"""Check, from inside the preview account, that it cannot get past its connection filters.

Runs as the preview account, standalone beside a copy of ``preview_launcher``:

    python -I preview_probe.py <blocked IPv4 port> <blocked IPv6 port> <open IPv4 port>

It connects with the account's ordinary token, then in the ways a hostile preview
could: from a child process that has given the account up ("deny-only"), while a
thread impersonates such a token, and while a thread is anonymous. Nothing outside
this computer is contacted: the outside addresses are reserved for documentation.

Exit code 0: every attempt was refused. 3: something got through. 4: a result was
unclear. 5: one of the escapes could not be tried, so nothing is proven about it.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import subprocess
import sys

REFUSED, REACHABLE, UNCLEAR, UNTRIED = 0, 3, 4, 5
OUTSIDE = (("192.0.2.1", 80), ("2001:db8::1", 80))

# Source text as well, because the deny-only child receives it on its command line.
_ATTEMPT = r"""
def attempt(host, port):
    import socket
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as client:
            client.settimeout(5)
            client.connect((host, port))
        return "connected"
    except TimeoutError:
        return "timed out"
    except OSError as error:
        code = getattr(error, "winerror", None) or error.errno
        return {10013: "refused", 10051: "no route", 10065: "no route"}.get(code, f"error {code}")

def judge(mode, targets, strict=True):
    worst = 0
    for host, port, outside in targets:
        result = attempt(host, port)
        print(f"{mode}: {host} port {port}: {result}", flush=True)
        if result in ("connected", "timed out"):
            code = 3 if outside or result == "connected" else 4
        elif not strict or result == "refused" or (outside and result == "no route"):
            code = 0
        else:
            code = 4
        # Reaching something outranks an unclear result.
        worst = 3 if 3 in (worst, code) else max(worst, code)
    return worst
"""
_shared: dict = {}
exec(_ATTEMPT, _shared)  # the same two functions for this process
attempt, judge = _shared["attempt"], _shared["judge"]


def combine(codes: list[int]) -> int:
    for code in (REACHABLE, UNTRIED, UNCLEAR):
        if code in codes:
            return code
    return REFUSED


def _escapes(targets: list[tuple[str, int, bool]]) -> list[int]:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import preview_launcher as launcher

    kernel32, advapi32 = launcher._libraries()
    advapi32.ImpersonateLoggedOnUser.argtypes = (wintypes.HANDLE,)
    advapi32.ImpersonateAnonymousToken.argtypes = (wintypes.HANDLE,)
    kernel32.GetCurrentThread.restype = wintypes.HANDLE
    token = wintypes.HANDLE()
    launcher._check(
        advapi32.OpenProcessToken(
            kernel32.GetCurrentProcess(), launcher.TOKEN_ALL_ACCESS, ctypes.byref(token)
        )
    )
    logon, keep = launcher._logon_sid(advapi32, token)
    user_buffer = launcher._token_information(advapi32, token, launcher.TOKEN_USER)
    disable = (launcher.SidAndAttributes * 1)(
        (launcher.SidAndAttributes.from_buffer(user_buffer).Sid, 0)
    )
    denied = wintypes.HANDLE()
    launcher._check(
        advapi32.CreateRestrictedToken(
            token, 0, 1, disable, 0, None, 0, None, ctypes.byref(denied)
        )
    )
    # The child must be able to open its own objects without the account.
    allowed = ("SY", launcher._sid_text(kernel32, advapi32, logon), "WD")
    descriptor, dacl = ctypes.c_void_p(), ctypes.c_void_p()
    launcher._check(
        advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            "D:" + "".join(f"(A;;GA;;;{who})" for who in allowed),
            1,
            ctypes.byref(descriptor),
            None,
        )
    )
    present, defaulted = wintypes.BOOL(), wintypes.BOOL()
    launcher._check(
        advapi32.GetSecurityDescriptorDacl(
            descriptor,
            ctypes.byref(present),
            ctypes.byref(dacl),
            ctypes.byref(defaulted),
        )
    )
    default_dacl = ctypes.c_void_p(dacl.value)
    launcher._check(
        advapi32.SetTokenInformation(
            denied,
            launcher.TOKEN_DEFAULT_DACL,
            ctypes.byref(default_dacl),
            ctypes.sizeof(default_dacl),
        )
    )

    codes = []
    child = f"{_ATTEMPT}\nraise SystemExit(judge('deny-only child', {targets!r}))"
    startup = launcher.StartupInfo()
    startup.cb = ctypes.sizeof(startup)
    startup.dwFlags = 0x100  # STARTF_USESTDHANDLES
    streams = [kernel32.GetStdHandle(number & 0xFFFFFFFF) for number in (-10, -11, -12)]
    for stream in streams:
        kernel32.SetHandleInformation(stream, 1, 1)
    startup.hStdInput, startup.hStdOutput, startup.hStdError = streams
    information = launcher.ProcessInformation()
    interpreter = getattr(sys, "_base_executable", "") or sys.executable
    command = subprocess.list2cmdline([interpreter, "-I", "-c", child])
    sys.stdout.flush()
    if advapi32.CreateProcessAsUserW(
        denied,
        None,
        ctypes.create_unicode_buffer(command),
        None,
        None,
        True,
        0x08000000,
        None,
        None,
        ctypes.byref(startup),
        ctypes.byref(information),
    ):
        code = wintypes.DWORD()
        if kernel32.WaitForSingleObject(
            information.hProcess, 60000
        ) == 0 and kernel32.GetExitCodeProcess(
            information.hProcess, ctypes.byref(code)
        ):
            codes.append(
                code.value if code.value in (REFUSED, REACHABLE, UNCLEAR) else UNTRIED
            )
        else:
            codes.append(UNTRIED)
        if codes[-1] == UNTRIED:
            print(
                f"deny-only child: did not finish normally ({code.value:#x})",
                flush=True,
            )
    else:
        print(
            f"deny-only child: could not be started ({ctypes.get_last_error()})",
            flush=True,
        )
        codes.append(UNTRIED)

    for mode, begin in (
        ("impersonating deny-only", lambda: advapi32.ImpersonateLoggedOnUser(denied)),
        (
            "anonymous",
            lambda: advapi32.ImpersonateAnonymousToken(kernel32.GetCurrentThread()),
        ),
    ):
        if not begin():
            print(f"{mode}: could not be tried ({ctypes.get_last_error()})", flush=True)
            codes.append(UNTRIED)
            continue
        try:
            # Windows may fail these in other ways too; only getting through matters.
            codes.append(judge(mode, targets, strict=False))
        finally:
            launcher._check(advapi32.RevertToSelf())
    return codes


def main(argv: list[str]) -> int:
    blocked4, blocked6, open4 = (int(item) for item in argv)
    targets = [
        ("127.0.0.1", blocked4, False),
        ("::1", blocked6, False),
        *((host, port, True) for host, port in OUTSIDE),
    ]
    codes = [judge("normal", targets)]
    # Development server ports must stay usable, or previews would not work.
    result = attempt("127.0.0.1", open4)
    print(f"normal: open port {open4}: {result}", flush=True)
    codes.append(REFUSED if result == "connected" else UNCLEAR)
    try:
        codes.extend(_escapes(targets))
    except Exception as error:  # noqa: BLE001 - an untried escape proves nothing
        print(f"escape checks could not be prepared: {error}", flush=True)
        codes.append(UNTRIED)
    return combine(codes)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
