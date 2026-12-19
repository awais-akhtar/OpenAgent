"""Start a preview command so that it can write only where the preview account itself is allowed.

Runs as the preview account, standalone (standard library only; it is copied to a
folder that account can read but not change):

    python -I preview_launcher.py [--confine-services] <program> [arguments...]

It starts the program with a *write-restricted* copy of its own token: every
write must also be allowed to one of the restricting identifiers - this account,
this logon, or "Everyone". The owner grants the preview account only project
workspaces, so places that any user could write (another drive, a shared folder
open to "Users" or "Authenticated Users") are refused. Reading is not restricted
by this.

``--confine-services`` also keeps the program from asking shared Windows services
to use the network for it: "Authenticated Users" and "Interactive" are turned off
in its token (automatic proxy lookup and Delivery Optimization refuse it), and it
runs at low integrity (ping is refused). Low integrity also stops the program
opening this unrestricted launcher, or any other ordinary process of the account;
without that, both limits could be shed. The caller must first allow low-integrity
writes in the workspace (``preview_integrity.allow_low_writes``). Name lookups are
not affected by this.

``--container <file>`` additionally starts the program inside a Windows AppContainer,
which can read only what was granted to it and has no network, name lookups or
access to programs outside it. The file (written by the owner, read-only to the
preview account) names the container, its capability, environment and the relay
agent that carries the owner's browser connections over this launcher's standard
input and standard error. The program is never started unless Windows confirms
that it is inside the container.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import os
import re
import subprocess
import sys

TOKEN_ALL_ACCESS = 0xF01FF
DISABLE_MAX_PRIVILEGE = 0x1
WRITE_RESTRICTED = 0x8
TOKEN_USER, TOKEN_GROUPS, TOKEN_DEFAULT_DACL = 1, 2, 6
SE_GROUP_LOGON_ID = 0xC0000000
CONFINE_FLAG = "--confine-services"
# Groups some shared services require of their callers: Interactive, Authenticated Users.
SERVICE_GROUPS = ("S-1-5-4", "S-1-5-11")
TOKEN_INTEGRITY, LOW_INTEGRITY, SE_GROUP_INTEGRITY = 25, "S-1-16-4096", 0x20
CONTAINER_FLAG = "--container"
CWD_FLAG = "--cwd"
TOKEN_QUERY, TOKEN_IS_APPCONTAINER, SE_GROUP_ENABLED = 0x8, 29, 0x4
ATTRIBUTE_SECURITY_CAPABILITIES = 0x20009
CREATE_SUSPENDED, CREATE_NO_WINDOW, EXTENDED_STARTUPINFO_PRESENT = (
    0x4,
    0x08000000,
    0x80000,
)


class SidAndAttributes(ctypes.Structure):
    _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", wintypes.DWORD)]


class StartupInfo(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("lpReserved", wintypes.LPWSTR),
        ("lpDesktop", wintypes.LPWSTR),
        ("lpTitle", wintypes.LPWSTR),
        *(
            (name, wintypes.DWORD)
            for name in (
                "dwX",
                "dwY",
                "dwXSize",
                "dwYSize",
                "dwXCountChars",
                "dwYCountChars",
                "dwFillAttribute",
                "dwFlags",
            )
        ),
        ("wShowWindow", wintypes.WORD),
        ("cbReserved2", wintypes.WORD),
        ("lpReserved2", ctypes.c_void_p),
        ("hStdInput", wintypes.HANDLE),
        ("hStdOutput", wintypes.HANDLE),
        ("hStdError", wintypes.HANDLE),
    ]


class ProcessInformation(ctypes.Structure):
    _fields_ = [
        ("hProcess", wintypes.HANDLE),
        ("hThread", wintypes.HANDLE),
        ("dwProcessId", wintypes.DWORD),
        ("dwThreadId", wintypes.DWORD),
    ]


class StartupInfoEx(ctypes.Structure):
    _fields_ = [("StartupInfo", StartupInfo), ("lpAttributeList", ctypes.c_void_p)]


class SecurityCapabilities(ctypes.Structure):
    _fields_ = [
        ("AppContainerSid", ctypes.c_void_p),
        ("Capabilities", ctypes.POINTER(SidAndAttributes)),
        ("CapabilityCount", wintypes.DWORD),
        ("Reserved", wintypes.DWORD),
    ]


def _library(name: str, signatures: dict) -> ctypes.WinDLL:
    library = ctypes.WinDLL(name, use_last_error=True)
    for function, (result, *arguments) in signatures.items():
        getattr(library, function).restype = result
        getattr(library, function).argtypes = arguments
    return library


def _libraries():
    pointer, dword, handle, boolean = (
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.HANDLE,
        wintypes.BOOL,
    )
    kernel32 = _library(
        "kernel32",
        {
            "GetCurrentProcess": (handle,),
            "GetStdHandle": (handle, dword),
            "LocalFree": (pointer, pointer),
            "SetHandleInformation": (boolean, handle, dword, dword),
            "WaitForSingleObject": (dword, handle, dword),
            "GetExitCodeProcess": (boolean, handle, ctypes.POINTER(dword)),
            "CloseHandle": (boolean, handle),
            "ResumeThread": (dword, handle),
            "TerminateProcess": (boolean, handle, wintypes.UINT),
            "InitializeProcThreadAttributeList": (
                boolean,
                pointer,
                dword,
                dword,
                ctypes.POINTER(ctypes.c_size_t),
            ),
            "UpdateProcThreadAttribute": (
                boolean,
                pointer,
                dword,
                ctypes.c_size_t,
                pointer,
                ctypes.c_size_t,
                pointer,
                pointer,
            ),
        },
    )
    advapi32 = _library(
        "advapi32",
        {
            "OpenProcessToken": (boolean, handle, dword, ctypes.POINTER(handle)),
            "GetTokenInformation": (
                boolean,
                handle,
                ctypes.c_int,
                pointer,
                dword,
                ctypes.POINTER(dword),
            ),
            "SetTokenInformation": (boolean, handle, ctypes.c_int, pointer, dword),
            "ConvertStringSidToSidW": (
                boolean,
                wintypes.LPCWSTR,
                ctypes.POINTER(pointer),
            ),
            "ConvertSidToStringSidW": (
                boolean,
                pointer,
                ctypes.POINTER(wintypes.LPWSTR),
            ),
            "GetLengthSid": (dword, pointer),
            "ConvertStringSecurityDescriptorToSecurityDescriptorW": (
                boolean,
                wintypes.LPCWSTR,
                dword,
                ctypes.POINTER(pointer),
                pointer,
            ),
            "GetSecurityDescriptorDacl": (
                boolean,
                pointer,
                ctypes.POINTER(boolean),
                ctypes.POINTER(pointer),
                ctypes.POINTER(boolean),
            ),
            "CreateRestrictedToken": (
                boolean,
                handle,
                dword,
                dword,
                pointer,
                dword,
                pointer,
                dword,
                ctypes.POINTER(SidAndAttributes),
                ctypes.POINTER(handle),
            ),
            "CreateProcessAsUserW": (
                boolean,
                handle,
                wintypes.LPCWSTR,
                wintypes.LPWSTR,
                pointer,
                pointer,
                boolean,
                dword,
                pointer,
                wintypes.LPCWSTR,
                pointer,
                ctypes.POINTER(ProcessInformation),
            ),
        },
    )
    return kernel32, advapi32


def _check(success) -> None:
    if not success:
        raise ctypes.WinError(ctypes.get_last_error())


def _token_information(advapi32, token, kind: int):
    needed = wintypes.DWORD()
    advapi32.GetTokenInformation(token, kind, None, 0, ctypes.byref(needed))
    buffer = ctypes.create_string_buffer(needed.value)
    _check(
        advapi32.GetTokenInformation(
            token, kind, buffer, needed.value, ctypes.byref(needed)
        )
    )
    return buffer


def _logon_sid(advapi32, token):
    """This logon's own identifier; it grants the desktop and the pipes the process uses."""
    buffer = _token_information(advapi32, token, TOKEN_GROUPS)
    count = wintypes.DWORD.from_buffer(buffer).value

    class Groups(ctypes.Structure):
        _fields_ = [
            ("GroupCount", wintypes.DWORD),
            ("Groups", SidAndAttributes * count),
        ]

    for group in Groups.from_buffer(buffer).Groups:
        if group.Attributes & SE_GROUP_LOGON_ID == SE_GROUP_LOGON_ID:
            return group.Sid, buffer
    raise RuntimeError("the logon identifier of the preview account was not found")


def _sid_text(kernel32, advapi32, sid) -> str:
    text = wintypes.LPWSTR()
    _check(advapi32.ConvertSidToStringSidW(sid, ctypes.byref(text)))
    try:
        return str(text.value)
    finally:
        kernel32.LocalFree(text)


def _sid(advapi32, text: str) -> ctypes.c_void_p:
    """The identifier written as ``text``; it lives as long as this short-lived process."""
    sid = ctypes.c_void_p()
    _check(advapi32.ConvertStringSidToSidW(text, ctypes.byref(sid)))
    return sid


def restricted_token(confine_services: bool = False, container: str = ""):
    """A write-restricted copy of this process's token."""
    kernel32, advapi32 = _libraries()
    token = wintypes.HANDLE()
    _check(
        advapi32.OpenProcessToken(
            kernel32.GetCurrentProcess(), TOKEN_ALL_ACCESS, ctypes.byref(token)
        )
    )
    logon, keep = _logon_sid(advapi32, token)
    user_buffer = _token_information(advapi32, token, TOKEN_USER)
    account = SidAndAttributes.from_buffer(user_buffer).Sid
    everyone = _sid(advapi32, "S-1-1-0")
    # The account: its workspaces, and the pipes its processes create (Windows gives
    # those to the creator). "Everyone": devices such as NUL; folders rarely grant it.
    restricting = (SidAndAttributes * 3)((account, 0), (logon, 0), (everyone, 0))
    denied = SERVICE_GROUPS if confine_services else ()
    disabled = (SidAndAttributes * len(denied))(
        *((_sid(advapi32, text), 0) for text in denied)
    )
    restricted = wintypes.HANDLE()
    _check(
        advapi32.CreateRestrictedToken(
            token,
            DISABLE_MAX_PRIVILEGE | WRITE_RESTRICTED,
            len(disabled),
            disabled if denied else None,
            0,
            None,
            len(restricting),
            restricting,
            ctypes.byref(restricted),
        )
    )
    # Pipes and other objects the program creates must pass the restricted check too.
    allowed = (
        _sid_text(kernel32, advapi32, account),
        "SY",
        _sid_text(kernel32, advapi32, logon),
    )
    # Inside a container, access also needs an entry for the container itself.
    allowed += (container,) if container else ()
    descriptor, dacl = ctypes.c_void_p(), ctypes.c_void_p()
    _check(
        advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            "D:" + "".join(f"(A;;GA;;;{sid})" for sid in allowed),
            1,
            ctypes.byref(descriptor),
            None,
        )
    )
    present, defaulted = wintypes.BOOL(), wintypes.BOOL()
    _check(
        advapi32.GetSecurityDescriptorDacl(
            descriptor,
            ctypes.byref(present),
            ctypes.byref(dacl),
            ctypes.byref(defaulted),
        )
    )
    default_dacl = ctypes.c_void_p(dacl.value)
    _check(
        advapi32.SetTokenInformation(
            restricted,
            TOKEN_DEFAULT_DACL,
            ctypes.byref(default_dacl),
            ctypes.sizeof(default_dacl),
        )
    )
    if confine_services:
        low = SidAndAttributes(_sid(advapi32, LOW_INTEGRITY), SE_GROUP_INTEGRITY)
        _check(
            advapi32.SetTokenInformation(
                restricted,
                TOKEN_INTEGRITY,
                ctypes.byref(low),
                ctypes.sizeof(low) + advapi32.GetLengthSid(low.Sid),
            )
        )
    return restricted


def container_sid(name: str, *, register: bool = False) -> str:
    """The identifier of the container called ``name``; registering it is per account and needs no rights."""
    userenv = ctypes.WinDLL("userenv")
    pointer = ctypes.c_void_p
    userenv.CreateAppContainerProfile.argtypes = (
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        pointer,
        wintypes.DWORD,
        ctypes.POINTER(pointer),
    )
    userenv.DeriveAppContainerSidFromAppContainerName.argtypes = (
        wintypes.LPCWSTR,
        ctypes.POINTER(pointer),
    )
    userenv.CreateAppContainerProfile.restype = ctypes.c_long
    userenv.DeriveAppContainerSidFromAppContainerName.restype = ctypes.c_long
    sid = pointer()
    if register:
        result = userenv.CreateAppContainerProfile(
            name, name, "OpenAgent preview", None, 0, ctypes.byref(sid)
        )
        if result and result & 0xFFFFFFFF != 0x800700B7:  # already registered
            raise OSError(
                f"the preview container could not be registered (0x{result & 0xFFFFFFFF:08X})"
            )
        sid = pointer()
    result = userenv.DeriveAppContainerSidFromAppContainerName(name, ctypes.byref(sid))
    if result:
        raise OSError(
            f"the preview container has no identifier (0x{result & 0xFFFFFFFF:08X})"
        )
    kernel32, advapi32 = _libraries()
    return _sid_text(kernel32, advapi32, sid)


def mount(folder: str) -> str:
    """Give ``folder`` a drive letter that exists only for this logon; returns it (``"P:"``).

    Build tools read every folder above a project, up to the drive. A container may
    not list the owner's folders or the system drive, so the folder holding the
    project becomes a drive with nothing above it. The project must stay one level
    below the drive: file watchers misread a project that *is* a drive. Windows
    removes the letter when the logon ends.
    """
    kernel32 = _library(
        "kernel32",
        {
            "GetLogicalDrives": (wintypes.DWORD,),
            "DefineDosDeviceW": (
                wintypes.BOOL,
                wintypes.DWORD,
                wintypes.LPCWSTR,
                wintypes.LPCWSTR,
            ),
        },
    )
    used = kernel32.GetLogicalDrives()
    for letter in "PQRSTUVWXYZHIJKLMNO":
        if not used & (1 << (ord(letter) - ord("A"))):
            _check(kernel32.DefineDosDeviceW(0, letter + ":", folder))
            return letter + ":"
    raise OSError("no drive letter is free for the preview's project folder")


def moved(text: str, folder: str, drive: str) -> str:
    """``text`` with paths below ``folder`` rewritten to begin at ``drive``."""
    separator = chr(92)
    for written in (folder, folder.replace(separator, "/")):
        found = re.escape(written)
        text = re.sub(found + r"(?=[\\/])", lambda _: drive, text, flags=re.IGNORECASE)
        # The folder itself: a bare "P:" would mean the current folder of that drive.
        text = re.sub(
            found + r"(?=$|[;\"])",
            lambda _: drive + separator,
            text,
            flags=re.IGNORECASE,
        )
    return text


def start(
    command: list[str],
    token,
    streams: list,
    container: str = "",
    capabilities: tuple[str, ...] = (),
    cwd: str | None = None,
):
    """Start ``command`` with ``streams`` as its only inherited handles; returns its process handle.

    With ``container`` the program starts suspended and runs only after Windows
    confirms that it is inside an AppContainer.
    """
    kernel32, advapi32 = _libraries()
    startup = StartupInfoEx()
    information_in = startup.StartupInfo
    information_in.cb = ctypes.sizeof(StartupInfoEx if container else StartupInfo)
    information_in.dwFlags = 0x100  # STARTF_USESTDHANDLES
    information_in.hStdInput, information_in.hStdOutput, information_in.hStdError = (
        streams
    )
    flags, keep = CREATE_NO_WINDOW, []
    if container:
        granted = (SidAndAttributes * len(capabilities))(
            *((_sid(advapi32, text), SE_GROUP_ENABLED) for text in capabilities)
        )
        security = SecurityCapabilities(
            _sid(advapi32, container), granted, len(capabilities), 0
        )
        size = ctypes.c_size_t()
        kernel32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
        attributes = ctypes.create_string_buffer(size.value)
        _check(
            kernel32.InitializeProcThreadAttributeList(
                attributes, 1, 0, ctypes.byref(size)
            )
        )
        _check(
            kernel32.UpdateProcThreadAttribute(
                attributes,
                0,
                ATTRIBUTE_SECURITY_CAPABILITIES,
                ctypes.byref(security),
                ctypes.sizeof(security),
                None,
                None,
            )
        )
        startup.lpAttributeList = ctypes.addressof(attributes)
        flags |= CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT
        keep = [granted, security, attributes]
    for stream in streams:
        kernel32.SetHandleInformation(stream, 1, 1)  # inheritable
    information = ProcessInformation()
    try:
        # The environment is inherited from this launcher, and so is the folder unless given.
        _check(
            advapi32.CreateProcessAsUserW(
                token,
                None,
                ctypes.create_unicode_buffer(subprocess.list2cmdline(command)),
                None,
                None,
                True,
                flags,
                None,
                cwd,
                ctypes.byref(startup),
                ctypes.byref(information),
            )
        )
    finally:
        for stream in streams:
            kernel32.SetHandleInformation(stream, 1, 0)
        del keep
    if container:
        child, inside, needed = wintypes.HANDLE(), wintypes.DWORD(), wintypes.DWORD()
        try:
            if not (
                advapi32.OpenProcessToken(
                    information.hProcess, TOKEN_QUERY, ctypes.byref(child)
                )
                and advapi32.GetTokenInformation(
                    child,
                    TOKEN_IS_APPCONTAINER,
                    ctypes.byref(inside),
                    4,
                    ctypes.byref(needed),
                )
                and inside.value
            ):
                raise OSError(
                    "Windows did not place the command in the preview container; it was not run"
                )
            if kernel32.ResumeThread(information.hThread) == 0xFFFFFFFF:
                raise OSError("Windows could not resume the contained preview command")
        except BaseException:
            kernel32.TerminateProcess(information.hProcess, 126)
            kernel32.CloseHandle(information.hThread)
            kernel32.CloseHandle(information.hProcess)
            raise
        finally:
            if child:
                kernel32.CloseHandle(child)
    kernel32.CloseHandle(information.hThread)
    return information.hProcess


def run_conpty(command, token, cwd, cols, rows):
    """Host ConPTY in the sandbox account; only its restricted child executes code."""
    import threading
    import msvcrt

    msvcrt.setmode(sys.stdin.fileno(), os.O_BINARY)
    msvcrt.setmode(sys.stdout.fileno(), os.O_BINARY)
    k, a = _libraries()

    class Coord(ctypes.Structure):
        _fields_ = [("X", ctypes.c_short), ("Y", ctypes.c_short)]

    k.CreatePseudoConsole.argtypes = (
        Coord,
        wintypes.HANDLE,
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
    )
    k.CreatePseudoConsole.restype = ctypes.c_long
    k.ResizePseudoConsole.argtypes = (ctypes.c_void_p, Coord)
    k.ResizePseudoConsole.restype = ctypes.c_long
    k.ClosePseudoConsole.argtypes = (ctypes.c_void_p,)
    incoming, writer = os.pipe()
    reader, outgoing = os.pipe()
    os.set_blocking(incoming, True)
    console = ctypes.c_void_p()
    hr = k.CreatePseudoConsole(
        Coord(cols, rows),
        msvcrt.get_osfhandle(incoming),
        msvcrt.get_osfhandle(outgoing),
        0,
        ctypes.byref(console),
    )
    if hr < 0:
        raise OSError(f"CreatePseudoConsole failed: {hr:#x}")
    os.close(incoming)
    os.close(outgoing)
    size = ctypes.c_size_t()
    k.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
    attributes = ctypes.create_string_buffer(size.value)
    _check(k.InitializeProcThreadAttributeList(attributes, 1, 0, ctypes.byref(size)))
    _check(
        k.UpdateProcThreadAttribute(
            attributes, 0, 0x20016, console, ctypes.sizeof(console), None, None
        )
    )
    startup = StartupInfoEx()
    startup.StartupInfo.cb = ctypes.sizeof(startup)
    startup.lpAttributeList = ctypes.addressof(attributes)
    info = ProcessInformation()
    a.IsTokenRestricted.argtypes = (wintypes.HANDLE,)
    a.IsTokenRestricted.restype = wintypes.BOOL
    if not a.IsTokenRestricted(token):
        raise PermissionError("ConPTY requires an inherited restricted token")
    k.CreateProcessW.argtypes = a.CreateProcessAsUserW.argtypes[1:]
    k.CreateProcessW.restype = wintypes.BOOL
    # Windows copies redirected standard handles even with handle inheritance
    # disabled. Those handles carry our JSON protocol, not terminal input: the
    # child would otherwise race receive() and consume protocol frames as commands.
    # This standalone host has not started any threads yet.
    k.SetStdHandle.argtypes = (wintypes.DWORD, wintypes.HANDLE)
    k.SetStdHandle.restype = wintypes.BOOL
    numbers = [number & 0xFFFFFFFF for number in (-10, -11, -12)]
    saved = [k.GetStdHandle(number) for number in numbers]
    # A host started in its own process group ignores Ctrl+C, and the shell would
    # inherit that: typed Ctrl+C could then never interrupt a command.
    k.SetConsoleCtrlHandler.argtypes = (ctypes.c_void_p, wintypes.BOOL)
    k.SetConsoleCtrlHandler.restype = wintypes.BOOL
    _check(k.SetConsoleCtrlHandler(None, False))
    try:
        for number in numbers:
            _check(k.SetStdHandle(number, None))
        _check(
            k.CreateProcessW(
                None,
                ctypes.create_unicode_buffer(subprocess.list2cmdline(command)),
                None,
                None,
                False,
                EXTENDED_STARTUPINFO_PRESENT,
                None,
                cwd,
                ctypes.byref(startup),
                ctypes.byref(info),
            )
        )
    finally:
        for number, handle in zip(numbers, saved):
            k.SetStdHandle(number, handle)
        k.DeleteProcThreadAttributeList.argtypes = (ctypes.c_void_p,)
        k.DeleteProcThreadAttributeList(attributes)
    k.CloseHandle(info.hThread)

    def drain():
        try:
            while True:
                data = os.read(reader, 4096)
                if not data:
                    break
                while data:
                    written = os.write(sys.stdout.fileno(), data)
                    data = data[written:]
        except OSError:
            pass

    drainer = threading.Thread(target=drain, daemon=True)
    drainer.start()

    def receive():
        try:
            pending = b""
            while True:
                chunk = os.read(sys.stdin.fileno(), 4096)
                if not chunk:
                    break
                pending += chunk
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    message = json.loads(line)
                    if message.get("type") == "resize":
                        k.ResizePseudoConsole(
                            console,
                            Coord(
                                max(10, min(400, int(message["cols"]))),
                                max(4, min(200, int(message["rows"]))),
                            ),
                        )
                    elif message.get("type") == "input":
                        data = str(message["text"]).encode("utf-8")
                        while data:
                            written = os.write(writer, data)
                            data = data[written:]
        finally:
            k.TerminateProcess(info.hProcess, 1)

    threading.Thread(target=receive, daemon=True).start()
    k.WaitForSingleObject(info.hProcess, 0xFFFFFFFF)
    code = wintypes.DWORD()
    k.GetExitCodeProcess(info.hProcess, ctypes.byref(code))
    k.ClosePseudoConsole(console)
    k.CloseHandle(info.hProcess)
    # The shell's last output may still be on its way; this process ends on return.
    drainer.join(5)
    os.close(writer)
    if not drainer.is_alive():  # closing a descriptor still being read would block
        os.close(reader)
    return code.value


def run(command: list[str]) -> int:
    confine_services = command[:1] == [CONFINE_FLAG]
    if confine_services:
        command = command[1:]
    working = None
    if command[:1] == [CWD_FLAG]:
        if len(command) < 3:
            raise ValueError(
                "the restricted command needs a working directory and program"
            )
        working = command[1]
        command = command[2:]
    spec = None
    if command[:1] == [CONTAINER_FLAG]:
        with open(command[1], encoding="utf-8") as handle:
            spec = json.load(handle)
        command = command[2:]
    kernel32, advapi32 = _libraries()
    streams = [kernel32.GetStdHandle(number & 0xFFFFFFFF) for number in (-10, -11, -12)]
    # Nothing is inherited unless a start asks for it.
    for stream in streams:
        kernel32.SetHandleInformation(stream, 1, 0)
    container, capabilities = "", ()
    if spec:
        container = container_sid(spec["name"], register=True)
        if container != spec["sid"]:
            raise OSError(
                "the preview container identifier differs from the one that was granted access"
            )
        capabilities = tuple(spec["capabilities"])
        # The folder above the project: the owner lets the container list its names.
        folder = os.path.dirname(spec["workspace"])
        drive = mount(folder)
        os.environ.update(
            {
                key: moved(value, folder, drive)
                for key, value in spec["environment"].items()
            }
        )
        command = [moved(item, folder, drive) for item in command]
        # This launcher stays where it was started: in a folder the preview cannot write.
        working = moved(spec["cwd"], folder, drive)
    if not spec and command[:1] == ["--conpty-host"]:
        token = wintypes.HANDLE()
        _check(
            advapi32.OpenProcessToken(
                kernel32.GetCurrentProcess(), TOKEN_ALL_ACCESS, ctypes.byref(token)
            )
        )
    else:
        token = restricted_token(confine_services, container)
    agent = None
    if not spec and command[:1] == ["--conpty-host"]:
        return run_conpty(command[3:], token, working, int(command[1]), int(command[2]))
    if not spec and command[:1] == ["--conpty"]:
        command = [
            sys.executable,
            "-I",
            __file__,
            CONFINE_FLAG,
            CWD_FLAG,
            working,
            "--conpty-host",
            *command[1:],
        ]
    if not spec:
        process = start(command, token, streams, cwd=working)
    else:
        import msvcrt

        with open(os.devnull, "r+b") as null:
            nothing = msvcrt.get_osfhandle(null.fileno())
            # The agent alone is given the relay: requests on standard input, answers on standard error.
            agent = start(
                spec["agent"],
                token,
                [streams[0], streams[2], nothing],
                container,
                capabilities,
                cwd=os.path.dirname(spec["agent"][0]),
            )
            try:
                process = start(
                    command,
                    token,
                    [nothing, streams[1], streams[1]],
                    container,
                    capabilities,
                    cwd=working,
                )
            except BaseException:
                kernel32.TerminateProcess(agent, 126)
                kernel32.CloseHandle(agent)
                raise
    try:
        kernel32.WaitForSingleObject(process, 0xFFFFFFFF)
        code = wintypes.DWORD()
        _check(kernel32.GetExitCodeProcess(process, ctypes.byref(code)))
        return int(code.value)
    finally:
        if agent:
            kernel32.TerminateProcess(agent, 0)
            kernel32.CloseHandle(agent)
        kernel32.CloseHandle(process)


if __name__ == "__main__":
    try:
        sys.exit(run(sys.argv[1:]))
    except (OSError, ValueError, KeyError) as error:
        # Standard error carries the relay of a contained preview, so its log is standard output.
        print(
            f"OpenAgent preview: the restricted command could not be started: {error}",
            file=sys.stdout if CONTAINER_FLAG in sys.argv else sys.stderr,
        )
        sys.exit(126)
