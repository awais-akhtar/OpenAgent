"""Run CodeQ previews as a restricted Windows account that has no network.

Windows Firewall can block one *account* from the network, whatever program it
runs. A one-time setup (approved by the owner in the administrator prompt)
creates a local account used only for previews and the firewall rules that block
it. The application itself keeps running without administrator rights and starts
previews as that account. The firewall does not cover connections to this
computer, and a program can slip past its rule by giving up its own account in
its access token; ``preview_loopback`` refuses both, leaving only development
server ports on this computer. The owner's browser still reaches the preview.
Setup is only trusted after ``preview_probe``, started as the account, has been
refused in every way it knows, including those escapes. Setup tries the filters
temporarily first and keeps them only if that succeeds and the owner's own
connections are unaffected.

Writing is also confined: the command runs through ``preview_launcher`` with a
write-restricted token, so it can change files only inside its project workspace.
The launcher also runs it at low integrity and without the groups that let a
program ask shared Windows services to use the network for it.
The command itself then runs inside a Windows AppContainer (``preview_runtime``):
it can read only its project workspace, copies of the Python and Node runtimes and
what Windows shows every such program; it has no network and no name lookups; and
nothing outside it can be connected to. The owner's browser reaches the preview
through a relay (``preview_relay``). A command that cannot be run that way is
refused, never run with less protection. Containers need no administrator rights.

Not covered: Windows system files and anything granted to "all application
packages" stay readable, and not every Windows service has been examined.

    python -m openagent.codebase.sandbox.preview_sandbox status|setup|remove [--data-dir DIR]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid

from ...config import desktop_home
from ...domain.security.security_privacy import decrypt_text, encrypt_text
from ...infrastructure import process_control
from ...infrastructure.util.files import (
    atomic_write_bytes,
    atomic_write_json,
    is_link,
    read_or_create_secret,
)
from . import preview_launcher, preview_loopback, preview_probe, preview_runtime
from .preview_folders import (
    allow_listing,
    read_dacl,
    revoke_listing,
    with_entry,
    write_dacl,
)
from .preview_integrity import allow_low_writes, remove_low_label
from .preview_relay import PreviewRelay, ports_in_use

ACCOUNT = "OAPreview"
ACCOUNT_DESCRIPTION = "OpenAgent offline CodeQ previews"
RULE = "OpenAgent CodeQ preview - block network"
_SID = re.compile(r"^S-1-5-21(-\d+){4}$")
# How long a passed local-service check is trusted before it is made again.
_PROBE_TRUSTED_SECONDS = 300
_probe_passed: dict[tuple[str, str], float] = {}
# The contained preview last started in each workspace.
_previews: dict[str, "RestrictedProcess"] = {}
_SETUP_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$name = '__ACCOUNT__'
$secure = ConvertTo-SecureString $env:OPENAGENT_PREVIEW_SECRET -AsPlainText -Force
$user = Get-LocalUser -Name $name -ErrorAction SilentlyContinue
if ($user) {
  if ($user.Description -ne '__DESCRIPTION__') { throw "An unrelated account named $name already exists; nothing was changed." }
  Set-LocalUser -Name $name -Password $secure
  Enable-LocalUser -Name $name
} else {
  New-LocalUser -Name $name -Password $secure -PasswordNeverExpires -UserMayNotChangePassword -AccountNeverExpires -Description '__DESCRIPTION__' | Out-Null
  Add-LocalGroupMember -SID 'S-1-5-32-545' -Member $name
}
$sid = (Get-LocalUser -Name $name).SID.Value
Remove-NetFirewallRule -DisplayName '__RULE__*' -ErrorAction SilentlyContinue
foreach ($direction in 'Outbound', 'Inbound') {
  New-NetFirewallRule -DisplayName "__RULE__ ($direction)" -Direction $direction -Action Block -Profile Any -LocalUser "D:(A;;CC;;;$sid)" | Out-Null
}
$list = 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon\SpecialAccounts\UserList'
if (-not (Test-Path $list)) { New-Item -Path $list -Force | Out-Null }
New-ItemProperty -Path $list -Name $name -Value 0 -PropertyType DWord -Force | Out-Null
Write-Output $sid
"""

_REMOVE_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$name = '__ACCOUNT__'
$user = Get-LocalUser -Name $name -ErrorAction SilentlyContinue
if ($user -and $user.Description -ne '__DESCRIPTION__') { throw "The account named $name was not created by OpenAgent; nothing was changed." }
Remove-NetFirewallRule -DisplayName '__RULE__*' -ErrorAction SilentlyContinue
$list = 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon\SpecialAccounts\UserList'
if (Test-Path $list) { Remove-ItemProperty -Path $list -Name $name -ErrorAction SilentlyContinue }
if ($user) { Remove-LocalUser -Name $name }
"""

# Run before the protection is removed: nothing may start or keep running as the account.
_RETIRE_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$name = '__ACCOUNT__'
$user = Get-LocalUser -Name $name -ErrorAction SilentlyContinue
if (-not $user) { return }
if ($user.Description -ne '__DESCRIPTION__') { throw "The account named $name was not created by OpenAgent; nothing was changed." }
Disable-LocalUser -Name $name
foreach ($process in Get-CimInstance Win32_Process) {
  $owner = Invoke-CimMethod -InputObject $process -MethodName GetOwnerSid -ErrorAction SilentlyContinue
  if ($owner.Sid -eq $user.SID.Value) { Stop-Process -Id $process.ProcessId -Force -ErrorAction SilentlyContinue }
}
$left = @(Get-CimInstance Win32_Process | Where-Object {
  (Invoke-CimMethod -InputObject $_ -MethodName GetOwnerSid -ErrorAction SilentlyContinue).Sid -eq $user.SID.Value })
if ($left.Count) { throw "A preview is still running; nothing else was removed." }
"""

_VERIFY_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$user = Get-LocalUser -Name '__ACCOUNT__' -ErrorAction SilentlyContinue
$rules = @(Get-NetFirewallRule -DisplayName '__RULE__*' -ErrorAction SilentlyContinue | ForEach-Object {
  @{ direction = "$($_.Direction)"; action = "$($_.Action)"; enabled = "$($_.Enabled)";
     users = "$(($_ | Get-NetFirewallSecurityFilter).LocalUser)" } })
$off = @(Get-NetFirewallProfile -PolicyStore ActiveStore | Where-Object { "$($_.Enabled)" -ne 'True' } | ForEach-Object { $_.Name })
@{ sid = "$($user.SID.Value)"; enabled = [bool]$user.Enabled; rules = $rules; profiles_off = $off } | ConvertTo-Json -Depth 4 -Compress
"""


def _fill(script: str) -> str:
    return (
        script.replace("__ACCOUNT__", ACCOUNT)
        .replace("__DESCRIPTION__", ACCOUNT_DESCRIPTION)
        .replace("__RULE__", RULE)
    )


def _powershell(script: str, environment: dict[str, str] | None = None) -> str:
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", _fill(script)],
        capture_output=True,
        text=True,
        timeout=120,
        env=environment,
        creationflags=process_control.NO_WINDOW,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            (completed.stderr or completed.stdout).strip()[-600:] or "PowerShell failed"
        )
    return completed.stdout.strip()


def verification_problem(report: dict, sid: str) -> str:
    """Why the restricted account cannot be trusted to be offline; empty when it can."""
    if report.get("sid") != sid or not report.get("enabled"):
        return "the preview account is missing or disabled"
    if report.get("profiles_off"):
        return "Windows Firewall is turned off for: " + ", ".join(
            map(str, report["profiles_off"])
        )
    blocking = {
        rule.get("direction")
        for rule in report.get("rules") or []
        if rule.get("action") == "Block"
        and rule.get("enabled") == "True"
        and sid in str(rule.get("users", ""))
    }
    missing = {"Inbound", "Outbound"} - blocking
    if missing:
        return (
            "the firewall rule that blocks the preview account is missing or disabled for "
            + ", ".join(sorted(missing))
        )
    return ""


def _listener(
    host: str, family: int, ports: range = range(20011, 20211)
) -> socket.socket:
    """A listener of the owner's; by default on a port previews must not reach."""
    for port in ports:
        listener = socket.socket(family, socket.SOCK_STREAM)
        try:
            listener.bind((host, port))
            listener.listen(16)
            return listener
        except OSError:
            listener.close()
    raise RuntimeError("no free port for checking the local-service block")


def _local_service_problem(sandbox: "PreviewSandbox", report=None) -> str:
    """Try, as the preview account, to get past the filters; empty when Windows refuses every way."""
    credential = sandbox.credential()
    probe = sandbox._install_launcher(credential["sid"]).with_name("preview_probe.py")
    interpreter = getattr(sys, "_base_executable", "") or sys.executable
    system = os.environ.get("SystemRoot", r"C:\Windows")
    environment = {
        name: os.environ[name]
        for name in ("SystemRoot", "SystemDrive", "ComSpec", "PATH")
        if os.environ.get(name)
    }
    with (
        _listener("127.0.0.1", socket.AF_INET) as blocked4,
        _listener("::1", socket.AF_INET6) as blocked6,
        _listener("127.0.0.1", socket.AF_INET, range(49711, 49911)) as allowed,
        tempfile.TemporaryFile() as output,
    ):
        ports = [str(item.getsockname()[1]) for item in (blocked4, blocked6, allowed)]
        process = RestrictedProcess(
            credential["account"],
            credential["password"],
            [interpreter, "-I", str(probe), *ports],
            cwd=system,
            environment=environment,
            stdout=output,
            stderr=output,
        )
        try:
            code = process.wait(120)
        finally:
            process.release()
        output.seek(0)
        text = output.read().decode("utf-8", "replace").strip()
    if report:
        report(text)
    if code == preview_probe.REFUSED:
        return ""
    if code == preview_probe.REACHABLE:
        return "the preview account can still reach the network or services on this computer; run the setup again"
    last = (text.splitlines() or ["no output"])[-1][-200:]
    return f"the preview account's block could not be checked (exit {code}: {last}); run the setup again"


def _low_integrity_attempt(host: str, port: int) -> str:
    """Whether one of the owner's own low-integrity programs can still connect."""
    kernel32, advapi32 = preview_launcher._libraries()
    token, low_token = (
        preview_launcher.wintypes.HANDLE(),
        preview_launcher.wintypes.HANDLE(),
    )
    preview_launcher._check(
        advapi32.OpenProcessToken(
            kernel32.GetCurrentProcess(),
            preview_launcher.TOKEN_ALL_ACCESS,
            ctypes.byref(token),
        )
    )
    preview_launcher._check(
        advapi32.CreateRestrictedToken(
            token, 0, 0, None, 0, None, 0, None, ctypes.byref(low_token)
        )
    )
    label = preview_launcher.SidAndAttributes(
        preview_launcher._sid(advapi32, preview_launcher.LOW_INTEGRITY),
        preview_launcher.SE_GROUP_INTEGRITY,
    )
    preview_launcher._check(
        advapi32.SetTokenInformation(
            low_token,
            preview_launcher.TOKEN_INTEGRITY,
            ctypes.byref(label),
            ctypes.sizeof(label) + advapi32.GetLengthSid(label.Sid),
        )
    )
    interpreter = getattr(sys, "_base_executable", "") or sys.executable
    code = "import socket,sys; socket.create_connection((sys.argv[1], int(sys.argv[2])), 5)"
    startup, information = (
        preview_launcher.StartupInfo(),
        preview_launcher.ProcessInformation(),
    )
    startup.cb = ctypes.sizeof(startup)
    preview_launcher._check(
        advapi32.CreateProcessAsUserW(
            low_token,
            None,
            ctypes.create_unicode_buffer(
                subprocess.list2cmdline(
                    [interpreter, "-I", "-c", code, host, str(port)]
                )
            ),
            None,
            None,
            False,
            0x08000000,
            None,
            None,
            ctypes.byref(startup),
            ctypes.byref(information),
        )
    )
    status = preview_launcher.wintypes.DWORD()
    try:
        if kernel32.WaitForSingleObject(information.hProcess, 30000) != 0:
            return "did not finish"
        preview_launcher._check(
            kernel32.GetExitCodeProcess(information.hProcess, ctypes.byref(status))
        )
    finally:
        for handle in (information.hProcess, information.hThread, token, low_token):
            kernel32.CloseHandle(handle)
    return "connected" if status.value == 0 else f"failed (exit {status.value})"


def _owner_reach() -> dict[str, str]:
    """What the owner's own connections do now, on this computer and outwards."""
    reach = {}
    for host, family in (("127.0.0.1", socket.AF_INET), ("::1", socket.AF_INET6)):
        with _listener(host, family) as listener:
            reach[host] = preview_probe.attempt(host, listener.getsockname()[1])
            if os.name == "nt":
                reach[f"low integrity {host}"] = _low_integrity_attempt(
                    host, listener.getsockname()[1]
                )
    for host, port in preview_probe.OUTSIDE:
        reach[host] = preview_probe.attempt(host, port)
    return reach


def owner_problem(before: dict[str, str], after: dict[str, str]) -> str:
    """Why the filters appear to affect the owner; empty when they do not."""
    for host, earlier in before.items():
        now = after.get(host, "missing")
        local = host.removeprefix("low integrity ") in ("127.0.0.1", "::1")
        if (local and now != "connected") or (
            now == "refused" and earlier != "refused"
        ):
            return f"the owner's own connection to {host} changed from '{earlier}' to '{now}'"
    return ""


def _grant(folder: Path, *entries: str) -> None:
    completed = subprocess.run(
        ["icacls", str(folder), "/grant", *entries],
        capture_output=True,
        text=True,
        timeout=120,
        creationflags=process_control.NO_WINDOW,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"could not set the preview account's access to {folder}")


def _current_user_sid() -> str:
    completed = subprocess.run(
        ["whoami", "/user", "/fo", "csv", "/nh"],
        capture_output=True,
        text=True,
        timeout=60,
        creationflags=process_control.NO_WINDOW,
    )
    sid = completed.stdout.strip().rsplit(",", 1)[-1].strip('"')
    if (
        completed.returncode != 0
        or not _SID.match(sid)
        and not sid.startswith("S-1-12-1-")
    ):
        raise RuntimeError("could not identify the current Windows account")
    return sid


class PreviewSandbox:
    def __init__(self, data_dir: Path | str) -> None:
        self.data_dir = Path(data_dir)
        self.credential_path = self.data_dir / "preview-sandbox.json"
        self.key_path = self.data_dir / ".preview-sandbox-key"
        # Folders given the list-only entry, so removal can take it back.
        self.folders_path = self.data_dir / "preview-sandbox-folders.json"
        # Workspaces given a container's entry: {folder: container identifier}.
        self.containers_path = self.data_dir / "preview-sandbox-containers.json"

    def _install_launcher(self, sid: str) -> Path:
        """Copy the launcher where the preview account can read it and cannot change it."""
        folder = self.data_dir / "preview-runtime"
        if is_link(folder) or folder.resolve().parent != self.data_dir.resolve():
            raise PermissionError(
                "preview launcher directory escapes its data directory"
            )
        folder.mkdir(parents=True, exist_ok=True)
        _grant(folder, f"*{sid}:(OI)(CI)RX", f"*{_current_user_sid()}:(OI)(CI)F")
        for name in ("preview_launcher.py", "preview_probe.py"):
            target = folder / name
            if is_link(target):
                raise PermissionError("preview launcher file is linked")
            source = Path(__file__).with_name(name).read_bytes()
            if not target.is_file() or target.read_bytes() != source:
                # Several projects can start previews at once. Never let one
                # launcher observe a half-written copy during an update.
                atomic_write_bytes(target, source)
        target = folder / "preview_launcher.py"
        self._allow_listing(target, sid)
        return target

    def listed_folders(self) -> list[str]:
        try:
            return [
                str(item)
                for item in json.loads(self.folders_path.read_text(encoding="utf-8"))
            ]
        except FileNotFoundError:
            return []

    def _allow_listing(self, workspace: Path, sid: str) -> None:
        changed = allow_listing(workspace, sid)
        if changed:
            try:
                folders = sorted({*self.listed_folders(), *changed})
                atomic_write_json(self.folders_path, folders, indent=1)
            except BaseException as error:
                failed = revoke_listing(changed, sid)
                if failed:
                    error.add_note(
                        "preview folder listing rollback failed for: "
                        + ", ".join(failed)
                    )
                raise

    def contained_workspaces(self) -> dict[str, str]:
        try:
            return dict(json.loads(self.containers_path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            return {}

    def revoke_folder_access(self) -> list[str]:
        """Take every added entry and label back and delete the runtime copies.

        Returns the folders not restored; the records of what was added are kept
        until that list is empty, so a later attempt can finish the job.
        """
        failed: list[str] = []
        containers = self.contained_workspaces()
        account = self.credential()["sid"] if self.configured else ""
        folders = set(containers)
        # Also workspaces previewed before containers were recorded.
        folders.update(
            str(item.resolve())
            for item in self.data_dir.glob("codebase-workspaces/*/workspace")
            if (item / ".openagent" / "preview-home").is_dir()
        )
        for folder in sorted(folders):
            if not Path(folder).is_dir():
                continue
            try:
                for sid in filter(None, (containers.get(folder), account)):
                    preview_runtime.revoke_container(Path(folder), sid)
                    if revoke_listing([str(Path(folder).parent)], sid):
                        failed.append(str(Path(folder).parent))
                remove_low_label(folder)
            except OSError:
                failed.append(folder)
        runtime = self.data_dir / "preview-runtime"
        if runtime.is_dir():
            shutil.rmtree(runtime, ignore_errors=True)
            if runtime.is_dir():
                failed.append(str(runtime))
        if account:
            failed += revoke_listing(self.listed_folders(), account)
        if not failed:
            self.containers_path.unlink(missing_ok=True)
            self.folders_path.unlink(missing_ok=True)
        return failed

    def forget_credential(self) -> None:
        self.credential_path.unlink(missing_ok=True)
        self.key_path.unlink(missing_ok=True)

    # ── credential ────────────────────────────────────────────────────────────
    @property
    def configured(self) -> bool:
        return self.credential_path.is_file()

    def _key(self) -> str:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return read_or_create_secret(self.key_path)

    def save_credential(self, sid: str, password: str) -> None:
        if not _SID.match(sid):
            raise ValueError("unexpected account identifier")
        envelope = encrypt_text(password, self._key())
        atomic_write_json(
            self.credential_path, {"account": ACCOUNT, "sid": sid, "secret": envelope}
        )

    def credential(self) -> dict[str, str]:
        record = json.loads(self.credential_path.read_text(encoding="utf-8"))
        if record.get("account") != ACCOUNT or not _SID.match(
            str(record.get("sid", ""))
        ):
            raise ValueError("the stored preview account record is not valid")
        return {
            "account": ACCOUNT,
            "sid": record["sid"],
            "password": decrypt_text(record["secret"], self._key()),
        }

    # ── state ─────────────────────────────────────────────────────────────────
    def status(self) -> dict[str, object]:
        if not self.configured:
            return {
                "configured": False,
                "ready": False,
                "problem": "the offline preview account has not been set up",
            }
        try:
            credential = self.credential()
            sid = credential["sid"]
            problem = verification_problem(json.loads(_powershell(_VERIFY_SCRIPT)), sid)
            # A new setup changes the password, so an earlier pass is not reused for it.
            checked = (sid, credential["password"])
            if not problem and time.monotonic() >= _probe_passed.get(checked, 0):
                problem = _local_service_problem(self)
                if not problem:
                    _probe_passed[checked] = time.monotonic() + _PROBE_TRUSTED_SECONDS
        except Exception as exc:  # noqa: BLE001 - any doubt means "not ready"
            problem = f"the setup could not be verified: {exc}"
        return {"configured": True, "ready": not problem, "problem": problem}

    # ── launching ─────────────────────────────────────────────────────────────
    def launch(
        self,
        command: list[str],
        *,
        cwd: Path,
        workspace: Path,
        environment: dict[str, str],
        stdout,
        stderr,
    ):
        """Start ``command`` as the restricted account, inside the workspace's own container.

        It can read only the workspace and the runtime copies, and write only in the
        workspace. Raises ``ContainmentRefused`` when it cannot be run that way.
        """
        credential = self.credential()
        workspace = Path(workspace).resolve()
        launcher = self._install_launcher(credential["sid"])
        interpreter = getattr(sys, "_base_executable", "") or sys.executable
        runtimes = preview_runtime.Runtimes(launcher.parent / "contained")
        # Before the workspace is touched: a command that cannot be contained changes nothing in it.
        program, agent, inside = preview_runtime.contained_plan(
            command,
            cwd=Path(cwd),
            workspace=workspace,
            runtimes=runtimes,
            host_python=interpreter,
            path=environment.get("PATH", ""),
        )
        # The owner is granted explicitly too, or what the preview account creates would
        # belong to it alone and the application could not read or delete it.
        _grant(
            workspace,
            f"*{credential['sid']}:(OI)(CI)M",
            f"*{_current_user_sid()}:(OI)(CI)F",
        )
        # Names only, not contents, of the folders above: build tools read them.
        self._allow_listing(workspace, credential["sid"])
        home = workspace / ".openagent" / "preview-home"
        home.mkdir(parents=True, exist_ok=True)
        # The command runs at low integrity, which may write only where this mark is.
        allow_low_writes(workspace)
        env = dict(environment)
        # Machine locations Windows components expect; without SystemDrive they create a
        # literal "%SystemDrive%" folder in the workspace that the owner cannot delete.
        for name in (
            "SystemDrive",
            "ProgramData",
            "ProgramFiles",
            "ProgramFiles(x86)",
            "ALLUSERSPROFILE",
        ):
            if os.environ.get(name):
                env[name] = os.environ[name]
        for name in ("TEMP", "TMP", "NPM_CONFIG_CACHE"):
            env[name] = str(home)
        # The account's own profile, which Windows needs to set a container up. Inside
        # the container these point into the workspace (see ``contained_plan``).
        profile = (
            Path(os.environ.get("USERPROFILE", r"C:\Users\Default")).parent
            / credential["account"]
        )
        env.update(
            {
                "USERPROFILE": str(profile),
                "HOME": str(profile),
                "APPDATA": str(profile / "AppData" / "Roaming"),
                "LOCALAPPDATA": str(profile / "AppData" / "Local"),
            }
        )
        name = preview_runtime.container_name(workspace)
        container = preview_launcher.container_sid(name)
        # Recorded first, so an entry can always be taken back.
        granted = {**self.contained_workspaces(), str(workspace): container}
        atomic_write_json(self.containers_path, granted, indent=1)
        preview_runtime.allow_container(workspace, container)
        # Names only, of the one folder above: the preview sees the project through it.
        above = workspace.parent
        write_dacl(above, with_entry(read_dacl(above), container))
        # In the folder the preview account can read and cannot change.
        spec = launcher.parent / f"launch-{uuid.uuid4().hex}.json"
        spec.write_text(
            json.dumps(
                {
                    "name": name,
                    "sid": container,
                    "capabilities": [preview_runtime.RUNTIME_CAPABILITY],
                    "agent": agent,
                    "environment": inside,
                    "workspace": str(workspace),
                    "cwd": str(Path(cwd).resolve()),
                }
            ),
            encoding="utf-8",
        )
        others = ports_in_use()  # before the preview can hold any
        to_preview, relay_out = os.pipe()
        relay_in, from_preview = os.pipe()
        # The launcher's input and error streams carry the relay; its output is the log.
        try:
            with (
                open(to_preview, "rb", closefd=True) as incoming,
                open(from_preview, "wb", closefd=True) as outgoing,
            ):
                process = RestrictedProcess(
                    credential["account"],
                    credential["password"],
                    [
                        interpreter,
                        "-I",
                        str(launcher),
                        "--confine-services",
                        "--container",
                        str(spec),
                        *program,
                    ],
                    # Never a folder the preview can write: Windows looks for libraries in it.
                    cwd=str(launcher.parent),
                    environment=env,
                    stdin=incoming,
                    stdout=stdout,
                    stderr=outgoing,
                )
        except BaseException:
            os.close(relay_out)
            os.close(relay_in)
            spec.unlink(missing_ok=True)
            raise
        try:
            process.relay = PreviewRelay(relay_out, relay_in, others)
        except BaseException:
            # Construction may fail after the process is running; stop its job.
            try:
                process.release()
            except Exception:
                pass
            finally:
                for descriptor in (relay_out, relay_in):
                    try:
                        os.close(descriptor)
                    except OSError:
                        pass
                spec.unlink(missing_ok=True)
            raise
        process.spec = spec
        _previews[str(workspace)] = process
        return process

    def _prepare_workspace(self, cwd: Path, workspace: Path):
        """Make ``workspace`` usable by a restricted command or shell, outside a preview."""
        workspace, cwd = Path(workspace).resolve(), Path(cwd).resolve()
        if cwd != workspace and workspace not in cwd.parents:
            raise PermissionError("command directory is outside the workspace")
        preview = _previews.get(str(workspace))
        if preview is not None and preview.poll() is None:
            raise PermissionError(
                "a preview is running in this workspace; stop the preview first"
            )
        credential = self.credential()
        launcher = self._install_launcher(credential["sid"])
        # While a past preview's container entry is on the workspace, Windows refuses the
        # restricted token every file in it. The next preview adds the entry again.
        container = self.contained_workspaces().get(str(workspace))
        if container:
            preview_runtime.revoke_container(workspace, container)
        _grant(
            workspace,
            f"*{credential['sid']}:(OI)(CI)M",
            f"*{_current_user_sid()}:(OI)(CI)F",
        )
        self._allow_listing(workspace, credential["sid"])
        allow_low_writes(workspace)
        home = workspace / ".openagent" / "command-home"
        home.mkdir(parents=True, exist_ok=True)
        profile = (
            Path(os.environ.get("USERPROFILE", r"C:\Users\Default")).parent
            / credential["account"]
        )
        return credential, launcher, workspace, cwd, home, profile

    def launch_workspace_command(
        self,
        command: list[str],
        *,
        cwd: Path,
        workspace: Path,
        environment: dict[str, str],
        stdout,
        stderr,
    ) -> RestrictedProcess:
        """Run an arbitrary command with workspace writes and blocked external network.

        This is deliberately less restrictive than a contained preview: the
        command may read files the preview account can read. It still cannot
        write outside the labelled workspace, and failure never falls back to
        the owner's account.
        """
        state = self.status()
        if not state["ready"]:
            raise PermissionError(
                f"Commands in this workspace run only as the restricted account: {state['problem']}. "
                "Set it up with: python -m openagent.codebase.sandbox.preview_sandbox setup"
            )
        credential, launcher, workspace, cwd, home, profile = self._prepare_workspace(
            cwd, workspace
        )
        env = dict(environment)
        env.update(
            {
                "USERPROFILE": str(profile),
                "HOME": str(home),
                "APPDATA": str(home),
                "LOCALAPPDATA": str(home),
                "TEMP": str(home),
                "TMP": str(home),
                "NPM_CONFIG_CACHE": str(home),
            }
        )
        interpreter = getattr(sys, "_base_executable", "") or sys.executable
        return RestrictedProcess(
            credential["account"],
            credential["password"],
            [
                interpreter,
                "-I",
                str(launcher),
                preview_launcher.CONFINE_FLAG,
                preview_launcher.CWD_FLAG,
                str(cwd),
                *command,
            ],
            cwd=str(launcher.parent),
            environment=env,
            stdout=stdout,
            stderr=stderr,
        )

    def launch_workspace_shell(
        self, command: list[str], *, cwd: Path, workspace: Path, cols: int, rows: int
    ):
        """Start the approved interactive shell with the same write and network limits."""
        state = self.status()
        if not state["ready"]:
            raise PermissionError(str(state["problem"]))
        credential, launcher, workspace, cwd, home, profile = self._prepare_workspace(
            cwd, workspace
        )
        from .workspace import SandboxManager

        env = SandboxManager.safe_environment({})
        env.update(
            {
                "USERPROFILE": str(profile),
                "HOME": str(home),
                "APPDATA": str(home),
                "LOCALAPPDATA": str(home),
                "TEMP": str(home),
                "TMP": str(home),
                "NPM_CONFIG_CACHE": str(home),
            }
        )
        interpreter = getattr(sys, "_base_executable", "") or sys.executable
        argv = [
            interpreter,
            "-I",
            str(launcher),
            preview_launcher.CONFINE_FLAG,
            preview_launcher.CWD_FLAG,
            str(cwd),
            "--conpty",
            str(cols),
            str(rows),
            *command,
        ]
        return RestrictedShellPipe(credential, argv, launcher.parent, env)


class RestrictedShellPipe:
    """ConPTY transport to a persistent shell under the restricted account."""

    def __init__(self, credential, argv, cwd, environment):
        import codecs
        import threading

        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._write_lock = threading.Lock()
        incoming_read, incoming_write = os.pipe()
        outgoing_read, outgoing_write = os.pipe()
        self._input = os.fdopen(incoming_write, "wb", buffering=0)
        self._output = os.fdopen(outgoing_read, "rb", buffering=0)
        try:
            with (
                os.fdopen(incoming_read, "rb", buffering=0) as incoming,
                os.fdopen(outgoing_write, "wb", buffering=0) as outgoing,
            ):
                self._process = RestrictedProcess(
                    credential["account"],
                    credential["password"],
                    argv,
                    cwd=str(cwd),
                    environment=environment,
                    stdin=incoming,
                    stdout=outgoing,
                    stderr=outgoing,
                )
        except BaseException:
            self._input.close()
            self._output.close()
            raise

    def read(self, size):
        while True:
            data = self._output.read(size)
            text = self._decoder.decode(data, final=not data)
            if text:
                return text
            if not data:
                raise EOFError

    def write(self, text):
        self._send({"type": "input", "text": text})

    def _send(self, message):
        with self._write_lock:
            self._input.write((json.dumps(message) + "\n").encode("utf-8"))

    def isalive(self):
        return self._process.poll() is None

    def setwinsize(self, rows, cols):
        self._send({"type": "resize", "rows": rows, "cols": cols})

    def close(self, force=True):
        self._process.release()
        self._input.close()
        self._output.close()


class RestrictedProcess:
    """A process started under another account, held in its own kill-on-close job.

    This account may not open the other account's child processes, so the job is
    how the whole preview tree is stopped. It offers the parts of ``Popen`` the
    sandbox manager uses.
    """

    # Set for a contained preview: the owner's relay to it and the file it was started from.
    relay: PreviewRelay | None = None
    spec: Path | None = None

    def __init__(
        self,
        account: str,
        password: str,
        command: list[str],
        *,
        cwd: str,
        environment: dict[str, str],
        stdout,
        stderr,
        stdin=None,
    ) -> None:
        if os.name != "nt":
            raise RuntimeError("the offline preview account is a Windows facility")
        import msvcrt
        from ctypes import wintypes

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

        command_line = subprocess.list2cmdline(command)
        if len(command_line) >= 1024:
            raise ValueError(
                "the preview command is too long for the offline preview account"
            )
        advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        advapi32.CreateProcessWithLogonW.argtypes = (
            wintypes.LPCWSTR,
            wintypes.LPCWSTR,
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.LPCWSTR,
            wintypes.LPWSTR,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.LPCWSTR,
            ctypes.POINTER(StartupInfo),
            ctypes.POINTER(ProcessInformation),
        )
        advapi32.CreateProcessWithLogonW.restype = wintypes.BOOL
        for function, arguments, result in (
            (
                kernel32.AssignProcessToJobObject,
                (wintypes.HANDLE, wintypes.HANDLE),
                wintypes.BOOL,
            ),
            (kernel32.ResumeThread, (wintypes.HANDLE,), wintypes.DWORD),
            (
                kernel32.TerminateProcess,
                (wintypes.HANDLE, wintypes.UINT),
                wintypes.BOOL,
            ),
            (
                kernel32.TerminateJobObject,
                (wintypes.HANDLE, wintypes.UINT),
                wintypes.BOOL,
            ),
            (
                kernel32.GetExitCodeProcess,
                (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)),
                wintypes.BOOL,
            ),
            (
                kernel32.WaitForSingleObject,
                (wintypes.HANDLE, wintypes.DWORD),
                wintypes.DWORD,
            ),
            (kernel32.CloseHandle, (wintypes.HANDLE,), wintypes.BOOL),
        ):
            function.argtypes, function.restype = arguments, result
        self._kernel32 = kernel32
        self.args = command
        self.returncode: int | None = None
        self._job = process_control.new_kill_on_close_job()
        if not self._job:
            raise RuntimeError("could not create the job that stops a preview")
        self.relay = None
        self.spec = None
        block = ctypes.create_unicode_buffer(
            "".join(
                f"{key}={value}\0"
                for key, value in sorted(
                    environment.items(), key=lambda item: item[0].upper()
                )
            )
            + "\0"
        )
        with open(os.devnull, "rb") as nothing:
            handles = [
                msvcrt.get_osfhandle(stream.fileno())
                for stream in (stdin or nothing, stdout, stderr)
            ]
            startup = StartupInfo()
            startup.cb = ctypes.sizeof(StartupInfo)
            startup.dwFlags = 0x100  # STARTF_USESTDHANDLES
            startup.hStdInput, startup.hStdOutput, startup.hStdError = handles
            information = ProcessInformation()
            for item in handles:
                os.set_handle_inheritable(item, True)
            try:
                # LOGON_WITH_PROFILE; CREATE_SUSPENDED | CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT
                created = advapi32.CreateProcessWithLogonW(
                    account,
                    ".",
                    password,
                    0x1,
                    None,
                    ctypes.create_unicode_buffer(command_line),
                    0x4 | 0x08000000 | 0x400,
                    block,
                    cwd,
                    ctypes.byref(startup),
                    ctypes.byref(information),
                )
                error = ctypes.get_last_error()
            finally:
                for item in handles:
                    os.set_handle_inheritable(item, False)
        if not created:
            self._close_job()
            raise RuntimeError(
                f"could not start the preview as the offline account: {ctypes.FormatError(error).strip()}"
            )
        self.pid = int(information.dwProcessId)
        self._process = information.hProcess
        # Suspended until it is in the job: nothing may run that cannot be stopped.
        if not kernel32.AssignProcessToJobObject(self._job, self._process):
            kernel32.TerminateProcess(self._process, 1)
            kernel32.CloseHandle(information.hThread)
            kernel32.CloseHandle(self._process)
            self._process = None
            self._close_job()
            raise RuntimeError(
                "could not place the preview in its job; it was not started"
            )
        resumed = kernel32.ResumeThread(information.hThread)
        kernel32.CloseHandle(information.hThread)
        if resumed == 0xFFFFFFFF:
            kernel32.TerminateJobObject(self._job, 1)
            kernel32.CloseHandle(self._process)
            self._process = None
            self._close_job()
            raise RuntimeError(
                "could not resume the preview after placing it in its job"
            )

    def poll(self) -> int | None:
        from ctypes import wintypes

        if self.returncode is None and self._process:
            code = wintypes.DWORD()
            if self._kernel32.WaitForSingleObject(
                self._process, 0
            ) == 0 and self._kernel32.GetExitCodeProcess(
                self._process, ctypes.byref(code)
            ):
                self.returncode = int(code.value)
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        milliseconds = 0xFFFFFFFF if timeout is None else int(timeout * 1000)
        if self.returncode is None and (
            not self._process
            or self._kernel32.WaitForSingleObject(self._process, milliseconds) != 0
        ):
            raise subprocess.TimeoutExpired(self.args, timeout or 0)
        return int(self.poll() or 0)

    def terminate_tree(self) -> None:
        if self._job:
            self._kernel32.TerminateJobObject(self._job, 1)

    terminate = kill = terminate_tree

    def release(self) -> None:
        """End anything still running in the preview's job, even after the started process exited."""
        try:
            self.poll()  # remember the exit code of a command that already ended
            self.terminate_tree()
            if self._process and self.returncode is None:
                try:
                    self.wait(10)  # the job was just ended
                except subprocess.TimeoutExpired:
                    pass  # closing the kill-on-close job below is the final stop guarantee
        finally:
            # Closing the job kills any child that survived an unsuccessful termination request.
            self._close_job()
            if self._process:
                self._kernel32.CloseHandle(self._process)
                self._process = None
            try:
                if self.relay:
                    self.relay.close()
                    self.relay = None
            finally:
                if self.spec:
                    self.spec.unlink(missing_ok=True)
                    self.spec = None

    def relayed_url(self, url: str) -> str:
        """``url``, as the preview reports it, at the address the owner's browser can open."""
        return self.relay.url(url) if self.relay else ""

    def _close_job(self) -> None:
        if self._job:
            ctypes.WinDLL("kernel32").CloseHandle(ctypes.c_void_p(self._job))
            self._job = 0


class WorkspaceCommandSandbox(PreviewSandbox):
    """The workspace-write account boundary for managed CodeQ commands."""

    def launch(
        self,
        command: list[str],
        *,
        cwd: Path,
        workspace: Path,
        environment: dict[str, str],
        stdout,
        stderr,
    ):
        return self.launch_workspace_command(
            command,
            cwd=cwd,
            workspace=workspace,
            environment=environment,
            stdout=stdout,
            stderr=stderr,
        )


# ── one-time setup ────────────────────────────────────────────────────────────
def apply_setup(sandbox: PreviewSandbox, report=None) -> None:
    """Create or refresh the account, rules and filters. Needs administrator rights.

    The filters are kept only after a temporary copy of them passed every check.
    """
    password = secrets.token_urlsafe(24) + "aA1!"
    sid = (
        _powershell(_SETUP_SCRIPT, {**os.environ, "OPENAGENT_PREVIEW_SECRET": password})
        .splitlines()[-1]
        .strip()
    )
    # Recorded first: if the filters then fail, the setup is seen as incomplete and
    # previews are refused instead of falling back to the weaker guard.
    sandbox.save_credential(sid, password)
    owner = _current_user_sid()
    before = _owner_reach()

    def require(stage: str) -> None:
        after = _owner_reach()
        if report:
            report(f"{stage}: owner connections before {before} and now {after}")
        # The owner first: nothing else matters if their networking is affected.
        problem = owner_problem(before, after) or _local_service_problem(
            sandbox, report
        )
        if problem:
            raise RuntimeError(
                f"{stage} check failed, the filters were not kept: {problem}"
            )

    with preview_loopback.trial(sid, owner):
        require("temporary filters")
    try:
        preview_loopback.apply(sid, owner)
        require("saved filters")
    except BaseException:
        preview_loopback.remove()
        raise


def apply_remove(sandbox: PreviewSandbox) -> None:
    """Stop every preview, then delete the account, rules and filters. Needs administrator rights.

    The stored records stay: the owner's side still needs them to take back what was granted.
    """
    _powershell(_RETIRE_SCRIPT)
    preview_loopback.remove()
    _powershell(_REMOVE_SCRIPT)


def clean_up_after_removal(sandbox: PreviewSandbox) -> int:
    """As the owner, after the account is gone: revoke its entries, then forget it."""
    failed = sandbox.revoke_folder_access()
    for folder in failed:
        print(f"Could not remove the preview account's entry from {folder}")
    if failed:
        print(
            "The account is removed. Run remove again to finish; its records were kept."
        )
        return 1
    sandbox.forget_credential()
    return 0


def _is_administrator() -> bool:
    return os.name == "nt" and bool(ctypes.windll.shell32.IsUserAnAdmin())


def _run_elevated(arguments: list[str]) -> int:
    """Re-run this module through the Windows administrator prompt and wait for it."""
    root = str(Path(__file__).resolve().parents[3])
    code = (
        f"import sys; sys.path.insert(0, {root!r}); "
        f"from openagent.codebase.sandbox.preview_sandbox import main; sys.exit(main({arguments!r}))"
    )
    parameters = subprocess.list2cmdline(["-c", code])
    script = (
        "$p = Start-Process -FilePath $env:OA_PYTHON -ArgumentList $env:OA_PARAMETERS "
        "-Verb RunAs -Wait -PassThru; exit $p.ExitCode"
    )
    return subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        env={**os.environ, "OA_PYTHON": sys.executable, "OA_PARAMETERS": parameters},
    ).returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline CodeQ preview account (Windows)."
    )
    parser.add_argument("action", choices=("status", "setup", "remove"))
    parser.add_argument("--data-dir", default="")
    # The part of "remove" run through the administrator prompt.
    parser.add_argument("--elevated-step", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args(argv)
    if os.name != "nt":
        print("The offline preview account is a Windows facility.")
        return 2
    directory = Path(options.data_dir or desktop_home()).resolve()
    sandbox = PreviewSandbox(directory)
    removing = options.action == "remove" and not options.elevated_step
    if options.action != "status" and not _is_administrator():
        print("Windows will ask you to approve this as administrator.")
        step = ["--elevated-step"] if removing else []
        code = _run_elevated([options.action, "--data-dir", str(directory), *step])
        if code == 0 and removing:
            code = clean_up_after_removal(sandbox)
            if code:
                return code
        if code != 0:
            print(f"Not completed (exit {code}). The prompt may have been declined.")
            return code
    elif options.action != "status":
        try:
            (apply_setup if options.action == "setup" else apply_remove)(sandbox)
        except Exception as exc:  # shown in the elevated window before it closes
            (directory / "preview-sandbox-error.log").write_text(
                str(exc), encoding="utf-8"
            )
            print(exc)
            return 1
        (directory / "preview-sandbox-error.log").unlink(missing_ok=True)
        return clean_up_after_removal(sandbox) if removing else 0
    error = directory / "preview-sandbox-error.log"
    if error.is_file():
        print(error.read_text(encoding="utf-8"))
    print(json.dumps(sandbox.status(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
