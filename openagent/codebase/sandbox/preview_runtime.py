"""What a contained preview may read and run.

A preview inside an AppContainer can open only what was granted to it. The owner
grants it two things: its own project workspace, and *copies* of the Python and
Node runtimes (the installed ones are never changed). The copies are shared by all
previews through one capability; each workspace has a container of its own, so one
project's preview cannot read another's.

Node needs one change in its copy: it names the pipes to its child processes
outside the only place a container may create them. A Node build where that name is
not found exactly once cannot be contained and is refused.

No administrator rights are needed.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import struct
import threading
import uuid

from .preview_folders import read_dacl
from openagent.infrastructure.util.hashing import sha256_hex
from openagent.infrastructure.util.files import is_link, is_within

# libuv's pipe name as it is stored in node.exe, and the name that replaces it.
_PIPE_NAME = rb"\?\pipe\uv\%llu-%lu" + b"\0"
_LOCAL_PIPE_NAME = rb"\?\pipe\LOCAL\%llu" + b"\0"
_MODIFY, _READ_EXECUTE = 0x1301BF, 0x1200A9
_COMPLETE = ".openagent-complete"
_BUILD_LOCKS: dict[str, threading.Lock] = {}
_BUILD_LOCKS_LOCK = threading.Lock()
NODE_COMMANDS = {
    "node": "node.exe",
    "node.exe": "node.exe",
    "npm": "npm.cmd",
    "npm.cmd": "npm.cmd",
    "npx": "npx.cmd",
    "npx.cmd": "npx.cmd",
}
PYTHON_COMMANDS = {"python", "python.exe", "python3", "python3.exe"}

# Compatibility only, not a security control: what a container refuses that Node expects.
NODE_SHIM = r"""'use strict';
const fs = require('fs'), path = require('path'), cp = require('child_process');
// A container cannot ask Windows for a file's real path (refused, or reported as missing);
// the path as given is used for a file that does exist.
const refused = e => e && (e.code === 'EPERM' || e.code === 'EACCES' || e.code === 'ENOENT');
const keep = p => { const full = path.resolve(String(p)); fs.statSync(full); return full; };
const wrapSync = f => function (p, o) { try { return f.call(this, p, o); } catch (e) { if (!refused(e)) throw e; return keep(p); } };
const sync = fs.realpathSync, native = sync.native;
fs.realpathSync = wrapSync(sync); fs.realpathSync.native = wrapSync(native);
const wrapCallback = f => function (p, o, cb) {
  const done = typeof o === 'function' ? o : cb;
  f.call(this, p, typeof o === 'function' ? undefined : o, (e, r) => {
    if (!refused(e)) return done(e, r);
    let full; try { full = keep(p); } catch (x) { return done(x); }
    done(null, full);
  });
};
const callback = fs.realpath, callbackNative = callback.native;
fs.realpath = wrapCallback(callback); fs.realpath.native = wrapCallback(callbackNative);
const promised = fs.promises.realpath;
fs.promises.realpath = async (p, o) => { try { return await promised(p, o); } catch (e) { if (!refused(e)) throw e; return keep(p); } };
require('module').syncBuiltinESMExports();
// A container may not open NUL: an ignored stream gets a pipe that is discarded.
const spawn = cp.ChildProcess.prototype.spawn;
cp.ChildProcess.prototype.spawn = function (options) {
  let stdio = options.stdio || 'pipe';
  if (typeof stdio === 'string') stdio = [stdio, stdio, stdio];
  const ignored = [];
  if (Array.isArray(stdio)) {
    stdio = stdio.slice();
    for (let i = 0; i < 3; i++) if (stdio[i] === 'ignore') { stdio[i] = 'pipe'; ignored.push(i); }
    options = { ...options, stdio };
  }
  const result = spawn.call(this, options);
  for (const i of ignored) {
    const stream = this.stdio && this.stdio[i];
    if (!stream) continue;
    if (i === 0) stream.end(); else stream.resume();
    this.stdio[i] = null;
    this[['stdin', 'stdout', 'stderr'][i]] = null;
  }
  return result;
};
"""


class ContainmentRefused(ValueError):
    """The command or its runtime cannot be contained; nothing was started."""


def container_name(workspace: Path | str) -> str:
    key = os.path.normcase(str(Path(workspace).resolve()))
    return "OpenAgent.CodeQ." + sha256_hex(key)[:32]


def _capability(name: str) -> str:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return "S-1-15-3-1024-" + "-".join(
        str(part) for part in struct.unpack("<8I", digest)
    )


# Held by every preview container; grants nothing but reading the runtime copies.
RUNTIME_CAPABILITY = _capability("openagent.codeq.preview.runtime")


# ── permissions ───────────────────────────────────────────────────────────────
def _change_access(path: Path, sid: str, rights: int, mode: int) -> None:
    """Grant (mode 1) or revoke (mode 4) an inherited entry for ``sid``, also on existing contents."""
    if os.name != "nt":
        raise RuntimeError("preview permissions are a Windows facility")
    from ctypes import wintypes

    pointer, dword = ctypes.c_void_p, wintypes.DWORD

    class Trustee(ctypes.Structure):
        _fields_ = [
            ("multiple", pointer),
            ("operation", ctypes.c_int),
            ("form", ctypes.c_int),
            ("type", ctypes.c_int),
            ("name", pointer),
        ]

    class Access(ctypes.Structure):
        _fields_ = [
            ("permissions", dword),
            ("mode", ctypes.c_int),
            ("inheritance", dword),
            ("trustee", Trustee),
        ]

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.argtypes = (pointer,)
    advapi32.ConvertStringSidToSidW.argtypes = (
        wintypes.LPCWSTR,
        ctypes.POINTER(pointer),
    )
    advapi32.GetNamedSecurityInfoW.argtypes = (
        wintypes.LPCWSTR,
        ctypes.c_int,
        dword,
        pointer,
        pointer,
        ctypes.POINTER(pointer),
        pointer,
        ctypes.POINTER(pointer),
    )
    advapi32.SetEntriesInAclW.argtypes = (
        dword,
        ctypes.POINTER(Access),
        pointer,
        ctypes.POINTER(pointer),
    )
    advapi32.SetNamedSecurityInfoW.argtypes = (
        wintypes.LPWSTR,
        ctypes.c_int,
        dword,
        pointer,
        pointer,
        pointer,
        pointer,
    )
    for function in (
        advapi32.GetNamedSecurityInfoW,
        advapi32.SetEntriesInAclW,
        advapi32.SetNamedSecurityInfoW,
    ):
        function.restype = dword
    identity, current, updated, descriptor = pointer(), pointer(), pointer(), pointer()
    if not advapi32.ConvertStringSidToSidW(sid, ctypes.byref(identity)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        status = advapi32.GetNamedSecurityInfoW(
            str(path),
            1,
            4,
            None,
            None,
            ctypes.byref(current),
            None,
            ctypes.byref(descriptor),
        )
        if status:
            raise ctypes.WinError(status)
        # Inherited by files and folders; the trustee is given as an identifier.
        entry = Access(rights, mode, 3, Trustee(None, 0, 0, 0, identity.value))
        status = advapi32.SetEntriesInAclW(
            1, ctypes.byref(entry), current, ctypes.byref(updated)
        )
        status = status or advapi32.SetNamedSecurityInfoW(
            str(path), 1, 4, None, None, updated, None
        )
        if status:
            raise ctypes.WinError(status)
    finally:
        for item in (identity, updated, descriptor):
            if item:
                kernel32.LocalFree(item)


def allow_container(workspace: Path, sid: str) -> None:
    """Let the container ``sid`` read and change its workspace."""
    _change_access(workspace, sid, _MODIFY, 1)


def revoke_container(path: Path, sid: str) -> None:
    _change_access(path, sid, 0, 4)


# ── runtime copies ────────────────────────────────────────────────────────────
def patched_node(data: bytes) -> bytes:
    """``data`` (node.exe) naming its child pipes where a container may create them."""
    if data.count(_PIPE_NAME) != 1:
        raise ContainmentRefused(
            "this version of Node.js cannot be run inside the preview container "
            "(its pipe name was not found exactly once), so the preview was not started"
        )
    return data.replace(_PIPE_NAME, _LOCAL_PIPE_NAME.ljust(len(_PIPE_NAME), b"\0"))


def _fingerprint(*items: Path, extra: bytes = b"") -> str:
    digest = hashlib.sha256(extra)
    for item in items:
        item = Path(item)
        digest.update(f"{os.path.normcase(str(item))}\n".encode("utf-8"))
        if item.is_dir():
            # Directory mtimes do not change when an existing file inside a nested
            # runtime package is replaced. These copies include whole installations,
            # so fingerprint every entry's metadata to invalidate stale copies.
            pending = [item]
            entries: list[Path] = []
            while pending:
                folder = pending.pop()
                with os.scandir(folder) as children:
                    for child in children:
                        if child.is_symlink():
                            continue
                        path = Path(child.path)
                        entries.append(path)
                        if child.is_dir(follow_symlinks=False):
                            pending.append(path)
            for path in sorted(
                entries, key=lambda value: value.relative_to(item).as_posix().casefold()
            ):
                stat = path.stat(follow_symlinks=False)
                relative = path.relative_to(item).as_posix()
                digest.update(
                    f"{relative}|{stat.st_mode}|{stat.st_size}|{stat.st_mtime_ns}\n".encode(
                        "utf-8"
                    )
                )
        else:
            stat = item.stat()
            digest.update(f"{stat.st_size}|{stat.st_mtime_ns}\n".encode("utf-8"))
    return digest.hexdigest()[:16]


def _build(target: Path, fill) -> Path:
    """Create ``target`` completely or not at all."""
    target = Path(target)
    key = os.path.normcase(str(target.absolute()))
    with _BUILD_LOCKS_LOCK:
        lock = _BUILD_LOCKS.setdefault(key, threading.Lock())
    # Multiple preview starts can request the same copied interpreter at once.
    # Serialize only builds of that copy so a later builder cannot remove a
    # completed target between another builder's marker check and rename.
    with lock:
        return _build_locked(target, fill)


def _build_locked(target: Path, fill) -> Path:
    if is_link(target) or is_link(target / _COMPLETE):
        raise ContainmentRefused("preview runtime copy is linked outside its owner")
    if (target / _COMPLETE).is_file():
        return target
    staging = target.with_name(f"{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        staging.mkdir()
        fill(staging)
        (staging / _COMPLETE).write_text("", encoding="ascii")
        if (target / _COMPLETE).is_file():
            # Another build finished first; previews may already use it, so it is kept.
            return target
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return target


class Runtimes:
    """The runtime copies below ``root``, built when first needed."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _prepare(self) -> None:
        if is_link(self.root):
            raise ContainmentRefused(
                "preview runtime directory is linked outside its owner"
            )
        self.root.mkdir(parents=True, exist_ok=True)
        # Set before anything is copied, so that every copy inherits it.
        if RUNTIME_CAPABILITY not in read_dacl(self.root):
            _change_access(self.root, RUNTIME_CAPABILITY, _READ_EXECUTE, 1)

    def python(self, executable: Path) -> Path:
        """The copy of the Python installation holding ``executable``."""
        source = Path(executable).resolve().parent
        if (
            not (source / "Lib" / "os.py").is_file()
            or not (source / "python.exe").is_file()
        ):
            raise ContainmentRefused(
                f"the Python at {executable} is not a complete installation that can be copied into the "
                "preview container (a Store or virtual-environment Python is not), so the preview was not started"
            )
        shim = Path(__file__).with_name("preview_python_shim.py").read_bytes()
        agent = Path(__file__).with_name("preview_agent.py").read_bytes()
        stamped = [source / "python.exe", source / "Lib" / "os.py"]
        packages = source / "Lib" / "site-packages"
        stamped += [packages] if packages.is_dir() else []

        def fill(folder: Path) -> None:
            skipped = shutil.ignore_patterns("Doc", "tcl", "test", "include", "libs")
            shutil.copytree(
                source,
                folder,
                dirs_exist_ok=True,
                ignore=lambda path, names: (
                    skipped(path, names)
                    if Path(path) in (source, source / "Lib")
                    else set()
                ),
            )
            (folder / "Lib" / "sitecustomize.py").write_bytes(shim)
            (folder / "openagent_preview_agent.py").write_bytes(agent)

        self._prepare()
        return _build(
            self.root / f"python-{_fingerprint(*stamped, extra=shim + agent)}", fill
        )

    def node(self, executable: Path) -> Path:
        """The patched copy of the Node.js installation holding ``executable``."""
        source = Path(executable).resolve().parent
        npm = source / "node_modules" / "npm"
        # npm is copied as a complete tree. Its package.json often keeps the same
        # timestamp when a nested CLI file is replaced, so fingerprint the tree.
        stamped = [source / "node.exe"] + ([npm] if npm.is_dir() else [])
        shim = NODE_SHIM.encode("utf-8")

        def fill(folder: Path) -> None:
            (folder / "node.exe").write_bytes(
                patched_node((source / "node.exe").read_bytes())
            )
            for name in ("npm.cmd", "npx.cmd"):
                if (source / name).is_file():
                    shutil.copyfile(source / name, folder / name)
            if npm.is_dir():
                shutil.copytree(npm, folder / "node_modules" / "npm")
            (folder / "openagent_preview_shim.cjs").write_bytes(shim)

        self._prepare()
        return _build(
            self.root / f"node-{_fingerprint(*stamped, extra=shim + _LOCAL_PIPE_NAME)}",
            fill,
        )


# ── what to run ───────────────────────────────────────────────────────────────
def contained_plan(
    command: list[str],
    *,
    cwd: Path,
    workspace: Path,
    runtimes: Runtimes,
    host_python: str,
    path: str,
) -> tuple[list[str], list[str], dict[str, str]]:
    """The command to run inside the container, the relay agent, and the environment both need there.

    Raises ``ContainmentRefused`` when the command cannot be run contained.
    """
    workspace = Path(workspace).resolve()
    first = str(command[0])
    name = Path(first).name.lower()
    bare = not any(mark in first for mark in "\\/")
    # As Windows does, the folder the command runs in comes before the search path.
    local = Path(cwd, first)
    found = (
        (str(local) if local.is_file() else shutil.which(first, path=path))
        if bare
        else str(local)
    )
    resolved = Path(found).resolve() if found else None

    node_found = shutil.which("node", path=path)
    node = None
    if node_found:
        try:
            node = runtimes.node(Path(node_found))
        except ContainmentRefused:
            if name in NODE_COMMANDS:
                raise
    python_found = shutil.which("python", path=path)
    python = None
    if python_found:
        try:
            python = runtimes.python(Path(python_found))
        except ContainmentRefused:
            if name in PYTHON_COMMANDS:
                raise
    # The relay inside the container needs a Python even when the project does not.
    agent_python = python or runtimes.python(Path(host_python))

    leading: list[str] = []
    inside_workspace = resolved is not None and is_within(resolved, workspace)
    system = Path(os.environ.get("SystemRoot", r"C:\Windows")).resolve() / "System32"
    if inside_workspace and resolved.is_file():
        if (resolved.parent.parent / "pyvenv.cfg").is_file():
            raise ContainmentRefused(
                "a virtual environment starts a Python outside the project, which the preview container "
                "cannot read, so the preview was not started"
            )
        program = str(resolved)
    elif (
        name in PYTHON_COMMANDS
        and python
        and (bare or resolved.parent == Path(python_found).resolve().parent)
    ):
        program = str(python / "python.exe")
    elif (
        name in NODE_COMMANDS
        and node
        and (bare or resolved.parent == Path(node_found).resolve().parent)
    ):
        program = str(node / "node.exe")
        tool = NODE_COMMANDS[name].removesuffix(".cmd")
        if tool != "node.exe":
            # npm's own script, not its .cmd file (see the batch files below).
            script = node / "node_modules" / "npm" / "bin" / f"{tool}-cli.js"
            if not script.is_file():
                raise ContainmentRefused(
                    f"'{tool}' was not found beside the installed Node.js, so the preview was not started"
                )
            leading = [str(script)]
    elif resolved is not None and resolved.is_file() and is_within(resolved, system):
        program = str(resolved)
    elif name.split(".")[0] in {"pnpm", "yarn", "corepack"}:
        tool = name.split(".")[0]
        state = (
            "is installed, but cannot be run inside the preview container"
            if found
            else "was not found on this computer and cannot be downloaded inside the preview container"
        )
        raise ContainmentRefused(
            f"'{tool}' {state}. Use npm (for example 'npm run dev') for this preview. The preview was not started"
        )
    elif name.split(".")[0] == "git":
        raise ContainmentRefused(
            "'git' cannot be run inside the preview container; run Git outside a preview. "
            "The preview was not started"
        )
    else:
        raise ContainmentRefused(
            f"'{first}' cannot be run inside the preview container: only Python, Node.js (node, npm, npx), "
            "Windows system programs and programs inside the project can. The preview was not started"
        )

    search = [
        str(folder)
        for folder in (
            node,
            agent_python,
            agent_python / "Scripts",
            system,
            system.parent,
        )
        if folder
    ]
    home = workspace / ".openagent" / "preview-home"
    environment = {
        "PATH": os.pathsep.join(search),
        **{
            key: str(home)
            for key in (
                "USERPROFILE",
                "HOME",
                "APPDATA",
                "TEMP",
                "TMP",
                "NPM_CONFIG_CACHE",
            )
        },
        "NPM_CONFIG_UPDATE_NOTIFIER": "false",
        "NODE_OPTIONS": "--preserve-symlinks --preserve-symlinks-main"
        + (
            f' --require "{(node / "openagent_preview_shim.cjs").as_posix()}"'
            if node
            else ""
        ),
    }
    agent = [
        str(agent_python / "python.exe"),
        "-I",
        str(agent_python / "openagent_preview_agent.py"),
    ]
    run = [program, *leading, *map(str, command[1:])]
    if program.lower().endswith((".cmd", ".bat")):
        # In a container, Windows' command processor refuses to start a batch file
        # named by its full path unless it is called.
        run = [str(system / "cmd.exe"), "/d", "/c", "call", *run]
    return run, agent, environment
