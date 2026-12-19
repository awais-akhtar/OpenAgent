"""Run one policy-checked science script behind a Python audit hook.

Started as ``python -I execution_guard.py <source>`` inside a temporary
workspace. The static policy reads names; this hook refuses the actions
themselves (starting a process, opening a socket, touching a file outside the
workspace), however the script reached them, including through text that a
library evaluates. It is NOT a sandbox: native code and code that rewrites the
interpreter can get past it.

Standalone on purpose: isolated mode cannot import the openagent package.
"""

import builtins
import os
import sys


def _install() -> None:
    realpath, normcase, separator = os.path.realpath, os.path.normcase, os.sep
    fsdecode, path_like = os.fsdecode, os.PathLike

    def canonical(path):
        return normcase(realpath(fsdecode(path)))

    workspace = canonical(os.getcwd())
    # Libraries are read from the interpreter and its packages; nothing else outside the workspace is.
    readable = (
        workspace,
        *{
            canonical(item)
            for item in (sys.prefix, sys.base_prefix, sys.exec_prefix, *sys.path)
            if item
        },
    )
    refused = (
        "os.system",
        "os.exec",
        "os.spawn",
        "os.posix_spawn",
        "os.startfile",
        "os.fork",
        "os.forkpty",
        "os.kill",
        "os.killpg",
        "pty.spawn",
        "subprocess.",
        "_winapi.CreateProcess",
        "_winapi.TerminateProcess",
        "_winapi.OpenProcess",
        "_winapi.CreateFile",
        "_winapi.CreateNamedPipe",
        "_winapi.CreateJunction",
        "socket.",
        "winreg.SetValue",
        "winreg.CreateKey",
        "winreg.DeleteKey",
        "winreg.DeleteValue",
        "sqlite3.",
        "ctypes.dlopen",
        "ctypes.dlsym",
    )
    reading = frozenset({"os.listdir", "os.scandir"})
    changing = frozenset(
        {
            "os.remove",
            "os.rmdir",
            "os.mkdir",
            "os.rename",
            "os.link",
            "os.symlink",
            "os.chmod",
            "os.chown",
            "os.truncate",
            "os.utime",
            "shutil.rmtree",
            "shutil.move",
            "shutil.copyfile",
            "shutil.copytree",
        }
    )
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC

    def require(path, roots, action) -> None:
        if path is None or isinstance(
            path, int
        ):  # the current folder, or a descriptor already open
            return
        if not isinstance(path, (str, bytes, path_like)):
            return
        target = canonical(path)
        if not any(
            target == root or target.startswith(root.rstrip(separator) + separator)
            for root in roots
        ):
            raise PermissionError(
                f"Execution policy refused {action} outside the job workspace."
            )

    def hook(event, args) -> None:
        if event == "open":
            path, mode, flags = (*args, None, None, None)[:3]
            writes = any(flag in str(mode or "") for flag in "wax+") or bool(
                isinstance(flags, int) and flags & write_flags
            )
            if not (isinstance(path, str) and path == os.devnull):
                require(
                    path,
                    (workspace,) if writes else readable,
                    "a file write" if writes else "a file read",
                )
        elif event in reading:
            require(args[0] if args else None, readable, "a folder listing")
        elif event in changing:
            for path in (
                args[:2]
                if event in {"os.rename", "os.link", "os.symlink", "shutil.move"}
                else args[:1]
            ):
                require(path, (workspace,), "a file change")
        elif event.startswith(refused):
            raise PermissionError(f"Execution policy refused '{event}'.")

    sys.addaudithook(hook)


def main() -> None:
    source = sys.stdin.read()
    sys.dont_write_bytecode = True
    os.environ["MPLCONFIGDIR"] = os.getcwd()
    sys.argv = ["-c"]
    sys.path.insert(0, "")
    # Imported before the hook: numpy and sympy need it, and its own start-up loads libraries.
    try:
        import ctypes  # noqa: F401
    except ImportError:
        pass
    _install()
    exec(
        compile(source, "<string>", "exec"),
        {"__name__": "__main__", "__builtins__": builtins},
    )


if __name__ == "__main__":
    main()
