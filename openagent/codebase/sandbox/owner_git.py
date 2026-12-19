"""Git run with the owner's rights on a CodeQ workspace, without running anything from it.

A preview can write anything inside its workspace. Git runs programs named by its
configuration (hooks, ``core.fsmonitor``, filter and diff drivers), so none of
that configuration may come from there:

* each managed workspace keeps its Git directory beside it (``owner-git``),
  where no preview is granted access, and the application tells Git to use that
  one; it never reads a ``.git`` inside the workspace (the pointer file left there
  is only for tools that run as part of the project's own commands);
* the stored configuration is reduced to settings that name no program;
* the owner's global and system configuration is replaced by the few harmless
  settings copied from it, so no driver exists for ``.gitattributes`` to select;
* hooks, the file system monitor and entering submodules are turned off.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
from openagent.infrastructure.process_control import NO_WINDOW
from openagent.infrastructure.util.files import is_link

GIT_DIRECTORY = "owner-git"
# Settings kept in a workspace's own configuration; none of them names a program.
_KEPT = re.compile(
    r"core\.(repositoryformatversion|filemode|logallrefupdates|symlinks|ignorecase|precomposeunicode"
    r"|autocrlf|eol|safecrlf|longpaths)"
    r"|user\.(name|email)|extensions\.(objectformat|refstorage)"
    r"|remote\..+\.(url|fetch|pushurl)|branch\..+\.(remote|merge)",
    re.DOTALL,
)
# Settings copied from the owner's global and system configuration.
_CARRIED = {
    "user.name",
    "user.email",
    "core.autocrlf",
    "core.eol",
    "core.safecrlf",
    "core.longpaths",
    "core.excludesfile",
    "core.quotepath",
    "init.defaultbranch",
}


def managed_git_dir(workspace: Path | str) -> Path | None:
    """The protected Git directory of a managed workspace; None for any other folder."""
    root = Path(workspace)
    candidate = root.parent / GIT_DIRECTORY
    return (
        candidate
        if root.name == "workspace" and candidate.is_dir() and not is_link(candidate)
        else None
    )


def has_repository(root: Path | str) -> bool:
    directory = managed_git_dir(root)
    if directory is not None:
        return (directory / "HEAD").is_file()
    return (Path(root) / ".git").exists()


def point_at_repository(workspace: Path) -> None:
    """Let ordinary tools in the workspace find its repository.

    Git run by the application never reads this file, so changing it affects nothing here.
    """
    pointer = workspace / ".git"
    if has_repository(workspace) and not os.path.lexists(pointer):
        pointer.write_text(
            f"gitdir: ../{GIT_DIRECTORY}\n", encoding="utf-8", newline="\n"
        )


def _query(arguments: list[str], cwd: Path) -> list[tuple[str, str]]:
    """``git config ... --list`` as pairs; reading configuration runs nothing."""
    git = shutil.which("git")
    if not git:
        return []
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith("GIT_")
    }
    completed = subprocess.run(
        [git, "config", *arguments, "-z", "--list"],
        cwd=str(cwd),
        env=environment,
        capture_output=True,
        timeout=20,
        stdin=subprocess.DEVNULL,
        creationflags=NO_WINDOW,
    )
    if completed.returncode != 0:
        return []
    pairs = []
    for item in completed.stdout.decode("utf-8", "replace").split("\0"):
        if item:
            key, separator, value = item.partition("\n")
            pairs.append((key, value if separator else "true"))
    return pairs


def _quoted(value: str) -> str:
    for old, new in (("\\", "\\\\"), ('"', '\\"'), ("\n", "\\n"), ("\t", "\\t")):
        value = value.replace(old, new)
    return f'"{value}"'


def _configuration(pairs: list[tuple[str, str]]) -> str:
    lines = ["[core]", "\tbare = false"]
    for key, value in pairs:
        if not _KEPT.fullmatch(key):
            continue
        section, rest = key.split(".", 1)
        subsection, _, name = rest.rpartition(".")
        if "\n" in subsection:
            continue
        header = section + (" " + _quoted(subsection) if subsection else "")
        lines += [f"[{header}]", f"\t{name} = {_quoted(value)}"]
    return "\n".join(lines) + "\n"


def _remove(path: Path) -> None:
    if is_link(path):
        try:
            os.rmdir(path)  # a junction or directory link: the link only
        except OSError:
            path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def sanitize(directory: Path) -> None:
    """Leave in a Git directory only data: no program names, hooks or links elsewhere."""
    if is_link(directory):
        raise PermissionError("protected Git directory is linked")
    for current, folders, files in os.walk(directory):
        for name in [*folders, *files]:
            path = Path(current, name)
            if is_link(path):
                _remove(path)
                if name in folders:
                    folders.remove(name)
    # ``commondir`` and ``gitdir`` would send Git to configuration elsewhere.
    for name in ("hooks", "info/attributes", "config.worktree", "commondir", "gitdir"):
        if os.path.lexists(directory / name):
            _remove(directory / name)
    config = directory / "config"
    if not (directory / "HEAD").is_file() and not config.is_file():
        return
    pairs = (
        _query(["--file", str(config), "--no-includes"], directory)
        if config.is_file()
        else []
    )
    text = _configuration(pairs)
    if (
        not config.is_file()
        or config.read_text(encoding="utf-8", errors="replace") != text
    ):
        config.write_text(text, encoding="utf-8", newline="\n")


def environment(workspace: Path | str) -> dict[str, str]:
    """Variables that make Git use the protected directory of ``workspace`` and run nothing."""
    root = Path(workspace)
    directory = root.parent / GIT_DIRECTORY
    if is_link(directory):
        raise PermissionError("protected Git directory is linked")
    if directory.is_dir():
        sanitize(directory)
    settings = [
        pair
        for scope in ("--system", "--global")
        for pair in _query([scope, "--includes"], root.parent)
        if pair[0] in _CARRIED
    ]
    # Later entries win, so these override anything above and in the repository.
    settings += [
        ("core.hooksPath", (directory / "no-hooks").as_posix()),
        ("core.fsmonitor", "false"),
        ("core.attributesFile", os.devnull),
        ("core.pager", "cat"),
        ("core.editor", "true"),
        ("diff.ignoreSubmodules", "all"),
        ("submodule.recurse", "false"),
        ("status.submoduleSummary", "false"),
        ("commit.gpgSign", "false"),
    ]
    values = {
        # Named even when it does not exist yet, so Git never searches the workspace for one.
        "GIT_DIR": str(directory),
        "GIT_WORK_TREE": str(root),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_ATTR_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_PAGER": "cat",
        "GIT_CONFIG_COUNT": str(len(settings)),
    }
    for number, (key, value) in enumerate(settings):
        values[f"GIT_CONFIG_KEY_{number}"], values[f"GIT_CONFIG_VALUE_{number}"] = (
            key,
            value,
        )
    return values
