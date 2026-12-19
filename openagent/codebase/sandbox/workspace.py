"""Workspace isolation, snapshots, and command execution backends."""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import tarfile
import tempfile
import threading
import time
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit
from uuid import uuid4

from ...infrastructure import process_control
from ...infrastructure.util.files import atomic_write_json
from ...domain.security.process_policy import ProcessPolicy, run_process
from . import owner_git
from .preview_sessions import reported_urls
from ..repository import (
    IGNORED_NAMES,
    RepositoryBoundaryError,
    RepositoryIntelligence,
    walk_tree,
)
from openagent.infrastructure.util.files import is_link, is_within
from openagent.infrastructure.util.limits import MIB
from openagent.infrastructure.process_control import NO_WINDOW


SECRET_NAME_PARTS = (
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PRIVATE_KEY",
    "API_KEY",
    "ACCESS_KEY",
)
ALLOWED_ENV = {
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "TEMP",
    "TMP",
    "HOME",
    "USERPROFILE",
    "LANG",
}
# A preview's log is cut back to its newer half when it grows past this.
LOG_LIMIT_BYTES = 4 * MIB
UNTRUSTED_REASON = (
    "A project preview has run in this workspace, so its files are untrusted: the preview could have "
    "changed any of them, including installed dependencies. Running this executes them with your "
    "account's full access. Approving allows CodeQ to run commands in this project until another "
    "preview is started."
)


class UntrustedFilesError(PermissionError):
    """Refused until the owner accepts that a preview may have changed the files."""


class CappedLog:
    """A pipe the owner drains into a file of bounded size.

    The process gets only the pipe, so it can neither grow the file past the limit
    nor move about in it.
    """

    def __init__(self, path: Path, limit: int | None = None) -> None:
        read_end, write_end = os.pipe()
        writer = None
        file = None
        try:
            writer = os.fdopen(write_end, "wb", buffering=0)
            file = path.open("w+b")
            self._writer = writer
            self._limit = limit or LOG_LIMIT_BYTES
            self._thread = threading.Thread(
                target=self._drain,
                args=(read_end, file),
                name="codeq-preview-log",
                daemon=True,
            )
            self._thread.start()
        except Exception:
            if file is not None:
                file.close()
            if writer is None:
                os.close(write_end)
            else:
                writer.close()
            os.close(read_end)
            raise

    def fileno(self) -> int:
        return self._writer.fileno()

    def detach(self) -> None:
        """Close the owner's writing end, once the process has its own."""
        self._writer.close()

    def _drain(self, descriptor: int, file) -> None:
        size = 0
        try:
            while chunk := os.read(descriptor, 65536):
                file.write(chunk)
                size += len(chunk)
                if size > self._limit:
                    file.seek(size - self._limit // 2)
                    kept = file.read()
                    file.seek(0)
                    file.write(kept)
                    file.truncate()
                    size = len(kept)
                file.flush()
        except OSError:
            pass  # a full disk; closing the pipe tells the process
        finally:
            file.close()
            os.close(descriptor)

    @property
    def closed(self) -> bool:
        return self._writer.closed and not self._thread.is_alive()

    def settle(self, seconds: float) -> None:
        """Wait for output still on its way; returns at once while writers remain after that."""
        self._thread.join(seconds)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.detach()
        self.settle(1.0)


def _tail(path: str, characters: int) -> str:
    """The last ``characters`` of a log, reading no more of the file than that needs."""
    try:
        with open(path, "rb") as source:
            size = source.seek(0, os.SEEK_END)
            source.seek(max(0, size - characters * 4))
            data = source.read(characters * 4)
    except OSError:
        return ""
    return (
        data.decode("utf-8", errors="replace")
        .replace("\r\n", "\n")
        .replace("\r", "\n")[-characters:]
    )


@dataclass(frozen=True)
class CommandResult:
    command: list[str]
    cwd: str
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float
    timed_out: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "cwd": self.cwd,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_ms": round(self.duration_ms, 3),
            "timed_out": self.timed_out,
        }


@contextmanager
def _open_snapshot_archive(
    path: Path, expected_sha256: str | None
) -> Iterator[tarfile.TarFile]:
    """Verify the exact file handle that tarfile will later read."""
    with path.open("rb") as source:
        if expected_sha256 is not None:
            if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
                raise RepositoryBoundaryError("snapshot has no valid recorded digest")
            if hashlib.file_digest(source, "sha256").hexdigest() != expected_sha256:
                raise RepositoryBoundaryError(
                    "snapshot digest differs from its recorded value"
                )
            source.seek(0)
        with tarfile.open(fileobj=source, mode="r:gz") as archive:
            yield archive


class SandboxManager:
    """Create disposable local or Docker-backed project workspaces."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._snapshot_directory().mkdir(exist_ok=True)
        self._processes: dict[str, dict[str, Any]] = {}
        self._process_lock = threading.RLock()
        # Called with a workspace path once a preview has started there.
        self.on_untrusted: list[Callable[[Path], Any]] = []
        # Workspaces made before Git metadata was kept outside them are moved now.
        for workspace in self.root.glob("*/workspace"):
            try:
                directory = self._workspace_directory(workspace.parent.name)
            except (ValueError, RepositoryBoundaryError):
                continue
            if workspace.resolve().parent == directory and not is_link(workspace):
                self._protect(workspace)
        self._restore_managed_processes()

    def _protect(self, workspace: Path) -> None:
        """Keep a workspace's Git metadata beside it, and remember earlier contained previews."""
        directory = workspace.parent / owner_git.GIT_DIRECTORY
        if is_link(directory) or directory.resolve().parent != workspace.parent:
            raise RepositoryBoundaryError(
                "protected Git directory escapes workspace owner"
            )
        if not directory.is_dir():
            inside = workspace / ".git"
            if inside.is_dir() and not is_link(inside):
                try:
                    os.replace(inside, directory)
                except OSError:
                    pass  # in use: left where it is, and never read
            directory.mkdir(exist_ok=True)
            owner_git.sanitize(directory)
            owner_git.point_at_repository(workspace)
        if (workspace / ".openagent" / "preview-home").is_dir() and self.preview_record(
            workspace.parent.name
        ) is None:
            self.mark_preview(workspace.parent.name, contained=True)

    # ── workspaces that have hosted a preview ─────────────────────────────────
    def _workspace_directory(self, workspace_id: str) -> Path:
        if type(workspace_id) is not str or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", workspace_id
        ):
            raise ValueError("workspace ID must be one bounded path segment")
        directory = self.root / workspace_id
        if is_link(directory) or directory.resolve().parent != self.root:
            raise RepositoryBoundaryError("workspace directory escapes sandbox root")
        return directory

    def _snapshot_directory(self) -> Path:
        directory = self.root / "snapshots"
        if is_link(directory) or directory.resolve() != directory:
            raise RepositoryBoundaryError("snapshot directory escapes sandbox root")
        return directory

    def _preview_record_path(self, workspace_id: str) -> Path:
        return self._workspace_directory(workspace_id) / "preview-hosted.json"

    def preview_record(self, workspace_id: str) -> dict[str, bool] | None:
        try:
            return dict(
                json.loads(
                    self._preview_record_path(workspace_id).read_text(encoding="utf-8")
                )
            )
        except FileNotFoundError:
            return None
        except (OSError, ValueError, TypeError):
            return {
                "contained": True,
                "accepted": False,
            }  # unreadable: the careful reading

    def mark_preview(self, workspace_id: str, *, contained: bool) -> None:
        earlier = self.preview_record(workspace_id) or {}
        record = {
            "contained": contained or bool(earlier.get("contained")),
            "accepted": False,
        }
        self._preview_record_path(workspace_id).write_text(
            json.dumps(record), encoding="utf-8"
        )

    def _restore_preview_record(
        self, workspace_id: str, record: dict[str, bool] | None
    ) -> None:
        """Put the record back when nothing was started after ``mark_preview``."""
        if record is None:
            self._preview_record_path(workspace_id).unlink(missing_ok=True)
        else:
            self._preview_record_path(workspace_id).write_text(
                json.dumps(record), encoding="utf-8"
            )

    def untrusted(self, workspace_id: str) -> bool:
        """Whether a preview may have changed files the owner has not agreed to run since."""
        record = self.preview_record(workspace_id)
        return record is not None and not record.get("accepted")

    def accept_untrusted(self, workspace_id: str) -> None:
        record = self.preview_record(workspace_id)
        if record is not None:
            self._preview_record_path(workspace_id).write_text(
                json.dumps({**record, "accepted": True}), encoding="utf-8"
            )

    def create(
        self,
        workspace_id: str,
        *,
        source: str | Path,
        backend: str = "local",
        branch: str = "",
    ) -> dict[str, Any]:
        """Copy ``source`` into a new workspace.

        A restricted workspace may be made, read and edited before its account is set up;
        every command in it is refused until then.
        """
        directory = self._workspace_directory(workspace_id)
        source_path = Path(source).expanduser().resolve()
        if not source_path.is_dir():
            raise ValueError("source repository must be an existing directory")
        if backend not in {"local", "restricted", "docker", "hosted"}:
            raise ValueError(
                "sandbox backend must be local, restricted, docker, or hosted"
            )
        if backend == "restricted" and os.name != "nt":
            raise ValueError("restricted backend requires Windows")
        if backend == "docker" and shutil.which("docker") is None:
            raise ValueError("Docker backend requested but docker is not installed")
        if (
            backend == "hosted"
            and not os.getenv("OPENAGENT_HOSTED_SANDBOX_COMMAND", "").strip()
        ):
            raise ValueError("Hosted backend requires OPENAGENT_HOSTED_SANDBOX_COMMAND")
        destination = (directory / "workspace").resolve()
        if destination.parent != directory:
            raise RepositoryBoundaryError("workspace path escapes sandbox root")
        if is_within(destination, source_path):
            raise RepositoryBoundaryError(
                "sandbox destination cannot be inside its source"
            )
        if destination.exists():
            raise ValueError("workspace already exists")
        destination.parent.mkdir(parents=True, exist_ok=True)
        # A failed copy must not leave a workspace that looks ready to adopt.
        with tempfile.TemporaryDirectory(
            prefix="workspace-copy-", dir=directory
        ) as temporary:
            staged = Path(temporary) / "workspace"
            shutil.copytree(
                source_path, staged, ignore=self._copy_ignore, symlinks=False
            )
            staged.rename(destination)
        git = shutil.which("git")
        # A ".git" file points at a repository elsewhere (a worktree or submodule
        # of the source); the copy gets its own metadata instead.
        if (destination / ".git").is_file():
            (destination / ".git").unlink()
        self._protect(destination)
        # CodeQ always gives local workspaces a run branch. A newly opened
        # folder is not necessarily a Git repository, so create Git metadata
        # only in the isolated copy; never initialize or stage the user's
        # source directory. This keeps checkout and diff tools usable for
        # ordinary folders as well as cloned repositories.
        if (
            git
            and backend in {"local", "restricted"}
            and branch
            and not owner_git.has_repository(destination)
        ):
            initialized = self._run_git(
                [git, "init", "--quiet"], destination, destination, timeout=20
            )
            if initialized.exit_code != 0:
                raise ValueError(
                    f"could not initialize isolated workspace Git metadata: {initialized.stderr.strip()}"
                )
        if git and owner_git.has_repository(destination):
            self._run_git(
                [git, "status", "--short"], destination, destination, timeout=20
            )
            if branch:
                safe_branch = self.safe_branch(branch)
                existing = self._run_git(
                    [git, "branch", "--list", safe_branch],
                    destination,
                    destination,
                    timeout=20,
                )
                command = (
                    [git, "checkout", safe_branch]
                    if existing.stdout.strip()
                    else [git, "checkout", "-b", safe_branch]
                )
                result = self._run_git(command, destination, destination, timeout=30)
                if result.exit_code != 0:
                    raise ValueError(
                        f"could not create sandbox branch: {result.stderr.strip()}"
                    )
        owner_git.point_at_repository(destination)
        repository = RepositoryIntelligence(destination)
        return {
            "id": workspace_id,
            "path": str(destination),
            "source": str(source_path),
            "backend": backend,
            "branch": branch,
            "repository": repository.scan(),
        }

    def path(self, workspace_id: str) -> Path:
        directory = self._workspace_directory(workspace_id)
        candidate = directory / "workspace"
        if is_link(candidate):
            raise RepositoryBoundaryError("workspace path is linked")
        path = candidate.resolve()
        if path.parent != directory or not path.is_dir():
            raise KeyError("workspace not found")
        return path

    def remove(self, workspace_id: str) -> None:
        path = self._workspace_directory(workspace_id)
        if not path.exists():
            raise KeyError("workspace not found")
        shutil.rmtree(path, onexc=self._make_writable)

    def snapshot(self, workspace_id: str, snapshot_id: str) -> dict[str, Any]:
        workspace = self.path(workspace_id)
        if type(snapshot_id) is not str or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", snapshot_id
        ):
            raise RepositoryBoundaryError("invalid snapshot id")
        directory = self._snapshot_directory()
        target = directory / f"{snapshot_id}.tar.gz"
        if is_link(target) or target.resolve().parent != directory:
            raise RepositoryBoundaryError("snapshot path escapes sandbox root")
        # Publish only a complete archive. An interrupted write must never
        # truncate an earlier snapshot or leave a partial one looking valid.
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".snapshot-", suffix=".tmp", dir=directory
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w+b") as output:
                with tarfile.open(fileobj=output, mode="w:gz") as archive:
                    for path, _ in walk_tree(workspace, IGNORED_NAMES):
                        archive.add(
                            path,
                            arcname=path.relative_to(workspace).as_posix(),
                            recursive=False,
                        )
                    # Protected Git metadata is stored under the usual name.
                    metadata = workspace.parent / owner_git.GIT_DIRECTORY
                    if owner_git.has_repository(workspace):
                        archive.add(metadata, arcname=".git", recursive=False)
                        for path, _ in walk_tree(metadata):
                            archive.add(
                                path,
                                arcname=f".git/{path.relative_to(metadata).as_posix()}",
                                recursive=False,
                            )
                output.flush()
                output.seek(0)
                digest = hashlib.file_digest(output, "sha256").hexdigest()
            # An exclusive link keeps concurrent snapshots from replacing one
            # another. Both paths are on the same filesystem.
            os.link(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return {
            "id": snapshot_id,
            "workspace_id": workspace_id,
            "path": str(target),
            "sha256": digest,
            "size_bytes": target.stat().st_size,
        }

    def restore(
        self,
        workspace_id: str,
        snapshot_path: str | Path,
        *,
        expected_sha256: str | None = None,
    ) -> None:
        workspace = self.path(workspace_id)
        archive_path = Path(snapshot_path).resolve()
        if archive_path.parent != self._snapshot_directory():
            raise RepositoryBoundaryError(
                "snapshot must belong to this sandbox manager"
            )
        metadata = workspace.parent / owner_git.GIT_DIRECTORY
        if is_link(metadata):
            raise RepositoryBoundaryError("protected Git directory is linked")
        staging = Path(
            tempfile.mkdtemp(prefix="openagent-restore-", dir=str(workspace.parent))
        )
        try:
            with _open_snapshot_archive(archive_path, expected_sha256) as archive:
                members: list[tuple[tarfile.TarInfo, Path]] = []
                seen: set[Path] = set()
                for member in archive.getmembers():
                    destination = (staging / member.name).resolve()
                    if destination == staging or staging not in destination.parents:
                        raise RepositoryBoundaryError(
                            "snapshot contains an unsafe path"
                        )
                    if destination in seen or not (member.isdir() or member.isfile()):
                        raise RepositoryBoundaryError(
                            "snapshot contains an unsafe member"
                        )
                    seen.add(destination)
                    members.append((member, destination))
                # Copy only ordinary files and directories. tarfile.extractall
                # permits link members whose target escapes this staging root.
                for member, destination in members:
                    if member.isdir():
                        destination.mkdir(parents=True, exist_ok=True)
                        continue
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    source = archive.extractfile(member)
                    if source is None:
                        raise RepositoryBoundaryError("snapshot file is unreadable")
                    with source, destination.open("xb") as target:
                        shutil.copyfileobj(source, target)
            restored_git = workspace.with_name("owner-git-restored")
            if restored_git.exists():
                shutil.rmtree(restored_git)
            if (staging / ".git").is_dir():
                shutil.move(str(staging / ".git"), restored_git)
            elif (staging / ".git").exists():
                (staging / ".git").unlink()
            replacement = workspace.with_name("workspace-restored")
            if replacement.exists():
                shutil.rmtree(replacement)
            shutil.move(str(staging), replacement)
            self._keep_uncaptured(workspace, replacement)
            old = workspace.with_name("workspace-old")
            if old.exists():
                shutil.rmtree(old)
            workspace.rename(old)
            try:
                replacement.rename(workspace)
            except OSError:
                self._keep_uncaptured(replacement, old)
                old.rename(workspace)  # keep the current files rather than none
                raise
            # The swap is done; a file that will not delete must not skip the Git restore below.
            shutil.rmtree(old, ignore_errors=True)
            if metadata.exists():
                shutil.rmtree(metadata, onexc=self._make_writable)
            if restored_git.is_dir():
                restored_git.rename(metadata)
                owner_git.sanitize(metadata)
            owner_git.point_at_repository(workspace)
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    @staticmethod
    def _keep_uncaptured(current: Path, replacement: Path) -> None:
        """Move what snapshots never hold (installed dependencies, build output) into ``replacement``."""
        for folder, names, files in os.walk(current):
            for name in [*names, *files]:
                path = Path(folder, name)
                skipped = name in IGNORED_NAMES - {".git"}
                if name in names and (skipped or is_link(path)):
                    names.remove(name)  # neither moved folders nor links are entered
                if skipped and not is_link(path):
                    target = replacement / path.relative_to(current)
                    if target.parent.is_dir() and not os.path.lexists(target):
                        path.rename(target)

    def git_changes(self, workspace_id: str) -> list[tuple[str, str]]:
        """``(XY, path)`` of every changed or untracked file; empty without a repository."""
        workspace = self.path(workspace_id)
        git = shutil.which("git")
        if not git or not owner_git.has_repository(workspace):
            return []
        result = self._run_git(
            [
                git,
                "status",
                "--porcelain=v1",
                "-z",
                "--no-renames",
                "--untracked-files=all",
            ],
            workspace,
            workspace,
            timeout=60,
        )
        return [
            (entry[:2], entry[3:])
            for entry in result.stdout.split("\0")
            if len(entry) > 3
        ]

    def git_unstage(self, workspace_id: str, paths: list[str]) -> None:
        """Take ``paths`` out of the next commit; the files themselves are not touched."""
        workspace = self.path(workspace_id)
        result = self._run_git(
            [
                shutil.which("git") or "git",
                "reset",
                "-q",
                "--",
                *(f":(literal){path}" for path in paths),
            ],
            workspace,
            workspace,
            timeout=60,
        )
        if result.exit_code != 0:
            raise ValueError(
                f"could not unstage secret-bearing files: {result.stderr.strip()}"
            )

    def run(
        self,
        workspace_id: str,
        command: list[str],
        *,
        cwd: str = "",
        backend: str = "local",
        timeout_seconds: int = 120,
        environment: dict[str, str] | None = None,
        docker_image: str = "python:3.12-slim",
    ) -> CommandResult:
        workspace = self.path(workspace_id)
        resolved_cwd = (
            RepositoryIntelligence(workspace).resolve(cwd) if cwd else workspace
        )
        timeout = max(1, min(int(timeout_seconds), 1800))
        env = self.safe_environment(environment or {})
        if self._is_git(command):
            # Git runs on this computer for every backend, so options such as
            # "-c alias.x=!command" would leave a container as well.
            if backend in {
                "restricted",
                "docker",
                "hosted",
            } and not self._safe_owner_git_command(command):
                raise PermissionError(
                    "Git command is outside the protected CodeQ operations"
                )
            # Always here, with protected metadata that no container or preview holds.
            return self._run_git(
                self._native_command(command),
                resolved_cwd,
                workspace,
                timeout=timeout,
                environment=env,
            )
        if backend == "restricted":
            return self._run_restricted(
                self._native_command(command), resolved_cwd, workspace, timeout, env
            )
        if backend == "docker":
            if shutil.which("docker") is None:
                raise ValueError("Docker backend is not available")
            relative = resolved_cwd.relative_to(workspace).as_posix()
            docker_cwd = "/workspace" if relative == "." else f"/workspace/{relative}"
            mounted = f"{workspace}:/workspace"
            # Named, so a timeout can remove the container: killing the docker client leaves it running.
            container = f"codeq-{uuid4().hex}"
            wrapped = [
                "docker",
                "run",
                "--rm",
                "--name",
                container,
                "--network",
                "none",
                "--memory",
                "1g",
                "--cpus",
                "2",
                "-v",
                mounted,
                "-w",
                docker_cwd,
            ]
            for key, value in env.items():
                if key not in ALLOWED_ENV:
                    wrapped.extend(["-e", f"{key}={value}"])
            wrapped.extend([docker_image, *command])
            result = self._run_local(
                wrapped,
                workspace,
                timeout=timeout,
                environment=self.safe_environment({}),
            )
            if result.timed_out:
                self._remove_container(container)
            return result
        if backend == "hosted":
            return self._run_hosted(
                workspace_id,
                command,
                cwd=resolved_cwd.relative_to(workspace).as_posix(),
                timeout=timeout,
                environment=environment or {},
            )
        if backend != "local":
            raise ValueError("unknown sandbox backend")
        return self._run_local(
            self._native_command(command),
            resolved_cwd,
            timeout=timeout,
            environment=env,
        )

    @staticmethod
    def _remove_container(name: str) -> None:
        try:
            subprocess.run(
                ["docker", "rm", "-f", name],
                capture_output=True,
                timeout=30,
                check=False,
                shell=False,
                creationflags=NO_WINDOW,
            )
        except (OSError, subprocess.SubprocessError):
            pass

    def _run_restricted(
        self,
        command: list[str],
        cwd: Path,
        workspace: Path,
        timeout: int,
        environment: dict[str, str],
    ) -> CommandResult:
        from .preview_sandbox import PreviewSandbox

        started = time.perf_counter()
        sandbox = PreviewSandbox(self.root.parent)
        with tempfile.TemporaryDirectory(
            prefix="codeq-command-", dir=workspace.parent
        ) as logs:
            stdout_path, stderr_path = Path(logs) / "stdout", Path(logs) / "stderr"
            stdout = CappedLog(stdout_path, 200_000)
            try:
                stderr = CappedLog(stderr_path, 200_000)
            except Exception:
                stdout.close()
                raise
            process = None
            timed_out = False
            try:
                process = sandbox.launch_workspace_command(
                    command,
                    cwd=cwd,
                    workspace=workspace,
                    environment=environment,
                    stdout=stdout,
                    stderr=stderr,
                )
                stdout.detach()
                stderr.detach()
                try:
                    exit_code = process.wait(timeout)
                except subprocess.TimeoutExpired:
                    timed_out, exit_code = True, 124
            finally:
                if process is not None:
                    process.release()
                stdout.close()
                stderr.close()
            return CommandResult(
                command,
                str(cwd),
                exit_code,
                _tail(str(stdout_path), 200_000),
                _tail(str(stderr_path), 200_000),
                (time.perf_counter() - started) * 1000,
                timed_out,
            )

    def start_process(
        self,
        workspace_id: str,
        command: list[str],
        *,
        cwd: str = "",
        backend: str = "local",
        environment: dict[str, str] | None = None,
        ends_with_application: bool = False,
        isolation: Any = None,
    ) -> dict[str, Any]:
        if backend == "restricted" and isolation is None:
            from .preview_sandbox import WorkspaceCommandSandbox

            isolation = WorkspaceCommandSandbox(self.root.parent)
        if backend not in {"local", "restricted"}:
            raise ValueError(
                "managed background processes currently require the local copied-workspace backend"
            )
        if (
            backend == "restricted"
            and self._is_git(command)
            and not self._safe_owner_git_command(command)
        ):
            raise PermissionError(
                "Git command is outside the protected CodeQ operations"
            )
        workspace = self.path(workspace_id)
        resolved_cwd = (
            RepositoryIntelligence(workspace).resolve(cwd) if cwd else workspace
        )
        process_id = uuid4().hex
        # Beside the workspace: nothing running inside it can replace or edit its logs.
        process_dir = workspace.parent / "process-logs"
        if is_link(
            process_dir
        ) or process_dir.resolve().parent != self._workspace_directory(workspace_id):
            raise RepositoryBoundaryError(
                "managed process log directory escapes sandbox root"
            )
        process_dir.mkdir(parents=True, exist_ok=True)
        stdout_path = process_dir / f"{process_id}.stdout.log"
        stderr_path = process_dir / f"{process_id}.stderr.log"
        # A preview ends with the application, so the application can drain its output.
        # Any other process may outlive it and writes to its files itself.
        piped = ends_with_application or isolation is not None
        earlier = self.preview_record(workspace_id)
        if piped:
            self.mark_preview(workspace_id, contained=isolation is not None)
        try:
            if piped:
                stdout_handle: Any = CappedLog(stdout_path)
                try:
                    stderr_handle: Any = CappedLog(stderr_path)
                except Exception:
                    stdout_handle.close()
                    raise
            else:
                stdout_handle = stdout_path.open("w", encoding="utf-8")
                try:
                    stderr_handle = stderr_path.open("w", encoding="utf-8")
                except Exception:
                    stdout_handle.close()
                    raise
        except Exception:
            if piped:
                self._restore_preview_record(workspace_id, earlier)
            raise
        try:
            native_command = self._native_command(command)
            environment = dict(environment or {})
            if self._is_git(command):
                environment.update(owner_git.environment(workspace))
            if isolation is not None:
                # Run as the restricted, network-blocked account.
                proc = isolation.launch(
                    native_command,
                    cwd=resolved_cwd,
                    workspace=workspace,
                    environment=self.safe_environment(environment),
                    stdout=stdout_handle,
                    stderr=stderr_handle,
                )
            else:
                proc = subprocess.Popen(
                    native_command,
                    cwd=str(resolved_cwd),
                    env=self.safe_environment(environment),
                    stdout=stdout_handle,
                    stderr=stderr_handle,
                    text=True,
                    shell=False,
                    creationflags=NO_WINDOW,
                    # Its own session on POSIX, so stopping can signal the whole group.
                    start_new_session=os.name != "nt",
                )
        except Exception as exc:
            stdout_handle.close()
            stderr_handle.close()
            # A failed start ran nothing, so it changed nothing.
            if piped:
                self._restore_preview_record(workspace_id, earlier)
            if isinstance(exc, FileNotFoundError) and isolation is None:
                raise ValueError(
                    f"'{command[0]}' was not found on this computer, so nothing was started"
                ) from exc
            raise
        job = 0
        registered = False
        try:
            if piped:
                stdout_handle.detach()
                stderr_handle.detach()
                for listener in self.on_untrusted:
                    listener(workspace)
            # A preview ends with the application; stopping its job also reaches
            # a server whose wrapper command already exited.
            job = (
                process_control.new_preview_job(proc)
                if ends_with_application and isolation is None
                else 0
            )
            record = {
                "job": job,
                "id": process_id,
                "workspace_id": workspace_id,
                "command": native_command,
                "cwd": str(resolved_cwd),
                "pid": int(proc.pid),
                "started_at": time.time(),
                "process": proc,
                "stdout_handle": stdout_handle,
                "stderr_handle": stderr_handle,
                "stdout_path": str(stdout_path),
                "stderr_path": str(stderr_path),
                "piped": piped,
                "contained": isolation is not None,
            }
            identity = self._process_identity(int(proc.pid))
            record["identity"] = identity
            with self._process_lock:
                self._processes[process_id] = record
                registered = True
            # A contained preview cannot be recovered: it ends with the application.
            if identity is not None and isolation is None:
                self._persist_managed_process(record)
            return self.process_status(workspace_id, process_id)
        except Exception:
            if registered:
                with self._process_lock:
                    self._processes.pop(process_id, None)
            try:
                if hasattr(proc, "terminate_tree"):
                    proc.terminate_tree()
                else:
                    process_control.terminate_tree(proc.pid)
                proc.wait(timeout=8)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass
            finally:
                cleanup = [lambda: process_control.end_job(job)]
                if hasattr(proc, "release"):
                    cleanup.append(proc.release)
                cleanup.extend((stdout_handle.close, stderr_handle.close))
                if piped:
                    cleanup.append(
                        lambda: self._restore_preview_record(workspace_id, earlier)
                    )
                cleanup.append(
                    lambda: self._process_metadata_path(
                        workspace_id, process_id
                    ).unlink(missing_ok=True)
                )
                for action in cleanup:
                    try:
                        action()
                    except Exception:
                        pass
            raise

    def process_status(self, workspace_id: str, process_id: str) -> dict[str, Any]:
        record = self._managed_process(workspace_id, process_id)
        proc: subprocess.Popen[Any] | None = record.get("process")
        exit_code = proc.poll() if proc is not None else record.get("exit_code")
        active = (
            proc.poll() is None
            if proc is not None
            else self._recovered_process_is_alive(record)
        )
        # A preview's logs stay open until its job has ended (see _end_leftovers).
        if exit_code is not None and not record.get("piped"):
            self._close_process_logs(record)
        return {
            "id": process_id,
            "pid": record["pid"],
            "command": record["command"],
            "cwd": record["cwd"],
            "status": "running" if active else "exited",
            "exit_code": exit_code,
            "duration_ms": round((time.time() - float(record["started_at"])) * 1000, 3),
        }

    def stop_process(self, workspace_id: str, process_id: str) -> dict[str, Any]:
        record = self._managed_process(workspace_id, process_id)
        proc: subprocess.Popen[Any] | None = record.get("process")
        if proc is not None and proc.poll() is None:
            # The command is often a wrapper ("npm run dev"); its server is a child,
            # so the whole tree is stopped, not only the process that was started.
            if hasattr(proc, "terminate_tree"):
                proc.terminate_tree()  # another account: stopped through its job
            else:
                process_control.terminate_tree(proc.pid)
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        elif proc is None and self._recovered_process_is_alive(record):
            self._terminate_recovered_process(record)
        self._end_leftovers(record)
        self._close_process_logs(record)
        # A recovered process may still have its log files open in the
        # original manager (or another process). Only this manager can
        # guarantee release of handles it created.
        if proc is not None:
            self._wait_for_process_log_release(record)
        result = self.process_status(workspace_id, process_id)
        with self._process_lock:
            self._processes.pop(process_id, None)
        self._process_metadata_path(workspace_id, process_id).unlink(missing_ok=True)
        return result

    def release_process(self, workspace_id: str, process_id: str) -> dict[str, Any]:
        """For a command that exited by itself: end whatever it left running.

        Its status and output stay readable, unlike after ``stop_process``.
        """
        record = self._managed_process(workspace_id, process_id)
        self._end_leftovers(record)
        self._close_process_logs(record)
        return self.process_status(workspace_id, process_id)

    @staticmethod
    def _end_leftovers(record: dict[str, Any]) -> None:
        proc = record.get("process")
        process_control.end_job(record.pop("job", 0))
        if hasattr(proc, "release"):
            proc.release()
        elif proc is not None and os.name != "nt":
            process_control.terminate_group(proc.pid)

    def process_url(self, workspace_id: str, process_id: str, url: str) -> str:
        """Where the owner can open ``url``, an address a running preview reported.

        A contained preview is only reachable through its relay; empty if it cannot be.
        """
        record = self._managed_process(workspace_id, process_id)
        proc = record.get("process")
        if hasattr(proc, "relayed_url"):
            return proc.relayed_url(url)
        return "" if record.get("contained") else url

    def local_ports(self, workspace_id: str) -> set[int]:
        """Ports of this computer served by the workspace's own running processes.

        For a contained preview these are its relayed addresses; otherwise the ports
        its process tree listens on. A port a preview only prints is not one.
        """
        with self._process_lock:
            records = [
                (key, item)
                for key, item in self._processes.items()
                if item["workspace_id"] == workspace_id
            ]
        ports: set[int] = set()
        for process_id, record in records:
            proc = record.get("process")
            if proc is None or proc.poll() is not None:
                continue
            if hasattr(proc, "relayed_url"):
                logs = self.process_logs(workspace_id, process_id)
                for reported in reported_urls(logs["stdout"], logs["stderr"]):
                    opened = proc.relayed_url(reported)
                    if opened:
                        ports.add(urlsplit(opened).port)
            elif not record.get("contained"):
                ports |= process_control.listening_ports(proc.pid)
        return ports

    def process_logs(
        self, workspace_id: str, process_id: str, *, limit: int = 100_000
    ) -> dict[str, Any]:
        record = self._managed_process(workspace_id, process_id)
        status = self.process_status(workspace_id, process_id)
        for key in ("stdout_handle", "stderr_handle"):
            try:
                handle = record.get(key)
                if isinstance(handle, CappedLog):
                    if status["status"] != "running":
                        handle.settle(0.5)
                elif handle is not None:
                    handle.flush()
            except (AttributeError, ValueError, OSError):
                pass
        bounded = max(1_000, min(int(limit), 500_000))
        return {
            **status,
            "stdout": _tail(record["stdout_path"], bounded),
            "stderr": _tail(record["stderr_path"], bounded),
        }

    def _managed_process(self, workspace_id: str, process_id: str) -> dict[str, Any]:
        with self._process_lock:
            record = self._processes.get(process_id)
        if record is None or record["workspace_id"] != workspace_id:
            raise KeyError("managed process not found")
        return record

    def _process_metadata_path(self, workspace_id: str, process_id: str) -> Path:
        # workspace_id is generated by CodebaseService, and process IDs are
        # UUID hex strings. Revalidate both before constructing a private path.
        if not workspace_id or any(
            char
            not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
            for char in workspace_id
        ):
            raise ValueError("invalid workspace ID for managed process")
        if len(process_id) != 32 or any(
            char not in "0123456789abcdef" for char in process_id.casefold()
        ):
            raise ValueError("invalid managed process ID")
        target = (
            self.root / ".managed-processes" / workspace_id / f"{process_id}.json"
        ).resolve()
        expected = (self.root / ".managed-processes" / workspace_id).resolve()
        if target.parent != expected or self.root.resolve() not in expected.parents:
            raise ValueError("managed process metadata path escaped its registry")
        return target

    def _persist_managed_process(self, record: dict[str, Any]) -> None:
        path = self._process_metadata_path(
            str(record["workspace_id"]), str(record["id"])
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            key: record[key]
            for key in (
                "id",
                "workspace_id",
                "command",
                "cwd",
                "pid",
                "started_at",
                "stdout_path",
                "stderr_path",
                "identity",
            )
        }
        atomic_write_json(path, payload, separators=(",", ":"))

    def _restore_managed_processes(self) -> None:
        registry = self.root / ".managed-processes"
        if not registry.is_dir():
            return
        for metadata_path in registry.glob("*/*.json"):
            try:
                payload = json.loads(metadata_path.read_text(encoding="utf-8"))
                workspace_id = str(payload["workspace_id"])
                process_id = str(payload["id"])
                if (
                    metadata_path.resolve()
                    != self._process_metadata_path(workspace_id, process_id).resolve()
                ):
                    continue
                workspace = self.path(workspace_id).resolve()
                cwd = Path(str(payload["cwd"])).resolve()
                log_root = (workspace.parent / "process-logs").resolve()
                if Path(str(payload["stdout_path"])).resolve().parent != log_root:
                    # Started by an earlier version, which kept logs inside the workspace.
                    log_root = (workspace / ".openagent" / "processes").resolve()
                stdout_path = Path(str(payload["stdout_path"])).resolve()
                stderr_path = Path(str(payload["stderr_path"])).resolve()
                if cwd != workspace and workspace not in cwd.parents:
                    continue
                if stdout_path.parent != log_root or stderr_path.parent != log_root:
                    continue
                if (
                    stdout_path.name != f"{process_id}.stdout.log"
                    or stderr_path.name != f"{process_id}.stderr.log"
                ):
                    continue
                identity = payload["identity"]
                if not isinstance(identity, dict) or not identity:
                    continue
                record = {
                    "id": process_id,
                    "workspace_id": workspace_id,
                    "command": [str(part) for part in payload["command"]],
                    "cwd": str(cwd),
                    "pid": int(payload["pid"]),
                    "started_at": float(payload["started_at"]),
                    "process": None,
                    "exit_code": None,
                    "stdout_handle": None,
                    "stderr_handle": None,
                    "stdout_path": str(stdout_path),
                    "stderr_path": str(stderr_path),
                    "identity": identity,
                }
                with self._process_lock:
                    self._processes[process_id] = record
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                continue

    @staticmethod
    def _process_identity(pid: int) -> dict[str, Any] | None:
        """Capture an OS process-start identity so a recovered PID cannot target a reused process."""
        try:
            if os.name == "nt":
                import ctypes
                from ctypes import wintypes

                class FileTime(ctypes.Structure):
                    _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]

                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.OpenProcess.restype = wintypes.HANDLE
                kernel32.OpenProcess.argtypes = [
                    wintypes.DWORD,
                    wintypes.BOOL,
                    wintypes.DWORD,
                ]
                kernel32.GetProcessTimes.restype = wintypes.BOOL
                kernel32.GetProcessTimes.argtypes = [
                    wintypes.HANDLE,
                    ctypes.POINTER(FileTime),
                    ctypes.POINTER(FileTime),
                    ctypes.POINTER(FileTime),
                    ctypes.POINTER(FileTime),
                ]
                kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
                kernel32.QueryFullProcessImageNameW.argtypes = [
                    wintypes.HANDLE,
                    wintypes.DWORD,
                    wintypes.LPWSTR,
                    ctypes.POINTER(wintypes.DWORD),
                ]
                kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
                handle = kernel32.OpenProcess(0x1000, False, pid)
                if not handle:
                    return None
                try:
                    created, exited, kernel, user = (
                        FileTime(),
                        FileTime(),
                        FileTime(),
                        FileTime(),
                    )
                    if not kernel32.GetProcessTimes(
                        handle,
                        ctypes.byref(created),
                        ctypes.byref(exited),
                        ctypes.byref(kernel),
                        ctypes.byref(user),
                    ):
                        return None
                    buffer = ctypes.create_unicode_buffer(32768)
                    size = wintypes.DWORD(len(buffer))
                    if not kernel32.QueryFullProcessImageNameW(
                        handle, 0, buffer, ctypes.byref(size)
                    ):
                        return None
                    start_time = (int(created.high) << 32) | int(created.low)
                    return {
                        "platform": "windows",
                        "created": start_time,
                        "image": buffer.value.casefold(),
                    }
                finally:
                    kernel32.CloseHandle(handle)
            if os.name == "posix" and Path(f"/proc/{pid}/stat").is_file():
                stat = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
                # comm is parenthesized and may contain spaces; the start-time
                # counter is field 22, i.e. index 19 after the final ')'.
                fields = stat[stat.rfind(")") + 2 :].split()
                image = str(Path(f"/proc/{pid}/exe").resolve())
                return {"platform": "posix-proc", "created": fields[19], "image": image}
        except (OSError, ValueError, IndexError, AttributeError):
            return None
        return None

    def _recovered_process_is_alive(self, record: dict[str, Any]) -> bool:
        identity = record.get("identity")
        current = self._process_identity(int(record["pid"]))
        return bool(identity and current == identity)

    def _terminate_recovered_process(self, record: dict[str, Any]) -> None:
        # Recheck the full process identity immediately before termination to
        # avoid signalling a different process if the original PID was reused.
        if not self._recovered_process_is_alive(record):
            return
        pid = int(record["pid"])
        if os.name == "nt":
            self._terminate_windows_process_tree(pid, record["identity"])
        else:
            os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 10
        while self._recovered_process_is_alive(record) and time.monotonic() < deadline:
            time.sleep(0.05)
        if self._recovered_process_is_alive(record):
            raise RuntimeError("recovered CodeQ preview process did not stop")

    def _terminate_windows_process_tree(
        self, root_pid: int, root_identity: dict[str, Any]
    ) -> None:
        root_created = int(root_identity["created"])
        # A .cmd preview launcher (for example npm.cmd) can own node.exe and
        # other children. Stop those descendants before terminating the
        # validated launcher, repeating the snapshot briefly for children that
        # were created while shutdown was beginning.
        for _ in range(4):
            parent_ids = self._windows_process_parent_ids()
            depths: dict[int, int] = {root_pid: 0}
            for _depth in range(len(parent_ids)):
                changed = False
                for process_id, parent_id in parent_ids.items():
                    if parent_id in depths and process_id not in depths:
                        depths[process_id] = depths[parent_id] + 1
                        changed = True
                if not changed:
                    break
            descendants = sorted(
                (
                    (depth, process_id)
                    for process_id, depth in depths.items()
                    if process_id != root_pid
                ),
                reverse=True,
            )
            if not descendants:
                break
            for _, process_id in descendants:
                identity = self._process_identity(process_id)
                if not identity or identity.get("platform") != "windows":
                    continue
                try:
                    if int(identity["created"]) < root_created:
                        continue
                except (TypeError, ValueError):
                    continue
                terminated = self._windows_terminate_pid(process_id, identity)
                if not terminated and self._process_identity(process_id) == identity:
                    # A process can exit between the final identity check and
                    # TerminateProcess; Windows may briefly keep its process
                    # object queryable after that failed signal. Give the OS
                    # a short bounded window to publish the exit before
                    # reporting a genuine failure.
                    exit_deadline = time.monotonic() + 1.0
                    while (
                        self._process_identity(process_id) == identity
                        and time.monotonic() < exit_deadline
                    ):
                        time.sleep(0.05)
                    if self._process_identity(process_id) == identity:
                        raise RuntimeError(
                            "could not stop a child of the recovered CodeQ preview process"
                        )
            time.sleep(0.05)
        if (
            not self._windows_terminate_pid(root_pid, root_identity)
            and self._process_identity(root_pid) == root_identity
        ):
            raise RuntimeError("could not stop the recovered CodeQ preview process")

    @staticmethod
    def _windows_process_parent_ids() -> dict[int, int]:
        import ctypes
        from ctypes import wintypes

        class ProcessEntry32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", wintypes.DWORD),
                ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", ctypes.c_long),
                ("dwFlags", wintypes.DWORD),
                ("szExeFile", wintypes.WCHAR * 260),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        kernel32.Process32FirstW.restype = wintypes.BOOL
        kernel32.Process32FirstW.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessEntry32W),
        ]
        kernel32.Process32NextW.restype = wintypes.BOOL
        kernel32.Process32NextW.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessEntry32W),
        ]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        snapshot = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)
        if snapshot == wintypes.HANDLE(-1).value:
            return {}
        try:
            entry = ProcessEntry32W()
            entry.dwSize = ctypes.sizeof(ProcessEntry32W)
            if not kernel32.Process32FirstW(snapshot, ctypes.byref(entry)):
                return {}
            parents: dict[int, int] = {}
            while True:
                parents[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
                if not kernel32.Process32NextW(snapshot, ctypes.byref(entry)):
                    break
            return parents
        finally:
            kernel32.CloseHandle(snapshot)

    @staticmethod
    def _windows_terminate_pid(process_id: int, identity: dict[str, Any]) -> bool:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.TerminateProcess.restype = wintypes.BOOL
        kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.OpenProcess(0x0001 | 0x1000 | 0x00100000, False, process_id)
        if not handle:
            return SandboxManager._process_identity(process_id) != identity
        try:
            # The open handle pins this exact OS process while its start-time
            # and executable identity are checked, preventing a reused PID
            # from being signalled.
            if SandboxManager._process_identity(process_id) != identity:
                return False
            if not kernel32.TerminateProcess(handle, 1):
                return False
            return kernel32.WaitForSingleObject(handle, 10_000) == 0
        finally:
            kernel32.CloseHandle(handle)

    @staticmethod
    def _close_process_logs(record: dict[str, Any]) -> None:
        for key in ("stdout_handle", "stderr_handle"):
            handle = record.get(key)
            if handle is None or getattr(handle, "closed", True):
                continue
            try:
                handle.close()
            except OSError:
                pass

    @staticmethod
    def _wait_for_process_log_release(record: dict[str, Any]) -> None:
        """Wait for Windows to release a stopped child's inherited log handles.

        A process can be signalled and reaped before Windows permits deletion of
        its redirected log files. A workspace may be discarded immediately after
        stop, so check delete sharing without removing the logs themselves.
        """
        if os.name != "nt":
            return
        deadline = time.monotonic() + 1.0
        for key in ("stdout_path", "stderr_path"):
            path = str(record[key])
            while True:
                try:
                    os.replace(path, path)
                    break
                except PermissionError as exc:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(
                            f"managed process stopped but its {key} remains locked"
                        ) from exc
                    time.sleep(0.01)

    @staticmethod
    def _is_git(command: list[str]) -> bool:
        return bool(command) and Path(str(command[0])).name.lower() in {
            "git",
            "git.exe",
        }

    @staticmethod
    def _safe_owner_git_command(command: list[str]) -> bool:
        """Only fixed CodeQ Git operations may cross into the owner's Git metadata."""
        args = [str(item) for item in command[1:]]
        if args in (
            ["status", "--short"],
            ["diff", "--no-renames"],
            ["diff", "--cached", "--no-renames"],
            ["add", "-A"],
        ):
            return True
        if (
            len(args) == 4
            and args[0] == "log"
            and args[2:] == ["--oneline", "--decorate"]
        ):
            return bool(re.fullmatch(r"-[1-9][0-9]?|-100", args[1]))
        if len(args) == 3 and args[:2] == ["commit", "-m"]:
            return bool(args[2].strip()) and len(args[2]) <= 2000
        if len(args) == 3 and args[0] == "checkout" and args[2] == "--":
            try:
                return SandboxManager.safe_branch(args[1]) == args[1]
            except ValueError:
                return False
        if len(args) == 3 and args[:2] == ["revert", "--no-edit"]:
            return bool(re.fullmatch(r"[A-Fa-f0-9]{7,40}|HEAD", args[2]))
        if len(args) == 3 and args[:2] == ["reset", "--hard"]:
            return bool(re.fullmatch(r"[A-Fa-f0-9]{7,40}|HEAD", args[2]))
        return False

    def _run_git(
        self,
        command: list[str],
        cwd: Path,
        workspace: Path,
        *,
        timeout: int,
        environment: dict[str, str] | None = None,
    ) -> CommandResult:
        env = {
            **(environment or self.safe_environment({})),
            **owner_git.environment(workspace),
        }
        if command[0].lower() in {"git", "git.exe"}:
            command = [shutil.which("git") or command[0], *command[1:]]
        return self._run_local(command, cwd, timeout=timeout, environment=env)

    @staticmethod
    def _make_writable(function, path, _error) -> None:
        os.chmod(path, 0o700)  # Git marks its object files read-only
        function(path)

    @staticmethod
    def _native_command(command: list[str]) -> list[str]:
        parts = [str(item) for item in command]
        if (
            os.name == "nt"
            and parts
            and parts[0].lower() in {"npm", "npx", "pnpm", "yarn"}
        ):
            command_file = shutil.which(f"{parts[0]}.cmd")
            if command_file:
                parts[0] = command_file
        return parts

    def _run_hosted(
        self,
        workspace_id: str,
        command: list[str],
        *,
        cwd: str,
        timeout: int,
        environment: dict[str, str],
    ) -> CommandResult:
        adapter = os.getenv("OPENAGENT_HOSTED_SANDBOX_COMMAND", "").strip()
        if not adapter:
            raise ValueError("Hosted sandbox adapter is not configured")
        adapter_command = shlex.split(adapter, posix=os.name != "nt")
        if os.name == "nt":
            adapter_command = [
                item[1:-1] if len(item) >= 2 and item[0] == item[-1] == '"' else item
                for item in adapter_command
            ]
        payload = {
            "protocol": "openagent.sandbox.v1",
            "action": "run",
            "workspace_id": workspace_id,
            "workspace_path": str(self.path(workspace_id)),
            "command": command,
            "cwd": cwd,
            "timeout_seconds": timeout,
            "environment": {
                key: value
                for key, value in environment.items()
                if not any(part in key.upper() for part in SECRET_NAME_PARTS)
            },
        }
        started = time.perf_counter()
        result = subprocess.run(
            adapter_command,
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout + 15,
            shell=False,
            check=False,
            creationflags=NO_WINDOW,
        )
        if result.returncode != 0:
            return CommandResult(
                command,
                cwd,
                int(result.returncode),
                result.stdout[-200_000:],
                result.stderr[-200_000:],
                (time.perf_counter() - started) * 1000,
            )
        try:
            response = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise ValueError("Hosted sandbox adapter returned invalid JSON") from exc
        return CommandResult(
            command,
            cwd,
            int(response.get("exit_code", -1)),
            str(response.get("stdout", ""))[-200_000:],
            str(response.get("stderr", ""))[-200_000:],
            float(response.get("duration_ms", (time.perf_counter() - started) * 1000)),
            bool(response.get("timed_out", False)),
        )

    @staticmethod
    def safe_environment(injected: dict[str, str]) -> dict[str, str]:
        env = {key: value for key, value in os.environ.items() if key in ALLOWED_ENV}
        for key, value in injected.items():
            clean_key = str(key).strip().upper()
            if not clean_key or any(part in clean_key for part in SECRET_NAME_PARTS):
                continue
            env[clean_key] = str(value)
        env["OPENAGENT_SANDBOX"] = "1"
        return env

    @staticmethod
    def safe_branch(value: str) -> str:
        """``value`` if ``git check-ref-format --branch`` would accept it, otherwise ValueError."""
        name = value.strip()
        if (
            not name
            or len(name) > 120
            or name == "@"
            or name.startswith("-")
            or name.endswith(".")
            or ".." in name
            or "@{" in name
            or any(
                ord(char) < 33 or ord(char) == 127 or char in "~^:?*[\\"
                for char in name
            )
            or any(
                not part or part.startswith(".") or part.endswith(".lock")
                for part in name.split("/")
            )
        ):
            raise ValueError("invalid Git branch name")
        return name

    @staticmethod
    def _copy_ignore(path: str, names: list[str]) -> set[str]:
        ignored = {name for name in names if name in IGNORED_NAMES - {".git"}}
        ignored.update({name for name in names if name.endswith((".pyc", ".pyo"))})
        # Junctions too: copying one would bring in files from outside the source.
        ignored.update({name for name in names if is_link(Path(path) / name)})
        return ignored

    @staticmethod
    def _run_local(
        command: list[str],
        cwd: Path,
        *,
        timeout: int,
        environment: dict[str, str] | None = None,
    ) -> CommandResult:
        started = time.perf_counter()
        try:
            process = run_process(
                [str(item) for item in command],
                cwd=cwd,
                env=environment,
                policy=ProcessPolicy(
                    timeout_seconds=max(1, int(timeout)),
                    max_output_bytes=200_000,
                    allowed_cwd_roots=(cwd.resolve(),),
                    env_keys=frozenset((environment or {}).keys())
                    | frozenset(ALLOWED_ENV)
                    | frozenset({"OPENAGENT_SANDBOX"}),
                ),
            )
            stderr = process.stderr
            if process.output_truncated:
                stderr = (
                    stderr
                    + "\nCommand output was truncated at the workspace policy limit."
                ).strip()
            return CommandResult(
                command,
                str(cwd),
                process.returncode,
                process.stdout,
                stderr,
                (time.perf_counter() - started) * 1000,
                process.timed_out,
            )
        except (PermissionError, ValueError) as exc:
            return CommandResult(
                command,
                str(cwd),
                127,
                "",
                str(exc),
                (time.perf_counter() - started) * 1000,
            )
