"""Permission-aware tools exposed to the software-engineering controller."""

from __future__ import annotations

import codecs
import difflib
import inspect
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from http.client import HTTPConnection, HTTPSConnection, HTTPException
from urllib.parse import urlparse
from typing import Any, Callable
from uuid import uuid4

from .sandbox import owner_git
from .sandbox.preview_network_guard import guard_environment
from .sandbox.preview_sandbox import PreviewSandbox
from .sandbox.preview_sessions import reported_urls
from ..infrastructure.util.files import is_link
from .repository import RepositoryIntelligence, is_secret_path, walk_tree
from .sandbox import UNTRUSTED_REASON, SandboxManager
from ..tools.browser import BrowserPolicy, BrowserRuntime, guarded_launch
from ..domain.security.redaction import redact_payload, redact_text
from openagent.infrastructure.util.hashing import sha256_hex
from openagent.infrastructure.util.files import prune_files
from openagent.infrastructure.util.limits import (
    BROWSER_ARTIFACTS_KEEP,
    BROWSER_ARTIFACTS_MAX_BYTES,
    BROWSER_CONSOLE_ERRORS_MAX,
)


RISK = {"automatic": 0, "sandbox": 1, "approval": 2, "denied": 3}
DENIED_COMMANDS = {
    "format",
    "mkfs",
    "shutdown",
    "reboot",
    "diskpart",
    "reg",
    "regedit",
    "net",
    "netsh",
    "sc",
    "sudo",
    "su",
}
MUTATING_GIT = {"push", "reset", "clean", "rebase", "merge", "cherry-pick", "tag"}
SAFE_RUNNERS = {
    "python",
    "python.exe",
    "pytest",
    "ruff",
    "mypy",
    "node",
    "npm",
    "npm.cmd",
    "npx",
    "pnpm",
    "yarn",
    "bun",
    "bun.exe",
    "bunx",
    "deno",
    "deno.exe",
    "git",
    "cargo",
    "rustc",
    "go",
    "dotnet",
    "java",
    "javac",
    "mvn",
    "gradle",
    "gradlew",
    "gradlew.bat",
    "cmake",
    "ctest",
    "ninja",
    "make",
    "zig",
    "ruby",
    "bundle",
    "php",
    "composer",
    "elixir",
    "mix",
    "dart",
    "flutter",
    "swift",
    "xcodebuild",
    "forge",
    "solc",
    "godot",
    "godot4",
}
# Tools that run files of the workspace with the owner's rights.
EXECUTING_TOOLS = {
    "run_shell",
    "run_tests",
    "run_linter",
    "run_typechecker",
    "run_build",
    "browser_test",
    "install_dependency",
    "start_process",
}


class ApprovalRequired(PermissionError):
    def __init__(self, tool: str, reason: str, payload: dict[str, Any]) -> None:
        super().__init__(reason)
        self.tool = tool
        self.reason = reason
        self.payload = payload


class UntrustedWorkspace(ApprovalRequired):
    """A preview may have changed the files this tool would run; only the owner can allow it."""


class ToolPolicy:
    """Classify tool operations before they reach a workspace backend."""

    def classify(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool == "accept_untrusted_files":
            return {"risk": 2, "label": "approval", "reason": UNTRUSTED_REASON}
        if tool in {
            "list_directory",
            "read_file",
            "read_files",
            "grep",
            "search_symbol",
            "find_references",
            "project_map",
            "git_status",
            "git_diff",
            "git_log",
            "process_status",
            "inspect_logs",
            "probe_local_url",
        }:
            return {
                "risk": 0,
                "label": "automatic",
                "reason": "read-only workspace operation",
            }
        if tool == "install_dependency":
            raw_command = arguments.get("command", [])
            command = (
                shlex.split(raw_command, posix=False)
                if isinstance(raw_command, str)
                else [str(item) for item in raw_command]
            )
            executable = Path(command[0]).name.lower() if command else ""
            package_managers = {
                "python",
                "python.exe",
                "pip",
                "pip.exe",
                "uv",
                "npm",
                "npm.cmd",
                "pnpm",
                "yarn",
                "poetry",
                "cargo",
                "go",
                "dotnet",
                "mvn",
                "gradle",
                "gradlew",
                "gradlew.bat",
                "bundle",
                "gem",
                "composer",
                "mix",
                "dart",
                "flutter",
                "swift",
                "forge",
            }
            if executable not in package_managers:
                return {
                    "risk": 3,
                    "label": "denied",
                    "reason": "dependency setup must use a recognized package manager",
                }
            return {
                "risk": 1,
                "label": "sandbox",
                "reason": "dependency setup inside protected workspace",
            }
        if tool in {
            "write_file",
            "patch_file",
            "delete_file",
            "move_file",
            "run_tests",
            "run_linter",
            "run_typechecker",
            "run_build",
            "browser_test",
            "stop_process",
            "restore_snapshot",
        }:
            return {
                "risk": 1,
                "label": "sandbox",
                "reason": "bounded sandbox operation",
            }
        if tool in {"git_commit", "git_checkout", "git_revert", "git_reset"}:
            return {
                "risk": 2,
                "label": "approval",
                "reason": "changing protected Git metadata needs approval",
            }
        if tool in {"browser_inspect", "browser_automate"}:
            raw_url = str(arguments.get("url", "")).strip()
            parsed = urlparse(raw_url)
            if (
                not raw_url
                or parsed.scheme not in {"http", "https"}
                or not parsed.hostname
            ):
                return {
                    "risk": 3,
                    "label": "denied",
                    "reason": f"{tool} requires a complete HTTP URL; create the page and start its local server before inspecting it",
                }
            host = (parsed.hostname or "").lower()
            risk = 1 if host in {"127.0.0.1", "localhost", "::1"} else 2
            return {
                "risk": risk,
                "label": "sandbox" if risk == 1 else "approval",
                "reason": "local browser inspection"
                if risk == 1
                else "external browser navigation requires approval",
            }
        if tool == "start_process":
            return self.classify("run_shell", {"command": arguments.get("command", [])})
        if tool == "run_shell":
            raw_command = arguments.get("command", [])
            if isinstance(raw_command, str):
                source = raw_command.strip().lower()
                inline_prefixes = (
                    "def ",
                    "async def ",
                    "class ",
                    "import ",
                    "from ",
                    "print(",
                    "@dataclass",
                    "if __name__",
                )
                if source.startswith(inline_prefixes) or (
                    "\n" in source
                    and not source.startswith(
                        tuple(f"{runner} " for runner in SAFE_RUNNERS)
                    )
                ):
                    return {
                        "risk": 3,
                        "label": "denied",
                        "reason": "inline source code is not an executable command; use write_file to create a source file, then run it with a command such as python file.py",
                    }
            command = (
                shlex.split(raw_command, posix=False)
                if isinstance(raw_command, str)
                else [str(item) for item in raw_command]
            )
            executable = Path(command[0]).name.lower() if command else ""
            if (
                executable in DENIED_COMMANDS
                or re.sub(r"\.(exe|com)$", "", executable) in DENIED_COMMANDS
            ):
                return {
                    "risk": 3,
                    "label": "denied",
                    "reason": "system administration commands are never autonomous",
                }
            if (
                executable == "git"
                and len(command) > 1
                and command[1].lower()
                in MUTATING_GIT | {"add", "commit", "checkout", "revert"}
            ):
                return {
                    "risk": 2,
                    "label": "approval",
                    "reason": "mutating Git operations require approval",
                }
            if executable not in SAFE_RUNNERS:
                return {
                    "risk": 2,
                    "label": "approval",
                    "reason": "unrecognized executable requires approval",
                }
            if executable in {
                "npm",
                "npm.cmd",
                "npx",
                "pnpm",
                "yarn",
                "bun",
                "bun.exe",
                "bunx",
                "deno",
                "deno.exe",
            } and any(
                item.lower() in {"install", "add", "publish"} for item in command[1:]
            ):
                if any(item.lower() == "publish" for item in command[1:]):
                    return {
                        "risk": 3,
                        "label": "denied",
                        "reason": "package publishing is outside the protected autonomous workspace",
                    }
                return {
                    "risk": 1,
                    "label": "sandbox",
                    "reason": "dependency setup inside protected workspace",
                }
            return {
                "risk": 1,
                "label": "sandbox",
                "reason": "recognized command in isolated workspace",
            }
        if tool in {
            "git_push",
            "deploy",
            "drop_database",
            "send_email",
            "purchase_service",
            "change_dns",
        }:
            return {
                "risk": 3,
                "label": "denied",
                "reason": "operation is outside autonomous scope",
            }
        return {
            "risk": 2,
            "label": "approval",
            "reason": "unknown tool requires approval",
        }


def _write_source(target: Path, text: str) -> None:
    """Write a source file exactly, and drop any bytecode cached from its old text.

    Python reuses ``__pycache__/<module>.*.pyc`` while the source's size and
    whole-second modification time are unchanged. A same-length edit made
    within a second of the previous test run (``a * b`` -> ``a + b``) was
    therefore tested against the old compiled code, and a correct fix was
    reported as still failing.
    """
    target.write_text(text, encoding="utf-8", newline="\n")
    if target.suffix == ".py":
        for cached in (target.parent / "__pycache__").glob(f"{target.stem}.*.pyc"):
            try:
                cached.unlink()
            except OSError:
                pass


class CodebaseTools:
    """Filesystem, search, command, Git, and validation tools for one workspace."""

    def __init__(
        self,
        sandbox: SandboxManager,
        workspace_id: str,
        *,
        backend: str = "local",
        event: Callable[..., None] | None = None,
        validate_edits: bool = False,
    ) -> None:
        # Set only by the application for an approved preview where the preview account
        # was never set up; never taken from tool arguments.
        self.sandbox = sandbox
        self.workspace_id = workspace_id
        self.backend = backend
        # Autonomous CodeQ runs check each edit before saving it; interactive tools do not.
        self.validate_edits = validate_edits
        # Files whose last patch_file search did not match. Further patches to them are refused
        # until write_file replaces the whole file, so a stale search cannot repeat indefinitely.
        self._stale_search_paths: set[str] = set()
        self.root = sandbox.path(workspace_id)
        self.repo = RepositoryIntelligence(self.root)
        self.policy = ToolPolicy()
        self.event = event or (lambda *args, **kwargs: None)

    def execute(
        self, tool: str, arguments: dict[str, Any], *, approved: bool = False
    ) -> dict[str, Any]:
        arguments = self._normalize_arguments(tool, arguments)
        if tool == "browser_automate":
            arguments["approved"] = approved
        handler = getattr(self, f"tool_{tool}", None)
        if handler is None:
            raise ValueError(f"unknown codebase tool: {tool}")
        accepted = set(inspect.signature(handler).parameters)
        arguments = {key: value for key, value in arguments.items() if key in accepted}
        decision = self.policy.classify(tool, arguments)
        if decision["risk"] == 3:
            raise PermissionError(decision["reason"])
        # Docker and the restricted backend keep commands out of the owner's account.
        if (
            tool in EXECUTING_TOOLS
            and self.backend not in {"docker", "restricted"}
            and not arguments.get("sandboxed")
            and self.sandbox.untrusted(self.workspace_id)
        ):
            if not approved:
                raise UntrustedWorkspace(tool, UNTRUSTED_REASON, arguments)
            # Approving the preview itself is not approval to run what it may change.
            if not arguments.get("preview"):
                self.sandbox.accept_untrusted(self.workspace_id)
        if decision["risk"] == 2 and not approved:
            raise ApprovalRequired(tool, decision["reason"], arguments)
        self.event(
            "tool.started",
            tool=tool,
            arguments=self._safe_arguments(arguments),
            risk=decision,
        )
        try:
            result = handler(**arguments)
        except Exception as exc:
            self.event("tool.failed", tool=tool, error=str(exc))
            raise
        self.event("tool.completed", tool=tool, result=self._bounded_result(result))
        return result

    @staticmethod
    def _normalize_arguments(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Accept the small vocabulary differences produced by local models."""
        normalized = dict(arguments or {})
        aliases = {
            "read_file": {"file": "path", "filename": "path", "file_path": "path"},
            "read_files": {"files": "paths", "filenames": "paths"},
            "write_file": {
                "file": "path",
                "filename": "path",
                "file_path": "path",
                "text": "content",
                "body": "content",
                "code": "content",
                "contents": "content",
            },
            "patch_file": {
                "file": "path",
                "filename": "path",
                "file_path": "path",
                "old": "search",
                "new": "replace",
                "pattern": "search",
                "replacement": "replace",
                "patches": "patch",
            },
            "delete_file": {"file": "path", "filename": "path", "file_path": "path"},
            "grep": {"pattern": "query", "text": "query", "search": "query"},
            "search_symbol": {"query": "name", "symbol": "name"},
            "find_references": {"query": "symbol", "name": "symbol", "text": "symbol"},
            "run_shell": {"cmd": "command", "argv": "command"},
            "start_process": {"cmd": "command", "argv": "command"},
        }.get(tool, {})
        for alias, canonical in aliases.items():
            if alias in normalized:
                value = normalized.pop(alias)
                if canonical not in normalized:
                    normalized[canonical] = value
        return normalized

    def tool_accept_untrusted_files(self) -> dict[str, Any]:
        self.sandbox.accept_untrusted(self.workspace_id)
        return {"accepted": True}

    def tool_list_directory(
        self, path: str = "", recursive: bool = False
    ) -> dict[str, Any]:
        target = self.repo.resolve(path, must_exist=True)
        skipped = {".git", "node_modules", ".venv", "__pycache__"}
        iterator = (
            (item for item, _ in walk_tree(target, skipped))
            if recursive
            else (item for item in target.iterdir() if not is_link(item))
        )
        entries = []
        for item in iterator:
            rel = item.relative_to(self.root).as_posix()
            if any(
                part in {".git", "node_modules", ".venv", "__pycache__"}
                for part in item.relative_to(self.root).parts
            ):
                continue
            if is_secret_path(rel):
                continue
            entries.append(
                {
                    "path": rel,
                    "type": "directory" if item.is_dir() else "file",
                    "size": item.stat().st_size if item.is_file() else 0,
                }
            )
            if len(entries) >= 5000:
                break
        return {"entries": entries, "truncated": len(entries) >= 5000}

    def tool_read_file(
        self, path: str, start_line: int = 1, end_line: int = 0
    ) -> dict[str, Any]:
        self._assert_not_sensitive(path)
        target = self.repo.resolve(path, must_exist=True)
        if not target.is_file() or target.stat().st_size > 2_000_000:
            raise ValueError("file is not readable text or exceeds 2 MB")
        with target.open("rb") as stream:
            raw = stream.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError("file is not readable text or exceeds 2 MB")
        # Match text-mode universal-newline normalization while retaining the
        # exact bytes for graph freshness, using one bounded read for both.
        text = (
            raw.decode("utf-8", errors="replace")
            .replace("\r\n", "\n")
            .replace("\r", "\n")
        )
        lines = text.splitlines()
        start = max(1, int(start_line))
        end = min(len(lines), int(end_line) if int(end_line or 0) > 0 else start + 1000)
        content = "\n".join(lines[start - 1 : end])
        # `sha256` remains the normalized text hash used by editor write
        # conflict checks. `content_sha256` is the exact byte hash used by the
        # repository/work-graph scanner, so CRLF/LF and a trailing newline do
        # not make unchanged indexed files appear stale in the Work Graph.
        return {
            "path": path,
            "start_line": start,
            "end_line": end,
            "content": content,
            "sha256": sha256_hex(text),
            "content_sha256": sha256_hex(raw),
        }

    def tool_read_files(self, paths: list[str]) -> dict[str, Any]:
        return {"files": [self.tool_read_file(str(path)) for path in paths[:30]]}

    def _check_edit(self, path: str, text: str) -> None:
        """Refuse an edit whose file type has a validity check that fails. Unknown types pass."""
        if not self.validate_edits:
            return
        # A leading byte order mark is kept in the file but is not part of the source.
        text = text.removeprefix("\ufeff")
        suffix = Path(str(path)).suffix.lower()
        if suffix in {".py", ".pyi"}:
            try:
                compile(text, str(path), "exec")
            except SyntaxError as exc:
                raise ValueError(
                    f"edit leaves a syntax error in {path} at line {exc.lineno}: {exc.msg}. The file was not changed; re-read it and fix the edit."
                ) from exc
        elif suffix == ".json":
            try:
                json.loads(text)
            except ValueError as exc:
                raise ValueError(
                    f"edit leaves invalid JSON in {path}: {exc}. The file was not changed; re-read it and fix the edit."
                ) from exc
        elif suffix in {".js", ".mjs", ".cjs"} and shutil.which("node"):
            # Workspace JavaScript is commonly browser ESM (including Vite
            # projects) even when package.json omits `type: module` or uses
            # CommonJS for Node scripts. Validate the syntax the browser entry
            # uses; .cjs remains the explicit CommonJS extension.
            module_type = "commonjs" if suffix == ".cjs" else "module"
            result = subprocess.run(
                ["node", "--check", "--input-type", module_type],
                input=text,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if result.returncode != 0:
                detail = (result.stderr or result.stdout).strip().splitlines()
                # Stack frames are indented by Node. Filtering before strip()
                # let the last frames displace the actual SyntaxError, leaving
                # repair agents with no actionable diagnostic.
                useful = [
                    line.strip()
                    for line in detail
                    if line.strip()
                    and not line.strip().startswith(("Node.js v", "at "))
                ]
                message = " ".join(useful[-4:])[-1200:] or "syntax error"
                raise ValueError(
                    f"edit leaves a JavaScript syntax error in {path}: {message}. The file was not changed; re-read it and fix the edit."
                )
        else:
            self._check_edit_with_grammar(path, text, suffix)
        self._check_no_new_duplicate_definitions(path, text, suffix)

    _grammar_indexer: Any = None

    def _check_no_new_duplicate_definitions(
        self, path: str, text: str, suffix: str
    ) -> None:
        """Refuse an edit that adds a second top-level definition of a name in the same file.

        Small models often "fix" a function by appending a new copy instead of
        replacing it. In JS/TS modules that is a load-time error (run current101
        hung `bun test`); in Python the old copy is silently shadowed. Names
        already duplicated before the edit are left alone.
        """
        from collections import Counter

        from .tree_sitter_index import TreeSitterIndexer, language_for_suffix

        language = language_for_suffix(suffix)
        if not language:
            return
        if CodebaseTools._grammar_indexer is None:
            CodebaseTools._grammar_indexer = TreeSitterIndexer()
        new_names = CodebaseTools._grammar_indexer.top_level_declarations(
            text, language
        )
        if not new_names:
            return
        try:
            target = self.repo.resolve(path)
            current = (
                target.read_text(encoding="utf-8", errors="replace")
                if target.is_file()
                else ""
            )
        except (OSError, ValueError):
            current = ""
        old_counts = Counter(
            CodebaseTools._grammar_indexer.top_level_declarations(current, language)
            or []
        )
        added = sorted(
            name
            for name, count in Counter(new_names).items()
            if count > 1 and count > old_counts.get(name, 0)
        )
        if added:
            raise ValueError(
                f"edit leaves a duplicate top-level definition of {', '.join(added)} in {path}. "
                "Replace the existing definition instead of adding a second one; the file was not changed."
            )

    def _check_edit_with_grammar(self, path: str, text: str, suffix: str) -> None:
        """Refuse an edit that leaves a file unparsable by its installed Tree-sitter grammar.

        Covers every language with a local grammar (TypeScript, Go, Rust, Java,
        C#, ...), not only the ones with a dedicated check above. The current
        file must parse cleanly first, so a grammar quirk on code that was
        already unusual never blocks an edit.
        """
        from .tree_sitter_index import TreeSitterIndexer, language_for_suffix

        language = language_for_suffix(suffix)
        if not language:
            return
        if CodebaseTools._grammar_indexer is None:
            CodebaseTools._grammar_indexer = TreeSitterIndexer()
        indexer = CodebaseTools._grammar_indexer
        errors = indexer.syntax_errors(text, language)
        if not errors:
            return
        try:
            target = self.repo.resolve(path)
            current = (
                target.read_text(encoding="utf-8", errors="replace")
                if target.is_file()
                else ""
            )
        except (OSError, ValueError):
            current = ""
        if current and indexer.syntax_errors(current, language):
            return
        where = "; ".join(f"line {item['line']}: {item['kind']}" for item in errors)
        raise ValueError(
            f"edit leaves a {language} syntax error in {path} ({where}). "
            "The file was not changed; re-read it and fix the edit."
        )

    @staticmethod
    def _keep_block_indentation(search: str, replace: str) -> str:
        """Re-apply the indentation of a replaced block when the replacement dropped it.

        Small models often return the replacement for an indented line with no leading
        indentation, which turns it into module-level code. When the matched block starts
        indented and the replacement starts at column 0, indent the replacement to match.
        Replacements that already carry their own indentation are left unchanged.
        """
        search_lines = search.split("\n")
        replace_lines = replace.split("\n")
        first_search = next((line for line in search_lines if line.strip()), "")
        first_replace = next((line for line in replace_lines if line.strip()), "")
        indent = first_search[: len(first_search) - len(first_search.lstrip())]
        if not indent or not first_replace or first_replace[:1].isspace():
            return replace
        return "\n".join(
            (indent + line) if line.strip() else line for line in replace_lines
        )

    @staticmethod
    def _replace_anchored(old: str, search: str, replace: str) -> str:
        """Replace every occurrence, anchoring a multi-line replacement to the matched line's indentation.

        A model often quotes an indented line without its leading whitespace
        (``return x`` for ``    return x``). The substring still matches, but a
        multi-line replacement written at column 0 is then spliced in with its
        first line indented by the surviving whitespace and every later line
        flush left, which breaks any indentation-sensitive language. When the
        match is preceded on its line only by whitespace and the search itself
        starts at column 0, that whitespace is prepended to each later
        non-blank replacement line so the block keeps its relative shape.
        """
        if "\n" not in replace or not search or search[:1].isspace():
            return old.replace(search, replace)
        pieces: list[str] = []
        position = 0
        while True:
            index = old.find(search, position)
            if index < 0:
                pieces.append(old[position:])
                break
            line_start = old.rfind("\n", 0, index) + 1
            prefix = old[line_start:index]
            pieces.append(old[position:index])
            if prefix and not prefix.strip():
                first, *rest = replace.split("\n")
                pieces.append(
                    "\n".join(
                        [
                            first,
                            *(
                                (prefix + line) if line.strip() else line
                                for line in rest
                            ),
                        ]
                    )
                )
            else:
                pieces.append(replace)
            position = index + len(search)
        return "".join(pieces)

    def tool_write_file(
        self,
        path: str,
        content: str,
        expected_sha256: str = "",
        preserve_line_numbers: bool = False,
    ) -> dict[str, Any]:
        self._assert_not_sensitive(path)
        stripped_context_numbers = (
            preserve_line_numbers is not True
            and self._looks_like_numbered_context(content)
        )
        if stripped_context_numbers:
            content = self._strip_context_line_numbers(content)
        target = self.repo.resolve(path)
        existed = target.is_file()
        old = target.read_text(encoding="utf-8", errors="replace") if existed else ""
        if expected_sha256 and sha256_hex(old) != expected_sha256:
            raise ValueError("file changed since it was read")
        try:
            self._check_edit(path, str(content))
        except ValueError as exc:
            # Run current104 (granite4:7b-a1b-h): a 3-line fragment was sent as
            # a full-file write for a 15-line file. Name the actual mistake so
            # the next attempt patches instead of rewriting.
            old_lines, new_lines = len(old.splitlines()), len(str(content).splitlines())
            if old_lines >= 6 and new_lines * 2 < old_lines:
                raise ValueError(
                    f"{exc} write_file replaces the whole file: you sent {new_lines} line(s) for a file of "
                    f"{old_lines} lines, which looks like a fragment. To change part of a file use patch_file "
                    "with the exact current text as search; use write_file only with the complete new file."
                ) from exc
            raise
        new_content = str(content)
        if not existed or old != new_content:
            target.parent.mkdir(parents=True, exist_ok=True)
            _write_source(target, new_content)
        self._stale_search_paths.discard(str(path).replace("\\", "/"))
        result = self._change_result(path, old, new_content)
        result["changed"] = not existed or old != new_content
        if existed and old == new_content:
            result["no_op"] = True
            result["message"] = (
                "No repository change was made because this file already has that exact content. "
                "Do not repeat the same write. Re-read the current source and make a different "
                "edit that satisfies the pending behavior."
            )
        if stripped_context_numbers:
            result["context_line_numbers_stripped"] = True
        return result

    @staticmethod
    def _looks_like_numbered_context(text: str) -> bool:
        """Detect a uniformly line-numbered repository excerpt without rewriting it."""
        lines = str(text).split("\n")
        offsets: set[int] = set()
        numbered = 0
        for index, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            match = re.match(r"^(\d+): ", line)
            if match is None:
                return False
            numbered += 1
            offsets.add(int(match.group(1)) - index)
        return numbered >= 2 and len(offsets) == 1

    @staticmethod
    def _strip_context_line_numbers(text: str) -> str:
        """Drop the ``N: `` prefix that repository context excerpts add.

        ``RepositoryIntelligence._relevant_excerpt`` numbers every line it
        shows, so text quoted straight out of that context cannot match the
        file it came from. Only strip when every non-empty line carries the
        prefix, which makes it unambiguously our own formatting rather than
        content that happens to begin with digits.
        """
        lines = text.split("\n")
        candidates = [line for line in lines if line.strip()]
        if not candidates or not all(re.match(r"^\d+: ", line) for line in candidates):
            return text
        return "\n".join(
            re.sub(r"^(?:\d+: )+", "", line) if line.strip() else line for line in lines
        )

    def tool_patch_file(
        self,
        path: str,
        search: str = "",
        replace: str = "",
        expected_occurrences: int = 1,
        patch: str = "",
    ) -> dict[str, Any]:
        self._assert_not_sensitive(path)
        key = str(path).replace("\\", "/")
        if key in self._stale_search_paths:
            raise ValueError(
                f"patch_file is refused for {path} because its last search did not match the file. "
                "Use write_file with the complete corrected file content instead."
            )
        if isinstance(patch, dict):
            diff_value = patch.get("unified_diff", patch.get("diff"))
            if isinstance(diff_value, str):
                patch = diff_value
            elif isinstance(patch.get("search"), str) and isinstance(
                patch.get("replace"), str
            ):
                search, replace, patch = patch["search"], patch["replace"], ""
            else:
                raise ValueError(
                    "patch must be a unified diff string or an object with search and replace strings"
                )
        elif isinstance(patch, list) and all(isinstance(line, str) for line in patch):
            patch = "\n".join(patch)
        target = self.repo.resolve(path, must_exist=True)
        try:
            # Replacement characters would be saved over every undecodable byte.
            old = target.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"{path} is not UTF-8 text, so it was not patched"
            ) from exc
        if patch and not search and not replace:
            numbered_source = self._strip_context_line_numbers(patch)
            if numbered_source != patch:
                raise ValueError(
                    "The `patch` value contains numbered source context, not a unified diff. "
                    "Do not pass `N: ` line prefixes to patch_file. For a full-file edit, "
                    "use write_file with the complete unnumbered content; for a narrow edit, "
                    "use patch_file with exact path, search, and replace strings."
                )
            try:
                new = self._apply_unified_patch(old, patch)
            except ValueError as exc:
                if not any(
                    marker in str(exc)
                    for marker in (
                        "line count does not match its header",
                        "unprefixed blank line",
                    )
                ):
                    raise
                # Smaller local models often emit a sound hunk body with a
                # wrong line count or omit the required prefix on a blank
                # context line. Retry only those syntax defects using the
                # actual hunk body. The body still has to match the declared
                # location or one unique exact context; stale/ambiguous edits
                # remain rejected.
                new = self._apply_unified_patch(old, patch, trust_hunk_body=True)
            self._check_edit(path, new)
            _write_source(target, new)
            return self._change_result(path, old, new)
        if not search and not replace:
            raise ValueError(
                "patch_file requires either search+replace or a unified diff in patch"
            )
        occurrences = old.count(search)
        if occurrences != int(expected_occurrences):
            # Accept a search copied verbatim out of a numbered context excerpt.
            renumbered = self._strip_context_line_numbers(search)
            if renumbered != search and old.count(renumbered) == int(
                expected_occurrences
            ):
                search = renumbered
                replace = self._strip_context_line_numbers(replace)
                occurrences = old.count(search)
        if occurrences != int(expected_occurrences):
            # "found 0" alone leaves a caller guessing at the text, and a model
            # that guessed once will guess again. Show the real content so the
            # next attempt can quote it exactly.
            detail = f"patch expected {expected_occurrences} occurrence(s), found {occurrences}"
            if occurrences == 0:
                excerpt = old if len(old) <= 4000 else old[:4000] + "\n...[truncated]"
                detail += (
                    f". The search text was not present in {path}."
                    f" Its current content is:\n{excerpt}\n"
                    "Copy the exact text to replace from that content."
                )
            self._stale_search_paths.add(key)
            raise ValueError(detail)
        replace = self._keep_block_indentation(search, replace)
        # A replacement whose later lines are deeper than its first is usually
        # written relative to the matched line (anchored); one whose later
        # lines already carry absolute indentation is not. The syntax check
        # decides between the two readings when it can.
        candidates = [self._replace_anchored(old, search, replace)]
        plain = old.replace(search, replace)
        if plain != candidates[0]:
            candidates.append(plain)
        errors: list[ValueError] = []
        new = candidates[0]
        for candidate in candidates:
            try:
                self._check_edit(path, candidate)
            except ValueError as exc:
                errors.append(exc)
                continue
            new = candidate
            errors.clear()
            break
        if errors:
            raise errors[0]
        if new == old:
            raise ValueError("patch_file would leave the file unchanged")
        _write_source(target, new)
        return self._change_result(path, old, new)

    @staticmethod
    def _apply_unified_patch(
        original: str, patch: str, *, trust_hunk_body: bool = False
    ) -> str:
        """Apply a bounded, single-file unified diff by exact context matching.

        No shell patch utility is invoked. Every hunk must match the current text at
        its declared line or at one unique exact location; ambiguous/stale hunks fail.
        """
        if not isinstance(patch, str) or len(patch) > 200_000:
            raise ValueError("patch must be a unified diff no larger than 200 KB")
        if original.startswith("\ufeff"):
            # A diff does not show the byte order mark, so line 1 is matched without it.
            return "\ufeff" + CodebaseTools._apply_unified_patch(
                original[1:],
                patch.replace("\ufeff", ""),
                trust_hunk_body=trust_hunk_body,
            )
        lines = patch.splitlines()
        source = original.splitlines()
        hunks: list[tuple[int, int, list[str], list[str]]] = []
        index = 0
        while index < len(lines):
            header = re.match(
                r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", lines[index]
            )
            if header is None:
                index += 1
                continue
            old_start = int(header.group(1))
            old_count = int(header.group(2) or "1")
            new_count = int(header.group(4) or "1")
            old_block: list[str] = []
            new_block: list[str] = []
            index += 1
            while index < len(lines) and not lines[index].startswith("@@ "):
                line = lines[index]
                if line.startswith("\\ No newline at end of file"):
                    index += 1
                    continue
                if not line:
                    if not trust_hunk_body:
                        raise ValueError(
                            "unified diff hunk contains an unprefixed blank line"
                        )
                    marker, content = " ", ""
                else:
                    marker, content = line[0], line[1:]
                if marker == " ":
                    old_block.append(content)
                    new_block.append(content)
                elif marker == "-":
                    old_block.append(content)
                elif marker == "+":
                    new_block.append(content)
                else:
                    break
                index += 1
            if len(old_block) != old_count and not trust_hunk_body:
                raise ValueError(
                    "unified diff hunk line count does not match its header"
                )
            if len(new_block) != new_count and not trust_hunk_body:
                raise ValueError(
                    "unified diff replacement line count does not match its header"
                )
            if trust_hunk_body and not old_block and old_count != 0:
                raise ValueError(
                    "unified diff insertion hunk has no exact context to verify"
                )
            if old_block == new_block:
                raise ValueError("unified diff hunk contains no changes")
            hunks.append((old_start, old_count, old_block, new_block))
        if not hunks:
            raise ValueError(
                "patch is not a supported unified diff; use path, search, and replace"
            )
        delta = 0
        for old_start, _old_count, old_block, new_block in hunks:
            # A hunk with no old lines ("-N,0") inserts after line N, not before it.
            position = max(
                0, old_start - (0 if _old_count == 0 and not old_block else 1) + delta
            )
            if source[position : position + len(old_block)] != old_block:
                matches = [
                    start
                    for start in range(len(source) - len(old_block) + 1)
                    if source[start : start + len(old_block)] == old_block
                ]
                if len(matches) != 1:
                    raise ValueError(
                        "unified diff context is stale or ambiguous; reread the file and regenerate the patch"
                    )
                position = matches[0]
            if (
                trust_hunk_body
                and _old_count > len(old_block)
                and position + len(old_block) < len(source)
            ):
                # The header claims more original lines than the body shows, and original lines
                # follow the matched body. Applying only the body would leave those lines in place
                # beside the new code, so the hunk does not describe this file. Refuse it.
                raise ValueError(
                    "unified diff header claims more original lines than its body and the file continues past it; reread the file and regenerate the patch"
                )
            source[position : position + len(old_block)] = new_block
            delta += len(new_block) - len(old_block)
        result = "\n".join(source)
        return result + ("\n" if original.endswith("\n") and result else "")

    def tool_delete_file(self, path: str) -> dict[str, Any]:
        self._assert_not_sensitive(path)
        target = self.repo.resolve(path, must_exist=True)
        if target.is_dir():
            raise ValueError("directory deletion is not supported by this tool")
        digest = sha256_hex(target.read_bytes())
        target.unlink()
        return {
            "path": path,
            "deleted": True,
            "old_sha256": digest,
            "new_sha256": "",
            "patch": f"deleted {path}",
        }

    def tool_move_file(self, source: str, destination: str) -> dict[str, Any]:
        self._assert_not_sensitive(source)
        self._assert_not_sensitive(destination)
        old = self.repo.resolve(source, must_exist=True)
        new = self.repo.resolve(destination)
        if old == new:
            raise ValueError("source and destination must differ")
        if new.exists() or new.is_symlink():
            raise FileExistsError("destination already exists: " + destination)
        if old.is_symlink() or not old.is_file():
            raise ValueError("move_file requires a regular source file")
        digest = sha256_hex(old.read_bytes()) if old.is_file() else ""
        new.parent.mkdir(parents=True, exist_ok=True)
        # An exclusive hard link fails if another writer creates the target
        # after the preflight check. Path.replace would silently overwrite it.
        os.link(old, new)
        old.unlink()
        return {
            "path": destination,
            "source": source,
            "destination": destination,
            "old_sha256": digest,
            "new_sha256": digest,
            "patch": f"moved {source} to {destination}",
        }

    def tool_grep(self, query: str, limit: int = 100) -> dict[str, Any]:
        matches = self.repo.search(query, limit=limit)
        return {"matches": matches}

    def tool_search_symbol(self, name: str) -> dict[str, Any]:
        project_map = self.repo.scan()
        needle = name.lower()
        return {
            "symbols": [
                item
                for item in project_map["symbols"]
                if needle in item["name"].lower()
            ][:200]
        }

    def tool_find_references(self, symbol: str, limit: int = 200) -> dict[str, Any]:
        return self.tool_grep(symbol, limit=limit)

    def tool_project_map(self) -> dict[str, Any]:
        return self.repo.scan()

    def tool_run_shell(
        self, command: list[str] | str, cwd: str = "", timeout_seconds: int = 120
    ) -> dict[str, Any]:
        return self._run_command(command, cwd, timeout_seconds)

    def _run_command(
        self,
        command: list[str] | str,
        cwd: str,
        timeout_seconds: int,
        output_filter: Callable[[str], str] | None = None,
    ) -> dict[str, Any]:
        parts = (
            shlex.split(command, posix=False)
            if isinstance(command, str)
            else [str(item) for item in command]
        )
        if not parts:
            raise ValueError("command is required")
        operation = self._guard_secret_staging(parts)
        result = self.sandbox.run(
            self.workspace_id,
            parts,
            cwd=cwd,
            backend=self.backend,
            timeout_seconds=timeout_seconds,
        )
        output = result.to_dict()
        if operation in {"add", "stage", "update-index"}:
            output["left_out_secret_files"] = self._unstage_secrets()
        if output_filter:
            output["stdout"] = output_filter(output["stdout"])
        self.event(
            "command.stdout",
            command=parts,
            chunk=redact_text(output["stdout"][-20_000:]),
        )
        if result.stderr:
            self.event(
                "command.stderr",
                command=parts,
                chunk=redact_text(result.stderr[-20_000:]),
            )
        return self._redact_result(output)

    @staticmethod
    def _git_write_operation(parts: list[str]) -> tuple[str, list[str]]:
        """The staging, committing or stashing subcommand of *parts* and its arguments."""
        if not SandboxManager._is_git(parts):
            return "", []
        rest = iter(parts[1:])
        for item in rest:
            if item in {"-C", "-c"}:
                next(rest, None)
            elif not item.startswith("-"):
                operation = item.lower()
                return (
                    (operation, list(rest))
                    if operation in {"add", "stage", "update-index", "commit", "stash"}
                    else ("", [])
                )
        return "", []

    def _secret_changes(self) -> list[tuple[str, str]]:
        return [
            (state, path)
            for state, path in self.sandbox.git_changes(self.workspace_id)
            if is_secret_path(path)
        ]

    def _unstage_secrets(self) -> list[str]:
        changes = self._secret_changes()
        staged = [path for state, path in changes if state[0] not in " ?D"]
        if staged:
            self.sandbox.git_unstage(self.workspace_id, staged)
        return sorted(path for state, path in changes if state[0] != "D")

    def _guard_secret_staging(self, parts: list[str]) -> str:
        """Keep secret files (``is_secret_path``) out of the index, commits and stashes.

        Refuses a command that names one, or that would take one in by itself;
        anything already staged is unstaged before a commit.
        """
        operation, arguments = self._git_write_operation(parts)
        if not operation:
            return ""
        refusal = "secret-bearing files are never staged, committed or stashed: "
        names: list[str] = []
        flags: list[str] = []
        rest = iter(arguments)
        for item in rest:
            if item in {"-m", "-F", "--message", "--file"}:
                next(rest, None)
            elif item.startswith("-") and item != "--":
                flags.append(item)
                if re.fullmatch(r"-[A-Za-z]*[mF]", item):
                    next(rest, None)
            elif item != "--":
                names.append(item.strip("\"'"))
        named = [name for name in names if is_secret_path(name)]
        if named:
            raise PermissionError(refusal + ", ".join(named))
        if operation == "commit":
            takes_working_files = bool(names) or any(
                flag in {"--all", "--include", "--only"}
                or re.match(r"-[A-Za-ln-z]*[aio]", flag)
                for flag in flags
            )
            self._unstage_secrets()
            taken = (
                [path for state, path in self._secret_changes() if state != "??"]
                if takes_working_files
                else []
            )
        elif operation == "stash" and (not names or names[0] in {"push", "save"}):
            taken = [path for _, path in self._secret_changes()]
        else:
            taken = []
        if taken:
            raise PermissionError(
                refusal
                + ", ".join(taken)
                + ". Stage the other files and commit without -a or paths."
            )
        return operation

    def tool_run_tests(self, command: list[str] | str | None = None) -> dict[str, Any]:
        return self._run_named("test", command)

    def tool_run_linter(self, command: list[str] | str | None = None) -> dict[str, Any]:
        return self._run_named("lint", command)

    def tool_run_typechecker(
        self, command: list[str] | str | None = None
    ) -> dict[str, Any]:
        return self._run_named("typecheck", command)

    def tool_run_build(self, command: list[str] | str | None = None) -> dict[str, Any]:
        return self._run_named("build", command)

    def tool_browser_test(
        self, command: list[str] | str | None = None
    ) -> dict[str, Any]:
        value = command or ["npx", "playwright", "test"]
        self._require_automatic_command(value)
        return self.tool_run_shell(value, timeout_seconds=600)

    def tool_start_process(
        self,
        command: list[str] | str,
        cwd: str = "",
        preview: bool = False,
        offline: bool = False,
        sandboxed: bool = False,
    ) -> dict[str, Any]:
        parts = (
            shlex.split(command, posix=False)
            if isinstance(command, str)
            else [str(item) for item in command]
        )
        if not parts:
            raise ValueError("command is required")
        if self._git_write_operation(parts)[0]:
            raise ValueError(
                "stage, commit and stash with run_shell, which keeps secret files out"
            )
        result = self.sandbox.start_process(
            self.workspace_id,
            parts,
            cwd=cwd,
            backend=self.backend,
            environment=guard_environment(self.sandbox.root / ".preview-guard")
            if offline and not sandboxed
            else None,
            isolation=PreviewSandbox(self.sandbox.root.parent) if sandboxed else None,
            # A project preview must not outlive the application.
            ends_with_application=preview,
        )
        self.event("process.started", process=result)
        return result

    def tool_process_status(self, process_id: str) -> dict[str, Any]:
        return self.sandbox.process_status(self.workspace_id, process_id)

    def tool_stop_process(self, process_id: str) -> dict[str, Any]:
        result = self.sandbox.stop_process(self.workspace_id, process_id)
        self.event("process.stopped", process=result)
        return result

    def tool_inspect_logs(
        self, process_id: str, limit: int = 100_000
    ) -> dict[str, Any]:
        return self._redact_result(
            self.sandbox.process_logs(self.workspace_id, process_id, limit=limit)
        )

    def tool_probe_local_url(self, url: str, process_id: str) -> dict[str, Any]:
        """Check readiness for a loopback HTTP(S) service without following redirects."""
        raw = str(url or "").strip()
        parsed = urlparse(raw)
        host = (parsed.hostname or "").lower()
        if (
            len(raw) > 2048
            or parsed.scheme not in {"http", "https"}
            or host not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise ValueError(
                "preview readiness checks only allow HTTP(S) loopback URLs"
            )
        try:
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
        except ValueError as exc:
            raise ValueError("preview URL has an invalid port") from exc
        if not 1 <= port <= 65535:
            raise ValueError("preview URL has an invalid port")
        process = self.sandbox.process_status(self.workspace_id, str(process_id or ""))
        if process.get("status") != "running":
            return {
                "url": raw,
                "reachable": False,
                "http_status": None,
                "error": "preview process is not running",
            }
        logs = self.sandbox.process_logs(
            self.workspace_id, str(process_id), limit=100_000
        )
        reported = reported_urls(logs.get("stdout", ""), logs.get("stderr", ""))
        # A contained preview is opened at the relayed address of what it reported.
        addresses = {
            self.sandbox.process_url(
                self.workspace_id, str(process_id), candidate
            ): candidate
            for candidate in reported
        }
        if raw not in reported and raw not in addresses:
            raise PermissionError(
                "readiness checks are limited to loopback URLs reported by this running preview process"
            )
        connection_scheme = parsed.scheme
        if raw in reported:
            relayed = urlparse(
                self.sandbox.process_url(self.workspace_id, str(process_id), raw)
            )
            # Empty means a contained preview that cannot be reached: the address it
            # printed is its own choice and is never connected to in its place.
            if not relayed.hostname:
                return {
                    "url": raw,
                    "reachable": False,
                    "http_status": None,
                    "error": "the preview cannot be reached through its relay",
                }
            host, port = relayed.hostname, relayed.port or port
            connection_scheme = relayed.scheme or connection_scheme
        target = parsed.path or "/"
        if parsed.query:
            target += f"?{parsed.query}"
        connection_class = (
            HTTPSConnection if connection_scheme == "https" else HTTPConnection
        )
        connection = connection_class(host, port, timeout=1.5)
        try:
            connection.request(
                "HEAD",
                target,
                headers={
                    "User-Agent": "OpenAgent-CodeQ-Readiness/1.0",
                    "Connection": "close",
                },
            )
            response = connection.getresponse()
            status = int(response.status)
            return {
                "url": raw,
                "reachable": 200 <= status < 300,
                "http_status": status,
                "content_type": str(response.getheader("Content-Type", ""))[:160],
                "redirect": status in {301, 302, 303, 307, 308},
            }
        except (OSError, HTTPException) as exc:
            return {
                "url": raw,
                "reachable": False,
                "http_status": None,
                "error": f"{type(exc).__name__}: local preview is not responding",
            }
        finally:
            connection.close()

    def _browser_policy(self) -> BrowserPolicy:
        """A page may also call the other local servers this project started (a separate API)."""
        return BrowserPolicy(
            preview_origins={
                f"http://127.0.0.1:{port}"
                for port in self.sandbox.local_ports(self.workspace_id)
            }
        )

    def tool_browser_inspect(
        self,
        url: str,
        actions: list[dict[str, Any]] | None = None,
        timeout_seconds: int = 120,
    ) -> dict[str, Any]:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("browser URL must be HTTP or HTTPS")
        external = parsed.hostname.casefold() not in {"127.0.0.1", "localhost", "::1"}
        # Docker and restricted cut the browser off themselves (the egress proxy would hand
        # the network back). A hosted runner's network is its operator's choice and the
        # openagent.sandbox.v1 protocol promises no egress control. Only local has the proxy.
        if external and self.backend in {"docker", "restricted", "hosted"}:
            raise PermissionError(
                f"browser_inspect on the {self.backend} backend has no network egress control and can only open "
                "a loopback preview; use the local backend for external pages"
            )
        probe_id = uuid4().hex
        local = self.backend == "local"
        # On this computer the probe runs outside the workspace: a preview must not be
        # able to change the script or supply the modules it loads.
        probe_dir = (
            self.sandbox.root / ".browser-probes" / probe_id
            if local
            else self.root / ".openagent" / "browser-artifacts"
        )
        probe_dir.mkdir(parents=True, exist_ok=True)
        script_path = probe_dir / f"probe-{probe_id}.cjs"
        payload_path = probe_dir / f"probe-{probe_id}.json"
        screenshot_path = probe_dir / f"probe-{probe_id}.png"

        def write_payload(launch: dict[str, Any]) -> None:
            payload = {
                "url": url,
                "actions": (actions or [])[:30],
                "screenshot": str(screenshot_path),
                "launch": launch,
            }
            payload_path.write_text(json.dumps(payload), encoding="utf-8")

        script_path.write_text(
            """const fs=require('fs'); const {chromium}=require('playwright');
const input=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
(async()=>{const browser=await chromium.launch({headless:true,...input.launch}); const page=await browser.newPage();
const consoleErrors=[]; const addError=t=>{if(consoleErrors.length<__CONSOLE_ERRORS_MAX__) consoleErrors.push(t)}; page.on('console',m=>{if(m.type()==='error') addError(m.text())}); page.on('pageerror',e=>addError(e.message));
const evidence=[]; await page.goto(input.url,{waitUntil:'domcontentloaded'}); evidence.push({action:'goto',url:page.url(),title:await page.title()});
for(const step of input.actions){if(step.action==='wait'){await page.waitForTimeout(Number(step.ms||250)); evidence.push({action:'wait',ms:Number(step.ms||250),url:page.url()}); continue;}
const locator=step.test_id?page.getByTestId(step.test_id):step.role?page.getByRole(step.role,{name:step.name}):page.locator(step.selector);
if(step.action==='click') await locator.click(); else if(step.action==='fill') await locator.fill(String(step.value||'')); else if(step.action==='press') await locator.press(String(step.key||'Enter')); else throw new Error('Unsupported browser action: '+step.action);
evidence.push({action:step.action,selector:step.selector||step.test_id||step.name||'',url:page.url()});}
await page.screenshot({path:input.screenshot,fullPage:true}); const result={url:page.url(),title:await page.title(),console_errors:consoleErrors,screenshot:input.screenshot,evidence};
await browser.close(); process.stdout.write(JSON.stringify(result));})().catch(error=>{console.error(error.stack||String(error));process.exit(1)});""".replace(
                "__CONSOLE_ERRORS_MAX__", str(BROWSER_CONSOLE_ERRORS_MAX)
            ),
            encoding="utf-8",
        )
        # A preview's page must not lead this computer's browser to a refused address.
        # An external URL only gets here once approved.
        try:
            if local:
                command = ["node", str(script_path), str(payload_path)]
                node_modules = Path(__file__).resolve().parents[2] / "node_modules"
                with guarded_launch(
                    self._browser_policy(), approved=external, url=url
                ) as launch:
                    write_payload(launch)
                    command_result = self.sandbox._run_local(
                        command,
                        probe_dir,
                        timeout=max(1, min(int(timeout_seconds), 1800)),
                        environment=self.sandbox.safe_environment(
                            {"NODE_PATH": str(node_modules)}
                            if node_modules.is_dir()
                            else {}
                        ),
                    )
            else:
                command = [
                    "node",
                    str(script_path.relative_to(self.root)),
                    str(payload_path.relative_to(self.root)),
                ]
                write_payload({})
                command_result = self.sandbox.run(
                    self.workspace_id,
                    command,
                    backend=self.backend,
                    timeout_seconds=timeout_seconds,
                )
            result = self._redact_result(command_result.to_dict())
            self.event(
                "command.stdout",
                command=command,
                chunk=redact_text(result.get("stdout", "")[-20_000:]),
            )
            if result.get("stderr"):
                self.event(
                    "command.stderr",
                    command=command,
                    chunk=redact_text(result.get("stderr", "")[-20_000:]),
                )
            evidence: dict[str, Any] = {}
            if result.get("exit_code") == 0:
                try:
                    evidence = json.loads(result.get("stdout", "{}"))
                except json.JSONDecodeError:
                    evidence = {"parse_error": "browser probe returned invalid JSON"}
            artifact = ""
            if screenshot_path.is_file():
                relative = f".openagent/browser-artifacts/{screenshot_path.name}"
                if local:
                    # resolve() refuses a folder a preview redirected out of the workspace.
                    kept = self.repo.resolve(relative)
                    kept.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(screenshot_path, kept)
                    prune_files(
                        kept.parent,
                        "*.png",
                        keep=BROWSER_ARTIFACTS_KEEP,
                        max_total_bytes=BROWSER_ARTIFACTS_MAX_BYTES,
                    )
                    if evidence.get("screenshot"):
                        evidence["screenshot"] = str(kept)
                artifact = relative
            return {**result, "browser": evidence, "artifact": artifact}
        finally:
            if local:
                shutil.rmtree(probe_dir, ignore_errors=True)
            else:
                script_path.unlink(missing_ok=True)
                payload_path.unlink(missing_ok=True)

    def tool_browser_automate(
        self,
        url: str,
        actions: list[dict[str, Any]] | None = None,
        timeout_seconds: int = 120,
        approved: bool = False,
    ) -> dict[str, Any]:
        runtime = BrowserRuntime(
            self.repo.resolve(".openagent"), policy=self._browser_policy()
        )
        result = runtime.run(
            url, actions=actions, approved=approved, timeout_seconds=timeout_seconds
        )
        artifact = str(result.get("artifact", ""))
        if artifact:
            try:
                result["artifact"] = Path(artifact).relative_to(self.root).as_posix()
            except ValueError:
                pass
        return result

    def tool_install_dependency(self, command: list[str] | str) -> dict[str, Any]:
        decision = self.policy.classify("install_dependency", {"command": command})
        if decision["risk"] != 1:
            raise PermissionError(decision["reason"])
        return self.tool_run_shell(command, timeout_seconds=900)

    def tool_git_status(self) -> dict[str, Any]:
        if not self._has_local_git_repository():
            return self._git_unavailable("status")
        return self.tool_run_shell(["git", "status", "--short"])

    def tool_git_diff(self, staged: bool = False) -> dict[str, Any]:
        if not self._has_local_git_repository():
            return self._git_unavailable("diff")
        # Without rename detection each section names one file, so it can be judged by that name.
        command = (
            ["git", "diff", "--cached", "--no-renames"]
            if staged
            else ["git", "diff", "--no-renames"]
        )
        return self._run_command(command, "", 120, self._without_secret_changes)

    def _without_secret_changes(self, diff: str) -> str:
        """Drop the content of every section of *diff* for a file that read_file refuses."""
        shown = []
        # Text before the first header is dropped: in cut output it is the middle of an unknown file.
        for section in re.split(r"(?m)^(?=diff --(?:git|cc|combined) )", diff)[1:]:
            header = section.split("\n", 1)[0].rstrip("\r")
            if self._diff_section_allowed(header):
                shown.append(section)
            else:
                shown.append(
                    f"{header}\n(changes to a secret-bearing file are not shown)\n"
                )
        return "".join(shown)

    def _diff_section_allowed(self, header: str) -> bool:
        kind, _, names = header[len("diff --") :].partition(" ")
        if kind == "git":  # "a/<path> b/<path>": two halves of equal length
            half = len(names) // 2
            first, names = names[:half], names[half + 1 :]
            if first.replace("a/", "b/", 1) != names:
                return False
        try:
            if names.startswith('"'):  # Git quotes unusual names with C escapes
                names = codecs.escape_decode(names[1:-1].encode("utf-8"))[0].decode(
                    "utf-8", "replace"
                )
            self._assert_not_sensitive(names[2:] if kind == "git" else names)
        except (OSError, ValueError):
            return False
        return True

    def tool_git_log(self, limit: int = 20) -> dict[str, Any]:
        if not self._has_local_git_repository():
            return self._git_unavailable("log")
        return self.tool_run_shell(
            [
                "git",
                "log",
                f"-{max(1, min(int(limit), 100))}",
                "--oneline",
                "--decorate",
            ]
        )

    def tool_git_commit(self, message: str) -> dict[str, Any]:
        self._require_local_git_repository()
        left_out = self.tool_run_shell(["git", "add", "-A"])["left_out_secret_files"]
        return {
            **self.tool_run_shell(["git", "commit", "-m", message]),
            "left_out_secret_files": left_out,
        }

    def tool_git_checkout(self, branch: str) -> dict[str, Any]:
        self._require_local_git_repository()
        return self.tool_run_shell(
            ["git", "checkout", self.sandbox.safe_branch(branch), "--"]
        )

    def tool_git_revert(self, revision: str) -> dict[str, Any]:
        self._require_local_git_repository()
        if not re.fullmatch(r"[A-Fa-f0-9]{7,40}", revision):
            raise ValueError("revision must be a Git commit hash")
        return self.tool_run_shell(["git", "revert", "--no-edit", revision])

    def tool_git_reset(self, revision: str = "HEAD") -> dict[str, Any]:
        self._require_local_git_repository()
        if revision != "HEAD" and not re.fullmatch(r"[A-Fa-f0-9]{7,40}", revision):
            raise ValueError("revision must be HEAD or a Git commit hash")
        return self.tool_run_shell(["git", "reset", "--hard", revision])

    def _has_local_git_repository(self) -> bool:
        return owner_git.has_repository(self.root)

    def _require_local_git_repository(self) -> None:
        """Keep Git operations inside the selected repository boundary.

        Git otherwise searches parent directories. That is surprising for a
        folder opened from the IDE when the folder happens to live below the
        OpenAgent checkout, and can expose or mutate the wrong repository.
        """

        if not self._has_local_git_repository():
            raise ValueError("selected workspace is not a Git repository")

    @staticmethod
    def _git_unavailable(operation: str) -> dict[str, Any]:
        return {
            "repository": False,
            "operation": operation,
            "command": ["git", operation],
            "cwd": "",
            "stdout": "",
            "stderr": "selected workspace is not a Git repository",
            "exit_code": 0,
            "duration_ms": 0,
            "timed_out": False,
        }

    def _run_named(self, name: str, command: list[str] | str | None) -> dict[str, Any]:
        if command is None:
            command = self.repo.scan().get("commands", {}).get(name, "")
        if not command:
            return {
                "skipped": True,
                "reason": f"no {name} command detected",
                "exit_code": -1,
            }
        self._require_automatic_command(command)
        return self.tool_run_shell(command, timeout_seconds=900)

    def _require_automatic_command(self, command: list[str] | str) -> None:
        """High-level validation tools cannot silently inherit run_shell approval."""
        decision = self.policy.classify("run_shell", {"command": command})
        if decision["risk"] != 1:
            raise PermissionError(
                f"This validation tool only runs recognized workspace commands. "
                f"Use run_shell for an operation that requires approval. {decision['reason']}"
            )

    @staticmethod
    def _change_result(path: str, old: str, new: str) -> dict[str, Any]:
        patch = "\n".join(
            difflib.unified_diff(
                old.splitlines(),
                new.splitlines(),
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
                lineterm="",
            )
        )
        return {
            "path": path,
            "old_sha256": sha256_hex(old),
            "new_sha256": sha256_hex(new),
            "patch": patch[-100_000:],
        }

    def _redact_result(self, result: dict[str, Any]) -> dict[str, Any]:
        return {
            key: redact_text(value) if key in {"stdout", "stderr"} else value
            for key, value in result.items()
        }

    def _safe_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return redact_payload(arguments)

    @staticmethod
    def _bounded_result(result: dict[str, Any]) -> dict[str, Any]:
        return {
            key: (value[-20_000:] if isinstance(value, str) else value)
            for key, value in result.items()
        }

    def _assert_not_sensitive(self, path: str) -> None:
        # The resolved name too: a link or short name may lead to a secret file.
        if is_secret_path(path) or is_secret_path(self.repo.resolve(path).name):
            raise PermissionError(
                "secret-bearing files are not exposed to codebase tools; use a vault-backed process binding"
            )
