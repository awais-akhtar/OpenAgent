"""Bounded repository discovery and context selection."""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import subprocess
import tomllib
from typing import Any, Iterable, Iterator

from .sandbox import owner_git
from openagent.infrastructure.util.files import is_link
from openagent.infrastructure.util.hashing import sha256_hex
from openagent.infrastructure.util.limits import MIB, codeq_scan_limits
from openagent.infrastructure.process_control import NO_WINDOW


IGNORED_NAMES = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "dist",
    "build",
    "coverage",
    ".next",
    ".cache",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
}
TEXT_SUFFIXES = {
    ".py",
    ".pyi",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".mts",
    ".cts",
    ".java",
    ".kt",
    ".kts",
    ".go",
    ".rs",
    ".c",
    ".h",
    ".cc",
    ".hh",
    ".cpp",
    ".hpp",
    ".cxx",
    ".hxx",
    ".cs",
    ".php",
    ".rb",
    ".swift",
    ".sql",
    ".html",
    ".css",
    ".scss",
    ".sass",
    ".vue",
    ".svelte",
    ".md",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".xml",
    ".sh",
    ".ps1",
    ".bat",
    ".cmd",
    ".ini",
    ".cfg",
    ".txt",
    ".prisma",
    ".sol",
    ".dart",
    ".ex",
    ".exs",
    ".gd",
    ".zig",
    ".scala",
    ".lua",
}
LANGUAGE_BY_SUFFIX = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".go": "go",
    ".rs": "rust",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hh": "cpp",
    ".hpp": "cpp",
    ".hxx": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".sql": "sql",
    ".vue": "vue",
    ".svelte": "svelte",
    ".scss": "scss",
    ".sass": "sass",
    ".html": "html",
    ".css": "css",
    ".json": "json",
    ".xml": "xml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".sh": "bash",
    ".ps1": "powershell",
    ".sol": "solidity",
    ".dart": "dart",
    ".ex": "elixir",
    ".exs": "elixir",
    ".gd": "gdscript",
    ".zig": "zig",
    ".scala": "scala",
    ".lua": "lua",
}
SENSITIVE_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".jks", ".keystore"}


def is_secret_path(path: str | Path) -> bool:
    """Whether a file's name says it holds secrets: never listed, searched or put in a prompt."""
    # Windows opens ".env " , ".env." and ".env::$DATA" as ".env".
    name = Path(str(path).strip()).name.lower().split(":", 1)[0].rstrip(". ")
    if name == ".env" or (
        name.startswith(".env.")
        and name not in {".env.example", ".env.sample", ".env.template"}
    ):
        return True
    if Path(name).suffix in SENSITIVE_SUFFIXES:
        return True
    return name in {
        "credentials",
        "credentials.json",
        "secrets.json",
        "id_rsa",
        "id_ed25519",
    }


SYMBOL_RE = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?(?:def|class|function|interface|type|enum|struct|trait)\s+([A-Za-z_$][\w$]*)",
    re.MULTILINE,
)
IMPORT_RE = re.compile(
    r"(?:from\s+([\w.]+)\s+import|import\s+([\w.@/\-]+)|require\([\"']([^\"']+)|from\s+[\"']([^\"']+))"
)
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
SYMBOL_RETRIEVAL_STOPWORDS = frozenset(
    {
        # Natural-language task vocabulary that occurs in many code identifiers.
        # These terms still participate in lexical retrieval, but alone they are
        # too broad to nominate a declaration as a graph-backed symbol hit.
        "build",
        "call",
        "calls",
        "class",
        "code",
        "current",
        "data",
        "file",
        "files",
        "fresh",
        "freshness",
        "function",
        "functions",
        "hash",
        "hashes",
        "line",
        "lines",
        "index",
        "indexed",
        "indexing",
        "method",
        "methods",
        "module",
        "modules",
        "parser",
        "path",
        "paths",
        "project",
        "range",
        "read",
        "repository",
        "request",
        "result",
        "results",
        "safe",
        "source",
        "sources",
        "test",
        "tests",
        "use",
        "used",
        "using",
        "valid",
        "validate",
        "validation",
        "write",
    }
)
ROUTE_CONTEXT_TERMS = frozenset(
    {
        "api",
        "route",
        "routes",
        "endpoint",
        "endpoints",
        "handler",
        "request",
        "get",
        "post",
        "put",
        "patch",
        "delete",
    }
)
ROUTE_IDENTIFIER_STOPWORDS = frozenset(
    {"api", "http", "https", "get", "post", "put", "patch", "delete"}
)


def _identifier_terms(terms: set[str]) -> set[str]:
    return {
        part.lower()
        for token in terms
        for part in re.findall(r"[A-Za-z0-9]+", token)
        if len(part) >= 3 and part.lower() not in SYMBOL_RETRIEVAL_STOPWORDS
    }


def _route_matches_task(
    node: dict[str, Any],
    *,
    query_lower: str,
    query_terms: set[str],
    identifier_terms: set[str],
) -> bool:
    route = str(node.get("route", "")).strip()
    if not route:
        return False
    route_terms = {
        part.lower()
        for part in re.findall(r"[A-Za-z0-9]+", route)
        if len(part) >= 3 and part.lower() not in ROUTE_IDENTIFIER_STOPWORDS
    }
    route_context = bool(query_terms & ROUTE_CONTEXT_TERMS)
    return (
        route.lower() in query_lower
        or (route_context and bool(route_terms & identifier_terms))
        or (
            str(node.get("method", "")).lower() in query_terms
            and bool(route_terms & identifier_terms)
        )
    )


def _symbol_matches_task(node: dict[str, Any], identifier_terms: set[str]) -> bool:
    name_terms = {
        part.lower()
        for part in re.findall(r"[A-Za-z0-9]+", str(node.get("label", "")))
        if len(part) >= 3
    }
    return bool(name_terms & identifier_terms)


@dataclass
class _TaskContextAccumulator:
    """Build current context rows while enforcing the serialized prompt budget."""

    repository: "RepositoryIntelligence"
    query_terms: set[str]
    per_file: int
    budget: int
    rows: list[dict[str, Any]] = field(default_factory=list)
    selected_paths: set[str] = field(default_factory=set)
    serialized_chars: int = 2
    truncated: bool = False
    stale_graph_paths: list[str] = field(default_factory=list)
    stale_fts_paths: list[str] = field(default_factory=list)

    def append_path(
        self,
        path_text: str,
        *,
        source: str,
        score: float = 0.0,
        relation: dict[str, Any] | None = None,
        expected_hash: str = "",
        stale_bucket: str = "fts",
    ) -> bool:
        from .work_graph import safe_relative_path

        relative = safe_relative_path(path_text)
        if not relative or relative in self.selected_paths:
            return False
        try:
            raw = self.repository._read_bounded(
                self.repository.resolve(relative, must_exist=True)
            )
        except (OSError, ValueError):
            return False
        if raw is None or b"\x00" in raw[:8192]:
            return False
        text = raw.decode("utf-8-sig", errors="replace")
        content = self.repository._relevant_excerpt(
            text, self.query_terms, self.per_file
        )
        content_hash = sha256_hex(raw)
        if expected_hash and content_hash != expected_hash:
            target = (
                self.stale_graph_paths
                if stale_bucket == "graph"
                else self.stale_fts_paths
            )
            target.append(relative)
            return False

        row: dict[str, Any] = {
            "path": relative,
            "score": score,
            "content": content[: self.per_file],
            "content_sha256": content_hash,
            **self.repository._excerpt_line_range(content[: self.per_file]),
            "retrieval_source": source,
        }
        if relation:
            relation_row = {
                "graph_relation": relation.get("relation", ""),
                "graph_related_to": relation.get("related_to", ""),
                "graph_provenance": relation.get("provenance", ""),
                "graph_confidence": relation.get("confidence", ""),
            }
            row.update(relation_row)
            row["graph_relations"] = [
                {
                    "relation": relation_row["graph_relation"],
                    "related_to": relation_row["graph_related_to"],
                    "provenance": relation_row["graph_provenance"],
                    "confidence": relation_row["graph_confidence"],
                }
            ]

        row_chars = len(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
        separator_chars = 1 if self.rows else 0
        remaining = self.budget - self.serialized_chars - separator_chars
        if row_chars > remaining:
            fixed = dict(row)
            fixed["content"] = ""
            overhead = len(json.dumps(fixed, ensure_ascii=False, separators=(",", ":")))
            content_budget = max(0, remaining - overhead - 8)
            if content_budget < 128:
                self.truncated = True
                return False
            row["content"] = row["content"][:content_budget]
            row.update(self.repository._excerpt_line_range(row["content"]))
            row_chars = len(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            if row_chars > remaining:
                self.truncated = True
                return False
            self.truncated = True

        self.rows.append(row)
        self.selected_paths.add(relative)
        self.serialized_chars += row_chars + separator_chars
        return True

    def append_graph_relation(
        self, row: dict[str, Any], neighbor: dict[str, Any]
    ) -> None:
        edge = {
            "relation": neighbor.get("relation", ""),
            "related_to": neighbor.get("related_to", ""),
            "provenance": neighbor.get("provenance", ""),
            "confidence": neighbor.get("confidence", ""),
        }
        relations = row.setdefault("graph_relations", [])
        if edge in relations:
            return
        old_size = len(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
        relations.append(edge)
        new_size = len(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
        if self.serialized_chars + new_size - old_size <= self.budget:
            self.serialized_chars += new_size - old_size
            return
        relations.pop()
        if not relations:
            row.pop("graph_relations", None)


class RepositoryBoundaryError(ValueError):
    pass


def walk_tree(
    root: Path, skipped: Iterable[str] = ()
) -> Iterator[tuple[Path, os.DirEntry]]:
    """Files and folders below ``root``, never entering or returning a link or junction."""
    skip = set(skipped)
    pending = [Path(root)]
    while pending:
        try:
            with os.scandir(pending.pop()) as entries:
                found = sorted(entries, key=lambda item: item.name)
        except OSError:
            continue
        folders = []
        for entry in found:
            if entry.name in skip or is_link(entry.path):
                continue
            path = Path(entry.path)
            yield path, entry
            if entry.is_dir(follow_symlinks=False):
                folders.append(path)
        pending.extend(reversed(folders))


def require_within_scan_limits(root: Path) -> None:
    """Refuse a folder too large to open, stopping the walk as soon as that is known."""
    max_files, max_bytes = codeq_scan_limits()
    files = size = 0
    for _, entry in walk_tree(root, IGNORED_NAMES):
        if not entry.is_file(follow_symlinks=False):
            continue
        files += 1
        try:
            size += entry.stat(follow_symlinks=False).st_size
        except OSError:
            pass  # gone or unreadable: the copy reports it
        if files > max_files:
            reason = f"more than {max_files:,} files (OPENAGENT_CODEQ_MAX_FILES)"
        elif size > max_bytes:
            reason = f"more than {max_bytes / MIB:,.0f} MiB (OPENAGENT_CODEQ_MAX_BYTES)"
        else:
            continue
        raise ValueError(
            f"This folder was not opened: it holds {reason}. Nothing was copied or changed. "
            "Choose a single project folder inside it, or raise the limit and restart OpenAgent."
        )


class RepositoryIntelligence:
    """Build and query a compact, persisted project map."""

    def __init__(
        self,
        root: str | Path,
        *,
        max_files: int = 50_000,
        max_file_bytes: int = 1_000_000,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.max_files = max(100, min(int(max_files), 100_000))
        self.max_file_bytes = max(8_192, min(int(max_file_bytes), 5_000_000))
        if not self.root.is_dir():
            raise RepositoryBoundaryError(
                "repository root must be an existing directory"
            )

    def resolve(self, relative_path: str, *, must_exist: bool = False) -> Path:
        value = str(relative_path).replace("\\", "/").strip().lstrip("/")
        candidate = (self.root / value).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise RepositoryBoundaryError(
                "path must remain inside the repository workspace"
            )
        if must_exist and not candidate.exists():
            raise FileNotFoundError(value)
        return candidate

    def files(self) -> list[Path]:
        found: list[Path] = []
        for path, entry in walk_tree(self.root, IGNORED_NAMES):
            if entry.is_file(follow_symlinks=False) and not is_secret_path(path):
                found.append(path)
                if len(found) >= self.max_files:
                    break
        return found

    def _index_source_file(
        self,
        path: Path,
        relative_path: str,
        text: str,
        content_sha256: str,
        *,
        parser: Any,
        cached: Any,
    ) -> tuple[dict[str, Any], bool]:
        if isinstance(cached, dict) and cached.get("content_sha256") == content_sha256:
            return self._cached_source_index(cached, content_sha256), True
        return self._parse_source_file(
            path, relative_path, text, content_sha256, parser
        ), False

    @staticmethod
    def _cached_source_index(
        cached: dict[str, Any], content_sha256: str
    ) -> dict[str, Any]:
        return {
            "content_sha256": content_sha256,
            "symbols": [
                dict(item)
                for item in cached.get("symbols", [])
                if isinstance(item, dict)
            ],
            "imports": [str(item) for item in cached.get("imports", []) if str(item)],
            "routes": [
                dict(item)
                for item in cached.get("routes", [])
                if isinstance(item, dict)
            ],
            "database_models": [
                dict(item)
                for item in cached.get("database_models", [])
                if isinstance(item, dict)
            ],
            "call_graph": [
                dict(item)
                for item in cached.get("call_graph", [])
                if isinstance(item, dict)
            ],
            "tree_sitter": cached.get("tree_sitter", {})
            if isinstance(cached.get("tree_sitter"), dict)
            else {},
        }

    def _parse_source_file(
        self,
        path: Path,
        relative_path: str,
        text: str,
        content_sha256: str,
        parser: Any,
    ) -> dict[str, Any]:
        from .tree_sitter_index import language_for_suffix

        parser_language = language_for_suffix(path.suffix.lower())
        parsed = (
            parser.parse(text, parser_language, max_source_bytes=self.max_file_bytes)
            if parser_language
            else None
        )
        if parsed and parsed.get("status") == "parsed":
            symbols, imports, calls, tree_sitter = self._tree_sitter_index(
                path,
                relative_path,
                text,
                content_sha256,
                parser_language,
                parsed,
                parser,
            )
        else:
            symbols = [
                {
                    "name": name,
                    "kind": kind,
                    "path": relative_path,
                    "line": line,
                    "content_sha256": content_sha256,
                    "provenance": self._symbol_provenance(path, text),
                }
                for name, kind, line in self._symbols(path, text)
            ]
            imports = sorted(
                {part for match in IMPORT_RE.findall(text) for part in match if part}
            )
            calls = (
                self._calls(path, relative_path, text)
                if path.suffix.lower() == ".py"
                else []
            )
            tree_sitter = parser.status(parser_language)
            if parsed:
                tree_sitter.update(
                    {
                        "status": parsed.get("status", "unavailable"),
                        "diagnostic_count": len(parsed.get("diagnostics", [])),
                        "used_for_relationships": False,
                    }
                )
        return {
            "content_sha256": content_sha256,
            "symbols": symbols,
            "imports": imports,
            "routes": self._routes(relative_path, text, content_sha256=content_sha256),
            "database_models": self._database_models(relative_path, text),
            "call_graph": calls,
            "tree_sitter": tree_sitter,
        }

    def _tree_sitter_index(
        self,
        path: Path,
        relative_path: str,
        text: str,
        content_sha256: str,
        parser_language: str,
        parsed: dict[str, Any],
        parser: Any,
    ) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]], dict[str, Any]]:
        # Parser output is preferred. Retain legacy declarations only where the
        # grammar does not expose a declaration, avoiding language omissions.
        parser_symbols = [
            {
                "name": str(item["name"]),
                "kind": str(item.get("kind", "symbol")),
                "path": relative_path,
                "line": int(item.get("line", 1)),
                "content_sha256": content_sha256,
                "provenance": f"tree-sitter:{parser_language}@{parser.version}",
            }
            for item in parsed.get("symbols", [])
            if item.get("name")
        ]
        fallback_symbols = [
            {
                "name": name,
                "kind": kind,
                "path": relative_path,
                "line": line,
                "content_sha256": content_sha256,
                "provenance": self._symbol_provenance(path, text),
            }
            for name, kind, line in self._symbols(path, text)
        ]
        parser_keys = {(item["name"], item["line"]) for item in parser_symbols}
        symbols = parser_symbols + [
            item
            for item in fallback_symbols
            if (item["name"], item["line"]) not in parser_keys
        ]
        imports = sorted(
            set(str(item) for item in parsed.get("imports", []) if str(item))
        )
        imports = sorted(
            set(imports)
            | {part for match in IMPORT_RE.findall(text) for part in match if part}
        )
        calls = [
            {"file": relative_path, **dict(item)}
            for item in parsed.get("calls", [])
            if isinstance(item, dict)
        ]
        if not calls and path.suffix.lower() == ".py":
            calls = self._calls(path, relative_path, text)
        tree_sitter = {
            "language": parser_language,
            "parser": "tree-sitter-language-pack",
            "parser_version": parser.version,
            "status": parsed.get("status", "parsed"),
            "diagnostic_count": len(parsed.get("diagnostics", [])),
            "used_for_relationships": True,
        }
        return symbols, imports, calls, tree_sitter

    def scan(
        self, *, previous: dict[str, Any] | None = None, force_reindex: bool = False
    ) -> dict[str, Any]:
        """Build a fresh file inventory and incrementally re-index changed files.

        Directory enumeration and content hashing still run on every call. Parser
        work and per-file relationship extraction are reused only when the source
        hash, scanner schema and locally installed grammar set are unchanged.
        """
        from .scip_index import read_scip_index
        from .tree_sitter_index import TreeSitterIndexer

        parser = TreeSitterIndexer()
        # 3: Python module-level UPPER_CASE constants are indexed as symbols.
        schema_version = 3
        prior_meta = (
            (previous or {}).get("index_metadata", {})
            if isinstance(previous, dict)
            else {}
        )
        cache_compatible = (
            not force_reindex
            and isinstance(previous, dict)
            and int(prior_meta.get("scanner_schema", 0) or 0) == schema_version
            and str(prior_meta.get("parser_cache_key", "")) == parser.cache_key
        )
        prior_cache = (
            (previous or {}).get("file_index_cache", {}) if cache_compatible else {}
        )
        files = self.files()
        languages: Counter[str] = Counter()
        symbols: list[dict[str, Any]] = []
        imports: dict[str, list[str]] = defaultdict(list)
        routes: list[dict[str, str]] = []
        database_models: list[dict[str, Any]] = []
        call_graph: list[dict[str, Any]] = []
        important: list[str] = []
        file_inventory: list[dict[str, Any]] = []
        file_index_cache: dict[str, dict[str, Any]] = {}
        tree_sitter_files: dict[str, dict[str, Any]] = {}
        reused_files = 0
        parsed_files = 0
        total_bytes = 0
        for path in files:
            rel = path.relative_to(self.root).as_posix()
            try:
                size = path.stat().st_size
            except OSError:
                continue
            total_bytes += size
            language = LANGUAGE_BY_SUFFIX.get(path.suffix.lower())
            if language:
                languages[language] += 1
            if path.name.lower() in {
                "package.json",
                "pyproject.toml",
                "requirements.txt",
                "cargo.toml",
                "go.mod",
                "pom.xml",
                "build.gradle",
                "docker-compose.yml",
                "docker-compose.yaml",
                "dockerfile",
                ".env.example",
                "readme.md",
                "manage.py",
                "vite.config.ts",
                "next.config.js",
                "composer.json",
                "gemfile",
                "mix.exs",
                "pubspec.yaml",
                "cmakelists.txt",
                "build.zig",
                "foundry.toml",
                "project.godot",
                "settings.gradle",
                "settings.gradle.kts",
                "hardhat.config.js",
                "hardhat.config.ts",
                "artisan",
                "package.swift",
            }:
                important.append(rel)
            indexable = (
                size <= self.max_file_bytes and path.suffix.lower() in TEXT_SUFFIXES
            )
            content_sha256 = ""
            text = None
            if indexable:
                try:
                    raw_content = self._read_bounded(path)
                    if raw_content is None:
                        indexable = False
                    else:
                        content_sha256 = sha256_hex(raw_content)
                except OSError:
                    indexable = False
                if indexable and raw_content is not None:
                    if b"\x00" not in raw_content[:8192]:
                        text = raw_content.decode("utf-8-sig", errors="replace")
            if text is None:
                file_inventory.append(
                    {
                        "path": rel,
                        "size_bytes": size,
                        "language": language or "",
                        "content_sha256": content_sha256,
                        "index_status": "metadata-only",
                    }
                )
                continue

            cached = prior_cache.get(rel) if isinstance(prior_cache, dict) else None
            indexed, reused = self._index_source_file(
                path,
                rel,
                text,
                content_sha256,
                parser=parser,
                cached=cached,
            )
            reused_files += int(reused)
            parsed_files += int(not reused)
            file_index_cache[rel] = indexed
            file_symbols = indexed["symbols"]
            file_imports = indexed["imports"]
            file_routes = indexed["routes"]
            file_models = indexed["database_models"]
            file_calls = indexed["call_graph"]
            tree_sitter_files[rel] = indexed["tree_sitter"]
            file_inventory.append(
                {
                    "path": rel,
                    "size_bytes": size,
                    "language": language or "",
                    "content_sha256": content_sha256,
                    "index_status": "indexed",
                }
            )
            symbols.extend(file_symbols)
            imports[rel] = file_imports[:200]
            routes.extend(file_routes)
            database_models.extend(file_models)
            call_graph.extend(file_calls)
        package = self._json_file("package.json")
        framework, database = self._detect_stack(files, package)
        commands = self._commands(package, files)
        scip = read_scip_index(self.root)
        symbols.extend(scip.get("symbols", []))
        return {
            "root": str(self.root),
            "file_count": len(files),
            "total_bytes": total_bytes,
            "languages": [name for name, _ in languages.most_common()],
            "language_counts": dict(languages),
            "framework": framework,
            "database": database,
            "entrypoints": self._entrypoints(files),
            "important_files": sorted(set(important))[:100],
            "file_inventory": file_inventory,
            "commands": commands,
            "validation_checks": self._validation_checks(files),
            "dependencies": self._dependencies(package),
            "configuration_files": self._configuration_files(files),
            "test_files": self._test_files(files),
            "symbols": symbols[:20_000],
            "imports": dict(list(imports.items())[:10_000]),
            "dependency_graph": [
                {"file": path, "imports": values}
                for path, values in list(imports.items())[:10_000]
            ],
            "call_graph": call_graph[:20_000],
            "database_models": database_models[:5_000],
            "routes": routes[:5_000],
            "scip_symbols": scip.get("symbols", []),
            "scip_occurrences": scip.get("occurrences", []),
            "scip_index": {
                key: value
                for key, value in scip.items()
                if key
                not in {"symbols", "occurrences", "file_hashes", "indexers_on_path"}
            },
            "tree_sitter_files": tree_sitter_files,
            "file_index_cache": file_index_cache,
            "index_metadata": {
                "scanner_schema": schema_version,
                "parser_cache_key": parser.cache_key,
                "tree_sitter_version": parser.version,
                "installed_grammars": list(parser.loaded_languages),
                "files_seen": len(files),
                "files_reused": reused_files,
                "files_parsed": parsed_files,
                "incremental": cache_compatible,
            },
            "git": self._git_state(),
            "truncated": len(files) >= self.max_files,
        }

    def select_context(
        self, query: str, *, limit: int = 20, max_chars: int = 100_000
    ) -> list[dict[str, Any]]:
        terms = {word.lower() for word in TOKEN_RE.findall(query)}
        scored: list[tuple[float, Path, str, str]] = []
        for path in self.files():
            candidate = self._read_context_candidate(path)
            if candidate is None:
                continue
            rel, raw, text = candidate
            score = self._context_file_score(path, rel, text, terms)
            if score:
                scored.append((float(score), path, text, sha256_hex(raw)))
        selected: list[dict[str, Any]] = []
        used = 0
        for score, path, text, content_hash in sorted(
            scored, key=lambda item: (-item[0], item[1].as_posix())
        )[: max(1, limit)]:
            remaining = max_chars - used
            if remaining <= 0:
                break
            excerpt = self._relevant_excerpt(text, terms, min(12_000, remaining))
            used += len(excerpt)
            selected.append(
                {
                    "path": path.relative_to(self.root).as_posix(),
                    "score": score,
                    "content": excerpt,
                    "content_sha256": content_hash,
                    **self._excerpt_line_range(excerpt),
                    "retrieval_source": "lexical",
                }
            )
        return selected

    def _read_context_candidate(self, path: Path) -> tuple[str, bytes, str] | None:
        if path.suffix.lower() not in TEXT_SUFFIXES:
            return None
        raw = self._read_bounded(path)
        if raw is None or b"\x00" in raw[:8192]:
            return None
        return (
            path.relative_to(self.root).as_posix(),
            raw,
            raw.decode("utf-8-sig", errors="replace"),
        )

    @staticmethod
    def _context_file_score(
        path: Path, relative_path: str, text: str, terms: set[str]
    ) -> int:
        name_words = {word.lower() for word in TOKEN_RE.findall(relative_path)}
        content_words = Counter(
            word.lower() for word in TOKEN_RE.findall(text[:250_000])
        )
        lowered_text = text[:250_000].lower()
        score = (
            sum(8 for term in terms if term in name_words)
            + sum(min(content_words[term], 12) * 2 for term in terms)
            + sum(2 for term in terms if term in lowered_text)
        )
        if path.name.lower() in {"package.json", "pyproject.toml", "readme.md"}:
            score += 2
        return score

    @staticmethod
    def _graph_file_hashes(graph_nodes: list[dict[str, Any]]) -> dict[str, str]:
        hashes: dict[str, str] = {}
        for node in graph_nodes:
            if node.get("kind") not in {"file", "test"} or not node.get("path"):
                continue
            path = str(node.get("path", "")).replace("\\", "/")
            digest = str(node.get("content_sha256", ""))
            # A test node is a semantic alias and may lack a hash; it must not
            # replace the file node's current revision with an empty value.
            if digest or path not in hashes:
                hashes[path] = digest
        return hashes

    def _append_graph_route_candidates(
        self,
        context: _TaskContextAccumulator,
        graph_nodes: list[dict[str, Any]],
        file_hashes: dict[str, str],
        query_lower: str,
        query_terms: set[str],
        identifier_terms: set[str],
    ) -> int:
        from .work_graph import safe_relative_path

        route_count = 0
        for node in graph_nodes:
            if node.get("kind") != "route" or not node.get("path"):
                continue
            route = str(node.get("route", "")).strip()
            method = str(node.get("method", "")).upper()
            if not _route_matches_task(
                node,
                query_lower=query_lower,
                query_terms=query_terms,
                identifier_terms=identifier_terms,
            ):
                continue
            relative = safe_relative_path(str(node.get("path", "")))
            expected_hash = file_hashes.get(relative, "")
            if not expected_hash:
                context.stale_graph_paths.append(relative)
                continue
            if context.append_path(
                relative,
                source="route",
                score=850_000.0,
                expected_hash=expected_hash,
                stale_bucket="graph",
                relation={
                    "relation": "matched-route-declaration",
                    "related_to": f"{method} {route}".strip(),
                    "provenance": "repository-route-index",
                    "confidence": "source-pattern",
                },
            ):
                route_count += 1
        return route_count

    def _append_graph_symbol_candidates(
        self,
        context: _TaskContextAccumulator,
        graph_nodes: list[dict[str, Any]],
        identifier_terms: set[str],
    ) -> list[str]:
        from .work_graph import safe_relative_path

        symbol_seeds: list[str] = []
        for node in graph_nodes:
            if node.get("kind") != "symbol" or not node.get("path"):
                continue
            if not _symbol_matches_task(node, identifier_terms):
                continue
            relative = safe_relative_path(str(node.get("path", "")))
            expected_hash = str(node.get("content_sha256", ""))
            try:
                current = self._read_bounded(self.resolve(relative, must_exist=True))
            except (OSError, ValueError):
                current = None
            current_hash = sha256_hex(current) if current is not None else ""
            if not expected_hash or current_hash != expected_hash:
                context.stale_graph_paths.append(relative)
                continue
            if context.append_path(relative, source="symbol", score=900_000.0):
                symbol_seeds.append(relative)
        return symbol_seeds

    @staticmethod
    def _append_fts_candidates(
        context: _TaskContextAccumulator,
        candidates: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    ) -> int:
        from .work_graph import safe_relative_path

        count = 0
        for candidate in list(candidates or [])[:100]:
            if not isinstance(candidate, dict):
                continue
            relative = safe_relative_path(str(candidate.get("path", "")))
            expected_hash = str(candidate.get("content_sha256", ""))
            if not relative or not expected_hash:
                continue
            if context.append_path(
                relative,
                source="fts",
                score=float(candidate.get("score", 0) or 0),
                expected_hash=expected_hash,
            ):
                count += 1
        return count

    def _append_lexical_candidates(
        self,
        context: _TaskContextAccumulator,
        query: str,
        limit: int,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        from .work_graph import safe_relative_path

        lexical_limit = max(0, min(int(limit), 100))
        lexical = (
            self.select_context(
                query,
                limit=lexical_limit,
                max_chars=min(context.budget, lexical_limit * context.per_file),
            )
            if lexical_limit
            else []
        )
        seeds: list[str] = []
        for candidate in lexical:
            relative = safe_relative_path(candidate.get("path", ""))
            if not relative:
                continue
            seeds.append(relative)
            context.append_path(
                relative, source="lexical", score=float(candidate.get("score", 0) or 0)
            )
        return lexical, seeds

    @staticmethod
    def _fresh_graph_seeds(
        context: _TaskContextAccumulator,
        seed_paths: list[str],
        file_hashes: dict[str, str],
    ) -> list[str]:
        hashes_by_context_path = {
            str(row["path"]): str(row["content_sha256"]) for row in context.rows
        }
        fresh: list[str] = []
        for relative in dict.fromkeys(seed_paths):
            expected_hash = file_hashes.get(relative, "")
            if (
                expected_hash
                and hashes_by_context_path.get(relative, "") == expected_hash
            ):
                fresh.append(relative)
            else:
                context.stale_graph_paths.append(relative)
        return fresh

    def _append_graph_neighbors(
        self,
        context: _TaskContextAccumulator,
        graph: dict[str, Any],
        file_hashes: dict[str, str],
        seeds: list[str],
        graph_limit: int,
    ) -> list[dict[str, Any]]:
        from .work_graph import related_code_paths, safe_relative_path

        neighbors = related_code_paths(
            graph, seeds, limit=max(0, min(int(graph_limit), 32))
        )
        for neighbor in neighbors:
            relative = safe_relative_path(neighbor.get("path", ""))
            if not relative:
                continue
            if relative in context.selected_paths:
                existing = next(
                    (row for row in context.rows if row["path"] == relative), None
                )
                if existing is not None:
                    context.append_graph_relation(existing, neighbor)
                continue
            expected_hash = file_hashes.get(relative, "")
            if not expected_hash:
                context.stale_graph_paths.append(relative)
                continue
            try:
                current = self._read_bounded(self.resolve(relative, must_exist=True))
            except (OSError, ValueError):
                current = None
            if current is None or sha256_hex(current) != expected_hash:
                context.stale_graph_paths.append(relative)
                continue
            context.append_path(relative, source="graph", relation=neighbor)
        return neighbors

    def select_task_context(
        self,
        query: str,
        graph: dict[str, Any],
        *,
        seed_paths: list[str] | tuple[str, ...] = (),
        limit: int = 16,
        max_chars: int = 48_000,
        max_file_chars: int = 6_000,
        graph_limit: int = 8,
        fts_candidates_input: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Retrieve current, bounded context from task files, lexical hits and graph edges.

        Explicit task files are included even when their names/content do not overlap
        the goal wording. Graph neighbors are included only when the current file hash
        still matches the graph revision. Rows are bounded before prompt serialization.
        """
        from .work_graph import safe_relative_path

        budget = max(2, min(int(max_chars), 100_000))
        per_file = max(256, min(int(max_file_chars), budget))
        query_terms = {word.lower() for word in TOKEN_RE.findall(query)}
        graph_nodes = [
            item for item in graph.get("nodes", []) if isinstance(item, dict)
        ]
        graph_file_hashes = self._graph_file_hashes(graph_nodes)
        context = _TaskContextAccumulator(self, query_terms, per_file, budget)

        clean_seeds: list[str] = []
        for raw_path in seed_paths:
            relative = safe_relative_path(raw_path)
            if relative and relative not in clean_seeds:
                clean_seeds.append(relative)
        for relative in clean_seeds:
            context.append_path(relative, source="task_file", score=1_000_000.0)

        query_identifier_terms = _identifier_terms(query_terms)

        route_candidates = self._append_graph_route_candidates(
            context,
            graph_nodes,
            graph_file_hashes,
            query.lower(),
            query_terms,
            query_identifier_terms,
        )
        symbol_seeds = self._append_graph_symbol_candidates(
            context, graph_nodes, query_identifier_terms
        )
        symbol_candidates = len(symbol_seeds)
        fts_candidates = self._append_fts_candidates(context, fts_candidates_input)
        lexical, lexical_seeds = self._append_lexical_candidates(context, query, limit)
        fresh_graph_seeds = self._fresh_graph_seeds(
            context,
            [*clean_seeds, *symbol_seeds, *lexical_seeds],
            graph_file_hashes,
        )
        neighbors = self._append_graph_neighbors(
            context,
            graph,
            graph_file_hashes,
            fresh_graph_seeds,
            graph_limit,
        )

        manifest = [
            {
                "path": row["path"],
                "source": row["retrieval_source"],
                "content_sha256": row["content_sha256"],
                "line_start": row["line_start"],
                "line_end": row["line_end"],
                "graph_relation": row.get("graph_relation", ""),
                "graph_confidence": row.get("graph_confidence", ""),
            }
            for row in context.rows
        ]
        return context.rows, {
            "context_chars": context.serialized_chars,
            "context_budget_chars": budget,
            "context_file_count": len(context.rows),
            "lexical_candidates": len(lexical),
            "fts_candidates": fts_candidates,
            "route_candidates": route_candidates,
            "symbol_candidates": symbol_candidates,
            "graph_candidates": len(neighbors),
            "stale_graph_paths": sorted(set(context.stale_graph_paths))[:32],
            "stale_fts_paths": sorted(set(context.stale_fts_paths))[:32],
            "truncated_to_budget": context.truncated,
            "manifest": manifest,
        }

    @staticmethod
    def _excerpt_line_range(excerpt: str) -> dict[str, int]:
        numbered = [int(match) for match in re.findall(r"(?m)^(\d+):", excerpt)]
        if numbered:
            return {"line_start": min(numbered), "line_end": max(numbered)}
        line_count = max(1, len(excerpt.splitlines()))
        return {"line_start": 1, "line_end": line_count}

    def search(self, query: str, *, limit: int = 100) -> list[dict[str, Any]]:
        pattern = re.compile(re.escape(query), re.IGNORECASE)
        results: list[dict[str, Any]] = []
        for path in self.files():
            if path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            text = self._read_text(path)
            if text is None:
                continue
            for line_no, line in enumerate(text.splitlines(), start=1):
                if pattern.search(line):
                    results.append(
                        {
                            "path": path.relative_to(self.root).as_posix(),
                            "line": line_no,
                            "text": line[:500],
                        }
                    )
                    if len(results) >= max(1, min(limit, 500)):
                        return results
        return results

    def _read_bounded(self, path: Path) -> bytes | None:
        """The bytes of a regular, non-link, non-secret file no larger than ``max_file_bytes``; else None.

        A workspace may hold anything a preview wrote: an enormous file or a link to a
        file elsewhere must not be read into memory or into the project index.
        """
        try:
            if (
                is_secret_path(path)
                or is_link(path)
                or not path.is_file()
                or path.stat().st_size > self.max_file_bytes
            ):
                return None
            with path.open("rb") as stream:
                raw = stream.read(self.max_file_bytes + 1)
            return raw if len(raw) <= self.max_file_bytes else None
        except OSError:
            return None

    def _read_text(self, path: Path) -> str | None:
        raw = self._read_bounded(path)
        if raw is None or b"\x00" in raw[:8192]:
            return None
        return raw.decode("utf-8-sig", errors="replace")

    def _symbols(self, path: Path, text: str) -> Iterable[tuple[str, str, int]]:
        if path.suffix.lower() == ".py":
            try:
                tree = ast.parse(text)
                for node in ast.walk(tree):
                    if isinstance(
                        node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
                    ):
                        yield (
                            node.name,
                            node.__class__.__name__.lower(),
                            int(node.lineno),
                        )
                # Module-level UPPER_CASE constants are part of a module's API
                # and are named in goals ("apply at exactly BULK_THRESHOLD").
                # Without them the goal-to-file join missed discounts.py
                # entirely (run current93). JS/TS `export const` is already
                # indexed by the declaration pattern.
                for node in tree.body:
                    targets = (
                        node.targets
                        if isinstance(node, ast.Assign)
                        else [node.target]
                        if isinstance(node, ast.AnnAssign)
                        else []
                    )
                    for target in targets:
                        if isinstance(target, ast.Name) and re.fullmatch(
                            r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+|[A-Z]{2,}[0-9]*", target.id
                        ):
                            yield target.id, "constant", int(node.lineno)
                return
            except SyntaxError:
                pass
        for match in SYMBOL_RE.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            prefix = text[match.start() : match.end()].strip().split()[0]
            yield match.group(1), prefix, line

    @staticmethod
    def _symbol_provenance(path: Path, text: str) -> str:
        if path.suffix.lower() != ".py":
            return "declaration-pattern"
        try:
            ast.parse(text)
            return "python-ast"
        except SyntaxError:
            return "declaration-pattern-invalid-python-syntax"

    def _routes(
        self, rel: str, text: str, *, content_sha256: str = ""
    ) -> list[dict[str, Any]]:
        patterns = [
            re.compile(
                r"(?:@\w+\.(get|post|put|patch|delete)|\b(app|router)\.(get|post|put|patch|delete))\s*\(\s*[\"']([^\"']+)",
                re.I,
            ),
            re.compile(
                r"\(\s*[\"'](GET|POST|PUT|PATCH|DELETE)[\"']\s*,\s*[\"']([^\"']+)", re.I
            ),
        ]
        output: list[dict[str, Any]] = []
        for pattern in patterns:
            for match in pattern.finditer(text):
                groups = [group for group in match.groups() if group]
                method = next(
                    (
                        item.upper()
                        for item in groups
                        if item.lower() in {"get", "post", "put", "patch", "delete"}
                    ),
                    "ANY",
                )
                route = groups[-1]
                output.append(
                    {
                        "method": method,
                        "path": route,
                        "file": rel,
                        "line": text.count("\n", 0, match.start()) + 1,
                        "content_sha256": content_sha256,
                        "provenance": "route-pattern-scan",
                    }
                )
        return output

    def _calls(self, path: Path, rel: str, text: str) -> list[dict[str, Any]]:
        if path.suffix.lower() != ".py":
            return []
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return []
        output: list[dict[str, Any]] = []
        for owner in ast.walk(tree):
            if not isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            calls: set[str] = set()
            for node in ast.walk(owner):
                if not isinstance(node, ast.Call):
                    continue
                if isinstance(node.func, ast.Name):
                    calls.add(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    calls.add(node.func.attr)
            if calls:
                output.append(
                    {
                        "file": rel,
                        "symbol": owner.name,
                        "line": int(owner.lineno),
                        "calls": sorted(calls)[:200],
                    }
                )
        return output

    @staticmethod
    def _database_models(rel: str, text: str) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        for match in re.finditer(r"(?m)^\s*model\s+([A-Za-z_]\w*)\s*\{", text):
            output.append(
                {
                    "name": match.group(1),
                    "kind": "prisma",
                    "file": rel,
                    "line": text.count("\n", 0, match.start()) + 1,
                }
            )
        for match in re.finditer(
            r"(?m)^\s*class\s+([A-Za-z_]\w*)\s*\([^\n]*(?:Model|Base)[^\n]*\)\s*:", text
        ):
            output.append(
                {
                    "name": match.group(1),
                    "kind": "orm",
                    "file": rel,
                    "line": text.count("\n", 0, match.start()) + 1,
                }
            )
        return output

    def _dependencies(self, package: dict[str, Any]) -> dict[str, list[str]]:
        dependencies: dict[str, list[str]] = {}
        if package:
            dependencies["npm"] = sorted(
                {*package.get("dependencies", {}), *package.get("devDependencies", {})}
            )[:5_000]
        requirements = self.root / "requirements.txt"
        required_text = self._read_text(requirements)
        if required_text is not None:
            values = []
            for line in required_text.splitlines():
                value = re.split(r"[<>=!~;\[]", line.strip(), maxsplit=1)[0]
                if value and not value.startswith("#"):
                    values.append(value)
            dependencies["python"] = sorted(set(values))[:5_000]
        pyproject = self.root / "pyproject.toml"
        project_text = self._read_text(pyproject)
        if project_text is not None:
            try:
                parsed = tomllib.loads(project_text)
                values = parsed.get("project", {}).get("dependencies", [])
                dependencies.setdefault("python", []).extend(
                    re.split(r"[<>=!~;\[]", str(value), maxsplit=1)[0]
                    for value in values
                )
                dependencies["python"] = sorted(
                    set(filter(None, dependencies["python"]))
                )[:5_000]
            except tomllib.TOMLDecodeError:
                pass
        return dependencies

    def _configuration_files(self, files: list[Path]) -> list[str]:
        markers = {".json", ".toml", ".yaml", ".yml", ".ini", ".cfg"}
        return sorted(
            path.relative_to(self.root).as_posix()
            for path in files
            if path.suffix.lower() in markers
            or path.name.lower() in {"dockerfile", "makefile", ".env.example"}
        )[:1_000]

    def _test_files(self, files: list[Path]) -> list[str]:
        output = []
        for path in files:
            rel = path.relative_to(self.root).as_posix()
            name = path.name.lower()
            if (
                any(
                    part.lower() in {"test", "tests", "__tests__"}
                    for part in path.parts
                )
                or name.startswith("test_")
                or any(token in name for token in (".test.", ".spec."))
            ):
                output.append(rel)
        return sorted(output)[:5_000]

    def _git_state(self) -> dict[str, Any]:
        if not owner_git.has_repository(self.root):
            return {
                "repository": False,
                "branch": "",
                "commit": "",
                "dirty": False,
                "changes": [],
            }
        # A managed workspace may have hosted a preview: nothing in it may configure Git.
        protected = (
            owner_git.environment(self.root)
            if owner_git.managed_git_dir(self.root)
            else {}
        )

        def run(*arguments: str, timeout: float = 3.0) -> str:
            try:
                result = subprocess.run(
                    ["git", *arguments],
                    cwd=str(self.root),
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=timeout,
                    check=False,
                    shell=False,
                    stdin=subprocess.DEVNULL,
                    env={
                        **os.environ,
                        # A project scan must never wait for credentials, a
                        # pager, or optional index maintenance in a desktop
                        # request thread.
                        "GIT_TERMINAL_PROMPT": "0",
                        "GIT_PAGER": "cat",
                        "GIT_OPTIONAL_LOCKS": "0",
                        **protected,
                    },
                    creationflags=NO_WINDOW,
                )
            except (OSError, subprocess.SubprocessError):
                return ""
            return result.stdout.strip() if result.returncode == 0 else ""

        status_lines = run("status", "--short", "--branch").splitlines()
        branch_line = next(
            (line[3:] for line in status_lines if line.startswith("## ")), ""
        )
        if branch_line.startswith("No commits yet on "):
            branch = branch_line.removeprefix("No commits yet on ").strip()
            commit = ""
        else:
            branch = branch_line.split("...", 1)[0].strip()
            commit = (
                run("rev-parse", "--verify", "HEAD", timeout=2.0)
                if status_lines
                else ""
            )
        changes = [line for line in status_lines if not line.startswith("## ")]
        return {
            "repository": True,
            "branch": branch,
            "commit": commit,
            "dirty": bool(changes),
            "changes": changes[:500],
        }

    @staticmethod
    def _dependency_framework(deps: dict[str, Any]) -> str:
        for dependency, label in (
            ("next", "nextjs"),
            ("@angular/core", "angular"),
            ("vue", "vue"),
            ("svelte", "svelte"),
            ("react", "react"),
        ):
            if dependency in deps:
                return label
        return ""

    @staticmethod
    def _manifest_framework(names: set[str]) -> str:
        manifest_stacks = (
            (("foundry.toml", "hardhat.config.js", "hardhat.config.ts"), "solidity"),
            (("config/application.rb",), "rails"),
            (("artisan",), "laravel"),
            (("mix.exs",), "phoenix"),
            (("pubspec.yaml",), "flutter"),
            (("project.godot",), "godot"),
            (("cmakelists.txt",), "cmake"),
            (("build.zig",), "zig"),
            (("cargo.toml",), "rust"),
            (("go.mod",), "go"),
        )
        framework = next(
            (
                label
                for markers, label in manifest_stacks
                if any(marker in names for marker in markers)
            ),
            "",
        )
        if not framework and any(name.endswith((".csproj", ".sln")) for name in names):
            return "dotnet"
        if not framework and any(name.endswith(".uproject") for name in names):
            return "unreal"
        if not framework and "projectsettings/projectversion.txt" in names:
            return "unity"
        if not framework and any(
            name.endswith(".xcodeproj/project.pbxproj") for name in names
        ):
            return "ios"
        if not framework and any(
            name in names for name in ("settings.gradle", "settings.gradle.kts")
        ):
            return (
                "android"
                if any("androidmanifest.xml" in name for name in names)
                else "spring"
            )
        return framework

    @staticmethod
    def _database_from_project(names: set[str], deps: dict[str, Any]) -> str:
        corpus = " ".join(names) + " " + json.dumps(deps)
        return next(
            (
                label
                for needle, label in (
                    ("prisma", "postgresql/prisma"),
                    ("psycopg", "postgresql"),
                    ("postgres", "postgresql"),
                    ("mysql", "mysql"),
                    ("mongodb", "mongodb"),
                    ("sqlite", "sqlite"),
                )
                if needle in corpus
            ),
            "",
        )

    def _detect_stack(
        self, files: list[Path], package: dict[str, Any]
    ) -> tuple[str, str]:
        names = {path.relative_to(self.root).as_posix().lower() for path in files}
        deps = (
            {**package.get("dependencies", {}), **package.get("devDependencies", {})}
            if package
            else {}
        )
        framework = self._dependency_framework(deps)
        if not framework and "manage.py" in names:
            framework = "django"
        if not framework:
            framework = self._manifest_framework(names)
        if not framework and any(name.endswith("app.py") for name in names):
            framework = "python"
        database = self._database_from_project(names, deps)
        return framework, database

    @staticmethod
    def _add_package_commands(
        package: dict[str, Any], commands: dict[str, str]
    ) -> None:
        scripts = package.get("scripts", {}) if package else {}
        for name in ("install", "dev", "test", "build", "lint", "typecheck"):
            if name == "install" and package:
                commands[name] = "npm install"
            elif name in scripts:
                commands[name] = f"npm run {name}"
        for candidate in ("test:e2e", "e2e", "test:browser"):
            if candidate in scripts:
                commands["browser"] = f"npm run {candidate}"
                break

    def _add_python_commands(
        self,
        package: dict[str, Any],
        files: list[Path],
        names: set[str],
        commands: dict[str, str],
    ) -> None:
        python_dependencies = set(self._dependencies(package).get("python", []))
        pyproject_text = (self._read_text(self.root / "pyproject.toml") or "").lower()
        if (
            "pytest" in python_dependencies
            or "pytest.ini" in names
            or "conftest.py" in names
            or "[tool.pytest" in pyproject_text
        ):
            commands.setdefault("test", "python -m pytest")
        elif any(
            path.name.lower().startswith("test_") and path.suffix.lower() == ".py"
            for path in files
        ):
            commands.setdefault("test", "python -m unittest discover -v")
        if "build" in python_dependencies or "[build-system]" in pyproject_text:
            commands.setdefault("build", "python -m build")
        if (
            "ruff" in python_dependencies
            or "[tool.ruff" in pyproject_text
            or "ruff.toml" in names
            or ".ruff.toml" in names
        ):
            commands.setdefault("lint", "python -m ruff check .")
        if (
            "mypy" in python_dependencies
            or "[tool.mypy" in pyproject_text
            or "mypy.ini" in names
        ):
            commands.setdefault("typecheck", "python -m mypy .")

    def _add_ecosystem_commands(
        self,
        files: list[Path],
        names: set[str],
        commands: dict[str, str],
    ) -> None:
        if "cargo.toml" in names:
            commands.update(
                {"test": "cargo test", "build": "cargo build", "lint": "cargo clippy"}
            )
        if "go.mod" in names:
            commands.update({"test": "go test ./...", "build": "go build ./..."})
        if "build.zig" in names:
            commands.update({"test": "zig build test", "build": "zig build"})
        if "foundry.toml" in names:
            commands.update({"test": "forge test", "build": "forge build"})
        if "mix.exs" in names:
            commands.update(
                {"test": "mix test", "build": "mix compile --warnings-as-errors"}
            )
        if "artisan" in names:
            commands.setdefault("test", "php artisan test")
        if "gemfile" in names and "config/application.rb" in {
            path.relative_to(self.root).as_posix().lower() for path in files
        }:
            commands.setdefault("test", "bundle exec rails test")
        if "pubspec.yaml" in names:
            commands.update({"test": "flutter test", "build": "flutter build bundle"})
        if "project.godot" in names:
            commands.setdefault("runtime", "godot --headless --path . --quit")

    def _commands(self, package: dict[str, Any], files: list[Path]) -> dict[str, str]:
        commands: dict[str, str] = {}
        names = {path.name.lower() for path in files}
        self._add_package_commands(package, commands)
        self._add_python_commands(package, files, names, commands)
        self._add_ecosystem_commands(files, names, commands)
        return commands

    def _validation_checks(self, files: list[Path]) -> list[dict[str, str]]:
        """Keep separate check commands for each discovered component and toolchain."""
        markers = {
            "package.json",
            "pyproject.toml",
            "pytest.ini",
            "requirements.txt",
            "cargo.toml",
            "go.mod",
            "build.zig",
            "foundry.toml",
            "mix.exs",
            "artisan",
            "gemfile",
            "pubspec.yaml",
            "project.godot",
        }
        roots = {
            self.root,
            *(path.parent for path in files if path.name.lower() in markers),
        }
        components: dict[Path, list[Path]] = {root: [] for root in roots}
        for path in files:
            for parent in path.parents:
                if parent in components:
                    components[parent].append(path)
                    break
        checks = []
        for root, paths in sorted(components.items()):
            component = self if root == self.root else RepositoryIntelligence(root)
            package = component._json_file("package.json")
            javascript: dict[str, str] = {}
            python: dict[str, str] = {}
            component._add_package_commands(package, javascript)
            component._add_python_commands(
                package, paths, {path.name.lower() for path in paths}, python
            )
            groups = [javascript, python]
            for path in paths:
                if path.parent == root and path.name.lower() in markers - {
                    "package.json",
                    "pyproject.toml",
                    "pytest.ini",
                    "requirements.txt",
                }:
                    ecosystem: dict[str, str] = {}
                    component._add_ecosystem_commands(
                        paths, {path.name.lower()}, ecosystem
                    )
                    groups.append(ecosystem)
            cwd = root.relative_to(self.root).as_posix()
            checks.extend(
                {"kind": kind, "command": command, "cwd": "" if cwd == "." else cwd}
                for group in groups
                for kind, command in group.items()
                if kind in {"lint", "typecheck", "test", "build", "browser", "runtime"}
            )
        return checks

    def _entrypoints(self, files: list[Path]) -> list[str]:
        preferred = {
            "main.py",
            "app.py",
            "manage.py",
            "server.py",
            "index.js",
            "index.ts",
            "src/index.ts",
            "src/main.ts",
            "src/main.tsx",
            "src/app/page.tsx",
            "src/app.tsx",
            "cmd/main.go",
            "lib/main.dart",
            "src/main.rs",
            "src/main.zig",
            "package.swift",
            "project.godot",
        }
        rels = [path.relative_to(self.root).as_posix() for path in files]
        return [
            rel
            for rel in rels
            if rel.lower() in preferred or Path(rel).name.lower() in preferred
        ][:50]

    def _json_file(self, relative: str) -> dict[str, Any]:
        text = self._read_text(self.root / relative)
        if text is None:
            return {}
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            return {}
        return value if isinstance(value, dict) else {}

    @staticmethod
    def _relevant_excerpt(text: str, terms: set[str], limit: int) -> str:
        lines = text.splitlines()
        hits = [
            index
            for index, line in enumerate(lines)
            if any(term in line.lower() for term in terms)
        ]
        if not hits:
            return text[:limit]
        indexes: set[int] = set()
        for hit in hits[:40]:
            indexes.update(range(max(0, hit - 4), min(len(lines), hit + 7)))
        excerpt = "\n".join(f"{index + 1}: {lines[index]}" for index in sorted(indexes))
        return excerpt[:limit]
