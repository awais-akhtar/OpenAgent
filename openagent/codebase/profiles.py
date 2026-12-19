"""Project intent and delivery contracts for CodeQ runs."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from .repository import walk_tree


STACK_HINTS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (("next.js", "nextjs", "next js"), "nextjs", "typescript"),
    (("react native",), "react-native", "typescript"),
    (("react",), "react", "javascript"),
    (("vue", "vue.js", "vuejs"), "vue", "javascript"),
    (("svelte", "sveltekit"), "svelte", "typescript"),
    (("angular",), "angular", "typescript"),
    (("django",), "django", "python"),
    (("fastapi", "fast api"), "fastapi", "python"),
    (("flask",), "flask", "python"),
    (("python",), "python", "python"),
    (("express", "node.js", "nodejs", "node js"), "node", "javascript"),
    (("spring boot", "spring", "java"), "spring", "java"),
    ((".net", "dotnet", "asp.net", "c#"), "dotnet", "csharp"),
    (("flutter", "dart"), "flutter", "dart"),
    (("electron",), "electron", "javascript"),
    (("tauri",), "tauri", "rust"),
    (("rust", "cargo"), "rust", "rust"),
    (("golang", "go service", " go "), "go", "go"),
    (("kotlin", "android"), "android", "kotlin"),
    (("swiftui", "swift", "ios"), "ios", "swift"),
    (("unity",), "unity", "csharp"),
    (("unreal",), "unreal", "cpp"),
    (
        ("solidity", "foundry", "hardhat", "smart contract", "web3"),
        "solidity",
        "solidity",
    ),
    (("ruby on rails", "rails", "ruby"), "rails", "ruby"),
    (("laravel", "php"), "laravel", "php"),
    (("phoenix", "elixir"), "phoenix", "elixir"),
    (("godot",), "godot", "gdscript"),
    (("cmake", "c++", "cpp"), "cmake", "cpp"),
    (("zig",), "zig", "zig"),
)

FUZZY_STACK_WORDS: dict[str, tuple[str, str]] = {
    "django": ("django", "python"),
    "fastapi": ("fastapi", "python"),
    "flask": ("flask", "python"),
    "react": ("react", "javascript"),
    "angular": ("angular", "typescript"),
    "svelte": ("svelte", "typescript"),
    "flutter": ("flutter", "dart"),
    "electron": ("electron", "javascript"),
}


def _contains_term(text: str, term: str) -> bool:
    """Match a stack or product term without matching inside another word."""
    return bool(re.search(rf"(?<!\w){re.escape(term.strip())}(?!\w)", text))


def _fuzzy_stack(text: str) -> tuple[str, str] | None:
    """Recognize a clearly misspelled framework name without guessing prose."""

    for match in re.finditer(r"[a-z][a-z0-9.+#-]{3,}", text):
        token = match.group(0)
        for canonical, stack in FUZZY_STACK_WORDS.items():
            if (
                abs(len(token) - len(canonical)) > 2
                or _transposition_distance(token, canonical) > 2
            ):
                continue

            # Fuzzy matching against every word in a long request turns common
            # product words into frameworks ("blank" was classified as Flask).
            # Require the candidate to appear in a software-stack phrase. Exact
            # framework names are handled separately by STACK_HINTS above.
            prefix_start = (
                max(
                    text.rfind(".", 0, match.start()),
                    text.rfind("!", 0, match.start()),
                    text.rfind("?", 0, match.start()),
                    text.rfind(";", 0, match.start()),
                )
                + 1
            )
            suffix_end = min(
                (
                    position
                    for marker in ".!?;"
                    if (position := text.find(marker, match.end())) >= 0
                ),
                default=len(text),
            )
            prefix = text[prefix_start : match.start()]
            suffix = text[match.end() : suffix_end]
            has_stack_intent = bool(
                re.search(
                    r"\b(?:build|create|make|use|using|with|framework|stack)\b", prefix
                )
            )
            names_stack_subject = bool(
                re.search(
                    r"\b(?:application|app|backend|frontend|service|framework|stack|project|website|api|ui|server|library)\b",
                    suffix,
                )
            )
            is_subject_at_sentence_start = not prefix.strip() and names_stack_subject
            if (
                has_stack_intent and names_stack_subject
            ) or is_subject_at_sentence_start:
                return stack
    return None


def _transposition_distance(left: str, right: str) -> int:
    """Return an optimal-string-alignment distance for short framework names."""

    rows = len(left) + 1
    columns = len(right) + 1
    matrix = [[0] * columns for _ in range(rows)]
    for row in range(rows):
        matrix[row][0] = row
    for column in range(columns):
        matrix[0][column] = column
    for row in range(1, rows):
        for column in range(1, columns):
            cost = 0 if left[row - 1] == right[column - 1] else 1
            matrix[row][column] = min(
                matrix[row - 1][column] + 1,
                matrix[row][column - 1] + 1,
                matrix[row - 1][column - 1] + cost,
            )
            if (
                row > 1
                and column > 1
                and left[row - 1] == right[column - 2]
                and left[row - 2] == right[column - 1]
            ):
                matrix[row][column] = min(
                    matrix[row][column], matrix[row - 2][column - 2] + 1
                )
    return matrix[-1][-1]


def classify_request(goal: str, project_map: dict[str, Any]) -> dict[str, Any]:
    """Describe the requested product without coupling the controller to one UI stack."""

    text = f" {str(goal).lower()} "
    existing_framework = str(project_map.get("framework", "")).strip().lower()
    existing_languages = [
        str(item).lower() for item in project_map.get("languages", [])
    ]
    framework = existing_framework
    language = existing_languages[0] if existing_languages else ""
    explicit_stack = False
    for needles, candidate_framework, candidate_language in STACK_HINTS:
        if any(_contains_term(text, needle) for needle in needles):
            framework = candidate_framework
            language = candidate_language
            explicit_stack = True
            break
    if not explicit_stack:
        fuzzy = _fuzzy_stack(text)
        if fuzzy:
            framework, language = fuzzy
            explicit_stack = True

    kind = "application"
    categories = (
        (
            ("mobile app", "android", "ios", "react native", "flutter"),
            "mobile application",
        ),
        (
            ("desktop app", "desktop application", "electron", "tauri"),
            "desktop application",
        ),
        (("api", "backend", "microservice", "web service", "service"), "service"),
        (("cli", "command line", "terminal tool"), "command-line application"),
        (("library", "package", "sdk"), "library"),
        (("game", "simulation"), "interactive application"),
        (
            ("dashboard", "website", "web app", "frontend", "page", "portal"),
            "web application",
        ),
        (("data pipeline", "etl", "machine learning", "ml model"), "data application"),
    )
    for needles, candidate in categories:
        if any(_contains_term(text, needle) for needle in needles):
            kind = candidate
            break
    if framework == "django" and any(
        term in text for term in ("frontend", "page", "website", "web app", "bootstrap")
    ):
        kind = "web application"

    greenfield = int(project_map.get("file_count", 0) or 0) == 0
    backend_terms = (
        "database",
        "postgres",
        "mysql",
        "mongodb",
        "backend",
        "api",
        "oauth",
        "google login",
        "stripe",
        "webhook",
        "authentication system",
    )
    architecture = (
        "full-stack"
        if kind == "web application" and any(term in text for term in backend_terms)
        else "single-runtime"
    )
    if greenfield and not framework:
        framework, language = "model-selected", "model-selected"

    return {
        "mode": "greenfield" if greenfield else "existing",
        "kind": kind,
        "framework": framework or "repository-native",
        "language": language or "repository-native",
        "explicit_stack": explicit_stack,
        "architecture": architecture,
        "requires_ui": kind
        in {
            "web application",
            "mobile application",
            "desktop application",
            "interactive application",
        },
        "requires_runtime": kind != "library",
        "requires_tests": True,
    }


def artifact_contract(profile: dict[str, Any]) -> dict[str, Any]:
    """Return minimum structural evidence expected from a new project."""

    framework = str(profile.get("framework", ""))
    contracts: dict[str, dict[str, Any]] = {
        "react": {
            "all": ["package.json", "index.html"],
            "any": ["src/App.jsx", "src/App.tsx"],
            "minimum_files": 4,
        },
        "nextjs": {
            "all": ["package.json"],
            "any": [
                "app/page.tsx",
                "app/page.jsx",
                "pages/index.tsx",
                "pages/index.jsx",
            ],
            "minimum_files": 4,
        },
        "vue": {"all": ["package.json"], "any": ["src/App.vue"], "minimum_files": 4},
        "svelte": {
            "all": ["package.json"],
            "any": ["src/routes/+page.svelte", "src/App.svelte"],
            "minimum_files": 4,
        },
        "angular": {
            "all": ["package.json", "angular.json"],
            "any": ["src/app/app.component.ts"],
            "minimum_files": 5,
        },
        "python": {"any_suffix": [".py"], "minimum_files": 2},
        "fastapi": {
            "any": ["main.py", "app/main.py", "src/main.py"],
            "minimum_files": 3,
        },
        "flask": {
            "any": ["app.py", "app/__init__.py", "src/app.py"],
            "minimum_files": 3,
        },
        "django": {"all": ["manage.py"], "any_suffix": [".py"], "minimum_files": 4},
        "node": {
            "all": ["package.json"],
            "any_suffix": [".js", ".ts"],
            "minimum_files": 3,
        },
        "go": {
            "all": ["go.mod"],
            "any": ["main.go", "cmd/main.go"],
            "minimum_files": 2,
        },
        "rust": {
            "all": ["Cargo.toml"],
            "any": ["src/main.rs", "src/lib.rs"],
            "minimum_files": 2,
        },
        "tauri": {"all": ["package.json", "src-tauri/Cargo.toml"], "minimum_files": 5},
        "dotnet": {"any_suffix": [".csproj"], "minimum_files": 3},
        "spring": {
            "any": ["pom.xml", "build.gradle", "build.gradle.kts"],
            "any_suffix": [".java", ".kt"],
            "minimum_files": 4,
        },
        "flutter": {
            "all": ["pubspec.yaml"],
            "any": ["lib/main.dart"],
            "minimum_files": 3,
        },
        "react-native": {
            "all": ["package.json"],
            "any": ["App.tsx", "App.jsx", "app/index.tsx"],
            "minimum_files": 4,
        },
        "android": {
            "any": ["settings.gradle", "settings.gradle.kts"],
            "any_suffix": [".kt", ".java"],
            "minimum_files": 5,
        },
        "ios": {"any": ["Package.swift"], "any_suffix": [".swift"], "minimum_files": 3},
        "electron": {
            "all": ["package.json"],
            "any": ["main.js", "src/main.js", "src/main.ts"],
            "minimum_files": 4,
        },
        "browser": {"all": ["index.html"], "any_suffix": [".js"], "minimum_files": 3},
        "solidity": {
            "any": ["foundry.toml", "hardhat.config.js", "hardhat.config.ts"],
            "any_suffix": [".sol"],
            "minimum_files": 3,
        },
        "rails": {
            "all": ["Gemfile"],
            "any": ["config/application.rb"],
            "minimum_files": 4,
        },
        "laravel": {"all": ["composer.json", "artisan"], "minimum_files": 4},
        "phoenix": {"all": ["mix.exs"], "minimum_files": 3},
        "godot": {"all": ["project.godot"], "any_suffix": [".gd"], "minimum_files": 3},
        "cmake": {
            "all": ["CMakeLists.txt"],
            "any_suffix": [".c", ".cc", ".cpp", ".cxx"],
            "minimum_files": 3,
        },
        "zig": {"all": ["build.zig"], "any_suffix": [".zig"], "minimum_files": 2},
        "unity": {
            "all": ["ProjectSettings/ProjectVersion.txt"],
            "any_suffix": [".cs"],
            "minimum_files": 4,
        },
        "unreal": {"any_suffix": [".uproject", ".cpp"], "minimum_files": 4},
    }
    return contracts.get(framework, {"minimum_files": 2})


def check_artifact_contract(root: Path, profile: dict[str, Any]) -> list[str]:
    contract = artifact_contract(profile)
    files = [
        path.relative_to(root).as_posix()
        for path, entry in walk_tree(
            root, {".git", "node_modules", ".venv", "dist", "build"}
        )
        if entry.is_file(follow_symlinks=False)
    ]
    lowered = {path.lower() for path in files}
    missing: list[str] = []
    for path in contract.get("all", []):
        if path.lower() not in lowered:
            missing.append(path)
    candidates = [str(path).lower() for path in contract.get("any", [])]
    if candidates and not any(path in lowered for path in candidates):
        missing.append("one of: " + ", ".join(contract["any"]))
    suffixes = tuple(str(item).lower() for item in contract.get("any_suffix", []))
    if suffixes and not any(path.endswith(suffixes) for path in lowered):
        missing.append("source file with suffix: " + ", ".join(suffixes))
    minimum = int(contract.get("minimum_files", 1))
    if len(files) < minimum:
        missing.append(f"at least {minimum} project files (found {len(files)})")
    if profile.get("architecture") == "full-stack":
        backend_suffixes = (
            ".py",
            ".js",
            ".mjs",
            ".cjs",
            ".ts",
            ".go",
            ".rs",
            ".java",
            ".cs",
        )
        has_backend = any(
            path.lower().endswith(backend_suffixes)
            and any(
                part in {"api", "backend", "server", "services"}
                for part in Path(path).parts[:-1]
            )
            for path in files
        )
        integrated_backend = (
            str(profile.get("framework", "")) == "django" and "manage.py" in lowered
        )
        if not has_backend and not integrated_backend:
            missing.append(
                "a server implementation under api/, backend/, server/, or services/"
            )
    return missing


def task_needs_file_change(title: str, agent: str) -> bool:
    text = str(title).lower()
    role = str(agent).lower()
    if role not in {
        "programmer",
        "frontend",
        "backend",
        "database",
        "debugger",
        "tester",
    }:
        return False
    write_verbs = (
        r"create|implement|build|add|update|modify|modifies|modifying|modified|"
        r"change|changes|changing|changed|edit|edits|editing|edited|"
        r"rewrite|rewrites|rewriting|rewritten|fix|repair|refactor|integrate|scaffold|style|configure|"
        # Planners also open edit tasks with these. Missing "make" got a
        # correct Granite plan discarded (run current108: "Make require_positive
        # reject zero", ...), and missing "use" counted real edits as stalls
        # (run current91). "ensure" stays out: "Ensure all tests pass" is a check.
        r"make|makes|making|use|uses|using|correct|adjust|replace|remove|rename|convert|enforce|apply|handle|support"
    )
    # Titles such as "Review existing pages for updates" describe inspection,
    # not a write. Do not let the noun "updates" turn a review task into a
    # file-change contract. A compound task remains a write task when it
    # explicitly asks for an edit after the review ("review and update").
    if re.match(
        r"^\s*(review|inspect|analy[sz]e|audit|assess|understand|investigate)\b", text
    ):
        return bool(re.search(rf"\b(?:then|and)\s+(?:{write_verbs})\b", text))
    if role == "tester":
        # A tester may add a test file, but validation tasks such as
        # "ensure dependencies are configured" must remain evidence tasks.
        return bool(
            re.search(
                r"\b(add|create|write|update)\b.*\b(test|tests|test suite|test coverage)\b",
                text,
            )
        )
    return bool(re.search(rf"\b(?:{write_verbs})\b", text))
