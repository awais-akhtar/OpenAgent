"""Test-driven function repair: the pure logic.

Small local models fail CodeQ's general agent loop on mechanics, not on
reasoning. Across 35 runs with 7B models, the leading failures were unchanged
patches, search text not found, edits outside the task's files, syntax errors
and malformed action JSON. Only 21% of their prompts contained any test file,
because the input budget dropped tests first, so the model rarely saw what
"correct" meant.

A controlled experiment on the five real bugs of the twelve-module Python
fixture graded each answer with the project's own test:

    prompt                                   qwen2.5-coder:7b   granite4:7b-a1b-h
    task title + whole file                  16/20              11/20
    failing test + failure + one function    20/20              18/20

So CodeQ does the mechanical work itself, and the model writes one function:
the runner's failures are parsed into tests, the code graph localizes the
functions a failing test calls, the prompt carries the failing test, the
observed failure and that one function, and the reply is spliced back by its
Tree-sitter line span. The service accepts an edit only when the suite
improves without new failures.

Nothing here touches the filesystem, a model or a process.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
import textwrap
from typing import Any, Iterable
from xml.etree import ElementTree

MAX_MESSAGE_CHARS = 1_200
MAX_REPORT_CHARS = 5_000_000
MAX_TEST_LINES = 40
MAX_CANDIDATES = 8  # rank_suspects decides the order across failing tests
_CALL = re.compile(r"(?<![\w$])([A-Za-z_$][\w$]*)\s*\(")
_NOT_CALLS = {
    "if",
    "for",
    "while",
    "switch",
    "return",
    "catch",
    "function",
    "def",
    "class",
    "new",
    "typeof",
    "print",
    "len",
    "str",
    "int",
    "float",
    "list",
    "dict",
    "set",
    "tuple",
    "range",
    "super",
    "isinstance",
    "test",
    "it",
    "describe",
    "expect",
    "assert",
    "assertEqual",
    "assertTrue",
    "assertFalse",
    "assertRaises",
    "assertIn",
    "assertIsNone",
    "assertAlmostEqual",
    "toBe",
    "toEqual",
    "toThrow",
    "toStrictEqual",
    # Assertion and harness helpers of other languages' test frameworks.
    "assertEquals",
    "assertNotEquals",
    "assertThrows",
    "assertNull",
    "assertNotNull",
    "assertThat",
    "assertSame",
    "strictEqual",
    "deepStrictEqual",
    "equal",
    "ok",
    "throws",
    "rejects",  # node:assert
    "Errorf",
    "Fatalf",
    "Error",
    "Fatal",
    "Run",
    "Helper",
    "Equal",
    "NoError",  # Go testing, testify
    "AreEqual",
    "IsTrue",
    "IsFalse",
    "Throws",
    "That",
    "Fact",
    "Theory",  # .NET
    "eq",
    "raise_error",
    "be",
    "fail",
    "println",
    "printf",
    "fmt",
    "require",  # RSpec, misc
}
_FENCE = re.compile(r"```[\w+-]*[ \t]*\n(.*?)```", re.S)
# Top-level (column 0) import lines only: an indented import is part of a body.
_IMPORT_LINE = re.compile(
    r"(?:import\s|from\s+[\w.]+\s+import\s|(?:const|let|var)\s+[\w{},\s]+=\s*require\("
    r"|use\s+[\w:\\{}, *]+;|using\s+[\w.=\s]+;|#include\s)"
)
# Lines that must stay above any import: a shebang, Go/Java/Kotlin `package`,
# C# file-scoped `namespace`, JavaScript directives.
_FILE_HEADER = re.compile(
    r"(?:#!|package\s|namespace\s[\w.]+;|[\"']use (?:strict|client|server)[\"'])"
)
# Modifiers a model drops when it returns a function; without them it stops being
# visible to the tests that call it (TypeScript `export`, Rust `pub`, Java/C# `public`).
_VISIBILITY = (
    "export default ",
    "export ",
    "pub(crate) ",
    "pub ",
    "public ",
    "internal ",
)
_ACCESS = re.compile(r"(?:export|pub|public|private|protected|internal)\b")


@dataclass(frozen=True)
class FailingTest:
    """One failing test as the runner reported it."""

    test_file: str
    name: str
    message: str


def _normalise(path: str) -> str:
    return path.replace("\\", "/").strip()


def _match_test_file(reported: str, test_files: Iterable[str]) -> str:
    """The project test file a runner's path or module name refers to, or ""."""
    reported = _normalise(reported)
    files = [_normalise(path) for path in test_files]
    for path in files:
        if (
            reported == path
            or reported.endswith("/" + path)
            or path.endswith("/" + reported)
        ):
            return path
    stem = reported.rsplit("/", 1)[-1].split(".")[0]
    matches = [path for path in files if path.rsplit("/", 1)[-1].split(".")[0] == stem]
    return matches[0] if len(matches) == 1 else ""


def _clip(lines: list[str]) -> str:
    # Stack frames carry absolute workspace paths and caret underlines carry
    # nothing; a small model's context is better spent on the assertion.
    noise = re.compile(
        r'\s*(?:at <anonymous>|at .+\(.+:\d+:\d+\)$|File ".+", line \d+|[~^\s]+$)'
    )
    kept = [line.rstrip() for line in lines if line.strip() and not noise.match(line)]
    text = "\n".join(kept).strip()
    return text[-MAX_MESSAGE_CHARS:]


def test_leaf(name: str) -> str:
    """The identifier or title a runner's test name refers to, for finding the test's code.

    Runners qualify names differently: ``validation > zero is not positive``
    (Bun), ``tax › rounds`` (Jest), ``tests::rounds`` (Cargo), ``TestRound/ties``
    (Go subtests), ``Shop.Tests.PricingTests.RoundsHalfUp`` (.NET),
    ``roundsHalfUp()`` (JUnit 5), ``test_x[case]`` (pytest).
    """
    text = re.sub(r"\[[^\]]*\]$", "", name.strip())
    # Parameters: "roundsHalfUp(int)" (JUnit 5), "Rounds(amount: 5)" (xUnit theories).
    # A title such as "rounds (half up)" keeps its parentheses.
    if re.fullmatch(r"[A-Za-z_$][\w$.]*\([^()]*\)", text):
        text = text[: text.index("(")]
    text = re.split(r"\s+(?:>|›)\s+", text)[-1]
    if "::" in text:
        text = text.rsplit("::", 1)[-1]
    if re.fullmatch(r"Test\w*/.+", text):
        text = text.split("/", 1)[0]
    elif re.fullmatch(r"[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)+", text):
        text = text.rsplit(".", 1)[-1]
    return text.strip()


def _definition_pattern(leaf: str) -> re.Pattern[str]:
    """A line that defines the test *leaf*: ``def leaf(``, ``func leaf(``, ``void leaf()``, ``test("leaf"``."""
    return re.compile(
        rf"(?<![\w$.]){re.escape(leaf)}(?![\w$])\s*[(<{{:]|[\"'`]{re.escape(leaf)}[\"'`]"
    )


def _locate(reported: str, name: str, files: list[str], sources: dict[str, str]) -> str:
    """The project file that holds the failing test: the runner's path, else the file defining its name."""
    if reported and (path := _match_test_file(reported, files)):
        return path
    pattern = _definition_pattern(test_leaf(name))
    ordered = sorted(sources, key=lambda path: (path not in files, path))
    return next((path for path in ordered if pattern.search(sources[path])), "")


def junit_failures(
    xml_text: str, test_files: Iterable[str], sources: dict[str, str] | None = None
) -> list[FailingTest]:
    """Failing tests in a JUnit XML report: the format most runners in most languages can write.

    Maven Surefire and Gradle write it by default; pytest, Jest, Vitest, node,
    Go (go-junit-report, gotestsum), Cargo (nextest), dotnet, PHPUnit and
    RSpec can. Reports declaring a DOCTYPE or entities are refused: the
    workspace is model-written, and entity expansion is the XML attack surface.
    """
    if len(xml_text) > MAX_REPORT_CHARS or re.search(
        r"<!(?:DOCTYPE|ENTITY)", xml_text, re.I
    ):
        return []
    try:
        root = ElementTree.fromstring(xml_text)
    except ElementTree.ParseError:
        return []
    files, found = list(test_files), []
    for case in root.iter("testcase"):
        problem = next(
            (child for child in case if child.tag in {"failure", "error"}), None
        )
        if problem is None:
            continue
        name = str(case.get("name", "")).strip()
        reported = str(case.get("file", "") or "")
        if not reported:
            # classname is a module or class path: "tests.test_pricing.PricingTests",
            # "com.shop.PricingTest". Try its parts from the most specific.
            parts = str(case.get("classname", "")).split(".")
            reported = next(
                (part for part in reversed(parts) if _match_test_file(part, files)), ""
            )
        test_file = _locate(reported, name, files, sources or {})
        message = "\n".join(
            filter(None, [str(problem.get("message", "") or ""), (problem.text or "")])
        )
        if test_file and name:
            found.append(FailingTest(test_file, name, _clip(message.splitlines())))
    return found


def _blocks(
    lines: list[str], start: re.Pattern[str], stop: re.Pattern[str]
) -> list[tuple[re.Match[str], list[str]]]:
    """Each line matching *start*, with the lines after it up to the next *start* or *stop*."""
    blocks: list[tuple[re.Match[str], list[str]]] = []
    for line in lines:
        header = start.match(line)
        if header:
            blocks.append((header, []))
        elif blocks and stop.match(line):
            blocks.append((None, []))  # type: ignore[arg-type]
        elif blocks and blocks[-1][0] is not None:
            blocks[-1][1].append(line)
    return [(header, body) for header, body in blocks if header is not None]


def failing_tests(
    output: str, test_files: Iterable[str], sources: dict[str, str] | None = None
) -> list[FailingTest]:
    """Failing tests in a test runner's console output.

    Formats: unittest, pytest, Bun, Jest/Vitest, node's test runner (spec and
    TAP), Go (text and ``-json``), Cargo, .NET (``dotnet test``) and Maven
    Surefire. A standard JUnit XML report is preferred when the run wrote one
    (``junit_failures``). When a runner does not name the test's file, the
    file defining the test's name is used (*sources*: path -> text). A failure
    no file can be found for is dropped: without the test's code the prompt
    would lack the specification.
    """
    files = list(test_files)
    sources = sources or {}
    lines = output.splitlines()
    found: list[FailingTest] = []

    def add(reported: str, name: str, message: list[str] | str) -> None:
        test_file = _locate(reported, name, files, sources)
        if test_file and name.strip():
            found.append(
                FailingTest(
                    test_file,
                    name.strip(),
                    _clip(message if isinstance(message, list) else [message]),
                )
            )

    # unittest: "FAIL: test_x (pkg.test_mod.Class.test_x)" followed by its traceback.
    for header, block in _blocks(
        lines,
        re.compile(r"(FAIL|ERROR): (\S+) \(([\w.]+)\)"),
        re.compile(r"={20,}|Ran \d+ tests?"),
    ):
        block = [text for text in block if not re.match(r"-{20,}\s*$", text)]
        frames = [
            m.group(1)
            for text in block
            for m in [re.search(r'File "([^"]+)"', text)]
            if m
        ]
        reported = next(
            (frame for frame in frames if _match_test_file(frame, files)), ""
        )
        if not reported:
            # "(pkg.test_mod.Class.test_x)" on 3.11+, "(pkg.test_mod.Class)" before; a module
            # that fails to import is "test_mod (unittest.loader._FailedTest.test_mod)", and
            # it must stay a failure: dropping it let an edit that broke an import look like a fix.
            parts = header.group(3).split(".")
            reported = next(
                (part for part in reversed(parts) if _match_test_file(part, files)), ""
            )
        add(
            reported,
            header.group(2),
            [text for text in block if not text.startswith("Traceback")],
        )

    # pytest short summary: "FAILED tests/test_x.py::Class::test_y - AssertionError: ..."
    # Parametrized ids may hold any characters: "test_round[1.5-2]".
    for line in lines:
        match = re.match(r"FAILED (\S+?)::(\S+?(?:\[[^\]]*\])?)(?: - (.*))?$", line)
        if match:
            add(
                match.group(1), match.group(2).rsplit("::", 1)[-1], match.group(3) or ""
            )

    # Bun: "path.test.ts:" sections (also *_test.ts, *_spec.ts); error text precedes each "(fail) name".
    section, buffer = "", []
    for line in lines:
        header = re.match(r"(\S.*\.[cm]?[jt]sx?):\s*$", line.strip())
        if header:
            section, buffer = header.group(1), []
            continue
        outcome = re.match(
            r"\s*\((pass|fail|skip|todo)\)\s+(.+?)(?:\s+\[[\d.]+m?s\])?\s*$", line
        )
        if outcome:
            if outcome.group(1) == "fail" and section:
                add(section, outcome.group(2), buffer)
            buffer = []
            continue
        buffer.append(line)

    # Jest: "FAIL path" then "● Suite › name" blocks. Vitest: "FAIL  path > suite > name"
    # then the error, ending at its " ❯ path:line:col" source frame or the next header.
    section = ""
    script = r"\S+\.[cm]?[jt]sx?"
    vitest_case = re.compile(rf"\s*FAIL\s+({script})\s+>\s+(.+?)\s*$")
    jest_file = re.compile(rf"\s*FAIL\s+({script})(?:\s+\([^)]*\))?\s*$")
    jest_case = re.compile(r"\s*●\s+(.+)$")
    block_end = re.compile(
        rf"\s*(?:❯\s+{script}:\d+|⎯{{3,}}|Test Suites:|Tests:|Test Files\s)"
    )
    current, buffer = "", []
    for line in [*lines, "\u0000end"]:
        vitest, file_header, case = (
            vitest_case.match(line),
            jest_file.match(line),
            jest_case.match(line),
        )
        if (
            vitest
            or file_header
            or case
            or line == "\u0000end"
            or (current and block_end.match(line))
        ):
            if current and section:
                add(section, current, buffer)
            current, buffer = "", []
            if vitest:
                section, current = vitest.group(1), vitest.group(2)
            elif file_header:
                section = file_header.group(1)
            elif case:
                current = case.group(1).strip()
            continue
        if current:
            buffer.append(line)

    # node --test, spec reporter: in "✖ failing tests:", "test at path:line:col" then "✖ name (ms)".
    if any(line.startswith("✖ failing tests:") for line in lines):
        tail = lines[
            next(
                index
                for index, line in enumerate(lines)
                if line.startswith("✖ failing tests:")
            )
            + 1 :
        ]
        location, current, buffer = "", "", []
        for line in tail:
            at = re.match(r"test at (.+?):\d+:\d+\s*$", line)
            name = re.match(r"✖ (.+?) \([\d.]+m?s\)\s*$", line)
            if at or name:
                if current:
                    add(location, current, buffer)
                current, buffer = "", []
                if at:
                    location = at.group(1)
                else:
                    current = name.group(1)
                continue
            if current:
                buffer.append(line)
        if current:
            add(location, current, buffer)

    # TAP (node --test --test-reporter=tap, and many others): "not ok N - name" + YAML block.
    for header, block in _blocks(
        lines,
        re.compile(r"\s*not ok \d+ - (.+?)(?:\s+#.*)?$"),
        re.compile(r"\s*(?:ok|not ok) \d+ |# Subtest:"),
    ):
        location = next(
            (
                m.group(1)
                for text in block
                for m in [re.search(r"location: '(.+?):\d+:\d+'", text)]
                if m
            ),
            "",
        )
        detail: list[str] = []
        for text in block:
            if re.match(r"\s+stack:", text):
                break
            if text.strip() in {"---", "..."} or re.match(
                r"\s+(?:duration_ms|type|location|failureType|code|name|operator):",
                text,
            ):
                continue
            detail.append(text)
        add(location.replace("\\\\", "\\"), header.group(1), detail)

    # Go: "--- FAIL: TestName (0.00s)". With -v the test's log lines come before it,
    # after "=== RUN   TestName"; without -v they follow it, indented.
    for index, line in enumerate(lines):
        header = re.match(r"\s*--- FAIL: (\S+) \(", line)
        if not header:
            continue
        test = header.group(1)
        started = next(
            (
                at
                for at in range(index - 1, -1, -1)
                if re.match(rf"=== RUN\s+{re.escape(test)}\s*$", lines[at])
            ),
            index,
        )
        before = [
            text
            for text in lines[started + 1 : index]
            if not re.match(r"\s*(?:=== |--- )", text)
        ]
        after = []
        for text in lines[index + 1 :]:
            if not text.startswith((" ", "\t")) or re.match(r"\s*(?:--- |=== )", text):
                break
            after.append(text)
        body = [*before, *after]
        location = next(
            (
                m.group(1)
                for text in body
                for m in [re.search(r"([\w./\\-]+_test\.go):\d+", text)]
                if m
            ),
            "",
        )
        add(location, test, body)
    # Go -json: {"Action":"output"|"fail","Test":...,"Output":...}
    outputs: dict[tuple[str, str], list[str]] = {}
    for line in lines:
        if not line.startswith("{") or '"Action"' not in line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        test = str(event.get("Test") or "")
        if not test:
            continue
        key = (str(event.get("Package") or ""), test)
        if event.get("Action") == "output":
            text = str(event.get("Output") or "").rstrip("\n")
            if not re.match(r"\s*(?:=== |--- )", text):
                outputs.setdefault(key, []).append(text)
        elif event.get("Action") == "fail":
            body = outputs.get(key, [])
            location = next(
                (
                    m.group(1)
                    for text in body
                    for m in [re.search(r"([\w./\\-]+_test\.go):\d+", text)]
                    if m
                ),
                "",
            )
            add(location, test, body)

    # Cargo: "---- tests::name stdout ----" then the panic message and location.
    for header, block in _blocks(
        lines,
        re.compile(r"---- (\S+) stdout ----\s*$"),
        re.compile(r"(?:failures:|test result:|---- )"),
    ):
        location = next(
            (
                m.group(1)
                for text in block
                for m in [re.search(r"panicked at (?:'.*', )?([^\s:]+\.rs):\d+", text)]
                if m
            ),
            "",
        )
        add(location, header.group(1), block)

    # .NET: "  Failed Namespace.Class.Method [12 ms]" then Error Message / Stack Trace.
    for header, block in _blocks(
        lines,
        re.compile(r"\s*Failed (\S+(?:\([^)]*\))?) \[[^\]]*\]\s*$"),
        re.compile(
            r"\s*(?:Failed|Passed|Skipped) \S.*\]\s*$|\s*Total tests|Failed!|Passed!"
        ),
    ):
        location = next(
            (
                m.group(1)
                for text in block
                for m in [re.search(r" in (.+?):line \d+", text)]
                if m
            ),
            "",
        )
        add(
            location,
            header.group(1),
            [text for text in block if not re.match(r"\s*(?:at |Stack Trace:)", text)],
        )

    # Maven Surefire: "[ERROR]   PricingTest.roundsHalfUp:12 expected: <955> but was: <954>".
    for line in lines:
        match = re.match(
            r"\[ERROR\]\s+([A-Za-z_$][\w$]*)\.([A-Za-z_$][\w$]*):\d+\s+(.*)$", line
        )
        if match:
            add(match.group(1), match.group(2), match.group(3))

    unique: dict[tuple[str, str], FailingTest] = {}
    for item in found:
        unique.setdefault((item.test_file, item.name), item)
    return list(unique.values())


def passed_count(output: str, reports: Iterable[str] = ()) -> int | None:
    """How many tests passed, from JUnit reports or the runner's summary; None when unknown.

    The failure list alone cannot show that an edit made tests disappear: when
    an edit breaks a module's import, the runner reports one load error, or
    nothing parseable, instead of that module's tests. The passed count must
    therefore rise for an edit to count as a fix.
    """
    reports = list(reports)
    if reports:
        total = 0
        for text in reports:
            if len(text) > MAX_REPORT_CHARS or re.search(
                r"<!(?:DOCTYPE|ENTITY)", text, re.I
            ):
                return None
            try:
                root = ElementTree.fromstring(text)
            except ElementTree.ParseError:
                return None
            total += sum(
                1
                for case in root.iter("testcase")
                if not any(
                    child.tag in {"failure", "error", "skipped"} for child in case
                )
            )
        return total

    def last(pattern: str) -> re.Match[str] | None:
        found = list(re.finditer(pattern, output, re.M))
        return found[-1] if found else None

    if ran := last(r"^Ran (\d+) tests? in "):  # unittest
        tail = output[ran.end() :]
        uncounted = sum(
            int(n)
            for n in re.findall(
                r"\b(?:failures|errors|skipped|expected failures)=(\d+)", tail
            )
        )
        return int(ran.group(1)) - uncounted
    if summary := last(
        r"^=*\s*(?:\d+ \w+(?: \w+)?, )*\d+ (?:passed|failed)\b.* in [\d.]+s"
    ):  # pytest
        found = re.search(r"(\d+) passed", summary.group(0))
        return int(found.group(1)) if found else 0
    if bun := last(r"^\s*(\d+) pass\s*$"):  # Bun
        return int(bun.group(1))
    if jest := last(r"^\s*Tests:?\s+.*$"):  # Jest, Vitest
        found = re.search(r"(\d+) passed", jest.group(0))
        if found or re.search(r"\d+ (?:failed|total)", jest.group(0)):
            return int(found.group(1)) if found else 0
    if node := last(r"^(?:ℹ|#) pass (\d+)\s*$"):  # node --test spec, TAP
        return int(node.group(1))
    if cargo := re.findall(
        r"^test result: \w+\. (\d+) passed", output, re.M
    ):  # Cargo, one per binary
        return sum(int(n) for n in cargo)
    if dotnet := last(
        r"(?:Failed|Passed)!\s+-\s+Failed:\s+\d+,\s+Passed:\s+(\d+)"
    ):  # dotnet test
        return int(dotnet.group(1))
    if maven := last(
        r"Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+)\s*$"
    ):  # Surefire total
        run_, failures, errors, skipped = (int(n) for n in maven.groups())
        return run_ - failures - errors - skipped
    if "=== RUN" in output or '"Action"' in output:  # go test -v / -json
        text = len(re.findall(r"^\s*--- PASS: ", output, re.M))
        events = len(re.findall(r'"Action":\s*"pass",[^\n]*"Test":', output))
        return text + events
    return None


def test_block(source: str, name: str) -> str:
    """The code of the test called *name* in *source*.

    Works on indentation, so it needs no grammar: the line that defines the
    test and every following line indented deeper, plus a closing line at the
    same indent (``});``, ``}``). Falls back to the top of the file.
    """
    lines = source.splitlines()
    pattern = _definition_pattern(test_leaf(name))
    start = next(
        (index for index, line in enumerate(lines) if pattern.search(line)), None
    )
    if start is None:
        return "\n".join(lines[: MAX_TEST_LINES * 2])
    indent = len(lines[start]) - len(lines[start].lstrip())
    block = [lines[start]]
    for line in lines[start + 1 :]:
        if not line.strip():
            block.append(line)
            continue
        depth = len(line) - len(line.lstrip())
        if depth > indent:
            block.append(line)
            continue
        if depth == indent and re.match(r"\s*[)}\]]", line):
            block.append(line)
        break
    return "\n".join(block[:MAX_TEST_LINES]).rstrip()


def called_names(code: str) -> list[str]:
    """Names called in *code*, in order of first appearance."""
    return list(
        dict.fromkeys(name for name in _CALL.findall(code) if name not in _NOT_CALLS)
    )


def candidates(
    test_code: str,
    definitions: dict[str, list[dict[str, Any]]],
    source_of: dict[str, str],
) -> list[dict[str, Any]]:
    """Functions a failing test exercises, nearest first: its direct calls, then their callees.

    *definitions* maps a name to its spans ``{"path", "start_line", "end_line", ...}``
    in non-test project files; *source_of* maps a path to its text. A name
    defined in more than two places is too ambiguous to edit blind.
    """

    def spans_for(names: Iterable[str]) -> list[dict[str, Any]]:
        picked: list[dict[str, Any]] = []
        for name in names:
            spans = definitions.get(name, [])
            if 0 < len(spans) <= 2:
                picked.extend(spans)
        return picked

    def is_class(span: dict[str, Any]) -> bool:
        return "class" in str(span.get("kind", ""))

    direct = spans_for(called_names(test_code))
    callees: list[dict[str, Any]] = []
    for span in direct:
        # A class body is definitions, not calls: scanning it made every method
        # header ("def __init__(") look like a call (run stage-s13).
        if is_class(span):
            continue
        lines = source_of.get(span["path"], "").splitlines()[
            span["start_line"] - 1 : span["end_line"]
        ]
        callees.extend(spans_for(called_names("\n".join(lines[1:]))))
    ordered: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for span in [*direct, *callees]:
        key = (span["path"], span["start_line"])
        if key not in seen and not is_class(span):
            seen.add(key)
            ordered.append(span)
    return ordered[:MAX_CANDIDATES]


def rank_suspects(
    candidates_by_test: dict[Any, list[dict[str, Any]]],
    passing_calls: dict[str, int],
) -> list[dict[str, Any]]:
    """Every candidate function across all failing tests, most suspicious first (Ochiai).

    ``failed(f) / sqrt(total_failed * (failed(f) + passed(f)))``, where
    ``failed(f)`` counts the failing tests whose candidates include ``f`` and
    ``passed(f)`` the call sites of ``f`` in passing test code. Ranking per test
    spent run current152's whole model budget on `stock`, `order_total_cents`
    and `__init__` (called only by an integration test that failed because of
    a callee) and on the already-fixed `apply_percentage`, while the real
    culprit, `bulk_discount_cents`, which two failing tests point at, never
    reached the stronger model. Ties keep first-seen order.
    """
    failing = max(1, len(candidates_by_test))
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    failed: dict[tuple[str, str], int] = {}
    for spans in candidates_by_test.values():
        for span in {(span["path"], span["name"]): span for span in spans}.values():
            key = (span["path"], span["name"])
            seen.setdefault(key, span)
            failed[key] = failed.get(key, 0) + 1

    def score(key: tuple[str, str]) -> float:
        passed = max(0, passing_calls.get(key[1], 0))
        return failed[key] / ((failing * (failed[key] + passed)) ** 0.5)

    order = list(seen)
    return [
        seen[key]
        for key in sorted(order, key=lambda key: (-score(key), order.index(key)))
    ]


def span_text(source: str, span: dict[str, Any]) -> str:
    return "\n".join(source.splitlines()[span["start_line"] - 1 : span["end_line"]])


_COMMENT_LINE = re.compile(r"\s*(?://|/\*|\*|#(?!include)|--|;;)")


def leading_comment(source: str, span: dict[str, Any]) -> str:
    """The comment block directly above *span*: the documentation of most languages.

    Python's docstring sits inside the function, so the model saw the rule
    ("BULK_THRESHOLD or more get BULK_PERCENT off"). TypeScript's JSDoc sits
    above it, outside the span, and run stage-s3's model never saw the same
    rule: it returned ``quantity > BULK_THRESHOLD`` unchanged twice.
    """
    lines = source.splitlines()[: span["start_line"] - 1]
    block: list[str] = []
    while lines and _COMMENT_LINE.match(lines[-1]):
        block.insert(0, lines.pop())
    return "\n".join(block)


def module_constants(source: str, function_code: str) -> str:
    """UPPER_CASE constants that *function_code* reads, declared in *source*.

    Spellings: ``BULK = 10`` (Python), ``export const BULK: number = 10``,
    ``const BULK: u32 = 10;`` (Rust), ``private static final int BULK = 10;`` (Java),
    ``public const int BULK = 10;`` (C#), ``const BULK = 10`` (Go).
    """
    modifiers = r"(?:(?:export|public|private|protected|internal|static|final|readonly|const|let|var|pub(?:\([\w ]+\))?)\s+)*"
    lines = []
    for line in source.splitlines():
        match = re.match(
            rf"\s*{modifiers}(?:[\w.<>\[\]?]+\s+)?([A-Z][A-Z0-9_]+)\s*(?::[^=]+)?=(?!=)",
            line,
        )
        if match and re.search(rf"\b{match.group(1)}\b", function_code):
            lines.append(line.rstrip())
    return "\n".join(lines)


def build_prompt(
    *,
    name: str,
    path: str,
    language: str,
    tests: list[tuple[str, str, str]],
    function_code: str,
    constants: str,
    callee_signatures: list[str],
    previous: str = "",
) -> str:
    """The whole prompt: each failing test with its output, then the one function to fix.

    *tests* holds ``(test_file, test_code, failure)`` for every failing test
    that exercises this function.
    """
    fence = language or ""
    parts = [
        f"{'A test fails' if len(tests) == 1 else 'These tests fail'}. Fix `{name}` so "
        f"{'it passes' if len(tests) == 1 else 'they pass'}. Change only this function and keep its name and signature.",
    ]
    for test_file, test_code, failure in tests:
        parts.append(
            f"Failing test ({test_file}):\n```{fence}\n{test_code}\n```\nTest output:\n{failure.strip() or '(no message)'}"
        )
    if constants:
        parts.append(f"Constants in {path}:\n```{fence}\n{constants}\n```")
    if callee_signatures:
        parts.append(
            "Functions it may call:\n```"
            + fence
            + "\n"
            + "\n".join(callee_signatures)
            + "\n```"
        )
    parts.append(f"Function to fix ({path}):\n```{fence}\n{function_code}\n```")
    if previous:
        parts.append(previous.strip())
    parts.append(
        f"Return the corrected `{name}` only, in one ```{fence} block. No explanation."
    )
    return "\n\n".join(parts)


def previous_attempt(language: str, code: str, result: str) -> str:
    """Feedback that shows the model its own rejected version and what it did.

    Without its code, run stage-s7's model answered twice with the identical
    wrong formatCents: it was told the output, not what produced it.
    """
    return f"Your previous version did not pass:\n```{language}\n{code.strip()}\n```\nResult:\n{result.strip()}"


def extract_function(reply: str, name: str) -> str:
    """The code block in *reply* that defines *name*, or ""."""
    blocks = _FENCE.findall(reply) or [reply]
    for test in (_defines, _mentions):
        for block in blocks:
            if test(block, name):
                return block.strip("\n")
    return ""


_NOT_A_TYPE = {
    "return",
    "await",
    "yield",
    "new",
    "throw",
    "else",
    "case",
    "echo",
    "print",
    "puts",
    "not",
    "and",
    "or",
    "in",
    "is",
}


def _mentions(code: str, name: str) -> bool:
    return bool(re.search(rf"(?<![\w$]){re.escape(name)}\s*[(<=:]", code))


def _defines(code: str, name: str) -> bool:
    """Whether *code* defines *name*, not just calls it: a keyword (def, function, func,
    fn, fun, sub, Go's receiver) or a type ("static int name(") before it, or
    "name = function" / "name = (". A reply whose first block was a usage example
    (``print(area(2))``) was otherwise spliced in as the function.
    """
    escaped = re.escape(name)
    if re.search(
        rf"\b(?:def|function|func|fn|fun|sub)\s+(?:\([^)]*\)\s*)?{escaped}\s*[(<]", code
    ):
        return True
    if re.search(
        rf"(?<![\w$.]){escaped}\s*[=:]\s*(?:async\s*)?(?:function\b|\()", code
    ):
        return True
    return any(
        match.group(1) not in _NOT_A_TYPE
        for match in re.finditer(rf"(\w+|[>\]?*&])\s+{escaped}\s*[(<]", code)
    )


def splice(source: str, span: dict[str, Any], replacement: str) -> str:
    """Replace *span* in *source* with *replacement*, keeping indentation and wrappers.

    The model usually returns a method without its class indentation, drops
    ``export``, or drops decorators. Lines of the original span before the
    line that names the function (decorators) are kept when the replacement
    has none, ``export`` is restored, and the replacement is re-indented to
    the original's depth.
    """
    newline = "\r\n" if "\r\n" in source else "\n"
    lines = source.splitlines()
    original = lines[span["start_line"] - 1 : span["end_line"]]
    name = str(span["name"])
    named = next(
        (
            index
            for index, line in enumerate(original)
            if re.search(rf"(?<![\w$]){re.escape(name)}(?![\w$])", line)
        ),
        0,
    )
    # Top-level imports in the reply belong with the file's imports: repeating
    # one inside the span is a duplicate binding in TypeScript, and dropping a
    # new one (Python's `import math`) breaks the function. Only lines the file
    # does not already have are added.
    dedented = textwrap.dedent(replacement).strip("\n").splitlines()
    present = {line.strip() for line in lines}
    hoisted = list(
        dict.fromkeys(
            line.strip()
            for line in dedented
            if _IMPORT_LINE.match(line) and line.strip() not in present
        )
    )
    new_lines = [line for line in dedented if not _IMPORT_LINE.match(line)]
    # A documentation comment echoed from the prompt stays where it already is,
    # above the span; repeating it would duplicate it.
    while new_lines and (not new_lines[0].strip() or _COMMENT_LINE.match(new_lines[0])):
        new_lines.pop(0)
    first = next(
        (
            index
            for index, line in enumerate(new_lines)
            if re.search(rf"(?<![\w$]){re.escape(name)}(?![\w$])", line)
        ),
        0,
    )
    if not new_lines:
        return source  # only imports and comments: there is no function to put in its place
    prefix = original[:named] if first == 0 else []
    head = original[named].lstrip()
    keyword = next((word for word in _VISIBILITY if head.startswith(word)), "")
    if keyword and not _ACCESS.match(new_lines[first].lstrip()):
        new_lines[first] = keyword + new_lines[first].lstrip()
    indent = original[named][: len(original[named]) - len(original[named].lstrip())]
    body = [indent + line if line.strip() else "" for line in new_lines]
    result = [
        *lines[: span["start_line"] - 1],
        *prefix,
        *body,
        *lines[span["end_line"] :],
    ]
    if hoisted:
        at = _import_insertion_index(result)
        result[at:at] = hoisted
    trailing = newline if source.endswith("\n") else ""
    return newline.join(result) + trailing


def _import_insertion_index(lines: list[str]) -> int:
    """Where a new import line goes: after the last complete top-level import statement,
    else after the file's header (shebang, ``package``, ``from __future__``, module docstring).

    Inserting before the first import put ``import math`` above ``from __future__``
    (a SyntaxError) and, in a file without imports, above Go's or Java's ``package``.
    """
    last = None
    index = 0
    while index < len(lines):
        if _IMPORT_LINE.match(lines[index]):
            # A grouped or multi-line import ("import (", "import {") ends where its brackets close.
            depth, end = 0, index
            for end in range(index, len(lines)):
                depth += sum(lines[end].count(c) for c in "({[") - sum(
                    lines[end].count(c) for c in ")}]"
                )
                if depth <= 0:
                    break
            last, index = end, end + 1
            continue
        index += 1
    if last is not None:
        return last + 1
    # No imports: below the header lines, leaving the comments above the first
    # declaration attached to it.
    after, first_code = 0, 0
    while first_code < len(lines) and (
        not lines[first_code].strip()
        or _FILE_HEADER.match(lines[first_code])
        or _COMMENT_LINE.match(lines[first_code])
    ):
        if _FILE_HEADER.match(lines[first_code]):
            after = first_code + 1
        first_code += 1
    docstring = (
        re.match(r'[rRuUbB]?("""|\'\'\')', lines[first_code])
        if first_code < len(lines)
        else None
    )
    if docstring:
        quote, at = docstring.group(1), first_code
        closes = lines[at].count(quote) >= 2
        at += 1
        while not closes and at < len(lines):
            closes = quote in lines[at]
            at += 1
        after = at
    return after
