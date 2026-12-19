"""Verify a reviewer's objection by running the exact call it names.

The final reviewer is a model, and small models state false defects with
confidence: runs current139, current140 and current143 were blocked by
"requirePositive currently accepts zero" while the test for zero passed on the
audited source. An objection is therefore treated as a claim to check, not a
verdict. The reviewer states one call and the result the requirement demands:

    {"call": "requirePositive(0, \"quantity\")", "expect": "throws"}

CodeQ runs that call against the audited source. The result matching the
expectation disproves the objection; a different result reproduces it.

The probe is data, never code. The call must name one top-level function and
pass only literal arguments; CodeQ writes the script itself and passes the
arguments as JSON, so nothing the model wrote is executed. Calls it cannot
express this way (methods, objects, callbacks) are not probed, and the
objection falls back to the evidence rules and, failing those, to a patch kept
for human review.

Nothing here runs a process; the service does, through the sandbox.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import math
import re
from typing import Any

THROWS = "throws"
RESULT_MARK = "PROBE_RESULT "
_IDENTIFIER = re.compile(r"[A-Za-z_$][\w$]*\Z")
_THROW_WORDS = {"throws", "throw", "raises", "raise", "error", "exception"}
_LANGUAGES = {
    "python": "python",
    "typescript": "script",
    "tsx": "script",
    "javascript": "script",
}


@dataclass(frozen=True)
class Probe:
    function: str
    args: tuple[Any, ...]
    expect: Any  # THROWS, or a JSON-compatible value

    def describe(self) -> str:
        expected = "throws" if self.expect == THROWS else json.dumps(self.expect)
        return f"{self.function}({', '.join(json.dumps(arg) for arg in self.args)}) -> {expected}"


def _literal(text: str) -> Any:
    """A literal argument or expectation in Python, JSON/JavaScript, Go, Java, C# or Rust spelling.

    Reviewer text is untrusted: absurdly deep nesting is refused like any other bad literal.
    """
    try:
        return _parse_literal(text)
    except RecursionError as exc:
        raise ValueError("literal is nested too deeply") from exc


def _parse_literal(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        pass

    # Numeric suffixes (5.0f, 100L, 2.5m, 10u32) and keyword spellings of true/false/none,
    # rewritten outside string literals only: 'true' and "A1d" are data.
    def rewrite(code: str) -> str:
        code = re.sub(
            r"(?<=\d)(?:[fFdDmMlL]|[ui](?:8|16|32|64|size)|f32|f64)\b", "", code
        )
        return re.sub(
            r"\b(true|false|null|undefined|nil|None)\b",
            lambda m: {"true": "True", "false": "False"}.get(m.group(1), "None"),
            code,
        )

    pieces = re.split(r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')""", text)
    value = ast.literal_eval(
        "".join(
            piece if index % 2 else rewrite(piece) for index, piece in enumerate(pieces)
        )
    )
    json.dumps(value)  # only JSON-compatible values can be passed to the probe
    return value


def parse_probe(raw: Any) -> Probe | None:
    """The probe a reviewer stated, or None when it is not one call with literal arguments."""
    if (
        not isinstance(raw, dict)
        or not isinstance(raw.get("call"), str)
        or "expect" not in raw
    ):
        return None
    call = raw["call"].strip().rstrip(";").strip()
    match = re.fullmatch(r"([A-Za-z_$][\w$]*)\s*\((.*)\)", call, re.S)
    if not match:
        return None
    try:
        args = _literal(f"[{match.group(2)}]") if match.group(2).strip() else []
    except (ValueError, SyntaxError, TypeError):
        return None
    if not isinstance(args, (list, tuple)):
        return None
    expect = raw["expect"]
    if isinstance(expect, str) and expect.strip().lower() in _THROW_WORDS:
        expect = THROWS
    else:
        try:
            json.dumps(expect)
        except (TypeError, ValueError):
            return None
    return Probe(match.group(1), tuple(args), expect)


def _arguments_at(text: str, open_index: int) -> str | None:
    """The text between the parenthesis at *open_index* and its match, skipping string contents."""
    depth, index, quote = 0, open_index, ""
    while index < len(text):
        char = text[index]
        if quote:
            if char == "\\":
                index += 1
            elif char == quote:
                quote = ""
        elif char in "\"'`":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
            if depth == 0:
                return text[open_index + 1 : index]
        index += 1
    return None


def approved_calls(function: str, test_sources: list[str]) -> list[tuple[Any, ...]]:
    """Argument tuples of every literal-argument call of *function* in the project's tests.

    The tests are the approved checks: once the suite has passed, each of
    these calls is behaviour the project has signed off. Language-independent:
    a call is the function's name and a parenthesised list of literals,
    qualified or not (``Pricing.applyPercentage(1005, 5.0)``,
    ``apply_percentage(1005, 5.0)``).
    """
    found: list[tuple[Any, ...]] = []
    pattern = re.compile(rf"(?<![\w$]){re.escape(function)}\s*\(")
    for text in test_sources:
        for match in pattern.finditer(text):
            inner = _arguments_at(text, match.end() - 1)
            if inner is None:
                continue
            try:
                args = _literal(f"[{inner}]") if inner.strip() else []
            except (ValueError, SyntaxError, TypeError):
                continue
            if isinstance(args, (list, tuple)):
                found.append(tuple(args))
    return found


def _shape(value: Any) -> str:
    if isinstance(value, bool):
        return "bool"
    if value is None:
        return "null"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    return "list" if isinstance(value, (list, tuple)) else "object"


def exercised_by(probe: Probe, approved: list[tuple[Any, ...]]) -> bool:
    """Whether an approved test already makes exactly the probe's call."""
    return any(
        len(args) == len(probe.args) and _same(list(args), list(probe.args))
        for args in approved
    )


def shaped_like(probe: Probe, approved: list[tuple[Any, ...]]) -> bool:
    """Whether the probe's inputs have the shape of an approved call: same arity, same literal kinds.

    A reviewer's own expected value is not an approved check. Runs current144
    and current145 were blocked by ``applyPercentage(1.25, 0.1) -> 1.36`` and
    ``apply_percentage(100.5, "price")``: fractional cents and a string
    percentage, inputs no test uses, judged against invented expectations. A
    reproduced probe counts only for inputs the approved tests also use.
    """
    shape = [_shape(arg) for arg in probe.args]
    return any([_shape(arg) for arg in args] == shape for args in approved)


def _module_name(path: str) -> str:
    parts = path.replace("\\", "/").removesuffix(".py").split("/")
    if parts and parts[-1] == "__init__":
        parts.pop()
    if not parts or not all(_IDENTIFIER.match(part) for part in parts):
        raise ValueError(f"{path} is not importable as a module")
    return ".".join(parts)


def command(probe: Probe, path: str, language: str, runner: str) -> list[str] | None:
    """The command that runs *probe* against the function defined in *path*, or None.

    *runner* is the interpreter: the project's Python for Python, ``bun`` for
    TypeScript and JavaScript. Every name is validated and every value passed
    as a JSON string literal.
    """
    kind = _LANGUAGES.get(language)
    if kind is None or not _IDENTIFIER.match(probe.function):
        return None
    payload = json.dumps(json.dumps(list(probe.args)))
    if kind == "python":
        try:
            module = _module_name(path)
        except ValueError:
            return None
        # A call the signature cannot bind (a missing argument) is not the requirement's
        # call: its TypeError must not count as "throws", so no result is printed.
        script = (
            "import inspect, json, sys\n"
            "sys.path.insert(0, '.')\n"
            f"from {module} import {probe.function} as target\n"
            f"args = json.loads({payload})\n"
            "try:\n"
            "    inspect.signature(target).bind(*args)\n"
            "except TypeError:\n"  # not callable, or the arguments do not bind
            "    sys.exit(3)\n"
            "except ValueError:\n"  # no introspectable signature: call it
            "    pass\n"
            "try:\n"
            "    value = target(*args)\n"
            "except Exception as exc:\n"
            f"    print({RESULT_MARK!r} + json.dumps({{'threw': type(exc).__name__ + ': ' + str(exc)}}))\n"
            "else:\n"
            f"    print({RESULT_MARK!r} + json.dumps({{'returned': value}}, default=repr))\n"
        )
        return [runner, "-B", "-c", script]
    specifier = json.dumps("./" + path.replace("\\", "/").removeprefix("./"))
    # An unexported name, or fewer arguments than required parameters, is not the
    # requirement's call: "target is not a function" must not count as "throws".
    script = (
        f"const module = await import({specifier});\n"
        f"const target = module[{json.dumps(probe.function)}];\n"
        f"const args = JSON.parse({payload});\n"
        "if (typeof target !== 'function' || args.length < target.length) process.exit(3);\n"
        "let outcome;\n"
        "try { const value = await target(...args); outcome = { returned: value === undefined ? null : value }; }\n"
        "catch (error) { outcome = { threw: String(error) }; }\n"
        f"console.log({json.dumps(RESULT_MARK)} + JSON.stringify(outcome));\n"
    )
    return [runner, "-e", script]


def outcome(output: str) -> dict[str, Any] | None:
    """The probe's recorded outcome, ``{"returned": value}`` or ``{"threw": message}``."""
    for line in reversed(output.splitlines()):
        if line.startswith(RESULT_MARK):
            try:
                parsed = json.loads(line[len(RESULT_MARK) :])
            except ValueError:
                return None
            return (
                parsed
                if isinstance(parsed, dict) and ({"returned", "threw"} & parsed.keys())
                else None
            )
    return None


def _same(expected: Any, actual: Any) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(expected, actual, rel_tol=0, abs_tol=1e-9)
    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        return len(expected) == len(actual) and all(
            _same(a, b) for a, b in zip(expected, actual)
        )
    if isinstance(expected, dict) and isinstance(actual, dict):
        return expected.keys() == actual.keys() and all(
            _same(expected[key], actual[key]) for key in expected
        )
    return expected == actual


def judge(probe: Probe, result: dict[str, Any] | None) -> str:
    """``disproved`` when the call behaves as the requirement demands, ``reproduced`` when not,
    ``inconclusive`` when the probe did not run."""
    if result is None:
        return "inconclusive"
    if probe.expect == THROWS:
        return "disproved" if "threw" in result else "reproduced"
    if "threw" in result:
        return "reproduced"
    return "disproved" if _same(probe.expect, result.get("returned")) else "reproduced"
