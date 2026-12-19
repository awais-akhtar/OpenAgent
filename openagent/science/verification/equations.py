"""Equation residual checks supplied by a caller."""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any, Iterable, Mapping

from ..models import ScientificFinding


def check_residuals(
    residuals: Iterable[float], *, tolerance: float = 1e-6
) -> ScientificFinding:
    tolerance = _validated_tolerance(tolerance)
    values = [abs(float(value)) for value in residuals]
    finite = all(math.isfinite(value) for value in values)
    maximum = max(values, default=0.0) if finite else float("inf")
    if not values:
        return ScientificFinding(
            check="equation_residuals",
            passed=False,
            message="Nothing was verified: no equation residuals were supplied.",
            severity="warning",
            evidence={
                "maximum_residual": 0.0,
                "tolerance": tolerance,
                "count": 0,
                "vacuous": True,
            },
        )
    passed = finite and maximum <= tolerance
    return ScientificFinding(
        check="equation_residuals",
        passed=passed,
        message="Equation residuals are within tolerance."
        if passed
        else "Equation residuals exceed tolerance.",
        severity="error" if not passed else "info",
        evidence={
            "maximum_residual": maximum,
            "tolerance": tolerance,
            "count": len(values),
        },
    )


def check_symbolic_equations(
    equations: Iterable[Mapping[str, Any] | str],
    *,
    tolerance: float = 1e-6,
) -> ScientificFinding:
    """Evaluate restricted algebraic equations with SymPy and report residuals."""

    tolerance = _validated_tolerance(tolerance)
    rows = list(equations)
    if not rows:
        return ScientificFinding(
            "symbolic_equations",
            False,
            "Nothing was verified: no symbolic equations were supplied.",
            "warning",
            {"checked": 0, "evaluated": 0, "vacuous": True, "tolerance": tolerance},
        )
    try:
        import sympy
    except ImportError:
        sympy = None
    residuals: list[float] = []
    errors: list[str] = []
    for index, row in enumerate(rows):
        expression = (
            str(row.get("expression", "")) if isinstance(row, Mapping) else str(row)
        )
        symbols = (
            row.get("symbols", {})
            if isinstance(row, Mapping) and isinstance(row.get("symbols"), Mapping)
            else {}
        )
        if not _safe_expression(expression):
            errors.append(f"Equation {index + 1} contains unsupported syntax.")
            continue
        try:
            left, right = (
                (expression.split("=", 1) + ["0"])[:2]
                if "=" in expression
                else (expression, "0")
            )
            left, right = left.strip(), right.strip()
            _require_bounded_powers(left)
            _require_bounded_powers(right)
            numeric_symbols = {
                str(name): float(value) for name, value in symbols.items()
            }
            if not all(math.isfinite(value) for value in numeric_symbols.values()):
                raise ValueError("equation symbols must be finite")
            if sympy is not None:
                names = {
                    name: sympy.Symbol(name)
                    for name in set(re.findall(r"[A-Za-z][A-Za-z0-9_]*", expression))
                }
                substitutions = {
                    names[name]: value
                    for name, value in numeric_symbols.items()
                    if name in names
                }
                residual = sympy.sympify(
                    left.replace("^", "**"), locals=names
                ) - sympy.sympify(right.replace("^", "**"), locals=names)
                numeric_residual = abs(float(residual.subs(substitutions).evalf()))
            else:
                numeric_residual = abs(
                    _evaluate_restricted(left, numeric_symbols)
                    - _evaluate_restricted(right, numeric_symbols)
                )
            if not math.isfinite(numeric_residual):
                raise ValueError("equation residual is not finite")
            residuals.append(numeric_residual)
        except (ArithmeticError, TypeError, ValueError, KeyError, SyntaxError) as exc:
            errors.append(f"Equation {index + 1} could not be evaluated: {exc}")
    maximum = max(residuals, default=float("inf") if errors else 0.0)
    passed = not errors and maximum <= tolerance
    return ScientificFinding(
        "symbolic_equations",
        passed,
        "Symbolic equations satisfy the supplied values."
        if passed
        else "One or more symbolic equations need review.",
        "error" if not passed else "info",
        {
            "checked": len(rows),
            "evaluated": len(residuals),
            "maximum_residual": maximum,
            "tolerance": tolerance,
            "errors": errors,
            "engine": "sympy" if sympy is not None else "restricted-algebra-fallback",
        },
    )


def _safe_expression(value: str) -> bool:
    return (
        bool(value.strip())
        and len(value) <= MAX_EXPRESSION_CHARS
        and "__" not in value
        and re.fullmatch(r"[A-Za-z0-9_+\-*/().=^ ]+", value) is not None
    )


MAX_EXPRESSION_CHARS = 1000
_MAX_EXPONENT = 1000.0


def _require_bounded_powers(expression: str) -> None:
    """Refuse exponent towers and huge constant exponents before SymPy evaluates integers exactly.

    ``9^9^9`` is plain arithmetic to SymPy, which would try to build a number with hundreds of
    millions of digits. Exponents that name a symbol are substituted as floats later and stay cheap.
    """
    tree = ast.parse(expression.replace("^", "**"), mode="eval")
    if _constant_bits(tree.body) > _MAX_CONSTANT_BITS:
        raise ValueError("constant powers are limited in size")
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            for child in ast.walk(node.right):
                if isinstance(child, ast.BinOp) and isinstance(child.op, ast.Pow):
                    raise ValueError("nested exponents are not supported")
                if (
                    isinstance(child, ast.Constant)
                    and isinstance(child.value, (int, float))
                    and abs(child.value) > _MAX_EXPONENT
                ):
                    raise ValueError("constant exponents are limited to 1000")


_MAX_CONSTANT_BITS = 100_000.0


def _constant_bits(node: ast.AST) -> float:
    """Upper bound on the bit length of an all-constant subexpression; anything with a symbol is a float, so 0."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return math.log2(abs(node.value) + 1.0) if math.isfinite(node.value) else 0.0
    if isinstance(node, ast.UnaryOp):
        return _constant_bits(node.operand)
    if isinstance(node, ast.BinOp):
        left, right = _constant_bits(node.left), _constant_bits(node.right)
        if isinstance(node.op, ast.Pow):
            exponent = node.right
            if isinstance(exponent, ast.UnaryOp):
                exponent = exponent.operand
            if (
                isinstance(exponent, ast.Constant)
                and isinstance(exponent.value, (int, float))
                and math.isfinite(exponent.value)
            ):
                return left * max(1.0, abs(exponent.value))
            return left * 2.0 ** min(right, 60.0)
        if isinstance(node.op, ast.Mult):
            return left + right
        return max(left, right) + 1.0
    return 0.0


def _validated_tolerance(value: float) -> float:
    tolerance = float(value)
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    return tolerance


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _evaluate_restricted(expression: str, symbols: Mapping[str, float]) -> float:
    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in symbols:
            return float(symbols[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            return float(
                _BINARY_OPERATORS[type(node.op)](
                    evaluate(node.left), evaluate(node.right)
                )
            )
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            return float(_UNARY_OPERATORS[type(node.op)](evaluate(node.operand)))
        raise ValueError("unsupported symbolic expression")

    return evaluate(ast.parse(expression.replace("^", "**"), mode="eval"))
