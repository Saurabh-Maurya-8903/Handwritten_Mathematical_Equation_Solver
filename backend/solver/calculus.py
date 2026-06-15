"""
Calculus: differentiation and integration solvers using SymPy.
Step-by-step for both differentiation and integration.
"""
from __future__ import annotations

import re

from sympy import E, Expr, Mul, cos, diff, exp, integrate, log, oo, pi, sin, tan, together
from sympy.abc import x
from sympy.parsing.sympy_parser import (
    implicit_multiplication,
    parse_expr,
    standard_transformations,
)

_TRANSFORMS = standard_transformations + (implicit_multiplication,)


def _normalize(s: str) -> str:
    s = s.strip()
    s = s.replace("²", "**2").replace("³", "**3")
    s = re.sub(r"\^", "**", s)  # all ^ to ** (e.g. e^x, x^2)
    return s


def _parse_expression(s: str) -> Expr:
    """Parse expression string. If '=' present, use LHS only."""
    s = _normalize(s)
    if "=" in s:
        s = s.split("=", 1)[0].strip()
    return parse_expr(s, transformations=_TRANSFORMS)


def _d(expr: Expr) -> str:
    return str(expr).replace("**", "^").replace("I", "i")


def _differentiation_steps(expr: Expr, result: Expr) -> tuple[list[str], Expr]:
    """Returns (steps, result_to_use). result_to_use may be rewritten (e.g. quotient form)."""
    steps = []
    # Sum rule
    if expr.is_Add:
        steps.append("Using the sum rule: d/dx(u + v) = du/dx + dv/dx. Differentiate each term:")
        for term in expr.args:
            steps.append("  d/dx(" + _d(term) + ") = " + _d(diff(term, x)))
        steps.append("So: d/dx(" + _d(expr) + ") = " + _d(result))
        return (steps, result)
    # Constant
    if expr.is_number:
        steps.append("d/dx(constant) = 0.")
        return (steps, result)
    # Power rule: x^n
    if expr.is_Pow and expr.base == x and expr.exp.is_number:
        n = expr.exp
        steps.append("Power rule: d/dx(x^n) = n·x^(n-1).")
        steps.append("Here n = " + _d(n) + ", so d/dx(" + _d(expr) + ") = " + _d(n) + "·x^(" + _d(n - 1) + ") = " + _d(result))
        return (steps, result)
    # Quotient rule: u/v stored as Mul(u, Pow(v,-1)) or Mul(Pow(v,-1), u). Check before product rule.
    if expr.is_Mul and len(expr.args) == 2:
        a, b = expr.args[0], expr.args[1]
        num, denom = None, None
        if a.is_Pow and a.exp == -1:
            denom = a.base
            num = b
        elif b.is_Pow and b.exp == -1:
            denom = b.base
            num = a
        if num is not None and denom is not None:
            du, dv = diff(num, x), diff(denom, x)
            # (u'v - uv') / v² — quotient form for answer (together gives single fraction e.g. (x²−1)/x²)
            result_quotient = together((du * denom - num * dv) / (denom ** 2))
            steps.append("Quotient rule: d/dx(u/v) = (u'·v - u·v') / v².")
            steps.append("Here u = " + _d(num) + ", v = " + _d(denom) + ".")
            steps.append("u' = " + _d(du) + ", v' = " + _d(dv) + ".")
            _u = "(" + _d(num) + ")" if num.is_Add else _d(num)
            _v = "(" + _d(denom) + ")" if denom.is_Add else _d(denom)
            steps.append("(u'·v - u·v') / v² = (" + _d(du) + "·" + _v + " - " + _u + "·" + _d(dv) + ") / (" + _d(denom) + ")²")
            steps.append("= " + _d(result_quotient))
            return (steps, result_quotient)
    # Constant multiple: c * f(x)
    if expr.is_Mul and len(expr.args) == 2:
        a, b = expr.args[0], expr.args[1]
        if a.is_number and not a.has(x) and b.has(x):
            steps.append("Constant multiple rule: d/dx(c·f(x)) = c·d/dx(f(x)).")
            steps.append("d/dx(" + _d(expr) + ") = " + _d(a) + " · d/dx(" + _d(b) + ") = " + _d(a) + " · " + _d(diff(b, x)) + " = " + _d(result))
            return (steps, result)
        if b.is_number and not b.has(x) and a.has(x):
            steps.append("Constant multiple rule: d/dx(c·f(x)) = c·d/dx(f(x)).")
            steps.append("d/dx(" + _d(expr) + ") = " + _d(b) + " · d/dx(" + _d(a) + ") = " + _d(b) + " · " + _d(diff(a, x)) + " = " + _d(result))
            return (steps, result)
    # Product rule: u * v (both depend on x)
    if expr.is_Mul and len(expr.args) == 2:
        u, v = expr.args[0], expr.args[1]
        if u.has(x) and v.has(x):
            du, dv = diff(u, x), diff(v, x)
            steps.append("Product rule: d/dx(u·v) = (du/dx)·v + u·(dv/dx).")
            steps.append("Here u = " + _d(u) + ", v = " + _d(v) + ".")
            steps.append("du/dx = " + _d(du) + ", dv/dx = " + _d(dv) + ".")
            steps.append("d/dx(u·v) = " + _d(du) + "·" + _d(v) + " + " + _d(u) + "·" + _d(dv) + " = " + _d(result))
            return (steps, result)
    # d/dx(x) = 1
    if expr == x:
        steps.append("d/dx(x) = 1.")
        return (steps, result)
    # sin(x), cos(x), tan(x), e^x, ln(x)
    if isinstance(expr, sin):
        steps.append("d/dx(sin(x)) = cos(x).")
        steps.append("So: d/dx(" + _d(expr) + ") = " + _d(result))
        return (steps, result)
    if isinstance(expr, cos):
        steps.append("d/dx(cos(x)) = -sin(x).")
        steps.append("So: d/dx(" + _d(expr) + ") = " + _d(result))
        return (steps, result)
    if isinstance(expr, tan):
        steps.append("d/dx(tan(x)) = sec²(x) = 1/cos²(x).")
        steps.append("So: d/dx(" + _d(expr) + ") = " + _d(result))
        return (steps, result)
    # e^f(x): exp(f(x)) or E^f(x)
    if isinstance(expr, exp) or (expr.is_Pow and expr.base == E):
        steps.append("Chain rule: d/dx(e^f(x)) = e^f(x)·d/dx(f(x)).")
        steps.append("d/dx(" + _d(expr) + ") = " + _d(result))
        return (steps, result)
    if expr == log(x):
        steps.append("d/dx(ln(x)) = 1/x.")
        steps.append("So: d/dx(" + _d(expr) + ") = " + _d(result))
        return (steps, result)
    # Fallback
    steps.append("Differentiating with respect to x:")
    steps.append("d/dx(" + _d(expr) + ") = " + _d(result))
    return (steps, result)


def solve_differentiation(equation: str) -> dict:
    """
    Differentiate expression w.r.t. x and return equation, answer, steps.
    equation: e.g. "x^2 + 3*x", "sin(x)", "x^3 * cos(x)". If "=" present, LHS is used.
    """
    try:
        expr = _parse_expression(equation)
    except Exception as e:
        return {
            "equation": equation,
            "answer": "",
            "steps": [],
            "error": f"Could not parse expression: {e}",
        }

    try:
        result = diff(expr, x)
    except Exception as e:
        return {
            "equation": equation,
            "answer": "",
            "steps": [],
            "error": f"Differentiation failed: {e}",
        }

    steps = ["Given: f(x) = " + _d(expr), "Find: d/dx(f(x))"]
    step_list, result_final = _differentiation_steps(expr, result)
    steps.extend(step_list)

    return {
        "equation": _normalize(equation).split("=")[0].strip() if "=" in equation else _normalize(equation),
        "answer": "d/dx(f(x)) = " + _d(result_final),
        "steps": steps,
        "error": None,
    }


def _parse_integration_input(s: str) -> tuple[str, None] | tuple[str, tuple[Expr, Expr]]:
    """Parse integration input. Returns (integrand_str, None) for indefinite or (integrand_str, (a, b)) for definite."""
    s = _normalize(s)
    # Optional leading "integrate ", "int ", "∫ "
    s = re.sub(r"^(integrate|int)\s+", "", s, flags=re.I).strip()
    s = re.sub(r"^\s*\u222b\s*", "", s)  # ∫ at start
    # Remove trailing "dx" if present
    s = re.sub(r"\bdx\s*$", "", s, flags=re.I).strip()
    # Definite: "expr from a to b"
    m = re.match(r"^(.+?)\s+from\s+(.+?)\s+to\s+(.+)$", s, re.I | re.DOTALL)
    if m:
        integrand_s, a_s, b_s = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        try:
            locals_ = {"pi": pi, "oo": oo}
            a = parse_expr(a_s, transformations=_TRANSFORMS, local_dict=locals_)
            b = parse_expr(b_s, transformations=_TRANSFORMS, local_dict=locals_)
            return (integrand_s, (a, b))
        except Exception:
            pass
    return (s, None)


def _is_quadratic_form(base: Expr) -> tuple[Expr, Expr] | None:
    """If base = a*x^2 + b (no x term), return (a, b). Otherwise None."""
    a = base.coeff(x**2)
    if a is None or a == 0:
        return None
    rest = (base - a * x**2).expand()
    if rest.has(x):
        return None
    return (a, rest)


def _try_usub_quadratic(expr: Expr) -> tuple[Expr, Expr, Expr, Expr, Expr, Expr] | None:
    """
    If expr = c·x·(a·x²+b)^n (u-sub / reverse chain rule), return (antiderivative, base, n, c, a, b).
    Antiderivative = c/(2a) · (a·x²+b)^(n+1)/(n+1). Otherwise None.
    """
    if not expr.is_Mul:
        return None
    for f in expr.args:
        if not f.is_Pow or not f.exp.is_number or f.exp == -1:
            continue
        q = _is_quadratic_form(f.base)
        if q is None:
            continue
        a, b = q
        n = f.exp
        pow_factor = f
        other = (expr / pow_factor).expand()
        if not other.has(x):
            continue
        # other should be c·x (c constant)
        try:
            coef = (other / x).expand()
        except Exception:
            continue
        if coef.has(x):
            continue
        # antiderivative = c/(2a) · (a·x²+b)^(n+1)/(n+1)
        base = a * x**2 + b
        antiderivative = (coef / (2 * a)) * (base ** (n + 1)) / (n + 1)
        return (antiderivative, base, n, coef, a, b)
    return None


def _usub_quadratic_steps(
    expr: Expr, result: Expr, base: Expr, n: Expr, c: Expr, a: Expr, b: Expr
) -> list[str]:
    """Step-by-step for u-substitution ∫ c·x·(a·x²+b)^n dx = c/(2a)·(a·x²+b)^(n+1)/(n+1) + C."""
    return [
        "Substitution (reverse chain rule): the integrand has the form (constant)·x·(quadratic)^n, "
        "where the derivative of the quadratic is a constant multiple of x.",
        "Let u = " + _d(base) + ". Then du/dx = " + _d(2 * a) + "·x, so x dx = du/(" + _d(2 * a) + ").",
        "∫ " + _d(c) + "·x·(" + _d(base) + ")^" + _d(n) + " dx = ∫ " + _d(c) + "·u^" + _d(n) + " · du/(" + _d(2 * a) + ") = "
        + _d(c) + "/(" + _d(2 * a) + ") · ∫ u^" + _d(n) + " du",
        "= " + _d(c) + "/(" + _d(2 * a) + ") · u^(" + _d(n + 1) + ")/(" + _d(n + 1) + ") + C = "
        + _d(c) + "/(" + _d(2 * a) + ") · (" + _d(base) + ")^(" + _d(n + 1) + ")/(" + _d(n + 1) + ") + C",
        "= " + _d(result) + " + C",
    ]


def _integration_steps(
    expr: Expr, result: Expr, definite: bool, lower: Expr | None, upper: Expr | None
) -> list[str]:
    """Build step-by-step explanation for integration. For definite, result is the evaluated number; otherwise result is antiderivative."""
    steps: list[str] = []
    # Sum rule
    if expr.is_Add:
        steps.append("Sum rule: ∫(u + v) dx = ∫u dx + ∫v dx. Integrate each term:")
        for term in expr.args:
            steps.append("  ∫(" + _d(term) + ") dx = " + _d(integrate(term, x)))
        steps.append("So: ∫(" + _d(expr) + ") dx = " + _d(result))
        if not definite:
            steps.append("Add constant of integration: + C")
        return steps
    # Constant
    if expr.is_number:
        steps.append("∫(constant) dx = constant · x.")
        steps.append("∫(" + _d(expr) + ") dx = " + _d(expr) + "·x")
        if not definite:
            steps.append("+ C")
        return steps
    # Power: x^n (n != -1)
    if expr.is_Pow and expr.base == x and expr.exp.is_number and expr.exp != -1:
        n = expr.exp
        steps.append("Reverse power rule: ∫ x^n dx = x^(n+1)/(n+1) for n ≠ -1.")
        steps.append("Here n = " + _d(n) + ", so ∫ " + _d(expr) + " dx = x^(" + _d(n + 1) + ")/(" + _d(n + 1) + ") = " + _d(result))
        if not definite:
            steps.append("+ C")
        return steps
    # 1/x
    if (expr.is_Pow and expr.base == x and expr.exp == -1) or expr == 1 / x:
        steps.append("∫ (1/x) dx = ln|x| + C.")
        steps.append("So: ∫(" + _d(expr) + ") dx = " + _d(result))
        if not definite:
            steps.append("+ C")
        return steps
    # Constant multiple: c * f(x)
    if expr.is_Mul and len(expr.args) == 2:
        a, b = expr.args[0], expr.args[1]
        if a.is_number and not a.has(x) and b.has(x):
            steps.append("Constant multiple: ∫ c·f(x) dx = c·∫ f(x) dx.")
            steps.append("∫(" + _d(expr) + ") dx = " + _d(a) + " · ∫(" + _d(b) + ") dx = " + _d(a) + " · " + _d(integrate(b, x)) + " = " + _d(result))
            if not definite:
                steps.append("+ C")
            return steps
        if b.is_number and not b.has(x) and a.has(x):
            steps.append("Constant multiple: ∫ c·f(x) dx = c·∫ f(x) dx.")
            steps.append("∫(" + _d(expr) + ") dx = " + _d(b) + " · ∫(" + _d(a) + ") dx = " + _d(b) + " · " + _d(integrate(a, x)) + " = " + _d(result))
            if not definite:
                steps.append("+ C")
            return steps
    # ∫ x dx = x²/2
    if expr == x:
        steps.append("∫ x dx = x²/2 + C.")
        steps.append("So: ∫(" + _d(expr) + ") dx = " + _d(result))
        if not definite:
            steps.append("+ C")
        return steps
    # sin(x), cos(x), tan(x)
    if isinstance(expr, sin):
        steps.append("∫ sin(x) dx = -cos(x) + C.")
        steps.append("So: ∫(" + _d(expr) + ") dx = " + _d(result))
        if not definite:
            steps.append("+ C")
        return steps
    if isinstance(expr, cos):
        steps.append("∫ cos(x) dx = sin(x) + C.")
        steps.append("So: ∫(" + _d(expr) + ") dx = " + _d(result))
        if not definite:
            steps.append("+ C")
        return steps
    if isinstance(expr, tan):
        steps.append("∫ tan(x) dx = -ln|cos(x)| + C.")
        steps.append("So: ∫(" + _d(expr) + ") dx = " + _d(result))
        if not definite:
            steps.append("+ C")
        return steps
    # e^x
    if isinstance(expr, exp) or (expr.is_Pow and expr.base == E):
        steps.append("∫ e^f(x) dx: when f(x)=x, ∫ e^x dx = e^x + C.")
        steps.append("So: ∫(" + _d(expr) + ") dx = " + _d(result))
        if not definite:
            steps.append("+ C")
        return steps
    # Fallback
    steps.append("Integrating with respect to x:")
    steps.append("∫(" + _d(expr) + ") dx = " + _d(result))
    if not definite:
        steps.append("+ C")
    return steps


def solve_integration(equation: str) -> dict:
    """
    Integrate expression w.r.t. x and return equation, answer, steps.
    Indefinite: "x^2", "sin(x)", "x^2 + 3*x", "e^x", "1/x"
    Definite: "x^2 from 0 to 1", "sin(x) from 0 to pi"
    If "=" present, LHS is used. Trailing "dx" is optional.
    """
    parsed = _parse_integration_input(equation)
    integrand_s, limits = parsed

    try:
        # If "=" in original, take LHS; integrand_s may already be cleaned
        if "=" in equation:
            integrand_s = _normalize(equation).split("=", 1)[0].strip()
            integrand_s = re.sub(r"\bdx\s*$", "", integrand_s, flags=re.I).strip()
        locals_ = {"e": E, "E": E, "pi": pi, "oo": oo}
        expr = parse_expr(integrand_s, transformations=_TRANSFORMS, local_dict=locals_)
    except Exception as e:
        return {
            "equation": equation,
            "answer": "",
            "steps": [],
            "error": f"Could not parse integrand: {e}",
        }

    definite = limits is not None

    # Try u-substitution (reverse chain rule) for c·x·(a·x²+b)^n → closed form (a·x²+b)^(n+1)·c/(2a)/(n+1)
    if expr.is_Mul:
        usub = _try_usub_quadratic(expr)
        if usub is not None:
            antiderivative, base, n, c, aq, bq = usub
            steps = ["Given: ∫(" + _d(expr) + ") dx" + (f" from {_d(limits[0])} to {_d(limits[1])}" if definite else "")]
            steps += _usub_quadratic_steps(expr, antiderivative, base, n, c, aq, bq)
            if definite:
                lo, hi = limits
                result_value = integrate(expr, (x, lo, hi))
                steps.append("For the definite integral, use F(x) = " + _d(antiderivative) + " (antiderivative without C).")
                steps.append("Evaluate F(b) − F(a) = F(" + _d(hi) + ") − F(" + _d(lo) + "):")
                steps.append("  = " + _d(result_value))
                answer = "∫(" + _d(expr) + ") dx from " + _d(lo) + " to " + _d(hi) + " = " + _d(result_value)
            else:
                answer = "∫(" + _d(expr) + ") dx = " + _d(antiderivative) + " + C"
            return {
                "equation": integrand_s + (" from " + _d(limits[0]) + " to " + _d(limits[1]) if definite else ""),
                "answer": answer,
                "steps": steps,
                "error": None,
            }

    try:
        if definite:
            a, b = limits
            antiderivative = integrate(expr, x)
            result_value = integrate(expr, (x, a, b))
        else:
            antiderivative = integrate(expr, x)
            result_value = antiderivative
    except Exception as e:
        return {
            "equation": integrand_s,
            "answer": "",
            "steps": [],
            "error": f"Integration failed: {e}",
        }

    steps = ["Given: ∫(" + _d(expr) + ") dx" + (f" from {_d(limits[0])} to {_d(limits[1])}" if definite else "")]

    if definite:
        steps.append("First find the antiderivative F(x) = ∫(" + _d(expr) + ") dx.")
        step_list = _integration_steps(expr, antiderivative, definite=False, lower=None, upper=None)
        # Drop the trailing "+ C" from antiderivative steps when we use it for definite
        steps.extend(s for s in step_list if s != "+ C" and not s.endswith("+ C"))
        steps.append("Antiderivative: F(x) = " + _d(antiderivative) + " + C. For definite integral we use F(x) = " + _d(antiderivative) + ".")
        steps.append("Evaluate F(b) - F(a) = F(" + _d(b) + ") - F(" + _d(a) + "):")
        steps.append("  = " + _d(result_value))
        answer = "∫(" + _d(expr) + ") dx from " + _d(a) + " to " + _d(b) + " = " + _d(result_value)
    else:
        step_list = _integration_steps(expr, antiderivative, definite=False, lower=None, upper=None)
        steps.extend(step_list)
        answer = "∫(" + _d(expr) + ") dx = " + _d(antiderivative) + " + C"

    return {
        "equation": integrand_s + (" from " + _d(limits[0]) + " to " + _d(limits[1]) if definite else ""),
        "answer": answer,
        "steps": steps,
        "error": None,
    }
