"""
Algebra (Quadratic) solver using SymPy.
Produces step-by-step: standard form, factorization or quadratic formula, roots.
"""
from __future__ import annotations

import re

from sympy import Expr, Mul, expand, factor, simplify, solve
from sympy.abc import x
from sympy.parsing.sympy_parser import (
    implicit_multiplication,
    parse_expr,
    standard_transformations,
)


def _normalize_equation_string(s: str) -> str:
    s = s.strip()
    s = s.replace("²", "**2").replace("³", "**3")
    s = re.sub(r"\^(\d+)", r"**\1", s)
    return s


def _parse_equation(s: str) -> Expr:
    """Parse equation string to SymPy expression (LHS - RHS, so we want = 0)."""
    s = _normalize_equation_string(s)
    transforms = standard_transformations + (implicit_multiplication,)
    if "=" in s:
        lhs, rhs = s.split("=", 1)
        lhs = parse_expr(lhs.strip(), transformations=transforms)
        rhs = parse_expr(rhs.strip(), transformations=transforms)
        return lhs - rhs
    return parse_expr(s, transformations=transforms)


def _expr_to_display(expr: Expr) -> str:
    return str(expr).replace("**", "^").replace("I", "i")


def solve_quadratic(equation: str) -> dict:
    """
    Solve quadratic equation and return equation, answer, and steps.
    equation: e.g. "x^2 + 5x + 6 = 0" or "x**2 + 5*x + 6"
    Returns: {"equation": str, "answer": str, "steps": [str], "error": str | None}
    """
    try:
        poly = _parse_equation(equation)
        poly = poly.expand()
        if poly.has(x) and poly.as_poly(x) is not None:
            p = poly.as_poly(x)
            if p is None or p.degree() != 2:
                return {
                    "equation": equation,
                    "answer": "",
                    "steps": [],
                    "error": "Expression is not a quadratic in x. Only equations of form ax² + bx + c = 0 are supported.",
                }
        else:
            return {
                "equation": equation,
                "answer": "",
                "steps": [],
                "error": "Could not parse as a quadratic equation in x.",
            }
    except Exception as e:
        return {
            "equation": equation,
            "answer": "",
            "steps": [],
            "error": f"Invalid equation or parse error: {e}",
        }

    steps = []
    eq_display = _normalize_equation_string(equation)
    steps.append(f"Given equation: {eq_display}")

    # Standard form: poly = 0 (poly is already LHS - RHS)
    steps.append("Rewrite in standard form: " + _expr_to_display(poly) + " = 0")

    # Try factorization (if it factors nicely over integers); otherwise quadratic formula
    fac = factor(poly)
    used_quadratic_formula = False
    if fac != poly and isinstance(fac, Mul) and fac.has(x):
        steps.append("Factorising: " + _expr_to_display(fac) + " = 0")
        steps.append("Applying zero-product property.")
    else:
        # Quadratic formula path: show formula, a,b,c, discriminant, then roots
        used_quadratic_formula = True
        steps.append("Using quadratic formula: x = (-b ± √(b² - 4ac)) / (2a)")
        p = poly.as_poly(x)
        coef = p.all_coeffs()  # [a, b, c] for ax² + bx + c
        a, b, c = coef[0], coef[1], coef[2]
        steps.append("With a = " + _expr_to_display(a) + ", b = " + _expr_to_display(b) + ", c = " + _expr_to_display(c) + ":")
        disc = simplify(b * b - 4 * a * c)
        steps.append("Discriminant Δ = b² - 4ac = " + _expr_to_display(disc))

    roots = solve(poly, x)
    reals = [r for r in roots if r.is_real]

    if reals:
        if len(reals) == 1:
            steps.append("Root: x = " + _expr_to_display(reals[0]))
            answer = f"x = {_expr_to_display(reals[0])}"
        else:
            steps.append("Roots: x = " + ", ".join(_expr_to_display(r) for r in reals))
            answer = "x = " + ", ".join(_expr_to_display(r) for r in reals)
    else:
        if used_quadratic_formula:
            steps.append("Δ < 0 ⇒ no real roots.")
        else:
            steps.append("No real roots.")
        if roots:
            steps.append("Complex roots: x = " + ", ".join(_expr_to_display(r) for r in roots))
            answer = "x = " + ", ".join(_expr_to_display(r) for r in roots) + " (complex)"
        else:
            answer = "No real roots."

    return {
        "equation": eq_display,
        "answer": answer,
        "steps": steps,
        "error": None,
    }
