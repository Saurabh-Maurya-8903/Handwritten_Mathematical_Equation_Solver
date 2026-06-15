"""
Basic (arithmetic) solver: +, −, ×, ÷ with operator precedence and step-by-step.
"""
from __future__ import annotations

import re
import math


def _normalize(s: str) -> str:
    s = s.strip()
    s = s.replace("\u00d7", "*").replace("\u00f7", "/")  # × → *, ÷ → /
    s = s.replace("\u2212", "-")  # − (Unicode minus) → -
    s = s.replace("√", "sqrt")
    return s


def _tokenize(s: str) -> list:
    """
    Tokenize arithmetic: numbers (int/float), '+', '-', '*', '/', '(', ')'.
    Handles unary minus: -3, -(3+2) → 0 - 3, 0 - (3+2).
    """
    s = _normalize(s)
    if "=" in s:
        s = s.split("=", 1)[0].strip()
    tokens = []
    i = 0
    n = len(s)
    unary_ok = True  # after start, '(', or an operator



    def read_number() -> int | float:
        nonlocal i
        start = i
        if i < n and s[i] == "." and i + 1 < n and s[i + 1].isdigit():
            i += 1
            while i < n and s[i].isdigit():
                i += 1
            return float(s[start:i])
        if i < n and s[i].isdigit():
            while i < n and (s[i].isdigit() or s[i] == "."):
                i += 1
            raw = s[start:i]
            return int(raw) if "." not in raw else float(raw)
        return None

    while i < n:
        while i < n and s[i] in " \t":
            i += 1
        if i >= n:
            break
        # ---- ROOT (sqrt) ----
        if s.startswith("sqrt", i):
            tokens.append("sqrt")
            unary_ok = True
            i += 4
        if s[i] == "(":
            tokens.append("(")
            unary_ok = True
            i += 1
        elif s[i] == ")":
            tokens.append(")")
            unary_ok = False
            i += 1
        elif s[i] == "+":
            tokens.append("+")
            unary_ok = True
            i += 1
        elif s[i] == "-":
            if unary_ok:  
                tokens.append(0)
                tokens.append("-")
                unary_ok = False
            else:
                tokens.append("-")
                unary_ok = True
            i += 1
        elif s[i] in "*/^":
            tokens.append(s[i])
            unary_ok = True
            i += 1
        else:
            num = read_number()
            if num is not None:
                tokens.append(num)
                unary_ok = False
            else:
                raise ValueError(f"Invalid character at position {i}: {repr(s[i:i+1])}")

    return tokens


def _fmt(n: int | float) -> str:
    """Format number: int if whole, else float rounded to 10 decimals."""
    if isinstance(n, float) and n == int(n):
        return str(int(n))
    if isinstance(n, float):
        return str(round(n, 10))
    return str(n)


def _display_op(op: str) -> str:
    return "×" if op == "*" else "÷" if op == "/" else "^" if op == "^" else op


def _format_expr(tokens: list) -> str:
    """Turn token list into a readable string (× and ÷ for display)."""
    parts = []
    for t in tokens:
        if t == "*":
            parts.append("×")
        elif t == "/":
            parts.append("÷")
        elif isinstance(t, (int, float)):
            parts.append(_fmt(t))
        else:
            parts.append(str(t))
    return " ".join(parts)


def _eval_no_parens(tokens: list) -> tuple[int | float, list[str]]:
    """
    Evaluate a flat list (no parentheses).
    Order: powers (^), then * /, then + -
    """
    steps = []
    t = list(tokens)

    # ---- ROOTS ----
    i = 0
    while i < len(t) - 1:
        if t[i] == "sqrt" and isinstance(t[i + 1], (int, float)):
            a = t[i + 1]
            if a < 0:
                raise ValueError("Square root of negative number")
            res = math.sqrt(a)
            steps.append("√" + _fmt(a) + " = " + _fmt(res))
            t = t[:i] + [res] + t[i + 2:]
        else:
            i += 1

    # ---- POWERS (right to left) ----
    i = len(t) - 2
    while i > 0:
        if t[i] == "^" and isinstance(t[i - 1], (int, float)) and isinstance(t[i + 1], (int, float)):
            a, b = t[i - 1], t[i + 1]
            res = a ** b
            steps.append(_fmt(a) + " ^ " + _fmt(b) + " = " + _fmt(res))
            t = t[: i - 1] + [res] + t[i + 2 :]
            i = len(t) - 2  # restart (right associativity)
        else:
            i -= 1

    # ---- MULTIPLY & DIVIDE (left to right) ----
    while True:
        found = False
        for i in range(1, len(t) - 1):
            if t[i] == "*" and isinstance(t[i - 1], (int, float)) and isinstance(t[i + 1], (int, float)):
                a, b = t[i - 1], t[i + 1]
                res = a * b
                steps.append(_fmt(a) + " × " + _fmt(b) + " = " + _fmt(res))
                t = t[: i - 1] + [res] + t[i + 2 :]
                found = True
                break
            if t[i] == "/" and isinstance(t[i - 1], (int, float)) and isinstance(t[i + 1], (int, float)):
                a, b = t[i - 1], t[i + 1]
                if b == 0:
                    raise ValueError("Division by zero")
                res = a / b
                steps.append(_fmt(a) + " ÷ " + _fmt(b) + " = " + _fmt(res))
                t = t[: i - 1] + [res] + t[i + 2 :]
                found = True
                break
        if not found:
            break

    # ---- ADD & SUBTRACT (left to right) ----
    while len(t) > 1:
        for i in range(1, len(t) - 1):
            if t[i] == "+" and isinstance(t[i - 1], (int, float)) and isinstance(t[i + 1], (int, float)):
                a, b = t[i - 1], t[i + 1]
                res = a + b
                steps.append(_fmt(a) + " + " + _fmt(b) + " = " + _fmt(res))
                t = t[: i - 1] + [res] + t[i + 2 :]
                break
            if t[i] == "-" and isinstance(t[i - 1], (int, float)) and isinstance(t[i + 1], (int, float)):
                a, b = t[i - 1], t[i + 1]
                res = a - b
                steps.append(_fmt(a) + " − " + _fmt(b) + " = " + _fmt(res))
                t = t[: i - 1] + [res] + t[i + 2 :]
                break
        else:
            break

    if len(t) != 1:
        raise ValueError("Invalid expression")

    return t[0], steps



def _eval_with_steps(tokens: list) -> tuple[int | float, list[str]]:
    """Evaluate token list. Resolve innermost parentheses first, then * and /, then + and -. Returns (value, steps)."""
    steps = []
    t = list(tokens)

    # Resolve innermost parentheses
    while "(" in t:
        j = t.index(")")
        i = j - 1
        while i >= 0 and t[i] != "(":
            i -= 1
        if i < 0:
            raise ValueError("Unbalanced parentheses")
        inner = t[i + 1 : j]
        val, inner_steps = _eval_no_parens(inner)
        steps.extend(inner_steps)
        steps.append("(" + _format_expr(inner) + ") = " + _fmt(val))
        t = t[:i] + [val] + t[j + 1 :]

    val, op_steps = _eval_no_parens(t)
    steps.extend(op_steps)
    return val, steps


def solve_basic(equation: str) -> dict:
    """
    Evaluate arithmetic: +, −, ×, ÷ with precedence. Step-by-step.
    Supports: 3 + 5 * 2, (6+2)/4, 10 - 3 - 2, -3 + 4, .5 * 2
    If '=' present, only the LHS is evaluated.
    """
    try:
        norm = _normalize(equation)
        if "=" in equation:
            norm = norm.split("=", 1)[0].strip()
        if not norm or not re.search(r"[\d.]", norm):
            return {
                "equation": equation,
                "answer": "",
                "steps": [],
                "error": "Please enter an arithmetic expression (e.g. 3 + 5 × 2).",
            }
        tokens = _tokenize(equation)
        if not tokens:
            return {
                "equation": equation,
                "answer": "",
                "steps": [],
                "error": "Could not parse expression.",
            }
        value, steps = _eval_with_steps(tokens)
        eq_display = _format_expr(_tokenize(equation))
        all_steps = ["Given: " + eq_display] + steps
        return {
            "equation": eq_display,
            "answer": "= " + _fmt(value),
            "steps": all_steps,
            "error": None,
        }
    except ValueError as e:
        return {
            "equation": equation,
            "answer": "",
            "steps": [],
            "error": str(e),
        }
    except Exception as e:
        return {
            "equation": equation,
            "answer": "",
            "steps": [],
            "error": f"Could not evaluate: {e}",
        }
