"""Bounded arithmetic tool and observation cap (verbatim logic from the campaign's runtime/tools.py)."""
import ast
import math
import operator

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}


def calculate(expression):
    if len(expression) > 256: raise ValueError("Expression too long")
    try: tree = ast.parse(expression, mode="eval")
    except SyntaxError as e: raise ValueError("Invalid arithmetic") from e
    if sum(1 for _ in ast.walk(tree)) > 64: raise ValueError("Expression too complex")

    def visit(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float): value = n.value
        elif isinstance(n, ast.UnaryOp) and type(n.op) in (ast.UAdd, ast.USub):
            value = visit(n.operand) * (1 if isinstance(n.op, ast.UAdd) else -1)
        elif isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            try: value = _OPS[type(n.op)](visit(n.left), visit(n.right))
            except ArithmeticError as e: raise ValueError("Arithmetic error") from e
        else: raise ValueError("Only bounded arithmetic is allowed")
        if not math.isfinite(value) or abs(value) > 1e15: raise ValueError("Numeric range exceeded")
        return value
    return str(visit(tree.body))


def bounded_observation(value, limit):
    if len(value.encode()) > limit: raise ValueError("Tool observation exceeds declared cap")
    return value
