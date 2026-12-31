"""
Utilities written as equations, such as "a_air + b_cost*gc_air".

The text is parsed, never run as Python code: only names, numbers,
arithmetic and the functions below are understood.
"""
import ast

import numpy as np

from .data import to_float_array
from .util import name_hint

FUNCTIONS = {"log": np.log, "exp": np.exp, "sqrt": np.sqrt, "abs": np.abs}
OPERATORS = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: np.divide,
    ast.Pow: np.power,
}


def parse(text):
    """Returns text as a tree. Raises ValueError if it is not understood."""
    if not isinstance(text, str):
        raise ValueError(f"write it as text, not {text!r}")
    if not text.strip():
        raise ValueError('it is empty. Write "0" if the utility is zero')
    try:
        tree = ast.parse(" ".join(text.split()), mode="eval").body
    except SyntaxError as error:
        hint = ""
        if "=" in text:
            hint = ". Write only what comes after the ="
        raise ValueError(
            f"can't read {text!r}: {error.msg}{hint}. Names can have "
            "letters, digits and _ only, and every product needs a *"
        ) from None
    _check(tree)
    return tree


def _check(node):
    if isinstance(node, ast.Name):
        return
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        _check(node.left)
        _check(node.right)
        return
    if isinstance(node, ast.UnaryOp) and isinstance(
        node.op, (ast.UAdd, ast.USub)
    ):
        _check(node.operand)
        return
    text = ast.unparse(node)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitXor):
        raise ValueError(f"write a power with **, not ^: '{text}'")
    if isinstance(node, ast.Call):
        name = ast.unparse(node.func)
        if name not in FUNCTIONS:
            raise ValueError(
                f"'{text}' uses {name_hint(name, FUNCTIONS)}. The functions "
                f"are {list(FUNCTIONS)}, and every product needs a *"
            )
        if len(node.args) != 1 or node.keywords:
            raise ValueError(f"'{text}': {name} takes one value")
        _check(node.args[0])
        return
    raise ValueError(
        f"'{text}' is not allowed. Use names, numbers, + - * / ** and "
        f"{list(FUNCTIONS)}"
    )


def names(tree):
    """The names in a tree, in the order written, without functions."""
    if isinstance(tree, ast.Name):
        return [tree.id]
    if isinstance(tree, ast.Call):
        return names(tree.args[0])
    return [n for part in ast.iter_child_nodes(tree) for n in names(part)]


def sign(tree):
    """-1 if a minus or a negative number is in front of the rest, or 1."""
    if isinstance(tree, ast.UnaryOp):
        minus = isinstance(tree.op, ast.USub)
        return sign(tree.operand) * (-1 if minus else 1)
    if isinstance(tree, ast.BinOp):
        if isinstance(tree.op, (ast.Mult, ast.Div)):
            return sign(tree.left) * sign(tree.right)
    return 1


def evaluate(text, df):
    """
    The value of an expression of columns for each row of df, as a float
    array. log(0) gives -inf, for the caller to report.
    """

    def value(node):
        if isinstance(node, ast.Name):
            return to_float_array(df[[node.id]])[:, 0]
        if isinstance(node, ast.Constant):
            return np.float64(node.value)
        if isinstance(node, ast.Call):
            return FUNCTIONS[node.func.id](value(node.args[0]))
        if isinstance(node, ast.UnaryOp):
            sign = -1.0 if isinstance(node.op, ast.USub) else 1.0
            return sign * value(node.operand)
        return OPERATORS[type(node.op)](value(node.left), value(node.right))

    with np.errstate(all="ignore"):
        return np.array(np.broadcast_to(value(parse(text)), len(df)))


def terms(tree, columns):
    """
    Splits a utility into terms with one coefficient each. Names in columns
    are data; the others are coefficients.

    Returns a list of (coefficient, text): what the coefficient is multiplied
    by, as an expression of columns, or None for a constant.
    """
    found = []
    for coef, factor in _expand(tree, set(columns)):
        text = None if factor is None else ast.unparse(factor)
        if coef is None:
            if text in ("0", "0.0"):
                continue
            raise ValueError(
                f"'{text}' needs a coefficient, such as b*{_grouped(factor)}."
                + (" It has only columns of the data" if names(factor) else "")
            )
        if (coef, text) in found:
            term = coef if text is None else f"{coef}*{_grouped(factor)}"
            raise ValueError(f"'{term}' is there twice")
        found.append((coef, text))
    return found


def _grouped(factor):
    """factor as text that can follow a *."""
    return ast.unparse(_product(ast.Name("b"), factor))[4:]


def _product(left, right):
    if left is None or right is None:
        return left or right
    return ast.BinOp(left, ast.Mult(), right)


def _expand(node, columns):
    """List of (coefficient or None, tree that multiplies it or None)."""

    def coefs(part):
        return [n for n in names(part) if n not in columns]

    def refuse(what, part):
        hints = ", ".join(name_hint(n, columns) for n in coefs(part))
        raise ValueError(
            f"'{ast.unparse(node)}' has {what}: {hints}. A name that is not "
            "a column of the data is a coefficient"
        )

    if not coefs(node):
        return [(None, node)]
    if isinstance(node, ast.Name):
        return [(node.id, None)]
    if isinstance(node, ast.Call):
        refuse(f"a coefficient inside {node.func.id}", node)
    if isinstance(node, ast.UnaryOp):
        inner = _expand(node.operand, columns)
        if isinstance(node.op, ast.UAdd):
            return inner
        return [(c, _negative(factor)) for c, factor in inner]
    left, right = _expand(node.left, columns), _expand(node.right, columns)
    if isinstance(node.op, ast.Add):
        return left + right
    if isinstance(node.op, ast.Sub):
        return left + [(c, _negative(factor)) for c, factor in right]
    if isinstance(node.op, ast.Pow):
        refuse("a coefficient in a power", node)
    if isinstance(node.op, ast.Div):
        if coefs(node.right):
            refuse("a coefficient under a division sign", node.right)
        return [
            (c, ast.BinOp(factor or ast.Constant(1), ast.Div(), node.right))
            for c, factor in left
        ]
    if coefs(node.left) and coefs(node.right):
        refuse("two coefficients in one product", node)
    return [
        (c1 or c2, _product(f1, f2)) for c1, f1 in left for c2, f2 in right
    ]


def _negative(factor):
    return ast.UnaryOp(ast.USub(), factor or ast.Constant(1))
