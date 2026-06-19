import math
from .parser import compile_expression
from .errors import InvalidIntervalError, ConvergenceError, InvalidInputError


def _ensure_callable(f_or_expr, var_name='x'):
    if callable(f_or_expr):
        return f_or_expr
    fn, vf = compile_expression(f_or_expr)
    if len(vf) == 0:
        return lambda x: fn({var_name: x})
    vname = next(iter(vf))
    return lambda x, vn=vname: fn({vn: x})


def trapezoidal(f, a, b, n=1000):
    if a >= b:
        raise InvalidIntervalError(f"Lower bound a={a} must be less than upper bound b={b}")
    if n < 1:
        raise InvalidInputError(f"Number of intervals n must be >= 1, got {n}")
    f = _ensure_callable(f)
    h = (b - a) / n
    total = 0.5 * (f(a) + f(b))
    for i in range(1, n):
        total += f(a + i * h)
    return total * h


def simpson(f, a, b, n=1000):
    if a >= b:
        raise InvalidIntervalError(f"Lower bound a={a} must be less than upper bound b={b}")
    if n < 2:
        raise InvalidInputError(f"Number of intervals n must be >= 2, got {n}")
    if n % 2 != 0:
        n += 1
    f = _ensure_callable(f)
    h = (b - a) / n
    total = f(a) + f(b)
    for i in range(1, n):
        x = a + i * h
        coef = 4.0 if i % 2 == 1 else 2.0
        total += coef * f(x)
    return total * h / 3.0


def _simpson_recursive(f, a, b, fa, fb, fc, whole, tol, depth, max_depth):
    c = (a + b) / 2.0
    h = b - a
    d = (a + c) / 2.0
    e = (c + b) / 2.0
    fd = f(d)
    fe = f(e)
    left = (h / 12.0) * (fa + 4.0 * fd + fc)
    right = (h / 12.0) * (fc + 4.0 * fe + fb)
    diff = left + right - whole
    if depth >= max_depth:
        return left + right + diff / 15.0
    if abs(diff) <= 15.0 * tol:
        return left + right + diff / 15.0
    tol_half = tol / 2.0
    ileft = _simpson_recursive(f, a, c, fa, fc, fd, left, tol_half, depth + 1, max_depth)
    iright = _simpson_recursive(f, c, b, fc, fb, fe, right, tol_half, depth + 1, max_depth)
    return ileft + iright


def adaptive_simpson(f, a, b, tol=1e-8, max_depth=30):
    if a >= b:
        raise InvalidIntervalError(f"Lower bound a={a} must be less than upper bound b={b}")
    if tol <= 0:
        raise InvalidInputError(f"Tolerance must be positive, got {tol}")
    f = _ensure_callable(f)
    fa = f(a)
    fb = f(b)
    c = (a + b) / 2.0
    fc = f(c)
    h = b - a
    whole = (h / 6.0) * (fa + 4.0 * fc + fb)
    result = _simpson_recursive(f, a, b, fa, fb, fc, whole, tol, 0, max_depth)
    return result
