import math
from typing import Callable, Tuple


class IntegrationError(Exception):
    pass


def _validate_inputs(f, a, b, n):
    if not callable(f):
        raise IntegrationError("f must be a callable function")
    if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
        raise IntegrationError("Integration limits must be finite numbers")
    if not isinstance(n, int) or n <= 0:
        raise IntegrationError("Number of steps must be a positive integer")
    if a == b:
        return 0.0
    return None


def trapezoidal(f, a, b, n):
    result = _validate_inputs(f, a, b, n)
    if result is not None:
        return result
    if n % 2 != 0:
        n += 1
    h = (b - a) / n
    s = 0.5 * (f(a) + f(b))
    for i in range(1, n):
        s += f(a + i * h)
    return s * h


def simpson(f, a, b, n):
    result = _validate_inputs(f, a, b, n)
    if result is not None:
        return result
    if n % 2 != 0:
        n += 1
    h = (b - a) / n
    s = f(a) + f(b)
    for i in range(1, n):
        x = a + i * h
        if i % 2 == 0:
            s += 2 * f(x)
        else:
            s += 4 * f(x)
    return s * h / 3.0


def _adaptive_simpson_recursive(f, a, b, eps, s, fa, fb, fc, depth, max_depth):
    c = (a + b) / 2.0
    h = b - a
    d = (a + c) / 2.0
    e = (c + b) / 2.0
    fd = f(d)
    fe = f(e)
    sleft = (h / 12.0) * (fa + 4 * fd + fc)
    sright = (h / 12.0) * (fc + 4 * fe + fb)
    s2 = sleft + sright
    if depth >= max_depth:
        return s2 + (s2 - s) / 15.0
    if abs(s2 - s) <= 15 * eps:
        return s2 + (s2 - s) / 15.0
    return (
        _adaptive_simpson_recursive(f, a, c, eps / 2.0, sleft, fa, fc, fd, depth + 1, max_depth)
        + _adaptive_simpson_recursive(f, c, b, eps / 2.0, sright, fc, fb, fe, depth + 1, max_depth)
    )


def adaptive_simpson(f, a, b, tol=1e-8, max_depth=50):
    if not callable(f):
        raise IntegrationError("f must be a callable function")
    if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
        raise IntegrationError("Integration limits must be finite numbers")
    if tol <= 0:
        raise IntegrationError("Tolerance must be positive")
    if max_depth <= 0:
        raise IntegrationError("max_depth must be positive")
    if a == b:
        return 0.0
    fa = f(a)
    fb = f(b)
    c = (a + b) / 2.0
    fc = f(c)
    h = b - a
    s = (h / 6.0) * (fa + 4 * fc + fb)
    result = _adaptive_simpson_recursive(f, a, b, tol, s, fa, fb, fc, 0, max_depth)
    if math.isnan(result) or math.isinf(result):
        raise IntegrationError("Integration failed: result is not finite")
    return result
