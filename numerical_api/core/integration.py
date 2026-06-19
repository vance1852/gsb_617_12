import math


class IntegrationError(Exception):
    pass


def trapezoidal(f, a: float, b: float, n: int = 1000) -> float:
    if n < 1:
        raise IntegrationError("分段数n必须>=1")
    if a == b:
        return 0.0
    if a > b:
        return -trapezoidal(f, b, a, n)
    h = (b - a) / n
    s = 0.5 * (f(a) + f(b))
    for i in range(1, n):
        s += f(a + i * h)
    return s * h


def simpson(f, a: float, b: float, n: int = 1000) -> float:
    if n < 2 or n % 2 != 0:
        raise IntegrationError("辛普森法n必须为正偶数")
    if a == b:
        return 0.0
    if a > b:
        return -simpson(f, b, a, n)
    h = (b - a) / n
    s = f(a) + f(b)
    for i in range(1, n):
        x = a + i * h
        if i % 2 == 0:
            s += 2.0 * f(x)
        else:
            s += 4.0 * f(x)
    return s * h / 3.0


def adaptive_simpson(f, a: float, b: float, tol: float = 1e-8, max_depth: int = 30) -> tuple:
    def recurse(a, b, fa, fb, fc, whole, depth, err):
        c = 0.5 * (a + b)
        d = 0.5 * (a + c)
        e = 0.5 * (c + b)
        fd = f(d)
        fe = f(e)
        left = (c - a) / 6.0 * (fa + 4.0 * fd + fc)
        right = (b - c) / 6.0 * (fc + 4.0 * fe + fb)
        new_val = left + right
        if depth >= max_depth:
            return new_val, err + abs(new_val - whole), depth + 1
        if abs(new_val - whole) <= 15.0 * tol:
            return new_val + (new_val - whole) / 15.0, err + abs(new_val - whole), depth + 1
        lval, lerr, ldepth = recurse(a, c, fa, fc, fd, left, depth + 1, err)
        rval, rerr, rdepth = recurse(c, b, fc, fb, fe, right, depth + 1, err)
        return lval + rval, lerr + rerr, max(ldepth, rdepth)

    if a == b:
        return 0.0, 0.0, 0
    reversed_flg = False
    if a > b:
        a, b = b, a
        reversed_flg = True
    c = 0.5 * (a + b)
    fa, fb, fc = f(a), f(b), f(c)
    whole = (b - a) / 6.0 * (fa + 4.0 * fc + fb)
    val, err, depth = recurse(a, b, fa, fb, fc, whole, 0, 0.0)
    if reversed_flg:
        val = -val
    return val, err, depth
