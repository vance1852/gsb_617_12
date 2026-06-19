import math
from typing import Callable, List, Tuple


class RootFinderError(Exception):
    pass


def bisection(f, a, b, tol=1e-8, max_iter=100):
    if not callable(f):
        raise RootFinderError("f must be a callable function")
    if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
        raise RootFinderError("Interval bounds must be finite numbers")
    if tol <= 0:
        raise RootFinderError("Tolerance must be positive")
    if max_iter <= 0:
        raise RootFinderError("max_iter must be positive")
    fa = f(a)
    fb = f(b)
    if math.isnan(fa) or math.isnan(fb):
        raise RootFinderError("Function returned NaN at interval bounds")
    if fa * fb > 0:
        raise RootFinderError("f(a) and f(b) must have opposite signs")
    if abs(fa) < tol:
        return True, 0, a
    if abs(fb) < tol:
        return True, 0, b
    n = 0
    while n < max_iter:
        c = (a + b) / 2.0
        fc = f(c)
        n += 1
        if abs(fc) < tol or (b - a) / 2.0 < tol:
            return True, n, c
        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc
    return False, n, (a + b) / 2.0


def _numerical_derivative(f, x, h=1e-8):
    return (f(x + h) - f(x - h)) / (2 * h)


def newton(f, x0, tol=1e-8, max_iter=100, h=1e-8):
    if not callable(f):
        raise RootFinderError("f must be a callable function")
    if math.isnan(x0) or math.isinf(x0):
        raise RootFinderError("Initial guess must be a finite number")
    if tol <= 0:
        raise RootFinderError("Tolerance must be positive")
    if max_iter <= 0:
        raise RootFinderError("max_iter must be positive")
    if h <= 0:
        raise RootFinderError("Derivative step h must be positive")
    x = x0
    fx = f(x)
    if math.isnan(fx):
        raise RootFinderError("Function returned NaN at initial guess")
    if abs(fx) < tol:
        return True, 0, x
    for n in range(1, max_iter + 1):
        fpx = _numerical_derivative(f, x, h)
        if abs(fpx) < 1e-300:
            return False, n, x
        dx = fx / fpx
        x_new = x - dx
        fx_new = f(x_new)
        if math.isnan(fx_new):
            return False, n, x_new
        if abs(fx_new) < tol or abs(dx) < tol:
            return True, n, x_new
        x = x_new
        fx = fx_new
    return False, max_iter, x


def _jacobian(f, x, h=1e-8):
    n = len(x)
    fx = f(x)
    J = [[0.0] * n for _ in range(n)]
    for j in range(n):
        x_plus = x[:]
        x_minus = x[:]
        x_plus[j] += h
        x_minus[j] -= h
        fx_plus = f(x_plus)
        fx_minus = f(x_minus)
        for i in range(n):
            J[i][j] = (fx_plus[i] - fx_minus[i]) / (2 * h)
    return J


def _solve_linear_system(A, b):
    n = len(b)
    aug = [row[:] + [b[i]] for i, row in enumerate(A)]
    for i in range(n):
        pivot_row = i
        max_val = abs(aug[i][i])
        for k in range(i + 1, n):
            if abs(aug[k][i]) > max_val:
                max_val = abs(aug[k][i])
                pivot_row = k
        if abs(aug[pivot_row][i]) < 1e-300:
            raise RootFinderError("Singular Jacobian matrix")
        aug[i], aug[pivot_row] = aug[pivot_row], aug[i]
        pivot_val = aug[i][i]
        for j in range(i, n + 1):
            aug[i][j] /= pivot_val
        for k in range(n):
            if k != i and abs(aug[k][i]) > 0:
                factor = aug[k][i]
                for j in range(i, n + 1):
                    aug[k][j] -= factor * aug[i][j]
    return [row[n] for row in aug]


def newton_system(f, x0, tol=1e-8, max_iter=100, h=1e-8):
    if not callable(f):
        raise RootFinderError("f must be a callable function")
    if not isinstance(x0, list) or len(x0) == 0:
        raise RootFinderError("Initial guess must be a non-empty list")
    for xi in x0:
        if math.isnan(xi) or math.isinf(xi):
            raise RootFinderError("Initial guess must contain finite numbers")
    if tol <= 0:
        raise RootFinderError("Tolerance must be positive")
    if max_iter <= 0:
        raise RootFinderError("max_iter must be positive")
    if h <= 0:
        raise RootFinderError("Jacobian step h must be positive")
    x = x0[:]
    fx = f(x)
    if any(math.isnan(fi) for fi in fx):
        raise RootFinderError("Function returned NaN at initial guess")
    residual = math.sqrt(sum(fi * fi for fi in fx))
    if residual < tol:
        return True, 0, x[:]
    for n in range(1, max_iter + 1):
        J = _jacobian(f, x, h)
        try:
            dx = _solve_linear_system(J, [-fi for fi in fx])
        except RootFinderError:
            return False, n, x[:]
        x_new = [x[i] + dx[i] for i in range(len(x))]
        fx_new = f(x_new)
        if any(math.isnan(fi) for fi in fx_new):
            return False, n, x_new
        residual_new = math.sqrt(sum(fi * fi for fi in fx_new))
        dx_norm = math.sqrt(sum(di * di for di in dx))
        if residual_new < tol or dx_norm < tol:
            return True, n, x_new
        x = x_new
        fx = fx_new
        residual = residual_new
    return False, max_iter, x[:]
