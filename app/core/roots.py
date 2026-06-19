import math
from .parser import compile_expression
from .errors import ConvergenceError, InvalidIntervalError, InvalidInputError


def _ensure_callable(f_or_expr, var_name='x'):
    if callable(f_or_expr):
        return f_or_expr
    fn, vf = compile_expression(f_or_expr)
    if len(vf) == 0:
        return lambda x: fn({var_name: x})
    vname = next(iter(vf))
    return lambda x, vn=vname: fn({vn: x})


def bisection(f, a, b, tol=1e-10, max_iter=100):
    if a >= b:
        raise InvalidIntervalError(f"a={a} must be less than b={b}")
    if tol <= 0:
        raise InvalidInputError(f"Tolerance must be positive, got {tol}")
    f = _ensure_callable(f)
    fa = f(a)
    fb = f(b)
    if abs(fa) < tol:
        return {'root': a, 'converged': True, 'iterations': 0, 'f_value': fa}
    if abs(fb) < tol:
        return {'root': b, 'converged': True, 'iterations': 0, 'f_value': fb}
    if fa * fb > 0:
        raise InvalidIntervalError(
            f"f(a)={fa} and f(b)={fb} have the same sign; bisection requires sign change"
        )
    for it in range(1, max_iter + 1):
        c = (a + b) / 2.0
        fc = f(c)
        if abs(fc) < tol or (b - a) / 2.0 < tol:
            return {'root': c, 'converged': True, 'iterations': it, 'f_value': fc}
        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc
    raise ConvergenceError(f"Bisection did not converge within {max_iter} iterations")


def newton(f, x0, tol=1e-10, max_iter=100, h=1e-7):
    if tol <= 0:
        raise InvalidInputError(f"Tolerance must be positive, got {tol}")
    if h <= 0:
        raise InvalidInputError(f"Step size h must be positive, got {h}")
    f = _ensure_callable(f)
    x = float(x0)
    fx = f(x)
    if abs(fx) < tol:
        return {'root': x, 'converged': True, 'iterations': 0, 'f_value': fx}
    for it in range(1, max_iter + 1):
        fxph = f(x + h)
        fpx = (fxph - fx) / h
        if abs(fpx) < 1e-300:
            raise ConvergenceError(f"Newton method: derivative near zero at x={x}")
        x_new = x - fx / fpx
        fx_new = f(x_new)
        if abs(fx_new) < tol or abs(x_new - x) < tol:
            return {'root': x_new, 'converged': True, 'iterations': it, 'f_value': fx_new}
        x = x_new
        fx = fx_new
    raise ConvergenceError(f"Newton method did not converge within {max_iter} iterations")
