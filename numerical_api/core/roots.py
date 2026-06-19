import math
from .linalg import solve_linear, mat_zeros, mat_vec_mul, LinAlgError


class RootError(Exception):
    pass


def bisect(f, a: float, b: float, tol: float = 1e-10, max_iter: int = 100) -> dict:
    fa = f(a)
    fb = f(b)
    if fa * fb > 0:
        raise RootError("二分法要求区间端点函数值异号")
    if abs(fa) < tol:
        return {'root': a, 'converged': True, 'iterations': 0, 'fval': fa}
    if abs(fb) < tol:
        return {'root': b, 'converged': True, 'iterations': 0, 'fval': fb}
    for it in range(max_iter):
        c = 0.5 * (a + b)
        fc = f(c)
        if abs(fc) < tol or abs(b - a) < tol:
            return {'root': c, 'converged': True, 'iterations': it + 1, 'fval': fc}
        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc
    return {'root': 0.5 * (a + b), 'converged': False, 'iterations': max_iter, 'fval': f(0.5 * (a + b))}


def newton(f, x0: float, fprime=None, tol: float = 1e-10, max_iter: int = 100, h: float = 1e-7) -> dict:
    x = float(x0)
    if fprime is None:
        def fprime(xv):
            return (f(xv + h) - f(xv - h)) / (2.0 * h)
    for it in range(max_iter):
        fx = f(x)
        if abs(fx) < tol:
            return {'root': x, 'converged': True, 'iterations': it, 'fval': fx}
        fpx = fprime(x)
        if abs(fpx) < 1e-300:
            raise RootError("牛顿法遇到导数为零")
        dx = -fx / fpx
        x = x + dx
        if abs(dx) < tol:
            return {'root': x, 'converged': True, 'iterations': it + 1, 'fval': f(x)}
    return {'root': x, 'converged': False, 'iterations': max_iter, 'fval': f(x)}


def numerical_jacobian(f, x: list, h: float = 1e-7) -> list:
    n = len(x)
    J = mat_zeros(n, n)
    fx = f(x)
    for j in range(n):
        xh = x[:]
        xh[j] += h
        fxh = f(xh)
        for i in range(n):
            J[i][j] = (fxh[i] - fx[i]) / h
    return J


def newton_system(f, x0: list, tol: float = 1e-10, max_iter: int = 100, h: float = 1e-7) -> dict:
    x = [float(xi) for xi in x0]
    n = len(x)
    for it in range(max_iter):
        fx = f(x)
        norm_fx = math.sqrt(sum(fxi ** 2 for fxi in fx))
        if norm_fx < tol:
            return {'root': x, 'converged': True, 'iterations': it, 'fval': fx}
        J = numerical_jacobian(f, x, h)
        try:
            dx = solve_linear(J, [-fxi for fxi in fx])
        except LinAlgError:
            raise RootError("多元牛顿法雅可比矩阵奇异")
        x = [x[i] + dx[i] for i in range(n)]
        norm_dx = math.sqrt(sum(dxi ** 2 for dxi in dx))
        if norm_dx < tol:
            return {'root': x, 'converged': True, 'iterations': it + 1, 'fval': f(x)}
    return {'root': x, 'converged': False, 'iterations': max_iter, 'fval': f(x)}
