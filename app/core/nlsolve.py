import math
from .parser import compile_expression
from .errors import ConvergenceError, DimensionMismatchError, InvalidInputError, SingularMatrixError
from .linalg import solve_linear, mat_zeros, mat_vec_mult, vec_norm, vec_sub


def _make_system(fns_expr, n):
    fns = []
    for expr in fns_expr:
        fn, vf = compile_expression(expr)
        fns.append(fn)
    def eval_system(x_vec):
        d = {}
        names = ['x', 'y', 'z', 'w', 'u', 'v']
        for i, xi in enumerate(x_vec):
            d[f'x{i}'] = xi
            if i < len(names):
                d[names[i]] = xi
        return [f(d) for f in fns]
    return eval_system


def _finite_diff_jacobian(F, x, h=1e-8):
    n = len(x)
    fx = F(x)
    J = mat_zeros(n, n)
    for j in range(n):
        xh = x[:]
        xh[j] += h
        fxh = F(xh)
        for i in range(n):
            J[i][j] = (fxh[i] - fx[i]) / h
    return J, fx


def multivariate_newton(fns_expr, x0, tol=1e-10, max_iter=100, h=1e-8):
    n = len(x0)
    if len(fns_expr) != n:
        raise DimensionMismatchError(f"Number of equations {len(fns_expr)} != number of variables {n}")
    if tol <= 0:
        raise InvalidInputError("Tolerance must be positive")
    F = _make_system(fns_expr, n)
    x = [float(xi) for xi in x0]
    J, fx = _finite_diff_jacobian(F, x, h)
    if vec_norm(fx) < tol:
        return {'root': x, 'converged': True, 'iterations': 0, 'residual': vec_norm(fx)}
    for it in range(1, max_iter + 1):
        try:
            dx = solve_linear(J, [-fi for fi in fx])
        except SingularMatrixError:
            raise ConvergenceError(f"Jacobian is singular at iteration {it}")
        x_new = [x[i] + dx[i] for i in range(n)]
        J_new, fx_new = _finite_diff_jacobian(F, x_new, h)
        if vec_norm(fx_new) < tol or vec_norm(dx) < tol:
            return {'root': x_new, 'converged': True, 'iterations': it, 'residual': vec_norm(fx_new)}
        x = x_new
        J = J_new
        fx = fx_new
    raise ConvergenceError(f"Multivariate Newton did not converge within {max_iter} iterations")
