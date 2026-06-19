import math
from .errors import InvalidInputError, DuplicateNodesError, DimensionMismatchError
from .linalg import solve_tridiagonal, mat_zeros, solve_linear, mat_vec_mult, mat_identity


def _check_points(xs, ys):
    n = len(xs)
    if n < 2:
        raise InvalidInputError("Need at least 2 points")
    if len(ys) != n:
        raise DimensionMismatchError(f"xs length {n} != ys length {len(ys)}")
    for i in range(1, n):
        if xs[i] <= xs[i-1]:
            raise InvalidInputError("x values must be strictly increasing")
    for i in range(1, n):
        if abs(xs[i] - xs[i-1]) < 1e-15:
            raise DuplicateNodesError("Duplicate x values found")
    return n


def lagrange_interpolate(xs, ys, x_eval):
    n = _check_points(xs, ys)
    if isinstance(x_eval, (list, tuple)):
        return [_lagrange_single(xs, ys, x, n) for x in x_eval]
    return _lagrange_single(xs, ys, x_eval, n)


def _lagrange_single(xs, ys, x, n):
    total = 0.0
    for i in range(n):
        term = ys[i]
        for j in range(n):
            if i != j:
                denom = xs[i] - xs[j]
                if abs(denom) < 1e-15:
                    raise DuplicateNodesError("Duplicate nodes in Lagrange interpolation")
                term *= (x - xs[j]) / denom
        total += term
    return total


def natural_cubic_spline(xs, ys, x_eval):
    n = _check_points(xs, ys)
    if n < 3:
        raise InvalidInputError("Natural cubic spline requires at least 3 points")
    h = [xs[i+1] - xs[i] for i in range(n-1)]
    alpha = [0.0] * (n - 1)
    for i in range(1, n-1):
        alpha[i] = (3.0/h[i])*(ys[i+1]-ys[i]) - (3.0/h[i-1])*(ys[i]-ys[i-1])
    l_diag = [1.0] + [0.0]*(n-2) + [1.0]
    mu = [0.0]*n
    z = [0.0]*n
    for i in range(1, n-1):
        l_diag[i] = 2.0*(xs[i+1]-xs[i-1]) - h[i-1]*mu[i-1]
        mu[i] = h[i]/l_diag[i]
        z[i] = (alpha[i] - h[i-1]*z[i-1])/l_diag[i]
    c = [0.0]*n
    b = [0.0]*(n-1)
    d = [0.0]*(n-1)
    for j in range(n-2, -1, -1):
        c[j] = z[j] - mu[j]*c[j+1]
        b[j] = (ys[j+1]-ys[j])/h[j] - h[j]*(c[j+1]+2.0*c[j])/3.0
        d[j] = (c[j+1]-c[j])/(3.0*h[j])
    a = ys[:-1]
    if isinstance(x_eval, (list, tuple)):
        return [_spline_eval(xs, a, b, c, d, n, x) for x in x_eval]
    return _spline_eval(xs, a, b, c, d, n, x_eval)


def _spline_eval(xs, a, b, c, d, n, x):
    for i in range(n-1):
        if xs[i] <= x <= xs[i+1] or (i == n-2 and xs[i] <= x <= xs[i+1] + 1e-15):
            dx = x - xs[i]
            return a[i] + b[i]*dx + c[i]*dx*dx + d[i]*dx*dx*dx
    if x < xs[0]:
        dx = x - xs[0]
        return a[0] + b[0]*dx + c[0]*dx*dx + d[0]*dx*dx*dx
    dx = x - xs[-2]
    return a[-1] + b[-1]*dx + c[-2]*dx*dx + d[-1]*dx*dx*dx
