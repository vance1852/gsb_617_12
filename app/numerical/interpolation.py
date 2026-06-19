import math
from typing import Union, List
from . import linalg


class InterpolationError(Exception):
    pass


def _validate_inputs(x: List[float], y: List[float]):
    if not isinstance(x, list) or not isinstance(y, list):
        raise InterpolationError("x and y must be lists")
    if len(x) != len(y):
        raise InterpolationError("x and y must have the same length")
    if len(x) < 2:
        raise InterpolationError("At least 2 data points required")
    try:
        x = [float(v) for v in x]
        y = [float(v) for v in y]
    except Exception:
        raise InterpolationError("x and y must contain numeric values")
    pairs = sorted(zip(x, y))
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    for i in range(1, len(xs)):
        if abs(xs[i] - xs[i-1]) < 1e-15:
            raise InterpolationError("x values must be strictly unique")
    return xs, ys


def _to_list(xq: Union[float, List[float]]) -> List[float]:
    if isinstance(xq, (int, float)):
        return [float(xq)], True
    if isinstance(xq, list):
        try:
            return [float(v) for v in xq], False
        except Exception:
            raise InterpolationError("x_query must contain numeric values")
    raise InterpolationError("x_query must be a scalar or list")


def lagrange_interpolate(x: List[float], y: List[float], x_query: Union[float, List[float]]) -> Union[float, List[float]]:
    xs, ys = _validate_inputs(x, y)
    xq, scalar = _to_list(x_query)
    n = len(xs)
    yq = []
    for xi in xq:
        total = 0.0
        for i in range(n):
            term = ys[i]
            for j in range(n):
                if i != j:
                    denom = xs[i] - xs[j]
                    term = term * (xi - xs[j]) / denom
            total += term
        yq.append(total)
    return yq[0] if scalar else yq


def natural_cubic_spline(x: List[float], y: List[float], x_query: Union[float, List[float]]) -> Union[float, List[float]]:
    xs, ys = _validate_inputs(x, y)
    xq, scalar = _to_list(x_query)
    n = len(xs)
    h = [xs[i+1] - xs[i] for i in range(n-1)]
    A = [[0.0]*n for _ in range(n)]
    rhs = [0.0]*n
    A[0][0] = 1.0
    A[-1][-1] = 1.0
    for i in range(1, n-1):
        A[i][i-1] = h[i-1]
        A[i][i] = 2.0 * (h[i-1] + h[i])
        A[i][i+1] = h[i]
        rhs[i] = 3.0 * ((ys[i+1] - ys[i])/h[i] - (ys[i] - ys[i-1])/h[i-1])
    M = linalg.solve(A, rhs)
    yq = []
    for xi in xq:
        if xi < xs[0] - 1e-12 or xi > xs[-1] + 1e-12:
            raise InterpolationError(f"Query point {xi} outside interpolation range [{xs[0]}, {xs[-1]}]")
        idx = 0
        for i in range(n-1):
            if xs[i] <= xi <= xs[i+1] + 1e-12:
                idx = i
                break
        hi = h[idx]
        a = ys[idx]
        b_coeff = (ys[idx+1] - ys[idx])/hi - hi*(2*M[idx] + M[idx+1])/3.0
        c = M[idx]
        d_coeff = (M[idx+1] - M[idx])/(3.0 * hi)
        dx = xi - xs[idx]
        val = a + b_coeff*dx + c*dx*dx + d_coeff*dx*dx*dx
        yq.append(val)
    return yq[0] if scalar else yq
