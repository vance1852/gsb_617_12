import math
from .linalg import solve_linear, mat_zeros, LinAlgError


class InterpError(Exception):
    pass


def lagrange(xs: list, ys: list, x_eval: list) -> list:
    n = len(xs)
    if n != len(ys):
        raise InterpError("x和y长度不一致")
    if n < 1:
        raise InterpError("至少需要一个点")
    seen = set()
    for xi in xs:
        if xi in seen:
            raise InterpError(f"重复的结点 x={xi}")
        seen.add(xi)
    result = []
    for x in x_eval:
        s = 0.0
        for i in range(n):
            term = ys[i]
            for j in range(n):
                if i != j:
                    denom = xs[i] - xs[j]
                    if abs(denom) < 1e-300:
                        raise InterpError("结点重复")
                    term *= (x - xs[j]) / denom
            s += term
        result.append(s)
    return result


def natural_cubic_spline(xs: list, ys: list, x_eval: list) -> list:
    n = len(xs)
    if n != len(ys):
        raise InterpError("x和y长度不一致")
    if n < 2:
        raise InterpError("三次样条至少需要2个点")
    for i in range(n - 1):
        if xs[i] >= xs[i + 1]:
            raise InterpError("x必须严格递增")
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    alpha = [0.0] * n
    for i in range(1, n - 1):
        alpha[i] = 3.0 / h[i] * (ys[i + 1] - ys[i]) - 3.0 / h[i - 1] * (ys[i] - ys[i - 1])
    l = [0.0] * n
    mu = [0.0] * n
    z = [0.0] * n
    l[0] = 1.0
    for i in range(1, n - 1):
        l[i] = 2.0 * (xs[i + 1] - xs[i - 1]) - h[i - 1] * mu[i - 1]
        if abs(l[i]) < 1e-300:
            raise InterpError("样条计算奇异")
        mu[i] = h[i] / l[i]
        z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i]
    l[n - 1] = 1.0
    c = [0.0] * n
    b = [0.0] * (n - 1)
    d = [0.0] * (n - 1)
    for j in range(n - 2, -1, -1):
        c[j] = z[j] - mu[j] * c[j + 1]
        b[j] = (ys[j + 1] - ys[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0
        d[j] = (c[j + 1] - c[j]) / (3.0 * h[j])
    result = []
    for x in x_eval:
        if x <= xs[0]:
            idx = 0
        elif x >= xs[-1]:
            idx = n - 2
        else:
            idx = 0
            for i in range(n - 1):
                if xs[i] <= x <= xs[i + 1]:
                    idx = i
                    break
        dx = x - xs[idx]
        y = ys[idx] + b[idx] * dx + c[idx] * dx * dx + d[idx] * dx * dx * dx
        result.append(y)
    return result
