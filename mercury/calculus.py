"""Numerical integration, root finding, ODE solvers, nonlinear systems."""

from __future__ import annotations

import math
from typing import Callable, List, Sequence, Tuple

from . import linalg
from .linalg import LinAlgError


class NumericError(ValueError):
    pass


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------

def trapezoid(f: Callable[[float], float], a: float, b: float, n: int = 1000) -> float:
    if n <= 0:
        raise NumericError("trapezoid: n must be > 0")
    if not math.isfinite(a) or not math.isfinite(b):
        raise NumericError("trapezoid: integration limits must be finite")
    if a == b:
        return 0.0
    h = (b - a) / n
    s = 0.5 * (f(a) + f(b))
    for i in range(1, n):
        s += f(a + i * h)
    return s * h


def simpson(f: Callable[[float], float], a: float, b: float, n: int = 1000) -> float:
    if n <= 0:
        raise NumericError("simpson: n must be > 0")
    if not math.isfinite(a) or not math.isfinite(b):
        raise NumericError("simpson: integration limits must be finite")
    if a == b:
        return 0.0
    if n % 2 == 1:
        n += 1  # simpson requires even subdivisions
    h = (b - a) / n
    s = f(a) + f(b)
    for i in range(1, n):
        x = a + i * h
        s += (4.0 if i % 2 == 1 else 2.0) * f(x)
    return s * h / 3.0


def _adaptive_simpson_rec(f, a, b, fa, fb, fc, S, tol, depth):
    c = 0.5 * (a + b)
    d = 0.5 * (a + c)
    e = 0.5 * (c + b)
    fd = f(d)
    fe = f(e)
    Sleft = (c - a) / 6.0 * (fa + 4 * fd + fc)
    Sright = (b - c) / 6.0 * (fc + 4 * fe + fb)
    if depth <= 0 or abs(Sleft + Sright - S) <= 15 * tol:
        return Sleft + Sright + (Sleft + Sright - S) / 15.0
    return (_adaptive_simpson_rec(f, a, c, fa, fc, fd, Sleft, tol / 2, depth - 1) +
            _adaptive_simpson_rec(f, c, b, fc, fb, fe, Sright, tol / 2, depth - 1))


def adaptive_simpson(f: Callable[[float], float], a: float, b: float,
                     tol: float = 1e-9, max_depth: int = 30) -> float:
    if tol <= 0:
        raise NumericError("adaptive_simpson: tol must be > 0")
    if not math.isfinite(a) or not math.isfinite(b):
        raise NumericError("adaptive_simpson: integration limits must be finite")
    if a == b:
        return 0.0
    fa = f(a)
    fb = f(b)
    c = 0.5 * (a + b)
    fc = f(c)
    S = (b - a) / 6.0 * (fa + 4 * fc + fb)
    return _adaptive_simpson_rec(f, a, b, fa, fb, fc, S, tol, max_depth)


# ---------------------------------------------------------------------------
# Root finding
# ---------------------------------------------------------------------------

def bisection(f: Callable[[float], float], a: float, b: float,
              tol: float = 1e-10, max_iter: int = 200) -> Tuple[float, bool, int]:
    if a == b:
        raise NumericError("bisection: a and b must differ")
    fa = f(a)
    fb = f(b)
    if fa == 0:
        return a, True, 0
    if fb == 0:
        return b, True, 0
    if fa * fb > 0:
        raise NumericError("bisection: f(a) and f(b) must have opposite signs")
    iters = 0
    lo, hi = (a, b) if a < b else (b, a)
    flo = f(lo)
    while iters < max_iter:
        iters += 1
        mid = 0.5 * (lo + hi)
        fmid = f(mid)
        if abs(fmid) < tol or 0.5 * (hi - lo) < tol:
            return mid, True, iters
        if flo * fmid < 0:
            hi = mid
        else:
            lo = mid
            flo = fmid
    return 0.5 * (lo + hi), False, iters


def newton(f: Callable[[float], float], x0: float,
           df: Callable[[float], float] = None,
           tol: float = 1e-10, max_iter: int = 100, h: float = 1e-6) -> Tuple[float, bool, int]:
    x = float(x0)
    for k in range(1, max_iter + 1):
        fx = f(x)
        if abs(fx) < tol:
            return x, True, k - 1
        if df is not None:
            dfx = df(x)
        else:
            dfx = (f(x + h) - f(x - h)) / (2 * h)
        if dfx == 0 or not math.isfinite(dfx):
            raise NumericError("newton: derivative is zero or non-finite")
        dx = fx / dfx
        x_new = x - dx
        if abs(x_new - x) < tol:
            return x_new, True, k
        x = x_new
    return x, False, max_iter


# ---------------------------------------------------------------------------
# ODE solvers
# ---------------------------------------------------------------------------

def rk4(f: Callable[[float, float], float], x0: float, y0: float,
        x_end: float, n: int = 100) -> List[Tuple[float, float]]:
    if n <= 0:
        raise NumericError("rk4: n must be > 0")
    h = (x_end - x0) / n
    if h == 0:
        raise NumericError("rk4: x_end must differ from x0")
    pts: List[Tuple[float, float]] = [(x0, y0)]
    x = x0
    y = y0
    for _ in range(n):
        k1 = f(x, y)
        k2 = f(x + 0.5 * h, y + 0.5 * h * k1)
        k3 = f(x + 0.5 * h, y + 0.5 * h * k2)
        k4 = f(x + h, y + h * k3)
        y = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        x = x + h
        pts.append((x, y))
    return pts


def rk4_system(f: Callable[[float, Sequence[float]], Sequence[float]],
               x0: float, y0: Sequence[float], x_end: float,
               n: int = 100) -> List[Tuple[float, List[float]]]:
    if n <= 0:
        raise NumericError("rk4_system: n must be > 0")
    h = (x_end - x0) / n
    if h == 0:
        raise NumericError("rk4_system: x_end must differ from x0")
    dim = len(y0)
    y = [float(v) for v in y0]
    x = x0
    pts: List[Tuple[float, List[float]]] = [(x, list(y))]
    for _ in range(n):
        k1 = list(f(x, y))
        ytmp = [y[i] + 0.5 * h * k1[i] for i in range(dim)]
        k2 = list(f(x + 0.5 * h, ytmp))
        ytmp = [y[i] + 0.5 * h * k2[i] for i in range(dim)]
        k3 = list(f(x + 0.5 * h, ytmp))
        ytmp = [y[i] + h * k3[i] for i in range(dim)]
        k4 = list(f(x + h, ytmp))
        y = [y[i] + h * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6.0 for i in range(dim)]
        x = x + h
        pts.append((x, list(y)))
    return pts


# Dormand-Prince RK45 (adaptive)
_DP_A = [
    [],
    [1 / 5],
    [3 / 40, 9 / 40],
    [44 / 45, -56 / 15, 32 / 9],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
    [35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
]
_DP_B5 = [35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0]
_DP_B4 = [5179 / 57600, 0.0, 7571 / 16695, 393 / 640, -92097 / 339200,
          187 / 2100, 1 / 40]
_DP_C = [0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0]


def rk45_adaptive(f: Callable[[float, Sequence[float]], Sequence[float]],
                  x0: float, y0: Sequence[float], x_end: float,
                  rtol: float = 1e-6, atol: float = 1e-9,
                  h_init: float = None, max_steps: int = 100000) -> List[Tuple[float, List[float]]]:
    if rtol <= 0 or atol <= 0:
        raise NumericError("rk45_adaptive: tolerances must be > 0")
    direction = 1.0 if x_end > x0 else -1.0
    if x_end == x0:
        raise NumericError("rk45_adaptive: x_end must differ from x0")
    dim = len(y0)
    y = [float(v) for v in y0]
    x = float(x0)
    if h_init is None:
        h = (x_end - x0) / 100.0
    else:
        h = h_init * direction
    pts: List[Tuple[float, List[float]]] = [(x, list(y))]
    steps = 0
    while (direction > 0 and x < x_end) or (direction < 0 and x > x_end):
        steps += 1
        if steps > max_steps:
            raise NumericError("rk45_adaptive: max_steps exceeded")
        # Don't overshoot
        if (direction > 0 and x + h > x_end) or (direction < 0 and x + h < x_end):
            h = x_end - x
        # Compute stages
        K: List[List[float]] = []
        for s in range(7):
            ytmp = list(y)
            for j in range(s):
                a = _DP_A[s][j]
                if a == 0.0:
                    continue
                kj = K[j]
                for i in range(dim):
                    ytmp[i] += h * a * kj[i]
            K.append(list(f(x + _DP_C[s] * h, ytmp)))
        # Solutions
        y5 = list(y)
        y4 = list(y)
        for s in range(7):
            b5 = _DP_B5[s]
            b4 = _DP_B4[s]
            ks = K[s]
            for i in range(dim):
                y5[i] += h * b5 * ks[i]
                y4[i] += h * b4 * ks[i]
        # Error estimate
        err = 0.0
        for i in range(dim):
            sc = atol + rtol * max(abs(y[i]), abs(y5[i]))
            diff = (y5[i] - y4[i]) / sc
            err += diff * diff
        err = math.sqrt(err / dim)
        if err <= 1.0 or abs(h) < 1e-14:
            x = x + h
            y = y5
            pts.append((x, list(y)))
            # increase step
            if err == 0:
                factor = 5.0
            else:
                factor = 0.9 * err ** (-1.0 / 5.0)
                factor = max(0.2, min(5.0, factor))
            h *= factor
        else:
            factor = 0.9 * err ** (-1.0 / 5.0)
            factor = max(0.1, factor)
            h *= factor
    return pts


# ---------------------------------------------------------------------------
# Multivariate Newton for nonlinear systems
# ---------------------------------------------------------------------------

def newton_system(F: Callable[[Sequence[float]], Sequence[float]],
                  x0: Sequence[float],
                  J: Callable[[Sequence[float]], Sequence[Sequence[float]]] = None,
                  tol: float = 1e-10, max_iter: int = 100,
                  h: float = 1e-6) -> Tuple[List[float], bool, int]:
    n = len(x0)
    x = [float(v) for v in x0]
    for k in range(1, max_iter + 1):
        fx = list(F(x))
        if len(fx) != n:
            raise NumericError("newton_system: F output dim must equal input dim")
        norm_f = math.sqrt(sum(v * v for v in fx))
        if norm_f < tol:
            return x, True, k - 1
        if J is not None:
            Jx = [list(row) for row in J(x)]
        else:
            # Forward differences
            Jx = [[0.0] * n for _ in range(n)]
            for j in range(n):
                xj_old = x[j]
                x[j] = xj_old + h
                fxh = list(F(x))
                x[j] = xj_old
                for i in range(n):
                    Jx[i][j] = (fxh[i] - fx[i]) / h
        try:
            dx = linalg.solve(Jx, [-v for v in fx])
        except LinAlgError as exc:
            raise NumericError(f"newton_system: Jacobian singular ({exc})")
        x_new = [x[i] + dx[i] for i in range(n)]
        step = math.sqrt(sum(d * d for d in dx))
        x = x_new
        if step < tol:
            return x, True, k
    return x, False, max_iter
