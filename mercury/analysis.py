"""Curve fitting, interpolation, descriptive statistics, FFT/IFFT."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from . import linalg
from .linalg import LinAlgError


class DataError(ValueError):
    pass


# ---------------------------------------------------------------------------
# Polynomial least-squares fitting
# ---------------------------------------------------------------------------

def polyfit(xs: Sequence[float], ys: Sequence[float], degree: int) -> Tuple[List[float], float]:
    """Fit polynomial y = c0 + c1 x + ... + cd x^d.

    Returns (coeffs ascending in degree, R^2).
    """
    if len(xs) != len(ys):
        raise DataError("polyfit: xs and ys must have equal length")
    n = len(xs)
    if degree < 0:
        raise DataError("polyfit: degree must be >= 0")
    if n < degree + 1:
        raise DataError("polyfit: need at least degree+1 points")
    # Build Vandermonde
    V = [[float(xs[i]) ** k for k in range(degree + 1)] for i in range(n)]
    Vt = linalg.transpose(V)
    A = linalg.matmul(Vt, V)
    b = linalg.matvec(Vt, [float(y) for y in ys])
    coeffs = linalg.solve(A, b)
    # R^2
    mean_y = sum(ys) / n
    ss_tot = sum((float(y) - mean_y) ** 2 for y in ys)
    ss_res = 0.0
    for i in range(n):
        yhat = sum(coeffs[k] * (xs[i] ** k) for k in range(degree + 1))
        ss_res += (ys[i] - yhat) ** 2
    if ss_tot == 0:
        r2 = 1.0 if ss_res == 0 else 0.0
    else:
        r2 = 1.0 - ss_res / ss_tot
    return coeffs, r2


def polyval(coeffs: Sequence[float], x: float) -> float:
    """Evaluate polynomial with ascending-degree coefficients via Horner."""
    result = 0.0
    for c in reversed(list(coeffs)):
        result = result * x + c
    return result


# ---------------------------------------------------------------------------
# Interpolation
# ---------------------------------------------------------------------------

def lagrange_interpolate(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    n = len(xs)
    if n != len(ys):
        raise DataError("lagrange: xs and ys must have equal length")
    if n == 0:
        raise DataError("lagrange: need at least one point")
    for i in range(n):
        for j in range(i + 1, n):
            if xs[i] == xs[j]:
                raise DataError("lagrange: duplicate x values")
    total = 0.0
    for i in range(n):
        num = 1.0
        den = 1.0
        for j in range(n):
            if i == j:
                continue
            num *= (x - xs[j])
            den *= (xs[i] - xs[j])
        total += ys[i] * num / den
    return total


class CubicSpline:
    """Natural cubic spline interpolant."""

    def __init__(self, xs: Sequence[float], ys: Sequence[float]):
        if len(xs) != len(ys):
            raise DataError("cubic_spline: xs and ys must have equal length")
        n = len(xs) - 1
        if n < 2:
            raise DataError("cubic_spline: need at least 3 points")
        # ensure sorted & unique
        idx = sorted(range(len(xs)), key=lambda k: xs[k])
        xs = [float(xs[i]) for i in idx]
        ys = [float(ys[i]) for i in idx]
        for i in range(len(xs) - 1):
            if xs[i] == xs[i + 1]:
                raise DataError("cubic_spline: duplicate x values")
        h = [xs[i + 1] - xs[i] for i in range(n)]
        # tridiagonal for second derivatives M[0..n] with M[0]=M[n]=0 (natural)
        # solve for interior M[1..n-1]
        size = n - 1
        if size == 0:
            # only 2 points -> linear; degenerate, but we required n>=2
            M = [0.0, 0.0]
        else:
            A = [[0.0] * size for _ in range(size)]
            rhs = [0.0] * size
            for i in range(1, n):
                row = i - 1
                A[row][row] = 2 * (h[i - 1] + h[i])
                if row - 1 >= 0:
                    A[row][row - 1] = h[i - 1]
                if row + 1 < size:
                    A[row][row + 1] = h[i]
                rhs[row] = 6 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1])
            M_int = linalg.solve(A, rhs)
            M = [0.0] + list(M_int) + [0.0]
        self.xs = xs
        self.ys = ys
        self.h = h
        self.M = M

    def __call__(self, x: float) -> float:
        xs = self.xs
        ys = self.ys
        h = self.h
        M = self.M
        # binary search for interval
        if x < xs[0] or x > xs[-1]:
            # extrapolate using nearest segment
            pass
        lo, hi = 0, len(xs) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if xs[mid] <= x:
                lo = mid
            else:
                hi = mid
        i = lo
        hi_h = h[i]
        a = (xs[i + 1] - x) / hi_h
        b = (x - xs[i]) / hi_h
        return (a * ys[i] + b * ys[i + 1]
                + ((a ** 3 - a) * M[i] + (b ** 3 - b) * M[i + 1]) * (hi_h ** 2) / 6.0)


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------

def describe(data: Sequence[float]) -> dict:
    if len(data) == 0:
        raise DataError("describe: empty data")
    xs = sorted(float(v) for v in data)
    n = len(xs)
    mean = sum(xs) / n
    variance = sum((v - mean) ** 2 for v in xs) / n  # population variance
    if n > 1:
        sample_var = sum((v - mean) ** 2 for v in xs) / (n - 1)
    else:
        sample_var = 0.0
    std = math.sqrt(variance)
    sample_std = math.sqrt(sample_var)

    def quantile(q: float) -> float:
        if n == 1:
            return xs[0]
        pos = q * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return xs[lo]
        frac = pos - lo
        return xs[lo] * (1 - frac) + xs[hi] * frac

    return {
        "count": n,
        "mean": mean,
        "variance": variance,
        "sample_variance": sample_var,
        "std": std,
        "sample_std": sample_std,
        "min": xs[0],
        "max": xs[-1],
        "median": quantile(0.5),
        "q1": quantile(0.25),
        "q3": quantile(0.75),
        "iqr": quantile(0.75) - quantile(0.25),
    }


# ---------------------------------------------------------------------------
# FFT / IFFT (radix-2 Cooley-Tukey, iterative)
# ---------------------------------------------------------------------------

def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _bit_reverse_indices(n: int) -> List[int]:
    bits = n.bit_length() - 1
    out = [0] * n
    for i in range(n):
        v = i
        r = 0
        for _ in range(bits):
            r = (r << 1) | (v & 1)
            v >>= 1
        out[i] = r
    return out


def fft(data: Sequence[complex]) -> List[complex]:
    n = len(data)
    if n == 0:
        raise DataError("fft: empty input")
    if not _is_pow2(n):
        raise DataError("fft: input length must be a power of 2")
    a = [complex(x) for x in data]
    rev = _bit_reverse_indices(n)
    for i in range(n):
        j = rev[i]
        if j > i:
            a[i], a[j] = a[j], a[i]
    size = 2
    while size <= n:
        half = size // 2
        theta = -2.0 * math.pi / size
        wn = complex(math.cos(theta), math.sin(theta))
        for start in range(0, n, size):
            w = complex(1.0, 0.0)
            for k in range(half):
                t = w * a[start + k + half]
                u = a[start + k]
                a[start + k] = u + t
                a[start + k + half] = u - t
                w *= wn
        size *= 2
    return a


def ifft(data: Sequence[complex]) -> List[complex]:
    n = len(data)
    if n == 0:
        raise DataError("ifft: empty input")
    if not _is_pow2(n):
        raise DataError("ifft: input length must be a power of 2")
    # IFFT by conjugating
    conj_in = [complex(x).conjugate() for x in data]
    y = fft(conj_in)
    return [(v.conjugate() / n) for v in y]
