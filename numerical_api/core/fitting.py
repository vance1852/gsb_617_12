import math
from .linalg import least_squares, mat_zeros


class FitError(Exception):
    pass


def polyfit(xs: list, ys: list, degree: int) -> dict:
    n = len(xs)
    if n != len(ys):
        raise FitError("x和y长度不一致")
    if degree < 0:
        raise FitError("阶数必须>=0")
    if n <= degree:
        raise FitError(f"数据点数量({n})必须大于阶数({degree})")
    A = mat_zeros(n, degree + 1)
    for i in range(n):
        xi = xs[i]
        val = 1.0
        for j in range(degree + 1):
            A[i][j] = val
            val *= xi
    coeffs = least_squares(A, ys)
    y_mean = sum(ys) / n
    ss_tot = sum((yi - y_mean) ** 2 for yi in ys)
    ss_res = 0.0
    y_fit = []
    for i in range(n):
        xi = xs[i]
        p = 0.0
        for j in range(degree, -1, -1):
            p = p * xi + coeffs[j]
        y_fit.append(p)
        ss_res += (ys[i] - p) ** 2
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 1e-30 else 1.0
    return {
        'coefficients': coeffs,
        'r_squared': r_squared,
        'y_fitted': y_fit,
        'degree': degree
    }
