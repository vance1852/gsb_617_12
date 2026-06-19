import math
from .errors import DimensionMismatchError, InvalidInputError
from .linalg import solve_linear, mat_zeros, mat_mult, mat_transpose


def mean(data):
    if not data:
        raise InvalidInputError("Data must be non-empty")
    return sum(data) / len(data)


def variance(data, sample=True):
    if not data:
        raise InvalidInputError("Data must be non-empty")
    n = len(data)
    if n < 2 and sample:
        raise InvalidInputError("Sample variance requires at least 2 data points")
    m = mean(data)
    s = sum((x - m) ** 2 for x in data)
    return s / (n - 1) if sample else s / n


def std(data, sample=True):
    return math.sqrt(variance(data, sample))


def median(data):
    if not data:
        raise InvalidInputError("Data must be non-empty")
    sorted_d = sorted(data)
    n = len(sorted_d)
    if n % 2 == 1:
        return sorted_d[n // 2]
    return (sorted_d[n//2 - 1] + sorted_d[n//2]) / 2.0


def quartiles(data):
    if not data:
        raise InvalidInputError("Data must be non-empty")
    sorted_d = sorted(data)
    n = len(sorted_d)
    def percentile(p):
        idx = p * (n - 1)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return sorted_d[lo]
        frac = idx - lo
        return sorted_d[lo] * (1 - frac) + sorted_d[hi] * frac
    q1 = percentile(0.25)
    q2 = percentile(0.50)
    q3 = percentile(0.75)
    return {'Q1': q1, 'Q2': q2, 'Q3': q3}


def descriptive_stats(data):
    if not data:
        raise InvalidInputError("Data must be non-empty")
    return {
        'count': len(data),
        'mean': mean(data),
        'variance_population': variance(data, sample=False),
        'variance_sample': variance(data, sample=True),
        'std_population': std(data, sample=False),
        'std_sample': std(data, sample=True),
        'min': min(data),
        'max': max(data),
        'median': median(data),
        'Q1': quartiles(data)['Q1'],
        'Q3': quartiles(data)['Q3'],
    }


def polynomial_fit(xs, ys, degree):
    n = len(xs)
    if n != len(ys):
        raise DimensionMismatchError(f"xs length {n} != ys length {len(ys)}")
    if degree < 0:
        raise InvalidInputError(f"Degree must be non-negative, got {degree}")
    if degree >= n:
        raise InvalidInputError(f"Degree {degree} must be less than number of points {n}")
    m = degree + 1
    X = [[xs[i]**j for j in range(m)] for i in range(n)]
    Xt = mat_transpose(X)
    XtX = mat_mult(Xt, X)
    Xty = [sum(Xt[k][i] * ys[i] for i in range(n)) for k in range(m)]
    try:
        coeffs = solve_linear(XtX, Xty)
    except Exception:
        raise InvalidInputError("Least squares system is singular")
    y_mean = mean(ys)
    ss_tot = sum((y - y_mean)**2 for y in ys)
    ss_res = sum((ys[i] - sum(coeffs[j] * xs[i]**j for j in range(m)))**2 for i in range(n))
    r_squared = 1.0 - ss_res / ss_tot if abs(ss_tot) > 1e-30 else 0.0
    return {'coefficients': coeffs[::-1], 'r_squared': r_squared, 'degree': degree}


def eval_polynomial(coeffs_high_to_low, x):
    result = 0.0
    for c in coeffs_high_to_low:
        result = result * x + c
    return result
