import math


class StatsError(Exception):
    pass


def mean(xs: list) -> float:
    n = len(xs)
    if n == 0:
        raise StatsError("数据不能为空")
    return sum(xs) / n


def variance(xs: list, sample: bool = True) -> float:
    n = len(xs)
    if n < 2:
        raise StatsError("计算方差至少需要2个数据点")
    mu = mean(xs)
    s = sum((x - mu) ** 2 for x in xs)
    return s / (n - 1 if sample else n)


def std(xs: list, sample: bool = True) -> float:
    return math.sqrt(variance(xs, sample))


def median(xs: list) -> float:
    n = len(xs)
    if n == 0:
        raise StatsError("数据不能为空")
    s = sorted(xs)
    if n % 2 == 1:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def quantile(xs: list, q: float) -> float:
    n = len(xs)
    if n == 0:
        raise StatsError("数据不能为空")
    if q < 0 or q > 1:
        raise StatsError("分位数必须在[0,1]")
    s = sorted(xs)
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    frac = pos - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def describe(xs: list, sample: bool = True) -> dict:
    n = len(xs)
    if n == 0:
        raise StatsError("数据不能为空")
    mu = mean(xs)
    var = variance(xs, sample) if n >= 2 else 0.0
    sd = math.sqrt(var) if n >= 2 else 0.0
    return {
        'n': n,
        'mean': mu,
        'variance': var,
        'std': sd,
        'min': min(xs),
        'max': max(xs),
        'median': median(xs),
        'q1': quantile(xs, 0.25),
        'q3': quantile(xs, 0.75)
    }
