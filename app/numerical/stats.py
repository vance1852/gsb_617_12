from typing import List, Tuple, Union


def _validate_data(data: List[Union[int, float]]) -> None:
    if not isinstance(data, list):
        raise TypeError("数据必须是列表类型")
    if len(data) == 0:
        raise ValueError("数据列表不能为空")
    for i, x in enumerate(data):
        if not isinstance(x, (int, float)):
            raise TypeError(f"数据元素必须是数值类型，第 {i} 个元素是 {type(x).__name__}")


def mean(data: List[Union[int, float]]) -> float:
    _validate_data(data)
    return sum(data) / len(data)


def variance(data: List[Union[int, float]], population: bool = True) -> float:
    _validate_data(data)
    n = len(data)
    if n == 1 and not population:
        raise ValueError("样本方差计算需要至少2个数据点")
    mu = mean(data)
    ss = sum((x - mu) ** 2 for x in data)
    return ss / n if population else ss / (n - 1)


def std(data: List[Union[int, float]], population: bool = True) -> float:
    return variance(data, population) ** 0.5


def max(data: List[Union[int, float]]) -> Union[int, float]:
    _validate_data(data)
    result = data[0]
    for x in data[1:]:
        if x > result:
            result = x
    return result


def min(data: List[Union[int, float]]) -> Union[int, float]:
    _validate_data(data)
    result = data[0]
    for x in data[1:]:
        if x < result:
            result = x
    return result


def median(data: List[Union[int, float]]) -> float:
    _validate_data(data)
    sorted_data = sorted(data)
    n = len(sorted_data)
    mid = n // 2
    if n % 2 == 1:
        return float(sorted_data[mid])
    else:
        return (sorted_data[mid - 1] + sorted_data[mid]) / 2.0


def quartiles(data: List[Union[int, float]]) -> Tuple[float, float]:
    _validate_data(data)
    sorted_data = sorted(data)
    n = len(sorted_data)
    
    def _percentile(sorted_list: List[Union[int, float]], p: float) -> float:
        k = (len(sorted_list) - 1) * p
        f = int(k)
        c = k - f
        if f + 1 < len(sorted_list):
            return sorted_list[f] * (1 - c) + sorted_list[f + 1] * c
        return float(sorted_list[f])
    
    q1 = _percentile(sorted_data, 0.25)
    q3 = _percentile(sorted_data, 0.75)
    return float(q1), float(q3)


def describe(data: List[Union[int, float]], population: bool = True) -> dict:
    _validate_data(data)
    q1, q3 = quartiles(data)
    return {
        "count": len(data),
        "mean": mean(data),
        "variance": variance(data, population),
        "std": std(data, population),
        "min": min(data),
        "max": max(data),
        "median": median(data),
        "Q1": q1,
        "Q3": q3,
        "IQR": q3 - q1,
    }
