from typing import List, Tuple, Union


def _validate_inputs(x: List[Union[int, float]], y: List[Union[int, float]], degree: int) -> None:
    if not isinstance(x, list) or not isinstance(y, list):
        raise TypeError("x 和 y 必须是列表类型")
    if len(x) != len(y):
        raise ValueError(f"x 和 y 的长度必须相同，x长度={len(x)}, y长度={len(y)}")
    if len(x) == 0:
        raise ValueError("数据点不能为空")
    if not isinstance(degree, int):
        raise TypeError("阶数必须是整数")
    if degree < 0:
        raise ValueError("阶数不能为负数")
    if len(x) <= degree:
        raise ValueError(f"数据点数量({len(x)})必须大于多项式阶数({degree})")
    for i, val in enumerate(x):
        if not isinstance(val, (int, float)):
            raise TypeError(f"x 的第 {i} 个元素必须是数值类型")
    for i, val in enumerate(y):
        if not isinstance(val, (int, float)):
            raise TypeError(f"y 的第 {i} 个元素必须是数值类型")


def _solve_linear_system(A: List[List[float]], b: List[float]) -> List[float]:
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[pivot_row][col]) < 1e-12:
            raise ValueError("矩阵奇异，无法求解（可能存在共线性问题）")
        M[col], M[pivot_row] = M[pivot_row], M[col]
        
        pivot_val = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= pivot_val
        
        for row in range(n):
            if row != col:
                factor = M[row][col]
                for j in range(col, n + 1):
                    M[row][j] -= factor * M[col][j]
    
    return [M[i][n] for i in range(n)]


def polyfit(x: List[Union[int, float]], y: List[Union[int, float]], degree: int) -> Tuple[List[float], float]:
    _validate_inputs(x, y, degree)
    n = len(x)
    m = degree + 1
    
    X = [[0.0] * m for _ in range(n)]
    for i in range(n):
        xi = x[i]
        X[i][0] = 1.0
        for j in range(1, m):
            X[i][j] = X[i][j - 1] * xi
    
    XtX = [[0.0] * m for _ in range(m)]
    Xty = [0.0] * m
    for i in range(m):
        for j in range(m):
            s = 0.0
            for k in range(n):
                s += X[k][i] * X[k][j]
            XtX[i][j] = s
        s = 0.0
        for k in range(n):
            s += X[k][i] * y[k]
        Xty[i] = s
    
    coeffs = _solve_linear_system(XtX, Xty)
    coeffs = coeffs[::-1]
    
    y_mean = sum(y) / n
    ss_tot = sum((yi - y_mean) ** 2 for yi in y)
    
    def poly_eval(coeffs_desc: List[float], xi: float) -> float:
        result = 0.0
        for c in coeffs_desc:
            result = result * xi + c
        return result
    
    ss_res = sum((yi - poly_eval(coeffs, xi)) ** 2 for xi, yi in zip(x, y))
    
    r_squared = 1.0 - ss_res / ss_tot if abs(ss_tot) > 1e-12 else 0.0
    
    return coeffs, r_squared


def polyval(coeffs: List[float], x: Union[int, float]) -> float:
    if not isinstance(coeffs, list) or len(coeffs) == 0:
        raise ValueError("系数列表不能为空")
    for i, c in enumerate(coeffs):
        if not isinstance(c, (int, float)):
            raise TypeError(f"第 {i} 个系数必须是数值类型")
    if not isinstance(x, (int, float)):
        raise TypeError("x 必须是数值类型")
    result = 0.0
    for c in coeffs:
        result = result * x + c
    return result
