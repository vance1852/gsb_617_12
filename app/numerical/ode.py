import math
from typing import Callable, Union, List, Tuple


class ODEError(Exception):
    pass


def _validate_scalar(x, name: str):
    if not isinstance(x, (int, float)):
        raise ODEError(f"{name} must be a scalar number")
    return float(x)


def _validate_vec(v, name: str):
    if not isinstance(v, list):
        raise ODEError(f"{name} must be a list")
    try:
        return [float(x) for x in v]
    except Exception:
        raise ODEError(f"{name} must contain numeric values")


def _vec_add(a: List[float], b: List[float]) -> List[float]:
    return [a[i] + b[i] for i in range(len(a))]


def _vec_scale(a: List[float], s: float) -> List[float]:
    return [x * s for x in a]


def rk4_single(f: Callable[[float, float], float], t0: float, y0: float, t_end: float, h: float) -> Tuple[List[float], List[float]]:
    t0 = _validate_scalar(t0, "t0")
    y0 = _validate_scalar(y0, "y0")
    t_end = _validate_scalar(t_end, "t_end")
    h = _validate_scalar(h, "h")
    if not callable(f):
        raise ODEError("f must be callable")
    if h <= 0:
        raise ODEError("Step size h must be positive")
    if t_end <= t0:
        raise ODEError("t_end must be greater than t0")
    n_steps = int(math.floor((t_end - t0) / h))
    t_list = [t0 + i * h for i in range(n_steps + 1)]
    y_list = [0.0] * (n_steps + 1)
    y_list[0] = y0
    for i in range(n_steps):
        ti = t_list[i]
        yi = y_list[i]
        k1 = h * f(ti, yi)
        k2 = h * f(ti + h/2, yi + k1/2)
        k3 = h * f(ti + h/2, yi + k2/2)
        k4 = h * f(ti + h, yi + k3)
        y_list[i+1] = yi + (k1 + 2*k2 + 2*k3 + k4) / 6
    return t_list, y_list


def rk4_system(f: Callable[[float, List[float]], List[float]], t0: float, y0: List[float], t_end: float, h: float) -> Tuple[List[float], List[List[float]]]:
    t0 = _validate_scalar(t0, "t0")
    t_end = _validate_scalar(t_end, "t_end")
    h = _validate_scalar(h, "h")
    y0 = _validate_vec(y0, "y0")
    if not callable(f):
        raise ODEError("f must be callable")
    if h <= 0:
        raise ODEError("Step size h must be positive")
    if t_end <= t0:
        raise ODEError("t_end must be greater than t0")
    n_eq = len(y0)
    test_out = f(t0, y0)
    if len(test_out) != n_eq:
        raise ODEError(f"f must return list of length {n_eq}")
    n_steps = int(math.floor((t_end - t0) / h))
    t_list = [t0 + i * h for i in range(n_steps + 1)]
    y_list = [[0.0]*n_eq for _ in range(n_steps + 1)]
    y_list[0] = y0[:]
    for i in range(n_steps):
        ti = t_list[i]
        yi = y_list[i]
        k1 = _vec_scale(f(ti, yi), h)
        k2 = _vec_scale(f(ti + h/2, _vec_add(yi, _vec_scale(k1, 0.5))), h)
        k3 = _vec_scale(f(ti + h/2, _vec_add(yi, _vec_scale(k2, 0.5))), h)
        k4 = _vec_scale(f(ti + h, _vec_add(yi, k3)), h)
        y_next = yi[:]
        for j in range(n_eq):
            y_next[j] += (k1[j] + 2*k2[j] + 2*k3[j] + k4[j]) / 6
        y_list[i+1] = y_next
    return t_list, y_list


def rk45_fehlberg(f: Callable[[float, float], float], t0: float, y0: float, t_end: float, tol: float = 1e-6, h_init: float = None, h_min: float = 1e-12, h_max: float = None) -> Tuple[List[float], List[float]]:
    t0 = _validate_scalar(t0, "t0")
    y0 = _validate_scalar(y0, "y0")
    t_end = _validate_scalar(t_end, "t_end")
    tol = _validate_scalar(tol, "tol")
    if not callable(f):
        raise ODEError("f must be callable")
    if tol <= 0:
        raise ODEError("Tolerance tol must be positive")
    if t_end <= t0:
        raise ODEError("t_end must be greater than t0")
    if h_init is None:
        h_init = (t_end - t0) / 100
    if h_max is None:
        h_max = (t_end - t0) / 10
    h_init = _validate_scalar(h_init, "h_init")
    h_min = _validate_scalar(h_min, "h_min")
    h_max = _validate_scalar(h_max, "h_max")
    if h_init <= 0 or h_min <= 0 or h_max <= 0:
        raise ODEError("Step sizes must be positive")
    a2, a3, a4, a5, a6 = 1/4, 3/8, 12/13, 1, 1/2
    b21 = 1/4
    b31, b32 = 3/32, 9/32
    b41, b42, b43 = 1932/2197, -7200/2197, 7296/2197
    b51, b52, b53, b54 = 439/216, -8, 3680/513, -845/4104
    b61, b62, b63, b64, b65 = -8/27, 2, -3544/2565, 1859/4104, -11/40
    c1, c3, c4, c5 = 25/216, 1408/2565, 2197/4104, -1/5
    dc1 = 16/135 - c1
    dc3 = 6656/12825 - c3
    dc4 = 28561/56430 - 2197/4104
    dc5 = -9/50 - c5
    dc6 = 2/55
    t_list = [t0]
    y_list = [y0]
    t = t0
    y = y0
    h = min(h_init, h_max)
    while t < t_end:
        if t + h > t_end:
            h = t_end - t
        k1 = h * f(t, y)
        k2 = h * f(t + a2*h, y + b21*k1)
        k3 = h * f(t + a3*h, y + b31*k1 + b32*k2)
        k4 = h * f(t + a4*h, y + b41*k1 + b42*k2 + b43*k3)
        k5 = h * f(t + a5*h, y + b51*k1 + b52*k2 + b53*k3 + b54*k4)
        k6 = h * f(t + a6*h, y + b61*k1 + b62*k2 + b63*k3 + b64*k4 + b65*k5)
        y4 = y + c1*k1 + c3*k3 + c4*k4 + c5*k5
        y5 = y + (c1+dc1)*k1 + (c3+dc3)*k3 + (c4+dc4)*k4 + (c5+dc5)*k5 + dc6*k6
        err = abs(y5 - y4)
        if err == 0:
            s = 5.0
        else:
            s = 0.84 * (tol * h / err) ** 0.25
        if err <= tol or h <= h_min:
            t += h
            y = y5
            t_list.append(t)
            y_list.append(y)
        h = min(max(s * h, h_min), h_max)
    return t_list, y_list
