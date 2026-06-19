import math
from .parser import compile_expression
from .errors import InvalidInputError, ConvergenceError, DimensionMismatchError


def _get_vars(fn, vf, x, y, multi=False):
    if multi:
        d = {'x': x}
        for i, yv in enumerate(y):
            d[f'y{i}'] = yv
            if len(y) <= 3:
                names = ['y', 'z', 'w']
                if i < len(names):
                    d[names[i]] = yv
        return d
    return {'x': x, 'y': y}


def _make_ode_fn(expr_str, system=False, n_eq=1):
    fn, vf = compile_expression(expr_str)
    if system:
        return lambda x, y: _eval_system(fn, vf, x, y, n_eq)
    return lambda x, y: fn({'x': x, 'y': y})


def _eval_system(fn, vf, x, y, n_eq):
    d = {'x': x}
    for i in range(n_eq):
        d[f'y{i}'] = y[i]
    names = ['y', 'z', 'w']
    for i in range(min(n_eq, len(names))):
        d[names[i]] = y[i]
    val = fn(d)
    return val


def _make_system_fns(expr_list, n_eq):
    fns = []
    vfs = []
    for expr in expr_list:
        fn, vf = compile_expression(expr)
        fns.append(fn)
        vfs.append(vf)
    def system(x, y):
        d = {'x': x}
        names = ['y', 'z', 'w']
        for i in range(n_eq):
            d[f'y{i}'] = y[i]
            if i < len(names):
                d[names[i]] = y[i]
        return [fn(d) for fn in fns]
    return system


def rk4(f_expr, x0, y0, x_end, n_steps, system=False, n_eq=1):
    if n_steps < 1:
        raise InvalidInputError(f"n_steps must be >= 1, got {n_steps}")
    if x_end == x0:
        raise InvalidInputError("x_end must differ from x0")
    if system:
        if not isinstance(y0, list):
            raise DimensionMismatchError("For systems, y0 must be a list")
        if len(y0) != n_eq:
            raise DimensionMismatchError(f"y0 length {len(y0)} != n_eq {n_eq}")
        f = _make_system_fns(f_expr if isinstance(f_expr, list) else [f_expr] * n_eq, n_eq)
    else:
        f = lambda x, y: _make_ode_fn(f_expr)(x, y)
    h = (x_end - x0) / n_steps
    xs = [x0]
    if system:
        ys = [y0[:]]
    else:
        ys = [float(y0)]
    x = float(x0)
    if system:
        y = y0[:]
    else:
        y = float(y0)
    for _ in range(n_steps):
        if system:
            k1 = f(x, y)
            k2 = f(x + h/2, [y[j] + h/2 * k1[j] for j in range(n_eq)])
            k3 = f(x + h/2, [y[j] + h/2 * k2[j] for j in range(n_eq)])
            k4 = f(x + h, [y[j] + h * k3[j] for j in range(n_eq)])
            y = [y[j] + h/6 * (k1[j] + 2*k2[j] + 2*k3[j] + k4[j]) for j in range(n_eq)]
        else:
            k1 = f(x, y)
            k2 = f(x + h/2, y + h/2 * k1)
            k3 = f(x + h/2, y + h/2 * k2)
            k4 = f(x + h, y + h * k3)
            y = y + h/6 * (k1 + 2*k2 + 2*k3 + k4)
        x = x + h
        xs.append(x)
        ys.append(y[:] if system else y)
    return {'x': xs, 'y': ys, 'n_steps': n_steps}


_DP_A = [
    [],
    [1/5],
    [3/40, 9/40],
    [44/45, -56/15, 32/9],
    [19372/6561, -25360/2187, 64448/6561, -212/729],
    [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656],
    [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84],
]
_DP_C = [0, 1/5, 3/10, 4/5, 8/9, 1, 1]
_DP_B5 = [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84, 0]
_DP_B4 = [5179/57600, 0, 7571/16695, 393/640, -92097/339200, 187/2100, 1/40]


def _rk45_step(f, x, y, h, n_eq):
    k = []
    for i in range(7):
        xi = x + _DP_C[i] * h
        yi = [y[j] for j in range(n_eq)]
        for j in range(i):
            aij = _DP_A[i][j] if j < len(_DP_A[i]) else 0
            for m in range(n_eq):
                yi[m] += h * aij * k[j][m]
        ki = f(xi, yi)
        k.append(ki)
    y5 = [y[j] + h * sum(_DP_B5[m] * k[m][j] for m in range(7)) for j in range(n_eq)]
    y4 = [y[j] + h * sum(_DP_B4[m] * k[m][j] for m in range(7)) for j in range(n_eq)]
    err = math.sqrt(sum((y5[j] - y4[j])**2 for j in range(n_eq)) / n_eq)
    return y5, err


def rk45_adaptive(f_expr, x0, y0, x_end, tol=1e-8, h_init=None, h_min=1e-12, h_max=None, max_steps=100000, system=False, n_eq=1):
    if x_end == x0:
        raise InvalidInputError("x_end must differ from x0")
    if tol <= 0:
        raise InvalidInputError("Tolerance must be positive")
    if system:
        if not isinstance(y0, list):
            raise DimensionMismatchError("For systems, y0 must be a list")
        n_eq_actual = len(y0)
        if n_eq_actual != n_eq:
            n_eq = n_eq_actual
        f = _make_system_fns(f_expr if isinstance(f_expr, list) else [f_expr]*n_eq, n_eq)
        y = y0[:]
    else:
        n_eq = 1
        fn, vf = compile_expression(f_expr)
        f = lambda x, yy: [fn({'x': x, 'y': yy[0]})]
        y = [float(y0)]
    x = float(x0)
    direction = 1.0 if x_end > x0 else -1.0
    if h_init is None:
        h = direction * 0.01 * abs(x_end - x0)
    else:
        h = direction * abs(h_init)
    if h_max is None:
        h_max = direction * abs(x_end - x0)
    else:
        h_max = direction * abs(h_max)
    h_min = direction * abs(h_min) if direction > 0 else -abs(h_min)
    xs = [x]
    ys = [y[:] if system else y[0]]
    steps = 0
    for _ in range(max_steps):
        if (direction > 0 and x >= x_end) or (direction < 0 and x <= x_end):
            break
        if direction * (x + h) > direction * x_end:
            h = x_end - x
        y_new, err = _rk45_step(f, x, y, h, n_eq)
        if err < tol or abs(h) <= abs(h_min) * 1.0001:
            x = x + h
            y = y_new
            xs.append(x)
            ys.append(y[:] if system else y[0])
            steps += 1
        if err == 0:
            factor = 5.0
        else:
            factor = 0.9 * (tol / err) ** 0.2
            factor = min(5.0, max(0.2, factor))
        h_new = h * factor
        if direction > 0:
            h = min(h_new, h_max)
            if abs(h) < abs(h_min):
                h = abs(h_min)
        else:
            h = max(h_new, h_min)
            if abs(h) < abs(h_min):
                h = -abs(h_min)
    if (direction > 0 and x < x_end - 1e-12) or (direction < 0 and x > x_end + 1e-12):
        raise ConvergenceError(f"RK45 did not reach x_end within {max_steps} steps")
    return {'x': xs, 'y': ys, 'n_steps': steps, 'n_accepted': steps}
