import math


class ODEError(Exception):
    pass


def rk4(f, x0: float, y0, x_end: float, n_steps: int) -> dict:
    if n_steps < 1:
        raise ODEError("步数必须>=1")
    h = (x_end - x0) / n_steps
    scalar = not isinstance(y0, list)
    if scalar:
        y = float(y0)
    else:
        y = [float(yi) for yi in y0]
    xs = [x0]
    ys = [y if scalar else y[:]]
    x = x0
    for _ in range(n_steps):
        if scalar:
            k1 = f(x, y)
            k2 = f(x + 0.5 * h, y + 0.5 * h * k1)
            k3 = f(x + 0.5 * h, y + 0.5 * h * k2)
            k4 = f(x + h, y + h * k3)
            y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        else:
            m = len(y)
            def add(a, b, s=1.0):
                return [a[i] + s * b[i] for i in range(m)]
            def scale(v, s):
                return [s * vi for vi in v]
            k1 = f(x, y)
            k2 = f(x + 0.5 * h, add(y, k1, 0.5 * h))
            k3 = f(x + 0.5 * h, add(y, k2, 0.5 * h))
            k4 = f(x + h, add(y, k3, h))
            y = add(y, [k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i] for i in range(m)], h / 6.0)
        x = x + h
        xs.append(x)
        ys.append(y if scalar else y[:])
    return {'x': xs, 'y': ys}


def _rkf45_step(f, x, y, h, scalar):
    if scalar:
        k1 = f(x, y)
        k2 = f(x + h/4, y + h/4*k1)
        k3 = f(x + 3*h/8, y + 3*h/32*k1 + 9*h/32*k2)
        k4 = f(x + 12*h/13, y + 1932*h/2197*k1 - 7200*h/2197*k2 + 7296*h/2197*k3)
        k5 = f(x + h, y + 439*h/216*k1 - 8*h*k2 + 3680*h/513*k3 - 845*h/4104*k4)
        k6 = f(x + h/2, y - 8*h/27*k1 + 2*h*k2 - 3544*h/2565*k3 + 1859*h/4104*k4 - 11*h/40*k5)
        y4 = y + h*(25/216*k1 + 1408/2565*k3 + 2197/4104*k4 - 1/5*k5)
        y5 = y + h*(16/135*k1 + 6656/12825*k3 + 28561/56430*k4 - 9/50*k5 + 2/55*k6)
        err = abs(y5 - y4)
    else:
        m = len(y)
        def add(a, b, s=1.0):
            return [a[i] + s * b[i] for i in range(m)]
        def scl(v, s):
            return [s * vi for vi in v]
        def lin(terms):
            r = [0.0]*m
            for v, coeff in terms:
                for i in range(m):
                    r[i] += coeff * v[i]
            return r
        k1 = f(x, y)
        k2 = f(x + h/4, add(y, scl(k1, h/4)))
        k3 = f(x + 3*h/8, add(y, lin([(k1, 3*h/32), (k2, 9*h/32)])))
        k4 = f(x + 12*h/13, add(y, lin([(k1, 1932*h/2197), (k2, -7200*h/2197), (k3, 7296*h/2197)])))
        k5 = f(x + h, add(y, lin([(k1, 439*h/216), (k2, -8*h), (k3, 3680*h/513), (k4, -845*h/4104)])))
        k6 = f(x + h/2, add(y, lin([(k1, -8*h/27), (k2, 2*h), (k3, -3544*h/2565), (k4, 1859*h/4104), (k5, -11*h/40)])))
        y4 = add(y, lin([(k1, 25*h/216), (k3, 1408*h/2565), (k4, 2197*h/4104), (k5, -h/5)]))
        y5 = add(y, lin([(k1, 16*h/135), (k3, 6656*h/12825), (k4, 28561*h/56430), (k5, -9*h/50), (k6, 2*h/55)]))
        err = math.sqrt(sum((y5[i] - y4[i])**2 for i in range(m)))
    return y5, err


def rk45(f, x0: float, y0, x_end: float, tol: float = 1e-8, h_init: float = None, max_steps: int = 10000) -> dict:
    scalar = not isinstance(y0, list)
    if scalar:
        y = float(y0)
    else:
        y = [float(yi) for yi in y0]
    x = float(x0)
    if h_init is None:
        h = (x_end - x0) / 100.0
    else:
        h = float(h_init)
    xs = [x]
    ys = [y if scalar else y[:]]
    steps = 0
    while abs(x - x_end) > 1e-15 and steps < max_steps:
        if x + h > x_end:
            h = x_end - x
        if h < 1e-15:
            break
        y_new, err = _rkf45_step(f, x, y, h, scalar)
        scale = tol
        if scalar:
            scale = tol + tol * abs(y_new)
        else:
            scale = tol + tol * max(abs(yi) for yi in y_new)
        if err <= scale or h < 1e-12:
            x = x + h
            y = y_new
            xs.append(x)
            ys.append(y if scalar else y[:])
            if err > 0:
                factor = 0.9 * (scale / err) ** 0.2
                factor = min(5.0, max(0.2, factor))
                h = h * factor
            else:
                h = h * 2.0
        else:
            factor = 0.9 * (scale / err) ** 0.25
            factor = max(0.1, factor)
            h = h * factor
        steps += 1
    converged = abs(x - x_end) <= 1e-10
    return {'x': xs, 'y': ys, 'converged': converged, 'steps': steps}
