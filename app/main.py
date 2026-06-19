from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Union
from .numerical import (
    parse_expression, ExpressionError, linalg, integration, roots,
    ode, interpolation, stats, fitting, fft_module
)

app = FastAPI(title="Numerical Computing API", version="1.0")


@app.get("/")
def root():
    return {
        "service": "Numerical Computing Toolbox",
        "version": "1.0",
        "note": "单变量ODE中表达式用x作自变量,y作因变量;ODE方程组表达式中用x作自变量,y0,y1...作因变量;其它表达式用任意变量名",
        "endpoints": [
            "/linear/solve", "/linear/det", "/linear/inverse",
            "/linear/lu", "/linear/qr", "/linear/cholesky", "/linear/eig",
            "/integrate/trapezoid", "/integrate/simpson", "/integrate/adaptive",
            "/roots/bisection", "/roots/newton", "/roots/newton_system",
            "/ode/rk4", "/ode/rk4_system", "/ode/rk45",
            "/interpolate/lagrange", "/interpolate/cubic_spline",
            "/fit/polyfit",
            "/stats/describe",
            "/fft/forward", "/fft/inverse"
        ]
    }


def _make_func_from_expr(expr_str: str):
    try:
        compiled = parse_expression(expr_str)
    except ExpressionError as e:
        raise HTTPException(status_code=400, detail=f"Expression parse error: {str(e)}")

    def f(**kwargs):
        try:
            return compiled.evaluate(**kwargs)
        except ExpressionError as e:
            raise HTTPException(status_code=400, detail=f"Evaluation error: {str(e)}")
    return f, compiled.variables


class LinSolveReq(BaseModel):
    A: List[List[float]]
    b: List[float]


@app.post("/linear/solve")
def api_solve(req: LinSolveReq):
    try:
        x = linalg.solve(req.A, req.b)
        return {"solution": x}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/linear/det")
def api_det(A: List[List[float]]):
    try:
        return {"determinant": linalg.determinant(A)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/linear/inverse")
def api_inv(A: List[List[float]]):
    try:
        return {"inverse": linalg.inverse(A)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/linear/lu")
def api_lu(A: List[List[float]]):
    try:
        L, U, P = linalg.lu_decompose(A)
        return {"L": L, "U": U, "P": P}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/linear/qr")
def api_qr(A: List[List[float]]):
    try:
        Q, R = linalg.qr_decompose(A)
        return {"Q": Q, "R": R}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/linear/cholesky")
def api_chol(A: List[List[float]]):
    try:
        L = linalg.cholesky(A)
        return {"L": L}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/linear/eig")
def api_eig(A: List[List[float]]):
    try:
        eigenvalues, eigenvectors = linalg.eig(A)
        return {"eigenvalues": eigenvalues, "eigenvectors": eigenvectors}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


class IntegrateReq(BaseModel):
    expression: str
    a: float
    b: float
    n: Optional[int] = 100
    tol: Optional[float] = 1e-8
    variable: Optional[str] = "x"


@app.post("/integrate/trapezoid")
def api_trapz(req: IntegrateReq):
    f, vars_ = _make_func_from_expr(req.expression)
    var = req.variable
    if var not in vars_ and len(vars_) > 0:
        var = list(vars_)[0]

    def f_of_x(x):
        return f(**{var: x})
    try:
        val = integration.trapezoidal(f_of_x, req.a, req.b, req.n)
        return {"result": val}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/integrate/simpson")
def api_simps(req: IntegrateReq):
    f, vars_ = _make_func_from_expr(req.expression)
    var = req.variable
    if var not in vars_ and len(vars_) > 0:
        var = list(vars_)[0]

    def f_of_x(x):
        return f(**{var: x})
    try:
        val = integration.simpson(f_of_x, req.a, req.b, req.n)
        return {"result": val}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/integrate/adaptive")
def api_adapt(req: IntegrateReq):
    f, vars_ = _make_func_from_expr(req.expression)
    var = req.variable
    if var not in vars_ and len(vars_) > 0:
        var = list(vars_)[0]

    def f_of_x(x):
        return f(**{var: x})
    try:
        val = integration.adaptive_simpson(f_of_x, req.a, req.b, req.tol)
        return {"result": val}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


class RootBisectionReq(BaseModel):
    expression: str
    a: float
    b: float
    tol: Optional[float] = 1e-10
    max_iter: Optional[int] = 100
    variable: Optional[str] = "x"


class RootNewtonReq(BaseModel):
    expression: str
    x0: float
    tol: Optional[float] = 1e-10
    max_iter: Optional[int] = 100
    variable: Optional[str] = "x"


class RootNewtonSysReq(BaseModel):
    expressions: List[str]
    x0: List[float]
    variables: Optional[List[str]] = None
    tol: Optional[float] = 1e-10
    max_iter: Optional[int] = 100


@app.post("/roots/bisection")
def api_bisect(req: RootBisectionReq):
    f, vars_ = _make_func_from_expr(req.expression)
    var = req.variable
    if var not in vars_ and len(vars_) > 0:
        var = list(vars_)[0]

    def f_of_x(x):
        return f(**{var: x})
    try:
        conv, it, r = roots.bisection(f_of_x, req.a, req.b, req.tol, req.max_iter)
        return {"converged": conv, "iterations": it, "root": r}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/roots/newton")
def api_newt(req: RootNewtonReq):
    f, vars_ = _make_func_from_expr(req.expression)
    var = req.variable
    if var not in vars_ and len(vars_) > 0:
        var = list(vars_)[0]

    def f_of_x(x):
        return f(**{var: x})
    try:
        conv, it, r = roots.newton(f_of_x, req.x0, req.tol, req.max_iter)
        return {"converged": conv, "iterations": it, "root": r}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/roots/newton_system")
def api_newt_sys(req: RootNewtonSysReq):
    n_eq = len(req.expressions)
    if req.variables:
        vars_ = req.variables
    else:
        vars_ = [f"x{i}" for i in range(n_eq)]
    compiled_list = []
    for e in req.expressions:
        try:
            compiled_list.append(parse_expression(e))
        except ExpressionError as ex:
            raise HTTPException(status_code=400, detail=f"Expression error: {str(ex)}")

    def f_sys(x):
        res = []
        for c in compiled_list:
            kwargs = {vars_[i]: x[i] for i in range(n_eq)}
            res.append(c.evaluate(**kwargs))
        return res
    try:
        conv, it, r = roots.newton_system(f_sys, req.x0, req.tol, req.max_iter)
        return {"converged": conv, "iterations": it, "root": r}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


class ODERK4Req(BaseModel):
    expression: str
    x0: float
    y0: float
    x_end: float
    h: float


class ODERK4SysReq(BaseModel):
    expressions: List[str]
    x0: float
    y0: List[float]
    x_end: float
    h: float


class ODERK45Req(BaseModel):
    expression: str
    x0: float
    y0: float
    x_end: float
    tol: Optional[float] = 1e-6
    h_init: Optional[float] = None


@app.post("/ode/rk4")
def api_rk4(req: ODERK4Req):
    try:
        compiled = parse_expression(req.expression)
    except ExpressionError as e:
        raise HTTPException(status_code=400, detail=str(e))

    def f(x, y):
        kwargs = {}
        for v in compiled.variables:
            if v in ('x', 't'):
                kwargs[v] = x
            else:
                kwargs[v] = y
        return compiled.evaluate(**kwargs)
    try:
        t, y = ode.rk4_single(f, req.x0, req.y0, req.x_end, req.h)
        pts = [{"x": t[i], "y": y[i]} for i in range(len(t))]
        return {"points": pts}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/ode/rk4_system")
def api_rk4_sys(req: ODERK4SysReq):
    n_eq = len(req.y0)
    if len(req.expressions) != n_eq:
        raise HTTPException(status_code=400, detail="Number of expressions must match y0 length")
    compiled_list = []
    for e in req.expressions:
        try:
            compiled_list.append(parse_expression(e))
        except ExpressionError as ex:
            raise HTTPException(status_code=400, detail=str(ex))

    def f_sys(x, y):
        res = []
        for c in compiled_list:
            kwargs = {'x': x, 't': x}
            for i in range(n_eq):
                kwargs[f'y{i}'] = y[i]
            res.append(c.evaluate(**kwargs))
        return res
    try:
        t, y = ode.rk4_system(f_sys, req.x0, req.y0, req.x_end, req.h)
        pts = [{"x": t[i], "y": y[i]} for i in range(len(t))]
        return {"points": pts}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/ode/rk45")
def api_rk45(req: ODERK45Req):
    try:
        compiled = parse_expression(req.expression)
    except ExpressionError as e:
        raise HTTPException(status_code=400, detail=str(e))

    def f(x, y):
        kwargs = {}
        for v in compiled.variables:
            if v in ('x', 't'):
                kwargs[v] = x
            else:
                kwargs[v] = y
        return compiled.evaluate(**kwargs)
    try:
        t, y = ode.rk45_fehlberg(f, req.x0, req.y0, req.x_end, req.tol, req.h_init)
        pts = [{"x": t[i], "y": y[i]} for i in range(len(t))]
        return {"points": pts}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


class InterpReq(BaseModel):
    x: List[float]
    y: List[float]
    x_query: Union[float, List[float]]


@app.post("/interpolate/lagrange")
def api_lagrange(req: InterpReq):
    try:
        val = interpolation.lagrange_interpolate(req.x, req.y, req.x_query)
        return {"result": val}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/interpolate/cubic_spline")
def api_spline(req: InterpReq):
    try:
        val = interpolation.natural_cubic_spline(req.x, req.y, req.x_query)
        return {"result": val}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


class PolyFitReq(BaseModel):
    x: List[float]
    y: List[float]
    degree: int


@app.post("/fit/polyfit")
def api_polyfit(req: PolyFitReq):
    try:
        coeffs, r2 = fitting.polyfit(req.x, req.y, req.degree)
        return {"coefficients_high_to_low": coeffs, "r_squared": r2}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/stats/describe")
def api_stats(data: List[float]):
    try:
        return stats.describe(data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


class FFTReq(BaseModel):
    data: List[Union[float, List[float]]]


@app.post("/fft/forward")
def api_fft(req: FFTReq):
    try:
        sig = []
        for v in req.data:
            if isinstance(v, list):
                sig.append(complex(v[0], v[1]))
            else:
                sig.append(complex(v))
        result = fft_module.fft_radix2(sig)
        return {"result": [[z.real, z.imag] for z in result]}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/fft/inverse")
def api_ifft(req: FFTReq):
    try:
        sig = []
        for v in req.data:
            if isinstance(v, list):
                sig.append(complex(v[0], v[1]))
            else:
                sig.append(complex(v))
        result = fft_module.ifft_radix2(sig)
        return {"result": [[z.real, z.imag] for z in result]}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
