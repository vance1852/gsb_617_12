from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Union
import math
import traceback

from app.core import linalg as la
from app.core import integrate as ig
from app.core import roots as rt
from app.core import ode as ode_mod
from app.core import interp as ip
from app.core import nlsolve as nl
from app.core import fft_mod as fft_m
from app.core import fitting as fit
from app.core import parser
from app.core.errors import NumericalError

app = FastAPI(title="数值计算工具箱 API", version="1.0.0")


@app.exception_handler(NumericalError)
async def numerical_error_handler(request, exc):
    return JSONResponse(status_code=400, content={"error": str(exc), "type": type(exc).__name__})


@app.get("/")
def root():
    return {
        "service": "数值计算工具箱",
        "version": "1.0.0",
        "endpoints": {
            "linear_algebra": ["/api/linalg/solve", "/api/linalg/det", "/api/linalg/inv"],
            "decomposition": ["/api/decomp/lu", "/api/decomp/qr", "/api/decomp/cholesky", "/api/decomp/eig"],
            "integration": ["/api/integrate/trapezoid", "/api/integrate/simpson", "/api/integrate/adaptive"],
            "root_finding": ["/api/root/bisection", "/api/root/newton"],
            "ode": ["/api/ode/rk4", "/api/ode/rk45", "/api/ode/system"],
            "interpolation": ["/api/interp/lagrange", "/api/interp/spline"],
            "nonlinear_system": ["/api/nlsolve/newton"],
            "fft": ["/api/fft/forward", "/api/fft/inverse"],
            "fitting": ["/api/fit/polynomial"],
            "statistics": ["/api/stats/describe"],
        }
    }


class MatrixVectorRequest(BaseModel):
    A: List[List[float]]
    b: List[float]


class MatrixRequest(BaseModel):
    A: List[List[float]]


class IntegrateRequest(BaseModel):
    expression: str
    a: float
    b: float
    n: Optional[int] = 1000


class AdaptiveIntegrateRequest(BaseModel):
    expression: str
    a: float
    b: float
    tol: Optional[float] = 1e-8


class BisectionRequest(BaseModel):
    expression: str
    a: float
    b: float
    tol: Optional[float] = 1e-10
    max_iter: Optional[int] = 100


class NewtonRequest(BaseModel):
    expression: str
    x0: float
    tol: Optional[float] = 1e-10
    max_iter: Optional[int] = 100


class RK4Request(BaseModel):
    expression: str
    x0: float
    y0: float
    x_end: float
    n_steps: int


class RK45Request(BaseModel):
    expression: str
    x0: float
    y0: float
    x_end: float
    tol: Optional[float] = 1e-8


class ODESystemRequest(BaseModel):
    expressions: List[str]
    x0: float
    y0: List[float]
    x_end: float
    n_steps: Optional[int] = None
    tol: Optional[float] = 1e-8
    adaptive: Optional[bool] = False


class LagrangeRequest(BaseModel):
    xs: List[float]
    ys: List[float]
    x_eval: Union[float, List[float]]


class SplineRequest(BaseModel):
    xs: List[float]
    ys: List[float]
    x_eval: Union[float, List[float]]


class NLSolveRequest(BaseModel):
    expressions: List[str]
    x0: List[float]
    tol: Optional[float] = 1e-10
    max_iter: Optional[int] = 100


class FFTRequest(BaseModel):
    signal: Optional[List[float]] = None
    real: Optional[List[float]] = None
    imag: Optional[List[float]] = None


def _complex_list_from_req(req):
    if req.signal is not None:
        return [complex(x, 0) for x in req.signal]
    if req.real is not None:
        im = req.imag if req.imag is not None else [0.0] * len(req.real)
        if len(im) != len(req.real):
            raise HTTPException(status_code=400, detail="real and imag must have same length")
        return [complex(req.real[i], im[i]) for i in range(len(req.real))]
    raise HTTPException(status_code=400, detail="Must provide 'signal' (real) or 'real'/'imag' lists")


class PolyFitRequest(BaseModel):
    xs: List[float]
    ys: List[float]
    degree: int


class StatsRequest(BaseModel):
    data: List[float]


@app.post("/api/linalg/solve")
def api_solve(req: MatrixVectorRequest):
    x = la.solve_linear(req.A, req.b)
    return {"solution": x}


@app.post("/api/linalg/det")
def api_det(req: MatrixRequest):
    d = la.determinant(req.A)
    return {"determinant": d}


@app.post("/api/linalg/inv")
def api_inv(req: MatrixRequest):
    inv = la.matrix_inverse(req.A)
    return {"inverse": inv}


@app.post("/api/decomp/lu")
def api_lu(req: MatrixRequest):
    result = la.lu_decompose(req.A)
    if result[0] is None:
        raise HTTPException(status_code=400, detail="Matrix is singular, LU decomposition failed")
    L, U, piv, sign = result
    return {"L": L, "U": U, "pivot": piv, "det_sign": sign}


@app.post("/api/decomp/qr")
def api_qr(req: MatrixRequest):
    Q, R = la.qr_decompose(req.A)
    return {"Q": Q, "R": R}


@app.post("/api/decomp/cholesky")
def api_chol(req: MatrixRequest):
    L = la.cholesky_decompose(req.A)
    LT = la.mat_transpose(L)
    return {"L": L, "L_T": LT}


@app.post("/api/decomp/eig")
def api_eig(req: MatrixRequest):
    eigs, eigvecs = la.eigenvalues(req.A)
    eig_list = []
    for i, ev in enumerate(eigs):
        if isinstance(ev, complex):
            eig_list.append({"value": {"real": ev.real, "imag": ev.imag}, "vector": eigvecs[i] if i < len(eigvecs) else []})
        else:
            eig_list.append({"value": float(ev), "vector": eigvecs[i] if i < len(eigvecs) else []})
    return {"eigenvalues": eig_list}


@app.post("/api/integrate/trapezoid")
def api_trap(req: IntegrateRequest):
    val = ig.trapezoidal(req.expression, req.a, req.b, req.n)
    return {"result": val, "method": "trapezoidal"}


@app.post("/api/integrate/simpson")
def api_simp(req: IntegrateRequest):
    val = ig.simpson(req.expression, req.a, req.b, req.n)
    return {"result": val, "method": "simpson"}


@app.post("/api/integrate/adaptive")
def api_adapt(req: AdaptiveIntegrateRequest):
    val = ig.adaptive_simpson(req.expression, req.a, req.b, req.tol)
    return {"result": val, "method": "adaptive_simpson", "tol": req.tol}


@app.post("/api/root/bisection")
def api_bisect(req: BisectionRequest):
    res = rt.bisection(req.expression, req.a, req.b, req.tol, req.max_iter)
    return res


@app.post("/api/root/newton")
def api_newton(req: NewtonRequest):
    res = rt.newton(req.expression, req.x0, req.tol, req.max_iter)
    return res


@app.post("/api/ode/rk4")
def api_rk4(req: RK4Request):
    res = ode_mod.rk4(req.expression, req.x0, req.y0, req.x_end, req.n_steps)
    return res


@app.post("/api/ode/rk45")
def api_rk45(req: RK45Request):
    res = ode_mod.rk45_adaptive(req.expression, req.x0, req.y0, req.x_end, req.tol)
    return res


@app.post("/api/ode/system")
def api_system(req: ODESystemRequest):
    n_eq = len(req.expressions)
    if len(req.y0) != n_eq:
        raise HTTPException(status_code=400, detail=f"y0 length {len(req.y0)} != number of equations {n_eq}")
    if req.adaptive:
        res = ode_mod.rk45_adaptive(req.expressions, req.x0, req.y0, req.x_end, req.tol, system=True, n_eq=n_eq)
    else:
        n = req.n_steps if req.n_steps else 100
        res = ode_mod.rk4(req.expressions, req.x0, req.y0, req.x_end, n, system=True, n_eq=n_eq)
    return res


@app.post("/api/interp/lagrange")
def api_lagrange(req: LagrangeRequest):
    val = ip.lagrange_interpolate(req.xs, req.ys, req.x_eval)
    return {"result": val}


@app.post("/api/interp/spline")
def api_spline(req: SplineRequest):
    val = ip.natural_cubic_spline(req.xs, req.ys, req.x_eval)
    return {"result": val}


@app.post("/api/nlsolve/newton")
def api_nl_newton(req: NLSolveRequest):
    res = nl.multivariate_newton(req.expressions, req.x0, req.tol, req.max_iter)
    return res


@app.post("/api/fft/forward")
def api_fft(req: FFTRequest):
    sig = _complex_list_from_req(req)
    spec = fft_m.fft(sig)
    return {
        "spectrum_real": [c.real for c in spec],
        "spectrum_imag": [c.imag for c in spec],
        "length": len(spec)
    }


@app.post("/api/fft/inverse")
def api_ifft(req: FFTRequest):
    sig = _complex_list_from_req(req)
    signal = fft_m.ifft(sig)
    return {
        "signal_real": [c.real for c in signal],
        "signal_imag": [c.imag for c in signal],
        "length": len(signal)
    }


@app.post("/api/fit/polynomial")
def api_polyfit(req: PolyFitRequest):
    res = fit.polynomial_fit(req.xs, req.ys, req.degree)
    return res


@app.post("/api/stats/describe")
def api_stats(req: StatsRequest):
    return fit.descriptive_stats(req.data)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
