"""Calculus / ODE / root finding HTTP endpoints."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from .. import calculus
from ..expression import parse


bp = Blueprint("calculus", __name__)


def _make_scalar_func(expr_src: str, var: str = "x"):
    expr = parse(expr_src, [var])

    def f(x: float) -> float:
        return expr.eval({var: x})
    return f


def _make_vector_field(exprs, vars_x: str, vars_y):
    """exprs: list of strings; returns f(x, y_vec) -> list."""
    parsed = [parse(e, [vars_x, *vars_y]) for e in exprs]

    def f(x, y):
        env = {vars_x: x}
        for i, name in enumerate(vars_y):
            env[name] = y[i]
        return [p.eval(env) for p in parsed]
    return f


def _make_multi_func(exprs, vars_):
    parsed = [parse(e, vars_) for e in exprs]

    def F(x):
        env = {name: x[i] for i, name in enumerate(vars_)}
        return [p.eval(env) for p in parsed]
    return F


@bp.post("/integrate")
def integrate_endpoint():
    data = request.get_json(force=True)
    expr_src = data["expression"]
    a = float(data["a"])
    b = float(data["b"])
    method = data.get("method", "simpson").lower()
    var = data.get("variable", "x")
    f = _make_scalar_func(expr_src, var)
    if method == "trapezoid":
        n = int(data.get("n", 1000))
        value = calculus.trapezoid(f, a, b, n)
    elif method == "simpson":
        n = int(data.get("n", 1000))
        value = calculus.simpson(f, a, b, n)
    elif method == "adaptive":
        tol = float(data.get("tol", 1e-9))
        value = calculus.adaptive_simpson(f, a, b, tol)
    else:
        return jsonify({"ok": False, "error": "BadRequest",
                        "message": f"unknown method: {method}"}), 400
    return jsonify({"ok": True, "value": value, "method": method})


@bp.post("/root")
def root_endpoint():
    data = request.get_json(force=True)
    expr_src = data["expression"]
    method = data.get("method", "bisection").lower()
    var = data.get("variable", "x")
    tol = float(data.get("tol", 1e-10))
    max_iter = int(data.get("max_iter", 200))
    f = _make_scalar_func(expr_src, var)
    if method == "bisection":
        a = float(data["a"])
        b = float(data["b"])
        root, ok, iters = calculus.bisection(f, a, b, tol=tol, max_iter=max_iter)
    elif method == "newton":
        x0 = float(data["x0"])
        df_src = data.get("derivative")
        df = _make_scalar_func(df_src, var) if df_src else None
        root, ok, iters = calculus.newton(f, x0, df=df, tol=tol, max_iter=max_iter)
    else:
        return jsonify({"ok": False, "error": "BadRequest",
                        "message": f"unknown method: {method}"}), 400
    return jsonify({"ok": True, "root": root, "converged": ok, "iterations": iters})


@bp.post("/ode")
def ode_endpoint():
    data = request.get_json(force=True)
    expr_src = data["expression"]
    x0 = float(data["x0"])
    y0 = float(data["y0"])
    x_end = float(data["x_end"])
    n = int(data.get("n", 100))
    var_x = data.get("var_x", "x")
    var_y = data.get("var_y", "y")
    expr = parse(expr_src, [var_x, var_y])

    def f(x, y):
        return expr.eval({var_x: x, var_y: y})

    pts = calculus.rk4(f, x0, y0, x_end, n)
    return jsonify({"ok": True,
                    "points": [{"x": p[0], "y": p[1]} for p in pts]})


@bp.post("/ode_system")
def ode_system_endpoint():
    data = request.get_json(force=True)
    exprs = data["expressions"]   # list of strings
    var_x = data.get("var_x", "x")
    vars_y = data.get("vars_y") or [f"y{i + 1}" for i in range(len(exprs))]
    if len(vars_y) != len(exprs):
        return jsonify({"ok": False, "error": "BadRequest",
                        "message": "len(vars_y) must equal len(expressions)"}), 400
    x0 = float(data["x0"])
    y0 = list(map(float, data["y0"]))
    x_end = float(data["x_end"])
    method = data.get("method", "rk4").lower()
    f = _make_vector_field(exprs, var_x, vars_y)
    if method == "rk4":
        n = int(data.get("n", 200))
        pts = calculus.rk4_system(f, x0, y0, x_end, n)
    elif method == "rk45":
        rtol = float(data.get("rtol", 1e-6))
        atol = float(data.get("atol", 1e-9))
        pts = calculus.rk45_adaptive(f, x0, y0, x_end, rtol=rtol, atol=atol)
    else:
        return jsonify({"ok": False, "error": "BadRequest",
                        "message": f"unknown method: {method}"}), 400
    return jsonify({"ok": True,
                    "points": [{"x": p[0], "y": p[1]} for p in pts],
                    "method": method,
                    "vars_y": vars_y})


@bp.post("/nonlinear_system")
def nonlinear_system_endpoint():
    data = request.get_json(force=True)
    exprs = data["expressions"]
    vars_ = data["variables"]
    x0 = list(map(float, data["x0"]))
    tol = float(data.get("tol", 1e-10))
    max_iter = int(data.get("max_iter", 100))
    if len(exprs) != len(vars_) or len(x0) != len(vars_):
        return jsonify({"ok": False, "error": "BadRequest",
                        "message": "system must be square: len(expressions)==len(variables)==len(x0)"}), 400
    F = _make_multi_func(exprs, vars_)
    sol, ok, iters = calculus.newton_system(F, x0, tol=tol, max_iter=max_iter)
    return jsonify({"ok": True, "solution": sol, "converged": ok,
                    "iterations": iters, "variables": vars_})
