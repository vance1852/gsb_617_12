"""Fitting / interpolation / statistics / FFT HTTP endpoints."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from .. import analysis

bp = Blueprint("analysis", __name__)


@bp.post("/polyfit")
def polyfit_endpoint():
    data = request.get_json(force=True)
    xs = list(map(float, data["x"]))
    ys = list(map(float, data["y"]))
    degree = int(data["degree"])
    coeffs, r2 = analysis.polyfit(xs, ys, degree)
    return jsonify({"ok": True, "coefficients": coeffs, "r_squared": r2,
                    "note": "coefficients ascending in degree: c0, c1, ..., cd"})


@bp.post("/interpolate")
def interpolate_endpoint():
    data = request.get_json(force=True)
    xs = list(map(float, data["x"]))
    ys = list(map(float, data["y"]))
    method = data.get("method", "lagrange").lower()
    queries = list(map(float, data["query"]))
    if method == "lagrange":
        ys_q = [analysis.lagrange_interpolate(xs, ys, x) for x in queries]
    elif method == "spline":
        sp = analysis.CubicSpline(xs, ys)
        ys_q = [sp(x) for x in queries]
    else:
        return jsonify({"ok": False, "error": "BadRequest",
                        "message": f"unknown method: {method}"}), 400
    return jsonify({"ok": True, "method": method, "query": queries, "values": ys_q})


@bp.post("/stats")
def stats_endpoint():
    data = request.get_json(force=True)
    arr = list(map(float, data["data"]))
    return jsonify({"ok": True, **analysis.describe(arr)})


def _parse_complex_array(arr):
    out = []
    for item in arr:
        if isinstance(item, dict):
            out.append(complex(float(item.get("re", 0.0)), float(item.get("im", 0.0))))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            out.append(complex(float(item[0]), float(item[1])))
        else:
            out.append(complex(float(item), 0.0))
    return out


def _serialize_complex_array(arr):
    return [{"re": v.real, "im": v.imag} for v in arr]


@bp.post("/fft")
def fft_endpoint():
    data = request.get_json(force=True)
    arr = _parse_complex_array(data["data"])
    res = analysis.fft(arr)
    return jsonify({"ok": True, "result": _serialize_complex_array(res)})


@bp.post("/ifft")
def ifft_endpoint():
    data = request.get_json(force=True)
    arr = _parse_complex_array(data["data"])
    res = analysis.ifft(arr)
    return jsonify({"ok": True, "result": _serialize_complex_array(res)})
