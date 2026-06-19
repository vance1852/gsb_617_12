"""Linear algebra HTTP endpoints."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from .. import linalg

bp = Blueprint("linalg", __name__)


def _get_matrix(payload: dict, key: str = "A"):
    if key not in payload:
        raise KeyError(key)
    return payload[key]


def _eig_to_json(eigs, vecs):
    out = []
    for i, lam in enumerate(eigs):
        item = {"real": lam.real, "imag": lam.imag}
        v = vecs[i] if i < len(vecs) else None
        if v is not None:
            item["vector"] = v
        out.append(item)
    return out


@bp.post("/solve")
def solve_endpoint():
    data = request.get_json(force=True, silent=False)
    A = _get_matrix(data, "A")
    b = data["b"]
    x = linalg.solve(A, b)
    return jsonify({"ok": True, "x": x})


@bp.post("/determinant")
def det_endpoint():
    data = request.get_json(force=True)
    A = _get_matrix(data)
    return jsonify({"ok": True, "determinant": linalg.determinant(A)})


@bp.post("/inverse")
def inverse_endpoint():
    data = request.get_json(force=True)
    A = _get_matrix(data)
    return jsonify({"ok": True, "inverse": linalg.inverse(A)})


@bp.post("/lu")
def lu_endpoint():
    data = request.get_json(force=True)
    A = _get_matrix(data)
    L, U, piv, sign = linalg.lu_decompose(A)
    return jsonify({"ok": True, "L": L, "U": U, "piv": piv, "sign": sign})


@bp.post("/qr")
def qr_endpoint():
    data = request.get_json(force=True)
    A = _get_matrix(data)
    Q, R = linalg.qr_decompose(A)
    return jsonify({"ok": True, "Q": Q, "R": R})


@bp.post("/cholesky")
def cholesky_endpoint():
    data = request.get_json(force=True)
    A = _get_matrix(data)
    L = linalg.cholesky(A)
    return jsonify({"ok": True, "L": L})


@bp.post("/eigen")
def eigen_endpoint():
    data = request.get_json(force=True)
    A = _get_matrix(data)
    with_vectors = bool(data.get("vectors", True))
    if with_vectors:
        eigs, vecs = linalg.eigen(A)
    else:
        eigs = linalg.eigenvalues(A)
        vecs = [None] * len(eigs)
    return jsonify({"ok": True, "eigenpairs": _eig_to_json(eigs, vecs)})
