"""End-to-end API smoke test using Flask's test client (no real network)."""

from __future__ import annotations

import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mercury.app import create_app

PASSED = 0
FAILED = 0


def check(name, cond, detail=""):
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print(f"  PASS  {name}")
    else:
        FAILED += 1
        print(f"  FAIL  {name}  {detail}")


app = create_app()
client = app.test_client()


def post(url, payload):
    resp = client.post(url, json=payload)
    return resp.status_code, resp.get_json()


print("[API smoke tests]")

code, body = post("/api/linalg/solve", {"A": [[2, 1], [1, 3]], "b": [3, 4]})
check("/linalg/solve 200", code == 200 and body["ok"])
check("/linalg/solve answer", abs(body["x"][0] - 1.0) < 1e-9 and abs(body["x"][1] - 1.0) < 1e-9)

code, body = post("/api/linalg/determinant", {"A": [[1, 2], [3, 4]]})
check("/linalg/determinant", body["ok"] and abs(body["determinant"] + 2) < 1e-9)

code, body = post("/api/linalg/inverse", {"A": [[1, 0], [0, 0]]})
check("/linalg/inverse singular -> 400", code == 400 and not body["ok"])

code, body = post("/api/calculus/integrate", {
    "expression": "sin(x)", "a": 0, "b": math.pi, "method": "simpson", "n": 1000
})
check("/calculus/integrate sin", body["ok"] and abs(body["value"] - 2.0) < 1e-6)

code, body = post("/api/calculus/integrate", {
    "expression": "x^2", "a": 0, "b": 1, "method": "adaptive", "tol": 1e-10
})
check("/calculus/integrate adaptive x^2", body["ok"] and abs(body["value"] - 1 / 3) < 1e-9)

code, body = post("/api/calculus/root", {
    "expression": "x^2 - 2", "method": "bisection", "a": 1, "b": 2
})
check("/calculus/root bisection sqrt2", body["ok"] and body["converged"]
      and abs(body["root"] - math.sqrt(2)) < 1e-8)

code, body = post("/api/calculus/root", {
    "expression": "cos(x) - x", "method": "newton", "x0": 0.5
})
check("/calculus/root newton", body["ok"] and body["converged"])

code, body = post("/api/calculus/ode", {
    "expression": "y", "x0": 0, "y0": 1, "x_end": 1, "n": 200
})
check("/calculus/ode exp", body["ok"] and abs(body["points"][-1]["y"] - math.e) < 1e-5)

code, body = post("/api/calculus/ode_system", {
    "expressions": ["y2", "-y1"],
    "vars_y": ["y1", "y2"],
    "x0": 0, "y0": [1, 0], "x_end": math.pi,
    "method": "rk45", "rtol": 1e-8, "atol": 1e-10,
})
check("/calculus/ode_system SHO RK45",
      body["ok"] and abs(body["points"][-1]["y"][0] + 1.0) < 1e-5)

code, body = post("/api/calculus/nonlinear_system", {
    "expressions": ["x*x + y*y - 2", "x - y"],
    "variables": ["x", "y"],
    "x0": [2, 0.5],
})
check("/calculus/nonlinear_system",
      body["ok"] and body["converged"]
      and abs(body["solution"][0] - body["solution"][1]) < 1e-8)

code, body = post("/api/analysis/polyfit", {
    "x": [-2, -1, 0, 1, 2, 3],
    "y": [3 * x * x + 2 * x + 1 for x in [-2, -1, 0, 1, 2, 3]],
    "degree": 2,
})
check("/analysis/polyfit", body["ok"] and abs(body["r_squared"] - 1.0) < 1e-9)

code, body = post("/api/analysis/interpolate", {
    "x": [0, 1, 2], "y": [1, 6, 15], "query": [1.5], "method": "lagrange"
})
check("/analysis/interpolate lagrange", body["ok"] and abs(body["values"][0] - 10.0) < 1e-9)

code, body = post("/api/analysis/stats", {"data": [1, 2, 3, 4, 5]})
check("/analysis/stats", body["ok"] and abs(body["mean"] - 3.0) < 1e-12)

code, body = post("/api/analysis/fft", {"data": [1, 0, 0, 0]})
check("/analysis/fft impulse", body["ok"]
      and all(abs(v["re"] - 1.0) < 1e-12 and abs(v["im"]) < 1e-12 for v in body["result"]))

code, body = post("/api/analysis/fft", {"data": [1, 2, 3]})
check("/analysis/fft non-pow2 -> 400", code == 400 and not body["ok"])

# bad expression
code, body = post("/api/calculus/integrate", {
    "expression": "sin(", "a": 0, "b": 1, "method": "simpson"
})
check("/calculus/integrate bad expr -> 400", code == 400 and not body["ok"])


print(f"\n--- {PASSED} passed, {FAILED} failed ---")
sys.exit(0 if FAILED == 0 else 1)
