import urllib.request
import json

BASE = "http://localhost:8000"

def post(path, data):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    resp = urllib.request.urlopen(req)
    return json.loads(resp.read().decode())

tests = []

print("Testing solve Ax=b...")
r = post("/api/linalg/solve", {"A": [[2,1,-1],[-3,-1,2],[-2,1,2]], "b": [8,-11,-3]})
tests.append(("solve 3x3", abs(r["solution"][0]-2) < 1e-6))
print(f"  solution: {r['solution']}")

print("Testing determinant...")
r = post("/api/linalg/det", {"A": [[1,2],[3,4]]})
tests.append(("det=-2", abs(r["determinant"] - (-2)) < 1e-10))
print(f"  det: {r['determinant']}")

print("Testing LU decomposition...")
r = post("/api/decomp/lu", {"A": [[4,3],[6,3]]})
tests.append(("LU decomp", "L" in r and "U" in r))
print(f"  L={r['L']}, U={r['U']}")

print("Testing QR decomposition...")
r = post("/api/decomp/qr", {"A": [[12,-51,4],[6,167,-68],[-4,24,-41]]})
tests.append(("QR decomp", "Q" in r and "R" in r))

print("Testing adaptive integration...")
r = post("/api/integrate/adaptive", {"expression": "sin(x)", "a": 0, "b": 3.141592653589793, "tol": 1e-8})
tests.append(("int sin 0..pi ~= 2", abs(r["result"] - 2) < 1e-6))
print(f"  int sin(x) from 0 to pi = {r['result']}")

print("Testing Simpson integration...")
r = post("/api/integrate/simpson", {"expression": "x^2", "a": 0, "b": 1, "n": 100})
tests.append(("int x^2 0..1 = 1/3", abs(r["result"] - 1/3) < 1e-8))

print("Testing bisection root finding...")
r = post("/api/root/bisection", {"expression": "x^2-2", "a": 1, "b": 2})
tests.append(("sqrt(2) via bisection", abs(r["root"] - 1.41421356) < 1e-6))
print(f"  root: {r['root']}, converged: {r['converged']}, iterations: {r['iterations']}")

print("Testing Newton root finding...")
r = post("/api/root/newton", {"expression": "sin(x)", "x0": 3})
tests.append(("pi via Newton on sin", abs(r["root"] - 3.14159265) < 1e-6))

print("Testing RK4...")
r = post("/api/ode/rk4", {"expression": "y", "x0": 0, "y0": 1, "x_end": 1, "n_steps": 100})
tests.append(("RK4 dy/dx=y -> e", abs(r["y"][-1] - 2.71828) < 1e-4))
print(f"  y(1) = {r['y'][-1]}")

print("Testing ODE system...")
r = post("/api/ode/system", {"expressions": ["y1", "-y0"], "x0": 0, "y0": [1,0], "x_end": 1.57079632679, "n_steps": 200, "adaptive": False})
tests.append(("ODE system", abs(r["y"][-1][0]) < 1e-3 and abs(r["y"][-1][1] + 1) < 1e-3))
print(f"  y0(pi/2) = {r['y'][-1][0]}, y1(pi/2) = {r['y'][-1][1]}")

print("Testing Lagrange interpolation...")
r = post("/api/interp/lagrange", {"xs": [0,1,2,3], "ys": [0,1,4,9], "x_eval": 2.5})
tests.append(("Lagrange x^2 at 2.5 = 6.25", abs(r["result"] - 6.25) < 1e-8))

print("Testing cubic spline...")
r = post("/api/interp/spline", {"xs": [0,1,2,3,4], "ys": [0,1,0,1,0], "x_eval": 2.0})
tests.append(("Spline at node = 0", abs(r["result"]) < 1e-10))

print("Testing nonlinear system...")
r = post("/api/nlsolve/newton", {"expressions": ["x^2+y^2-1", "x-y"], "x0": [1.0, 0.5]})
tests.append(("NL Newton", abs(r["root"][0] - 0.7071) < 1e-3))
print(f"  root: {r['root']}")

print("Testing FFT...")
import math
N = 8
sig = [math.sin(2*math.pi*1*k/N) for k in range(N)]
r = post("/api/fft/forward", {"signal": sig})
spec_re = r["spectrum_real"]
spec_im = r["spectrum_imag"]
r2 = post("/api/fft/inverse", {"real": spec_re, "imag": spec_im})
err = max(abs(r2["signal_real"][i] - sig[i]) for i in range(N))
tests.append(("FFT roundtrip", err < 1e-10))
print(f"  FFT roundtrip max error: {err}")

print("Testing polynomial fit...")
r = post("/api/fit/polynomial", {"xs": [1,2,3,4,5], "ys": [2,4,6,8,10], "degree": 1})
tests.append(("Linear fit R^2=1", abs(r["r_squared"] - 1) < 1e-10))
print(f"  coeffs: {r['coefficients']}, R^2: {r['r_squared']}")

print("Testing descriptive stats...")
r = post("/api/stats/describe", {"data": [1,2,3,4,5,6,7,8,9,10]})
tests.append(("stats mean=5.5", abs(r["mean"] - 5.5) < 1e-10))
print(f"  mean: {r['mean']}, median: {r['median']}")

print("\n" + "="*50)
passed = sum(1 for _, ok in tests if ok)
failed = sum(1 for _, ok in tests if not ok)
print(f"API Tests: {passed} passed, {failed} failed")
for name, ok in tests:
    print(f"  {'PASS' if ok else 'FAIL'}: {name}")
if failed == 0:
    print("ALL API TESTS PASSED!")
