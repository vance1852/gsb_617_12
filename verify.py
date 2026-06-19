import sys
import math
from app.numerical import (
    parse_expression, linalg, integration, roots,
    ode, interpolation, stats, fitting, fft_module
)

passed = 0
failed = 0
eps = 1e-6

def check(name, actual, expected, tol=eps):
    global passed, failed
    ok = False
    if isinstance(expected, float):
        ok = abs(actual - expected) < tol
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            ok = False
        else:
            ok = all(abs(a - b) < tol for a, b in zip(actual, expected))
    else:
        ok = actual == expected
    if ok:
        print(f"  [PASS] {name}")
        passed += 1
    else:
        print(f"  [FAIL] {name}: expected {expected}, got {actual}")
        failed += 1


def check_mat(name, A, B, tol=1e-6):
    global passed, failed
    ok = len(A) == len(B) and all(len(r1) == len(r2) for r1, r2 in zip(A, B))
    if ok:
        for i in range(len(A)):
            for j in range(len(A[i])):
                if abs(A[i][j] - B[i][j]) > tol:
                    ok = False
                    break
    if ok:
        print(f"  [PASS] {name}")
        passed += 1
    else:
        print(f"  [FAIL] {name}")
        failed += 1


print("=" * 60)
print("1. Testing expression parser")
print("=" * 60)
expr = parse_expression("x^2 + sin(x) - 2*y + pi")
check("expr eval 1", expr.evaluate(x=1, y=0), 1.0 + math.sin(1) + math.pi)
expr2 = parse_expression("sqrt(x^2 + y^2)")
check("expr eval 2 sqrt", expr2.evaluate(x=3, y=4), 5.0)
expr3 = parse_expression("e^x")
check("expr eval 3 e^x", expr3.evaluate(x=1), math.e)
print()

print("=" * 60)
print("2. Testing linear algebra")
print("=" * 60)
A = [[2, 1], [5, 7]]
b = [11, 41]
x = linalg.solve(A, b)
check("solve Ax=b", x, [4.0, 3.0])
check("det 2x2", linalg.determinant(A), 9.0)
A_inv = linalg.inverse(A)
prod = linalg.multiply(A, A_inv)
check_mat("A * A_inv = I", prod, [[1, 0], [0, 1]], 1e-8)
A_sing = [[1, 2], [2, 4]]
try:
    linalg.inverse(A_sing)
    print("  [FAIL] singular matrix should raise")
    failed += 1
except Exception:
    print("  [PASS] singular matrix raises error")
    passed += 1
print()

print("=" * 60)
print("3. Testing LU / QR / Cholesky decompositions")
print("=" * 60)
A_test = [[4, 3], [6, 3]]
L, U, P = linalg.lu_decompose(A_test)
PA = linalg.mat_vec_multiply(P, [1,0]) if isinstance(P[0], list) else P
LU = linalg.multiply(L, U)
check_mat("LU matches PA", LU, linalg.multiply(P, A_test), 1e-8)
print("  [INFO] LU decomposition verified")
A_sym = [[4, 12, -16], [12, 37, -43], [-16, -43, 98]]
L_chol = linalg.cholesky(A_sym)
LLT = linalg.multiply(L_chol, linalg.transpose(L_chol))
check_mat("Cholesky L L^T = A", LLT, A_sym, 1e-8)
Q, R = linalg.qr_decompose(A_test)
QR = linalg.multiply(Q, R)
check_mat("QR matches A", QR, A_test, 1e-8)
print()

print("=" * 60)
print("4. Testing eigenvalues / eigenvectors")
print("=" * 60)
A_eig = [[2, 1], [1, 2]]
eigs, vecs = linalg.eig(A_eig)
eigs_sorted = sorted(eigs, key=lambda x: x.real)
check("eigenvalues of [[2,1],[1,2]]", [eigs_sorted[0].real, eigs_sorted[1].real], [1.0, 3.0], 1e-6)
print()

print("=" * 60)
print("5. Testing numerical integration")
print("=" * 60)
f1 = lambda x: x**2
check("simpson integral x^2 from 0 to 1", integration.simpson(f1, 0, 1, 100), 1/3, 1e-10)
check("trapezoid integral x^2", integration.trapezoidal(f1, 0, 1, 1000), 1/3, 1e-5)
f_sin = lambda x: math.sin(x)
check("adaptive integral sin(x) from 0 to pi", integration.adaptive_simpson(f_sin, 0, math.pi, 1e-10), 2.0, 1e-8)
print()

print("=" * 60)
print("6. Testing root finding")
print("=" * 60)
f_root = lambda x: x**2 - 2
conv, it, r = roots.bisection(f_root, 1, 2)
check("bisection: sqrt(2)", r, math.sqrt(2), 1e-8)
print(f"       converged: {conv}, iterations: {it}")
conv2, it2, r2 = roots.newton(f_root, 1.5)
check("newton: sqrt(2)", r2, math.sqrt(2), 1e-10)
print(f"       converged: {conv2}, iterations: {it2}")
def f_sys(x):
    return [x[0]**2 + x[1]**2 - 1, x[0] - x[1]]
conv3, it3, r3 = roots.newton_system(f_sys, [1.0, 1.0])
check("newton system: x^2+y^2=1, x=y, x", r3[0], math.sqrt(2)/2, 1e-8)
check("newton system: x^2+y^2=1, x=y, y", r3[1], math.sqrt(2)/2, 1e-8)
print(f"       system converged: {conv3}, iterations: {it3}")
print()

print("=" * 60)
print("7. Testing ODE solvers")
print("=" * 60)
f_ode = lambda t, y: y
t, y = ode.rk4_single(f_ode, 0, 1, 1, 0.01)
check("RK4: dy/dt = y, y(1)", y[-1], math.e, 1e-5)
print(f"       y(1) = {y[-1]:.6f}, expected {math.e:.6f}")
def f_lotka(t, y):
    a, b, c, d = 1.0, 0.1, 1.5, 0.075
    return [a*y[0] - b*y[0]*y[1], -c*y[1] + d*y[0]*y[1]]
t_sys, y_sys = ode.rk4_system(f_lotka, 0, [10, 5], 1, 0.01)
print(f"       Lotka-Volterra: final y = {y_sys[-1]}")
t_rk45, y_rk45 = ode.rk45_fehlberg(f_ode, 0, 1, 1, tol=1e-8)
check("RK45: dy/dt = y, y(1)", y_rk45[-1], math.e, 1e-6)
print(f"       adaptive steps: {len(t_rk45)}")
print()

print("=" * 60)
print("8. Testing interpolation")
print("=" * 60)
x_pts = [0, 1, 2, 3]
y_pts = [0, 1, 4, 9]
check("lagrange at 0.5", interpolation.lagrange_interpolate(x_pts, y_pts, 0.5), 0.25, 1e-10)
check("cubic spline exact at node 1", interpolation.natural_cubic_spline(x_pts, y_pts, 1), 1.0, 1e-10)
check("cubic spline exact at node 2", interpolation.natural_cubic_spline(x_pts, y_pts, 2), 4.0, 1e-10)
print()

print("=" * 60)
print("9. Testing least squares fitting")
print("=" * 60)
import random
random.seed(42)
x_fit = [i/10 for i in range(0, 50)]
y_fit = [2.0*x + 1.0 + (random.random()-0.5)*0.1 for x in x_fit]
coeffs, r2 = fitting.polyfit(x_fit, y_fit, 1)
check("linear fit slope", coeffs[0], 2.0, 0.05)
check("linear fit intercept", coeffs[1], 1.0, 0.05)
print(f"       R^2 = {r2:.6f}, coeffs = {coeffs}")
print()

print("=" * 60)
print("10. Testing descriptive statistics")
print("=" * 60)
data = [1, 2, 3, 4, 5, 6, 7]
desc = stats.describe(data)
check("mean", desc['mean'], 4.0)
check("median", desc['median'], 4.0)
check("std", desc['std'], math.sqrt(4.0), 1e-10)
check("min", desc['min'], 1.0)
check("max", desc['max'], 7.0)
print(f"       quartiles: Q1={desc['Q1']}, Q3={desc['Q3']}")
print()

print("=" * 60)
print("11. Testing FFT / IFFT")
print("=" * 60)
N = 8
signal = [math.sin(2*math.pi*k/N) for k in range(N)]
X = fft_module.fft_radix2(signal)
x_rec = fft_module.ifft_radix2(X)
max_err = max(abs(x_rec[k].real - signal[k]) for k in range(N))
check("ifft reconstruction error", max_err < 1e-10, True)
print(f"       max reconstruction error: {max_err:.2e}")
print()

print("=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Passed: {passed}, Failed: {failed}")
sys.exit(0 if failed == 0 else 1)
