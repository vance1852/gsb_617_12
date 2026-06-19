import sys
import os
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core import linalg as la
from app.core import integrate as ig
from app.core import roots as rt
from app.core import ode as ode_mod
from app.core import interp as ip
from app.core import nlsolve as nl
from app.core import fft_mod as fft_m
from app.core import fitting as fit
from app.core import parser

passed = 0
failed = 0


def check(name, actual, expected, tol=1e-6):
    global passed, failed
    err = abs(actual - expected)
    ok = err < tol
    if ok:
        passed += 1
        print(f"  PASS: {name} (got {actual:.10g}, expected {expected:.10g}, err={err:.2e})")
    else:
        failed += 1
        print(f"  FAIL: {name} (got {actual:.10g}, expected {expected:.10g}, err={err:.2e})")


def check_vec(name, actual, expected, tol=1e-6):
    global passed, failed
    ok = len(actual) == len(expected)
    max_err = 0
    if ok:
        for a, e in zip(actual, expected):
            max_err = max(max_err, abs(a - e))
        ok = max_err < tol
    if ok:
        passed += 1
        print(f"  PASS: {name} (max_err={max_err:.2e})")
    else:
        failed += 1
        print(f"  FAIL: {name} (length match: {len(actual)==len(expected)}, max_err={max_err:.2e})")


def check_mat(name, actual, expected, tol=1e-6):
    global passed, failed
    ok = len(actual) == len(expected)
    max_err = 0
    if ok:
        for i in range(len(actual)):
            if len(actual[i]) != len(expected[i]):
                ok = False
                break
            for j in range(len(actual[i])):
                max_err = max(max_err, abs(actual[i][j] - expected[i][j]))
        ok = ok and max_err < tol
    if ok:
        passed += 1
        print(f"  PASS: {name} (max_err={max_err:.2e})")
    else:
        failed += 1
        print(f"  FAIL: {name} (max_err={max_err:.2e})")


print("=" * 60)
print("1. Expression Parser Tests")
print("=" * 60)
check("2+3*4", parser.evaluate("2+3*4"), 14.0)
check("(2+3)*4", parser.evaluate("(2+3)*4"), 20.0)
check("2^3", parser.evaluate("2^3"), 8.0)
check("-2^2", parser.evaluate("-2^2"), -4.0)
check("sin(pi/2)", parser.evaluate("sin(pi/2)"), 1.0)
check("cos(pi)", parser.evaluate("cos(pi)"), -1.0)
check("exp(0)", parser.evaluate("exp(0)"), 1.0)
check("ln(e)", parser.evaluate("ln(e)"), 1.0, tol=1e-10)
check("sqrt(16)", parser.evaluate("sqrt(16)"), 4.0)
check("abs(-5)", parser.evaluate("abs(-5)"), 5.0)
check("x=3, x^2+1", parser.evaluate("x^2+1", {'x': 3}), 10.0)
check("2x implicit mul", parser.evaluate("2x", {'x': 3}), 6.0)
check("(x+1)(x-1)=x^2-1", parser.evaluate("(x+1)(x-1)", {'x': 3}), 8.0)
check("pi", parser.evaluate("pi"), math.pi, tol=1e-12)
check("e", parser.evaluate("e"), math.e, tol=1e-12)
check("log(1)", parser.evaluate("log(1)"), 0.0)
check("atan2(1,1)", parser.evaluate("atan(1,1)"), math.pi/4, tol=1e-10)

print("\n" + "=" * 60)
print("2. Linear Algebra: solve, det, inverse")
print("=" * 60)

A = [[2, 1, -1], [-3, -1, 2], [-2, 1, 2]]
b = [8, -11, -3]
x_sol = la.solve_linear(A, b)
check_vec("solve 3x3 system [2,3,-1]", x_sol, [2, 3, -1], tol=1e-8)

A2 = [[1, 2], [3, 4]]
d = la.determinant(A2)
check("det([[1,2],[3,4]])=-2", d, -2.0, tol=1e-10)

A3 = [[4, 7], [2, 6]]
inv_A3 = la.matrix_inverse(A3)
prod = la.mat_mult(A3, inv_A3)
check_mat("A*A^{-1}=I 2x2", prod, [[1,0],[0,1]], tol=1e-8)

I3 = la.mat_identity(3)
inv_I3 = la.matrix_inverse(I3)
check_mat("inv(I)=I", inv_I3, I3, tol=1e-10)

print("\n" + "=" * 60)
print("3. Matrix Decompositions: LU, QR, Cholesky")
print("=" * 60)

A4 = [[4, 3], [6, 3]]
L, U, piv, sgn = la.lu_decompose(A4)
PA = [A4[piv[i]] for i in range(2)]
LU = la.mat_mult(L, U)
check_mat("PA = LU (2x2)", LU, PA, tol=1e-10)

A5 = [[12, -51, 4], [6, 167, -68], [-4, 24, -41]]
Q, R = la.qr_decompose(A5)
QR = la.mat_mult(Q, R)
check_mat("QR = A (3x3 Householder)", QR, A5, tol=1e-6)
QtQ = la.mat_mult(la.mat_transpose(Q), Q)
check_mat("Q^T Q = I", QtQ, la.mat_identity(3), tol=1e-8)

A6 = [[4, 12, -16], [12, 37, -43], [-16, -43, 98]]
L6 = la.cholesky_decompose(A6)
LLt = la.mat_mult(L6, la.mat_transpose(L6))
check_mat("LL^T = A (Cholesky 3x3)", LLt, A6, tol=1e-6)

print("\n" + "=" * 60)
print("4. Eigenvalues (QR algorithm)")
print("=" * 60)

A7 = [[2, -1], [-1, 2]]
eigs7, evecs7 = la.eigenvalues(A7)
eigs_sorted = sorted([float(e) if not isinstance(e, complex) else e.real for e in eigs7])
check("eigenvalue 1 of [[2,-1],[-1,2]]", eigs_sorted[0], 1.0, tol=1e-6)
check("eigenvalue 3 of [[2,-1],[-1,2]]", eigs_sorted[1], 3.0, tol=1e-6)

A8 = [[3, 0, 0], [0, 1, 0], [0, 0, 5]]
eigs8, _ = la.eigenvalues(A8)
eigs8r = sorted([float(e) if not isinstance(e, complex) else e.real for e in eigs8])
check("eigenvalues of diag(3,1,5) -> 1", eigs8r[0], 1.0, tol=1e-6)
check("eigenvalues of diag(3,1,5) -> 3", eigs8r[1], 3.0, tol=1e-6)
check("eigenvalues of diag(3,1,5) -> 5", eigs8r[2], 5.0, tol=1e-6)

A9 = [[2, 0], [0, 2]]
eigs9, _ = la.eigenvalues(A9)
check("double eigenvalue 2 (2x2 identity*2)", abs(eigs9[0]) + abs(eigs9[1]), 4.0, tol=1e-6)

print("\n" + "=" * 60)
print("5. Numerical Integration")
print("=" * 60)

i1 = ig.simpson("x^2", 0, 1, n=100)
check("int_0^1 x^2 dx = 1/3 (Simpson)", i1, 1/3, tol=1e-10)

i2 = ig.trapezoidal("x^2", 0, 1, n=1000)
check("int_0^1 x^2 dx = 1/3 (Trapezoid)", i2, 1/3, tol=1e-4)

i3 = ig.simpson("sin(x)", 0, math.pi, n=1000)
check("int_0^pi sin(x) dx = 2 (Simpson)", i3, 2.0, tol=1e-6)

i4 = ig.adaptive_simpson("sin(x)", 0, math.pi, tol=1e-10)
check("int_0^pi sin(x) dx = 2 (Adaptive)", i4, 2.0, tol=1e-8)

i5 = ig.adaptive_simpson("exp(-x^2)", -1, 1, tol=1e-10)
from math import erf
expected5 = math.sqrt(math.pi) * erf(1)
check("int_{-1}^1 e^(-x^2) dx (Adaptive)", i5, expected5, tol=1e-8)

i6 = ig.simpson("1/x", 1, math.e, n=200)
check("int_1^e 1/x dx = 1 (Simpson)", i6, 1.0, tol=1e-6)

print("\n" + "=" * 60)
print("6. Root Finding")
print("=" * 60)

r1 = rt.bisection("x^2 - 2", 1, 2)
check("sqrt(2) via bisection on x^2-2", r1['root'], math.sqrt(2), tol=1e-8)
assert r1['converged']

r2 = rt.newton("x^2 - 2", 1.5)
check("sqrt(2) via Newton on x^2-2", r2['root'], math.sqrt(2), tol=1e-10)
assert r2['converged']
print(f"  Newton iterations for sqrt(2): {r2['iterations']}")

r3 = rt.newton("sin(x)", 3.0)
check("root of sin(x)=pi via Newton", r3['root'], math.pi, tol=1e-8)

r4 = rt.bisection("cos(x) - x", 0, 1)
check("root of cos(x)=x (Dottie number) via bisection", r4['root'], 0.739085, tol=1e-5)

print("\n" + "=" * 60)
print("7. ODE Solvers (RK4, RK45)")
print("=" * 60)

sol_rk4 = ode_mod.rk4("y", 0, 1, 1, n_steps=100)
check("dy/dx=y, y(0)=1, y(1)=e (RK4)", sol_rk4['y'][-1], math.e, tol=1e-6)

sol_rk45 = ode_mod.rk45_adaptive("y", 0, 1, 1, tol=1e-8)
check("dy/dx=y, y(0)=1, y(1)=e (RK45)", sol_rk45['y'][-1], math.e, tol=1e-6)

sol_ode2 = ode_mod.rk4("-2*x*y", 0, 1, 2, n_steps=200)
check("dy/dx=-2xy, y(0)=1, y(2)=e^(-4) (RK4)", sol_ode2['y'][-1], math.exp(-4), tol=1e-4)

print("\n" + "=" * 60)
print("8. ODE Systems (RK4/RK45)")
print("=" * 60)

sys_expr = ["y1", "-y0"]
sys_sol = ode_mod.rk4(sys_expr, 0, [1, 0], math.pi/2, n_steps=200, system=True, n_eq=2)
check_sys_x = sys_sol['y'][-1][0]
check_sys_y = sys_sol['y'][-1][1]
check("System: dy0/dx=y1, dy1/dx=-y0 => y0(pi/2)=0", check_sys_x, 0.0, tol=1e-3)
check("System: y1(pi/2)=-1", check_sys_y, -1.0, tol=1e-3)

sys_sol2 = ode_mod.rk45_adaptive(sys_expr, 0, [1, 0], math.pi/2, tol=1e-8, system=True, n_eq=2)
check("System RK45: y0(pi/2)=0", sys_sol2['y'][-1][0], 0.0, tol=1e-4)
check("System RK45: y1(pi/2)=-1", sys_sol2['y'][-1][1], -1.0, tol=1e-4)

print("\n" + "=" * 60)
print("9. Interpolation (Lagrange, Cubic Spline)")
print("=" * 60)

xs_d = [0, 1, 2, 3]
ys_d = [0, 1, 4, 9]
v_lag = ip.lagrange_interpolate(xs_d, ys_d, 2.5)
check("Lagrange: x^2 at x=2.5 => 6.25", v_lag, 6.25, tol=1e-8)

xs_s = [0, 1, 2, 3, 4]
ys_s = [0, 1, 0, 1, 0]
v_spline = ip.natural_cubic_spline(xs_s, ys_s, 2.0)
check("Cubic spline at node x=2 => 0", v_spline, 0.0, tol=1e-8)

xs_lin = [0, 1, 2, 3]
ys_lin = [0, 2, 4, 6]
v_sl = ip.natural_cubic_spline(xs_lin, ys_lin, 1.5)
check("Cubic spline on linear data: y(1.5)=3", v_sl, 3.0, tol=1e-6)

print("\n" + "=" * 60)
print("10. Nonlinear Systems (Multivariate Newton)")
print("=" * 60)

nl1 = nl.multivariate_newton(["x^2 + y^2 - 1", "x - y"], [1.0, 0.5])
r = nl1['root']
check("Nonlinear system: x^2+y^2=1, x=y => x=sqrt(1/2)", r[0], math.sqrt(0.5), tol=1e-8)
check("Nonlinear system: y=sqrt(1/2)", r[1], math.sqrt(0.5), tol=1e-8)

nl2 = nl.multivariate_newton(["x + y - 3", "x^2 + y^2 - 5"], [1.0, 2.0])
r2 = nl2['root']
check("Nonlinear: x+y=3, x^2+y^2=5 => x=1,y=2 or x=2,y=1 (sum=3)", sum(r2), 3.0, tol=1e-6)
check("Nonlinear: x^2+y^2=5", r2[0]**2 + r2[1]**2, 5.0, tol=1e-6)

print("\n" + "=" * 60)
print("11. FFT")
print("=" * 60)

N = 8
signal = [math.sin(2 * math.pi * 1 * k / N) for k in range(N)]
spec = fft_m.fft(signal)
recovered = fft_m.ifft(spec)
max_err_fft = max(abs(recovered[i].real - signal[i]) for i in range(N))
check("FFT->IFFT recovers original signal (max_err)", max_err_fft, 0.0, tol=1e-10)

signal2 = [1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0]
spec2 = fft_m.fft(signal2)
rec2 = fft_m.ifft(spec2)
max_err2 = max(abs(rec2[i].real - signal2[i]) for i in range(8))
check("FFT->IFFT on symmetric signal", max_err2, 0.0, tol=1e-10)

delta = [1.0] + [0.0]*7
spec_delta = fft_m.fft(delta)
flat = all(abs(c.real - 1.0) < 1e-10 and abs(c.imag) < 1e-10 for c in spec_delta)
print(f"  {'PASS' if flat else 'FAIL'}: FFT of delta=[1,0,0,...] is all ones")
if flat: passed += 1
else: failed += 1

print("\n" + "=" * 60)
print("12. Curve Fitting & Descriptive Statistics")
print("=" * 60)

xs_f = [0, 1, 2, 3, 4, 5]
ys_f = [0.1, 1.0, 4.2, 8.8, 15.8, 25.1]
fit_res = fit.polynomial_fit(xs_f, ys_f, 2)
print(f"  Quadratic fit coefficients (high->low): {fit_res['coefficients']}")
print(f"  R^2: {fit_res['r_squared']:.6f}")
check("Quadratic fit R^2 > 0.99", fit_res['r_squared'], 1.0, tol=0.02)

xs_lin_fit = [1, 2, 3, 4, 5]
ys_lin_fit = [2, 4, 6, 8, 10]
fit_lin = fit.polynomial_fit(xs_lin_fit, ys_lin_fit, 1)
check("Linear fit y=2x: slope=2", abs(fit_lin['coefficients'][0] - 2.0), 0.0, tol=1e-8)
check("Linear fit y=2x: intercept~0", abs(fit_lin['coefficients'][1]), 0.0, tol=1e-8)
check("Linear fit perfect R^2=1", fit_lin['r_squared'], 1.0, tol=1e-10)

data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
st = fit.descriptive_stats(data)
check("mean of 1..10 = 5.5", st['mean'], 5.5, tol=1e-10)
check("min = 1", st['min'], 1.0)
check("max = 10", st['max'], 10.0)
check("median = 5.5", st['median'], 5.5)
check("population variance of 1..10", st['variance_population'], 8.25, tol=1e-8)
check("Q1 of 1..10", st['Q1'], 3.25, tol=1e-8)
check("Q3 of 1..10", st['Q3'], 7.75, tol=1e-8)

print("\n" + "=" * 60)
print("13. Error Handling Tests")
print("=" * 60)

try:
    la.solve_linear([[1, 1], [1, 1]], [2, 2])
    print("  FAIL: Should raise SingularMatrixError")
    failed += 1
except la.SingularMatrixError:
    print("  PASS: Singular matrix detected")
    passed += 1
except Exception as e:
    print(f"  PASS: Singular matrix raised error: {type(e).__name__}")
    passed += 1

try:
    ig.trapezoidal("x^2", 2, 1, 10)
    print("  FAIL: Should raise InvalidIntervalError")
    failed += 1
except Exception:
    print("  PASS: Invalid interval (a>=b) caught")
    passed += 1

try:
    rt.bisection("x^2 + 1", 0, 1)
    print("  FAIL: Should raise error (no sign change)")
    failed += 1
except Exception:
    print("  PASS: No sign change in bisection caught")
    passed += 1

try:
    la.cholesky_decompose([[1, 2], [2, 1]])
    print("  FAIL: Should raise NonPositiveDefiniteError")
    failed += 1
except Exception:
    print("  PASS: Non-SPD matrix caught in Cholesky")
    passed += 1

try:
    parser.evaluate("2 +* 3")
    print("  FAIL: Should raise ParseError")
    failed += 1
except Exception:
    print("  PASS: Bad expression caught")
    passed += 1

try:
    ip.lagrange_interpolate([1, 1], [1, 2], 1)
    print("  FAIL: Should raise error for duplicate nodes")
    failed += 1
except Exception:
    print("  PASS: Duplicate nodes caught")
    passed += 1

try:
    nl.multivariate_newton(["x+y"], [1.0, 2.0])
    print("  FAIL: Should raise dimension mismatch")
    failed += 1
except Exception:
    print("  PASS: Dimension mismatch caught")
    passed += 1

print("\n" + "=" * 60)
print(f"RESULTS: {passed} passed, {failed} failed, total {passed+failed}")
print("=" * 60)

if failed > 0:
    sys.exit(1)
else:
    print("ALL TESTS PASSED!")
    sys.exit(0)
