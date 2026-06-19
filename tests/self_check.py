"""Self-validation script for the Mercury numerical service.

Run with:  python -m tests.self_check    (from project root)
       or: python tests/self_check.py

Each check compares against an analytical / known answer. The script prints a
PASS/FAIL summary and exits with a non-zero status if anything fails.
"""

from __future__ import annotations

import math
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mercury import linalg, calculus, analysis
from mercury.expression import parse, evaluate, ExpressionError


PASSED = 0
FAILED = 0
FAILURES = []


def check(name, cond, detail=""):
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print(f"  PASS  {name}")
    else:
        FAILED += 1
        FAILURES.append((name, detail))
        print(f"  FAIL  {name}  {detail}")


def approx(a, b, tol=1e-7):
    return abs(a - b) <= tol * (1.0 + max(abs(a), abs(b)))


def vec_close(a, b, tol=1e-7):
    return len(a) == len(b) and all(approx(x, y, tol) for x, y in zip(a, b))


def mat_close(A, B, tol=1e-7):
    if len(A) != len(B):
        return False
    return all(vec_close(ra, rb, tol) for ra, rb in zip(A, B))


def section(title):
    print(f"\n[{title}]")


# ---------------------------------------------------------------------------
# Expression parser
# ---------------------------------------------------------------------------
section("Expression parser")
check("constant pi", approx(evaluate("pi", {}), math.pi))
check("sin(pi/2)", approx(evaluate("sin(pi/2)", {}), 1.0))
check("x^2 - 2 at sqrt(2)", approx(parse("x^2 - 2", ["x"])(math.sqrt(2)), 0.0, 1e-12))
check("multivar sin(x)*cos(y)", approx(parse("sin(x)*cos(y)", ["x", "y"])(0.3, 0.4),
                                       math.sin(0.3) * math.cos(0.4)))
check("unary minus and ^", approx(parse("-x^2", ["x"])(3.0), -9.0))
check("right-associative ^", approx(parse("2^3^2", [])(), 512.0))
try:
    evaluate("1/0", {})
    check("division by zero raises", False)
except ExpressionError:
    check("division by zero raises", True)
try:
    evaluate("foo(1)", {})
    check("unknown function raises", False)
except ExpressionError:
    check("unknown function raises", True)
try:
    parse("1+", [])
    check("syntax error raises", False)
except ExpressionError:
    check("syntax error raises", True)


# ---------------------------------------------------------------------------
# Linear algebra
# ---------------------------------------------------------------------------
section("Linear algebra")
A = [[4.0, 3.0, 2.0], [1.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
b = [1.0, 2.0, 3.0]
x = linalg.solve(A, b)
check("Ax=b residual", vec_close(linalg.matvec(A, x), b, 1e-9))

# determinant
A2 = [[1.0, 2.0], [3.0, 4.0]]
check("det 2x2", approx(linalg.determinant(A2), -2.0))
check("det 3x3", approx(linalg.determinant([[2, 0, 1], [3, 1, 4], [1, 2, 1]]), -9.0))

# inverse
A3 = [[4.0, 3.0], [6.0, 3.0]]
inv = linalg.inverse(A3)
prod = linalg.matmul(A3, inv)
check("A * A^-1 = I", mat_close(prod, [[1, 0], [0, 1]], 1e-9))

# singular -> error
try:
    linalg.inverse([[1.0, 2.0], [2.0, 4.0]])
    check("singular matrix raises", False)
except linalg.LinAlgError:
    check("singular matrix raises", True)

# LU
L, U, piv, sign = linalg.lu_decompose(A)
P = [[1.0 if piv[i] == j else 0.0 for j in range(3)] for i in range(3)]
PA = linalg.matmul(P, A)
LU = linalg.matmul(L, U)
check("PA = LU", mat_close(PA, LU, 1e-9))

# QR
Aqr = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]]
Q, R = linalg.qr_decompose(Aqr)
QtQ = linalg.matmul(linalg.transpose(Q), Q)
check("Q^T Q = I", mat_close(QtQ, linalg.identity(3), 1e-9))
check("QR = A", mat_close(linalg.matmul(Q, R), Aqr, 1e-9))

# Cholesky
SPD = [[4.0, 12.0, -16.0], [12.0, 37.0, -43.0], [-16.0, -43.0, 98.0]]
Lc = linalg.cholesky(SPD)
LLt = linalg.matmul(Lc, linalg.transpose(Lc))
check("LL^T = A (Cholesky)", mat_close(LLt, SPD, 1e-9))
try:
    linalg.cholesky([[1.0, 2.0], [2.0, 1.0]])
    check("non-PD raises", False)
except linalg.LinAlgError:
    check("non-PD raises", True)

# Eigenvalues - diagonal
eigs = linalg.eigenvalues([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 5.0]])
real_eigs = sorted(e.real for e in eigs)
check("diag eigenvalues", vec_close(real_eigs, [2.0, 3.0, 5.0], 1e-7))

# Eigenvalues - symmetric
Asym = [[2.0, 1.0], [1.0, 2.0]]
eigs2 = sorted(e.real for e in linalg.eigenvalues(Asym))
check("sym 2x2 eigenvalues {1,3}", vec_close(eigs2, [1.0, 3.0], 1e-7))

# Eigenvectors via inverse iteration
eigs3, vecs3 = linalg.eigen([[2.0, 1.0], [1.0, 2.0]])
ok_pair = False
for lam, v in zip(eigs3, vecs3):
    if v is None:
        continue
    Av = linalg.matvec([[2.0, 1.0], [1.0, 2.0]], v)
    lv = [lam.real * vi for vi in v]
    if vec_close(Av, lv, 1e-5):
        ok_pair = True
check("eigenvector residual", ok_pair)


# ---------------------------------------------------------------------------
# Calculus
# ---------------------------------------------------------------------------
section("Calculus / integration / roots / ODE")

# integrals: ∫_0^pi sin(x) dx = 2
fsin = lambda x: math.sin(x)
check("trapezoid sin", approx(calculus.trapezoid(fsin, 0, math.pi, 2000), 2.0, 1e-4))
check("simpson sin", approx(calculus.simpson(fsin, 0, math.pi, 1000), 2.0, 1e-9))
check("adaptive simpson sin", approx(calculus.adaptive_simpson(fsin, 0, math.pi, 1e-10), 2.0, 1e-9))

# ∫_0^1 x^2 dx = 1/3
check("simpson x^2", approx(calculus.simpson(lambda x: x * x, 0, 1, 100), 1 / 3, 1e-9))

# bisection: x^2 - 2 in [1,2] -> sqrt(2)
root, ok, it = calculus.bisection(lambda x: x * x - 2, 1.0, 2.0, tol=1e-12)
check("bisection sqrt(2)", ok and approx(root, math.sqrt(2), 1e-9))

# newton: cos(x) - x in (0, 1) -> ~0.7390851332
root2, ok2, it2 = calculus.newton(lambda x: math.cos(x) - x, 0.5, tol=1e-12)
check("newton cos(x)-x", ok2 and approx(root2, 0.7390851332151607, 1e-9))

# RK4: dy/dx = y, y(0)=1, y(1) = e
pts = calculus.rk4(lambda x, y: y, 0.0, 1.0, 1.0, n=200)
check("RK4 exp", approx(pts[-1][1], math.e, 1e-6))

# RK4 system: SHO y'' = -y -> [y, y']
def sho(x, y):
    return [y[1], -y[0]]
pts_sys = calculus.rk4_system(sho, 0.0, [1.0, 0.0], math.pi, n=2000)
check("RK4 system cos(pi)", approx(pts_sys[-1][1][0], -1.0, 1e-5))

# RK45 adaptive: same problem
pts_a = calculus.rk45_adaptive(sho, 0.0, [1.0, 0.0], 2 * math.pi, rtol=1e-8, atol=1e-10)
last = pts_a[-1][1]
check("RK45 SHO returns to (1,0)", vec_close(last, [1.0, 0.0], 1e-5))

# Nonlinear system: f1 = x^2 + y^2 - 2, f2 = x - y -> (1,1) or (-1,-1)
def F(v):
    x, y = v
    return [x * x + y * y - 2, x - y]
sol, okn, itn = calculus.newton_system(F, [2.0, 0.5])
check("nonlinear system circle&line",
      okn and approx(sol[0], sol[1], 1e-9) and approx(sol[0] ** 2 + sol[1] ** 2, 2.0, 1e-9))


# ---------------------------------------------------------------------------
# Analysis: fit / interp / stats / FFT
# ---------------------------------------------------------------------------
section("Analysis")

# Polyfit on perfect parabola
xs = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
ys = [3 * x * x + 2 * x + 1 for x in xs]
coeffs, r2 = analysis.polyfit(xs, ys, 2)
check("polyfit coeffs", vec_close(coeffs, [1.0, 2.0, 3.0], 1e-8))
check("polyfit R^2 = 1", approx(r2, 1.0, 1e-9))

# Lagrange exact on parabola
xs_l = [0.0, 1.0, 2.0]
ys_l = [1.0, 6.0, 15.0]   # 2x^2+3x+1
yq = analysis.lagrange_interpolate(xs_l, ys_l, 1.5)
check("lagrange parabola", approx(yq, 2 * 1.5 * 1.5 + 3 * 1.5 + 1, 1e-9))

# duplicate x raises
try:
    analysis.lagrange_interpolate([1.0, 1.0], [2.0, 3.0], 1.5)
    check("lagrange duplicates raise", False)
except analysis.DataError:
    check("lagrange duplicates raise", True)

# Cubic spline reproduces sin reasonably
xs_s = [i * math.pi / 8 for i in range(9)]
ys_s = [math.sin(v) for v in xs_s]
sp = analysis.CubicSpline(xs_s, ys_s)
err = max(abs(sp(0.3) - math.sin(0.3)), abs(sp(2.1) - math.sin(2.1)))
check("cubic spline sin error", err < 1e-3)

# Stats
st = analysis.describe([1.0, 2.0, 3.0, 4.0, 5.0])
check("stats mean", approx(st["mean"], 3.0))
check("stats median", approx(st["median"], 3.0))
check("stats q1/q3", approx(st["q1"], 2.0) and approx(st["q3"], 4.0))
check("stats variance (pop)", approx(st["variance"], 2.0))

# FFT roundtrip
signal = [complex(math.sin(2 * math.pi * 3 * i / 16)) for i in range(16)]
spec = analysis.fft(signal)
back = analysis.ifft(spec)
diff = max(abs(signal[i] - back[i]) for i in range(16))
check("FFT/IFFT roundtrip", diff < 1e-9)

# FFT of impulse: delta -> all-ones
impulse = [complex(0)] * 8
impulse[0] = complex(1)
spec2 = analysis.fft(impulse)
check("FFT impulse all ones", all(abs(v - complex(1, 0)) < 1e-12 for v in spec2))

# FFT non-pow2 raises
try:
    analysis.fft([1, 2, 3])
    check("FFT non-pow2 raises", False)
except analysis.DataError:
    check("FFT non-pow2 raises", True)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print(f"\n--- {PASSED} passed, {FAILED} failed ---")
if FAILED:
    print("Failures:")
    for name, detail in FAILURES:
        print(f"  - {name}: {detail}")
    sys.exit(1)
sys.exit(0)
