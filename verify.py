import sys
import os
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from numerical_api.parser.expression import evaluate, compile_expr, ExprError
from numerical_api.core.linalg import (
    solve_linear, determinant, inverse, lu_decomp, cholesky, qr_decomp,
    qr_eigen, mat_mul, mat_identity, LinAlgError
)
from numerical_api.core.integration import trapezoidal, simpson, adaptive_simpson
from numerical_api.core.roots import bisect, newton, newton_system
from numerical_api.core.ode import rk4, rk45
from numerical_api.core.fitting import polyfit
from numerical_api.core.interpolation import lagrange, natural_cubic_spline
from numerical_api.core.fft_mod import fft, ifft, fft_real, FFTError
from numerical_api.core.stats import describe

passed = 0
failed = 0


def check(name, condition, tol=1e-8):
    global passed, failed
    ok = False
    if isinstance(condition, bool):
        ok = condition
    elif isinstance(condition, (int, float)):
        ok = abs(condition) < tol
    else:
        ok = all(abs(x) < tol for x in condition)
    if ok:
        passed += 1
        print(f"  [PASS] {name}")
    else:
        failed += 1
        print(f"  [FAIL] {name}")


print("=" * 60)
print("  1. 表达式解析器测试")
print("=" * 60)

try:
    check("常量 pi", abs(evaluate("pi") - math.pi))
    check("常量 e", abs(evaluate("e") - math.e))
    check("简单算术 2+3*4", abs(evaluate("2+3*4") - 14))
    check("括号与优先级 (2+3)*4", abs(evaluate("(2+3)*4") - 20))
    check("幂运算 2^10", abs(evaluate("2^10") - 1024))
    check("一元负号 -3+5", abs(evaluate("-3+5") - 2))
    check("函数 sin(pi/2)", abs(evaluate("sin(pi/2)") - 1.0))
    check("函数 exp(1)", abs(evaluate("exp(1)") - math.e))
    check("多变量 x^2 + y", abs(evaluate("x^2 + y", {'x': 3, 'y': 1}) - 10))
    check("sqrt(2)", abs(evaluate("sqrt(2)") - math.sqrt(2)))
    check("log(e^3)", abs(evaluate("log(exp(3))") - 3))
    print("表达式解析器全部通过!")
except Exception as e:
    print(f"表达式测试异常: {e}")

print()
print("=" * 60)
print("  2. 线性代数测试")
print("=" * 60)

A = [[2, 1, -1], [-3, -1, 2], [-2, 1, 2]]
b = [8, -11, -3]
x = solve_linear(A, b)
check("解 Ax=b (已知解 x=2,y=3,z=-1)", [x[0] - 2, x[1] - 3, x[2] + 1])

A2 = [[1, 2], [3, 4]]
det2 = determinant(A2)
check("2x2行列式 det([[1,2],[3,4]]) = -2", abs(det2 - (-2)))

A3 = [[6, 1, 1], [4, -2, 5], [2, 8, 7]]
det3 = determinant(A3)
check("3x3行列式", abs(det3 - (-306)))

Ainv = inverse(A2)
I = mat_mul(A2, Ainv)
Itrue = mat_identity(2)
check("矩阵求逆 AA^-1 = I", [I[i][j] - Itrue[i][j] for i in range(2) for j in range(2)], tol=1e-8)

L, U, P, sign = lu_decomp(A)
PA = [[A[P[i]][j] for j in range(3)] for i in range(3)]
LU = mat_mul(L, U)
check("LU分解 PA = LU", [PA[i][j] - LU[i][j] for i in range(3) for j in range(3)])

A_sym = [[4, 12, -16], [12, 37, -43], [-16, -43, 98]]
Lchol = cholesky(A_sym)
Lt = [[Lchol[j][i] for j in range(3)] for i in range(3)]
LLt = mat_mul(Lchol, Lt)
check("Cholesky分解 LL^T = A", [A_sym[i][j] - LLt[i][j] for i in range(3) for j in range(3)])

Aqr = [[12, -51, 4], [6, 167, -68], [-4, 24, -41]]
Q, R = qr_decomp(Aqr)
QR = mat_mul(Q, R)
Qt = [[Q[j][i] for j in range(3)] for i in range(3)]
QtQ = mat_mul(Qt, Q)
check("QR分解 QR = A", [Aqr[i][j] - QR[i][j] for i in range(3) for j in range(3)], tol=1e-6)
check("Q正交性 Q^T Q = I", [QtQ[i][j] - (1 if i == j else 0) for i in range(3) for j in range(3)], tol=1e-6)

A_eig = [[2, -1], [-1, 2]]
evals, evecs = qr_eigen(A_eig)
evals_sorted = sorted(evals)
check("特征值: [[2,-1],[-1,2]] 特征值应为1和3",
      [evals_sorted[0] - 1, evals_sorted[1] - 3], tol=1e-6)

print()
print("=" * 60)
print("  3. 数值积分测试")
print("=" * 60)

f_x2 = compile_expr("x^2")
f1 = lambda x: f_x2(x=x)
check("梯形法 ∫0-1 x²dx = 1/3", abs(trapezoidal(f1, 0, 1, 10000) - 1/3), tol=1e-4)
check("辛普森法 ∫0-1 x²dx = 1/3", abs(simpson(f1, 0, 1, 100) - 1/3), tol=1e-10)

f_sin = compile_expr("sin(x)")
f2 = lambda x: f_sin(x=x)
check("辛普森法 ∫0-pi sin(x)dx = 2", abs(simpson(f2, 0, math.pi, 200) - 2.0), tol=1e-8)

val, err, depth = adaptive_simpson(f2, 0, math.pi, tol=1e-10)
check("自适应辛普森 ∫0-pi sin(x)dx = 2", abs(val - 2.0), tol=1e-10)
print(f"    自适应递归深度: {depth}, 误差估计: {err:.2e}")

f_exp = compile_expr("exp(-x^2)")
f3 = lambda x: f_exp(x=x)
val, _, _ = adaptive_simpson(f3, -1, 1, tol=1e-10)
exact_gauss = math.erf(1) * math.sqrt(math.pi)
check("自适应辛普森 ∫-1-1 exp(-x²)dx = erf(1)*√π", abs(val - exact_gauss), tol=1e-8)

print()
print("=" * 60)
print("  4. 方程求根测试")
print("=" * 60)

f_sqrt2 = compile_expr("x^2 - 2")
f_r = lambda x: f_sqrt2(x=x)
res = bisect(f_r, 1, 2, tol=1e-12)
check(f"二分法求√2: root={res['root']:.10f}, conv={res['converged']}", abs(res['root'] - math.sqrt(2)), tol=1e-10)

res = newton(f_r, 1.0, tol=1e-12)
check(f"牛顿法求√2: root={res['root']:.10f}, iters={res['iterations']}", abs(res['root'] - math.sqrt(2)), tol=1e-10)

f_cos = compile_expr("cos(x) - x")
f_c = lambda x: f_cos(x=x)
res = newton(f_c, 0.5, tol=1e-12)
check("牛顿法求 cos(x)=x 的根 (Dottie数≈0.739085)", abs(res['root'] - 0.7390851332), tol=1e-8)


def sys_func(xvec):
    x, y = xvec
    return [x * x + y * y - 1, x - y]

res = newton_system(sys_func, [1.0, 0.0], tol=1e-10)
check("多元牛顿法解 x²+y²=1, x=y (解(√2/2,√2/2))",
      [res['root'][0] - math.sqrt(2)/2, res['root'][1] - math.sqrt(2)/2], tol=1e-8)

print()
print("=" * 60)
print("  5. 常微分方程测试")
print("=" * 60)

f_ode = compile_expr("y")
def ode_f(x, y): return f_ode(x=x, y=y)
res = rk4(ode_f, 0.0, 1.0, 1.0, 100)
check("RK4 dy/dx=y, y(0)=1, y(1)=e", abs(res['y'][-1] - math.e), tol=1e-6)

f_ode2 = compile_expr("-y + x")
def ode_f2(x, y): return f_ode2(x=x, y=y)
res = rk4(ode_f2, 0.0, 0.0, 2.0, 200)
exact = lambda x: math.exp(-x) + x - 1
check("RK4 dy/dx=x-y, y(0)=0 解析解y(x)=e^-x+x-1", abs(res['y'][-1] - exact(2.0)), tol=1e-5)

res = rk45(ode_f, 0.0, 1.0, 1.0, tol=1e-10)
check(f"RK45(自适应) dy/dx=y, y(1)=e, steps={res['steps']}", abs(res['y'][-1] - math.e), tol=1e-8)


def sys_ode(x, y):
    y1, y2 = y
    return [y2, -y1]

res = rk4(sys_ode, 0.0, [1.0, 0.0], math.pi, 500)
check("RK4二阶方程组: 简谐振动 y''=-y, y(0)=1, y'(0)=0, y(pi)=-1",
      abs(res['y'][-1][0] - (-1.0)), tol=1e-4)

print()
print("=" * 60)
print("  6. 曲线拟合测试")
print("=" * 60)

xs = [0.0, 1.0, 2.0, 3.0, 4.0]
ys = [1.0, 3.0, 5.0, 7.0, 9.0]
res = polyfit(xs, ys, 1)
check("线性拟合 y=2x+1: 系数应约为[1,2]", [res['coefficients'][0] - 1, res['coefficients'][1] - 2], tol=1e-8)
check("线性拟合 R²应接近1", abs(res['r_squared'] - 1.0), tol=1e-10)

xs2 = [i * 0.1 for i in range(21)]
ys2 = [x * x + 0.01 * ((-1)**i) for i, x in enumerate(xs2)]
res2 = polyfit(xs2, ys2, 2)
check("二次拟合 y=x²+noise: 系数约为[0,0,1]",
      [res2['coefficients'][0], res2['coefficients'][1], res2['coefficients'][2] - 1.0], tol=0.05)
check("二次拟合 R²接近1", abs(res2['r_squared'] - 1.0), tol=0.01)

print()
print("=" * 60)
print("  7. 插值测试")
print("=" * 60)

xs_i = [0, 1, 2, 3]
ys_i = [0, 1, 4, 9]
xev = [0.5, 1.5, 2.5]
yev = lagrange(xs_i, ys_i, xev)
check("拉格朗日插值 x², x=0.5→0.25", abs(yev[0] - 0.25), tol=1e-10)
check("拉格朗日插值 x², x=1.5→2.25", abs(yev[1] - 2.25), tol=1e-10)

yspl = natural_cubic_spline(xs_i, ys_i, xs_i)
check("三次样条插值在结点处精确 (0,1,4,9)",
      [abs(yspl[i] - ys_i[i]) for i in range(4)], tol=1e-10)
xs_lin = [0, 1, 2, 3, 4]
ys_lin = [0, 1, 2, 3, 4]
yspl_lin = natural_cubic_spline(xs_lin, ys_lin, [0.5, 1.5, 2.5])
check("三次样条对线性数据精确还原",
      [abs(yspl_lin[i] - (0.5 + i)) for i in range(3)], tol=1e-10)

print()
print("=" * 60)
print("  8. FFT测试")
print("=" * 60)

import cmath
N = 8
signal = [math.sin(2 * math.pi * k / N) for k in range(N)]
X = fft(signal)
xrec = ifft(X)
check("FFT→IFFT 复原原信号", [abs(xrec[k].real - signal[k]) + abs(xrec[k].imag) for k in range(N)], tol=1e-10)

N2 = 16
dc = 2.0
freq1 = 3
ampl = 1.5
signal2 = [dc + ampl * math.sin(2 * math.pi * freq1 * k / N2) for k in range(N2)]
X2 = fft(signal2)
check("FFT直流分量正确 (≈dc*N2)", abs(X2[0].real - dc * N2), tol=1e-8)
check("FFT频点幅值正确 (≈ampl*N2/2)", abs(abs(X2[freq1]) - ampl * N2 / 2), tol=1e-8)

print()
print("=" * 60)
print("  9. 描述统计测试")
print("=" * 60)

data = [3, 1, 4, 1, 5, 9, 2, 6]
st = describe(data)
check(f"均值={st['mean']}", abs(st['mean'] - (3+1+4+1+5+9+2+6)/8), tol=1e-10)
check("min=1", abs(st['min'] - 1))
check("max=9", abs(st['max'] - 9))
check("中位数=(3+4)/2=3.5", abs(st['median'] - 3.5))

print()
print("=" * 60)
print(f"  验证完成! 通过: {passed}, 失败: {failed}")
print("=" * 60)
if failed == 0:
    print("  所有算法验证通过!")
else:
    print("  有测试失败，请检查实现。")
    sys.exit(1)
