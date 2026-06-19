from flask import Flask, request, jsonify
from flask_cors import CORS
import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from numerical_api.parser.expression import compile_expr, ExprError
from numerical_api.core.linalg import (
    solve_linear, determinant, inverse, lu_decomp, cholesky, qr_decomp,
    qr_eigen, mat_mul, mat_identity, mat_zeros, LinAlgError
)
from numerical_api.core.integration import trapezoidal, simpson, adaptive_simpson, IntegrationError
from numerical_api.core.roots import bisect, newton, newton_system, RootError
from numerical_api.core.ode import rk4, rk45, ODEError
from numerical_api.core.fitting import polyfit, FitError
from numerical_api.core.interpolation import lagrange, natural_cubic_spline, InterpError
from numerical_api.core.fft_mod import fft, ifft, fft_real, FFTError
from numerical_api.core.stats import describe, StatsError

app = Flask(__name__)
CORS(app)


def make_error(msg, code=400):
    return jsonify({'error': str(msg)}), code


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'service': 'numerical-api'})


@app.route('/api/linalg/solve', methods=['POST'])
def api_solve():
    try:
        d = request.get_json(force=True)
        A = d['A']
        b = d['b']
        x = solve_linear(A, b)
        return jsonify({'solution': x})
    except (LinAlgError, KeyError, TypeError) as e:
        return make_error(e)


@app.route('/api/linalg/det', methods=['POST'])
def api_det():
    try:
        d = request.get_json(force=True)
        A = d['A']
        det = determinant(A)
        return jsonify({'determinant': det})
    except (LinAlgError, KeyError, TypeError) as e:
        return make_error(e)


@app.route('/api/linalg/inverse', methods=['POST'])
def api_inv():
    try:
        d = request.get_json(force=True)
        A = d['A']
        Ainv = inverse(A)
        return jsonify({'inverse': Ainv})
    except (LinAlgError, KeyError, TypeError) as e:
        return make_error(e)


@app.route('/api/linalg/lu', methods=['POST'])
def api_lu():
    try:
        d = request.get_json(force=True)
        A = d['A']
        L, U, P, sign = lu_decomp(A)
        PA = [[A[P[i]][j] for j in range(len(A))] for i in range(len(A))]
        LU = mat_mul(L, U)
        return jsonify({'L': L, 'U': U, 'P': P, 'sign': sign,
                        'verify_LU_equals_PA': all(abs(PA[i][j] - LU[i][j]) < 1e-8 for i in range(len(L)) for j in range(len(L)))})
    except (LinAlgError, KeyError, TypeError) as e:
        return make_error(e)


@app.route('/api/linalg/cholesky', methods=['POST'])
def api_chol():
    try:
        d = request.get_json(force=True)
        A = d['A']
        L = cholesky(A)
        Lt = [[L[j][i] for j in range(len(L))] for i in range(len(L))]
        LLt = mat_mul(L, Lt)
        return jsonify({'L': L,
                        'verify_LLT_equals_A': all(abs(A[i][j] - LLt[i][j]) < 1e-8 for i in range(len(L)) for j in range(len(L)))})
    except (LinAlgError, KeyError, TypeError) as e:
        return make_error(e)


@app.route('/api/linalg/qr', methods=['POST'])
def api_qr():
    try:
        d = request.get_json(force=True)
        A = d['A']
        Q, R = qr_decomp(A)
        QR = mat_mul(Q, R)
        QtQ = mat_mul([[Q[j][i] for j in range(len(Q))] for i in range(len(Q))], Q)
        I = mat_identity(len(Q))
        return jsonify({'Q': Q, 'R': R,
                        'verify_QR_equals_A': all(abs(A[i][j] - QR[i][j]) < 1e-8 for i in range(len(A)) for j in range(len(A[0]))),
                        'verify_Q_orthogonal': all(abs(QtQ[i][j] - I[i][j]) < 1e-8 for i in range(len(Q)) for j in range(len(Q)))})
    except (LinAlgError, KeyError, TypeError) as e:
        return make_error(e)


@app.route('/api/linalg/eigen', methods=['POST'])
def api_eigen():
    try:
        d = request.get_json(force=True)
        A = d['A']
        eigenvalues, eigenvectors = qr_eigen(A)
        pairs = sorted(zip(eigenvalues, eigenvectors), key=lambda p: -p[0])
        return jsonify({'eigenvalues': [p[0] for p in pairs], 'eigenvectors': [p[1] for p in pairs]})
    except (LinAlgError, KeyError, TypeError) as e:
        return make_error(e)


@app.route('/api/integrate/trapezoidal', methods=['POST'])
def api_trap():
    try:
        d = request.get_json(force=True)
        f = compile_expr(d['expr'])
        vars_ = f.vars
        if len(vars_) != 1 or vars_[0] not in ('x', 't'):
            return make_error("积分表达式必须是单变量函数")
        vname = vars_[0]
        a = float(d['a'])
        b = float(d['b'])
        n = int(d.get('n', 1000))
        val = trapezoidal(lambda xv: f(**{vname: xv}), a, b, n)
        return jsonify({'integral': val})
    except (ExprError, IntegrationError, KeyError, TypeError, ValueError) as e:
        return make_error(e)


@app.route('/api/integrate/simpson', methods=['POST'])
def api_simp():
    try:
        d = request.get_json(force=True)
        f = compile_expr(d['expr'])
        vars_ = f.vars
        if len(vars_) != 1:
            return make_error("积分表达式必须是单变量函数")
        vname = vars_[0]
        a = float(d['a'])
        b = float(d['b'])
        n = int(d.get('n', 1000))
        val = simpson(lambda xv: f(**{vname: xv}), a, b, n)
        return jsonify({'integral': val})
    except (ExprError, IntegrationError, KeyError, TypeError, ValueError) as e:
        return make_error(e)


@app.route('/api/integrate/adaptive', methods=['POST'])
def api_adapt():
    try:
        d = request.get_json(force=True)
        f = compile_expr(d['expr'])
        vars_ = f.vars
        if len(vars_) != 1:
            return make_error("积分表达式必须是单变量函数")
        vname = vars_[0]
        a = float(d['a'])
        b = float(d['b'])
        tol = float(d.get('tol', 1e-8))
        val, err, depth = adaptive_simpson(lambda xv: f(**{vname: xv}), a, b, tol)
        return jsonify({'integral': val, 'error_estimate': err, 'recursion_depth': depth})
    except (ExprError, IntegrationError, KeyError, TypeError, ValueError) as e:
        return make_error(e)


@app.route('/api/roots/bisect', methods=['POST'])
def api_bisect():
    try:
        d = request.get_json(force=True)
        f = compile_expr(d['expr'])
        vars_ = f.vars
        if len(vars_) != 1:
            return make_error("求根表达式必须是单变量函数")
        vname = vars_[0]
        a = float(d['a'])
        b = float(d['b'])
        tol = float(d.get('tol', 1e-10))
        max_iter = int(d.get('max_iter', 100))
        res = bisect(lambda xv: f(**{vname: xv}), a, b, tol, max_iter)
        return jsonify(res)
    except (ExprError, RootError, KeyError, TypeError, ValueError) as e:
        return make_error(e)


@app.route('/api/roots/newton', methods=['POST'])
def api_newton():
    try:
        d = request.get_json(force=True)
        f = compile_expr(d['expr'])
        vars_ = f.vars
        if len(vars_) != 1:
            return make_error("求根表达式必须是单变量函数")
        vname = vars_[0]
        x0 = float(d['x0'])
        tol = float(d.get('tol', 1e-10))
        max_iter = int(d.get('max_iter', 100))
        res = newton(lambda xv: f(**{vname: xv}), x0, None, tol, max_iter)
        return jsonify(res)
    except (ExprError, RootError, KeyError, TypeError, ValueError) as e:
        return make_error(e)


@app.route('/api/roots/newton_system', methods=['POST'])
def api_newton_sys():
    try:
        d = request.get_json(force=True)
        exprs = d['exprs']
        varnames = d['vars']
        x0 = [float(x) for x in d['x0']]
        if len(exprs) != len(varnames) or len(x0) != len(varnames):
            return make_error("方程数、变量数、初值维度必须一致")
        funcs = [compile_expr(e) for e in exprs]

        def sys_func(xvec):
            kwargs = {varnames[i]: xvec[i] for i in range(len(varnames))}
            return [fn(**kwargs) for fn in funcs]
        tol = float(d.get('tol', 1e-10))
        max_iter = int(d.get('max_iter', 100))
        res = newton_system(sys_func, x0, tol, max_iter)
        return jsonify(res)
    except (ExprError, RootError, KeyError, TypeError, ValueError, LinAlgError) as e:
        return make_error(e)


@app.route('/api/ode/rk4', methods=['POST'])
def api_rk4():
    try:
        d = request.get_json(force=True)
        expr = d['expr']
        x0 = float(d['x0'])
        x_end = float(d['x_end'])
        n_steps = int(d['n_steps'])
        if isinstance(expr, str):
            f = compile_expr(expr)

            def func(x, y):
                return f(x=x, y=y)
            y0 = float(d['y0'])
            scalar = True
        else:
            exprs = expr
            varnames = d.get('vars', ['y' + str(i) for i in range(len(exprs))])
            funcs = [compile_expr(e) for e in exprs]

            def func(x, y):
                kwargs = {'x': x}
                for i, vn in enumerate(varnames):
                    kwargs[vn] = y[i]
                return [fn(**kwargs) for fn in funcs]
            y0 = [float(yi) for yi in d['y0']]
            scalar = False
        res = rk4(func, x0, y0, x_end, n_steps)
        return jsonify(res)
    except (ExprError, ODEError, KeyError, TypeError, ValueError) as e:
        return make_error(e)


@app.route('/api/ode/rk45', methods=['POST'])
def api_rk45():
    try:
        d = request.get_json(force=True)
        expr = d['expr']
        x0 = float(d['x0'])
        x_end = float(d['x_end'])
        tol = float(d.get('tol', 1e-8))
        if isinstance(expr, str):
            f = compile_expr(expr)

            def func(x, y):
                return f(x=x, y=y)
            y0 = float(d['y0'])
        else:
            exprs = expr
            varnames = d.get('vars', ['y' + str(i) for i in range(len(exprs))])
            funcs = [compile_expr(e) for e in exprs]

            def func(x, y):
                kwargs = {'x': x}
                for i, vn in enumerate(varnames):
                    kwargs[vn] = y[i]
                return [fn(**kwargs) for fn in funcs]
            y0 = [float(yi) for yi in d['y0']]
        res = rk45(func, x0, y0, x_end, tol)
        return jsonify(res)
    except (ExprError, ODEError, KeyError, TypeError, ValueError) as e:
        return make_error(e)


@app.route('/api/fit/polyfit', methods=['POST'])
def api_polyfit():
    try:
        d = request.get_json(force=True)
        xs = [float(x) for x in d['x']]
        ys = [float(y) for y in d['y']]
        degree = int(d['degree'])
        res = polyfit(xs, ys, degree)
        return jsonify(res)
    except (FitError, KeyError, TypeError, ValueError, LinAlgError) as e:
        return make_error(e)


@app.route('/api/interp/lagrange', methods=['POST'])
def api_lagrange():
    try:
        d = request.get_json(force=True)
        xs = [float(x) for x in d['x']]
        ys = [float(y) for y in d['y']]
        x_eval = [float(x) for x in d['x_eval']]
        res = lagrange(xs, ys, x_eval)
        return jsonify({'y': res, 'x_eval': x_eval})
    except (InterpError, KeyError, TypeError, ValueError) as e:
        return make_error(e)


@app.route('/api/interp/spline', methods=['POST'])
def api_spline():
    try:
        d = request.get_json(force=True)
        xs = [float(x) for x in d['x']]
        ys = [float(y) for y in d['y']]
        x_eval = [float(x) for x in d['x_eval']]
        res = natural_cubic_spline(xs, ys, x_eval)
        return jsonify({'y': res, 'x_eval': x_eval})
    except (InterpError, KeyError, TypeError, ValueError) as e:
        return make_error(e)


@app.route('/api/fft/forward', methods=['POST'])
def api_fft():
    try:
        d = request.get_json(force=True)
        x = [float(xi) for xi in d['x']]
        res = fft_real(x, inverse=False)
        return jsonify(res)
    except (FFTError, KeyError, TypeError, ValueError) as e:
        return make_error(e)


@app.route('/api/fft/inverse', methods=['POST'])
def api_ifft():
    try:
        d = request.get_json(force=True)
        re = [float(xi) for xi in d['real']]
        im = [float(xi) for xi in d.get('imag', [0.0] * len(re))]
        x = [complex(re[i], im[i]) for i in range(len(re))]
        res = ifft(x)
        return jsonify({
            'real': [z.real for z in res],
            'imag': [z.imag for z in res]
        })
    except (FFTError, KeyError, TypeError, ValueError) as e:
        return make_error(e)


@app.route('/api/stats/describe', methods=['POST'])
def api_stats():
    try:
        d = request.get_json(force=True)
        xs = [float(x) for x in d['x']]
        sample = bool(d.get('sample', True))
        res = describe(xs, sample)
        return jsonify(res)
    except (StatsError, KeyError, TypeError, ValueError) as e:
        return make_error(e)


if __name__ == '__main__':
    print("=" * 60)
    print("  Numerical API Server Starting")
    print("  Listening on http://127.0.0.1:5000")
    print("=" * 60)
    app.run(host='127.0.0.1', port=5000, debug=False)
