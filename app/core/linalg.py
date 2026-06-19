import math
from .errors import (
    DimensionMismatchError, SingularMatrixError, NonPositiveDefiniteError,
    ConvergenceError, InvalidInputError
)

EPS = 1e-12


def mat_zeros(rows, cols=None):
    if cols is None:
        cols = rows
    return [[0.0 for _ in range(cols)] for _ in range(rows)]


def mat_identity(n):
    m = mat_zeros(n, n)
    for i in range(n):
        m[i][i] = 1.0
    return m


def mat_copy(a):
    return [row[:] for row in a]


def mat_transpose(a):
    rows = len(a)
    if rows == 0:
        return []
    cols = len(a[0])
    return [[a[i][j] for i in range(rows)] for j in range(cols)]


def mat_mult(a, b):
    ra, ca = len(a), len(a[0])
    rb, cb = len(b), len(b[0])
    if ca != rb:
        raise DimensionMismatchError(f"Cannot multiply {ra}x{ca} and {rb}x{cb}")
    c = mat_zeros(ra, cb)
    for i in range(ra):
        for k in range(ca):
            aik = a[i][k]
            if aik == 0:
                continue
            for j in range(cb):
                c[i][j] += aik * b[k][j]
    return c


def mat_vec_mult(a, v):
    ra, ca = len(a), len(a[0])
    if ca != len(v):
        raise DimensionMismatchError(f"Matrix {ra}x{ca} vs vector {len(v)}")
    result = [0.0] * ra
    for i in range(ra):
        s = 0.0
        for j in range(ca):
            s += a[i][j] * v[j]
        result[i] = s
    return result


def vec_dot(u, v):
    if len(u) != len(v):
        raise DimensionMismatchError(f"Dot product: {len(u)} vs {len(v)}")
    return sum(a * b for a, b in zip(u, v))


def vec_norm(v):
    return math.sqrt(sum(x * x for x in v))


def vec_sub(u, v):
    return [a - b for a, b in zip(u, v)]


def vec_add(u, v):
    return [a + b for a, b in zip(u, v)]


def vec_scale(v, s):
    return [x * s for x in v]


def mat_same_shape(a):
    rows = len(a)
    if rows == 0:
        raise InvalidInputError("Empty matrix")
    cols = len(a[0])
    for i, row in enumerate(a):
        if len(row) != cols:
            raise DimensionMismatchError(f"Row {i} has {len(row)} cols, expected {cols}")
    return rows, cols


def lu_decompose(a):
    n = len(a)
    mat_same_shape(a)
    lu = mat_copy(a)
    piv = list(range(n))
    sign = 1.0
    for k in range(n - 1):
        max_val = abs(lu[k][k])
        max_row = k
        for i in range(k + 1, n):
            if abs(lu[i][k]) > max_val:
                max_val = abs(lu[i][k])
                max_row = i
        if max_val < EPS:
            return None, None, None
        if max_row != k:
            lu[k], lu[max_row] = lu[max_row], lu[k]
            piv[k], piv[max_row] = piv[max_row], piv[k]
            sign = -sign
        for i in range(k + 1, n):
            factor = lu[i][k] / lu[k][k]
            lu[i][k] = factor
            for j in range(k + 1, n):
                lu[i][j] -= factor * lu[k][j]
    if abs(lu[n-1][n-1]) < EPS:
        return None, None, None
    L = mat_zeros(n, n)
    U = mat_zeros(n, n)
    for i in range(n):
        L[i][i] = 1.0
        for j in range(n):
            if j < i:
                L[i][j] = lu[i][j]
            else:
                U[i][j] = lu[i][j]
    return L, U, piv, sign


def forward_sub(L, b, piv=None):
    n = len(L)
    if piv is not None:
        pb = [b[piv[i]] for i in range(n)]
    else:
        pb = b[:]
    y = [0.0] * n
    for i in range(n):
        s = pb[i]
        for j in range(i):
            s -= L[i][j] * y[j]
        y[i] = s / L[i][i] if abs(L[i][i]) > EPS else s
    return y


def back_sub(U, y):
    n = len(U)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = y[i]
        for j in range(i + 1, n):
            s -= U[i][j] * x[j]
        if abs(U[i][i]) < EPS:
            raise SingularMatrixError("Matrix is singular (zero pivot in back substitution)")
        x[i] = s / U[i][i]
    return x


def solve_linear(A, b):
    rows, cols = mat_same_shape(A)
    if rows != cols:
        raise DimensionMismatchError("Coefficient matrix must be square")
    if len(b) != rows:
        raise DimensionMismatchError(f"RHS vector length {len(b)} != matrix rows {rows}")
    result = lu_decompose(A)
    if result[0] is None:
        raise SingularMatrixError("Matrix is singular or nearly singular")
    L, U, piv, sign = result
    y = forward_sub(L, b, piv)
    x = back_sub(U, y)
    return x


def determinant(A):
    rows, cols = mat_same_shape(A)
    if rows != cols:
        raise DimensionMismatchError("Determinant requires square matrix")
    result = lu_decompose(A)
    if result[0] is None:
        return 0.0
    L, U, piv, sign = result
    det = sign
    for i in range(rows):
        det *= U[i][i]
    return det


def matrix_inverse(A):
    rows, cols = mat_same_shape(A)
    if rows != cols:
        raise DimensionMismatchError("Inverse requires square matrix")
    n = rows
    aug = []
    for i in range(n):
        row = A[i][:] + [0.0] * n
        row[n + i] = 1.0
        aug.append(row)
    for col in range(n):
        max_row = col
        max_val = abs(aug[col][col])
        for r in range(col + 1, n):
            if abs(aug[r][col]) > max_val:
                max_val = abs(aug[r][col])
                max_row = r
        if max_val < EPS:
            raise SingularMatrixError("Matrix is singular, cannot compute inverse")
        if max_row != col:
            aug[col], aug[max_row] = aug[max_row], aug[col]
        pivot = aug[col][col]
        for j in range(col, 2 * n):
            aug[col][j] /= pivot
        for r in range(n):
            if r != col and abs(aug[r][col]) > EPS:
                factor = aug[r][col]
                for j in range(col, 2 * n):
                    aug[r][j] -= factor * aug[col][j]
    inv = [row[n:] for row in aug]
    return inv


def qr_decompose(A):
    m = len(A)
    if m == 0:
        raise InvalidInputError("Empty matrix")
    n = len(A[0])
    mat_same_shape(A)
    R = mat_copy(A)
    Q = mat_identity(m)
    for k in range(min(m - 1, n)):
        x = [R[i][k] for i in range(k, m)]
        norm_x = vec_norm(x)
        if norm_x < EPS:
            continue
        sign = 1.0 if x[0] >= 0 else -1.0
        v = x[:]
        v[0] += sign * norm_x
        v_norm = vec_norm(v)
        if v_norm < EPS:
            continue
        v = [vi / v_norm for vi in v]
        for j in range(k, n):
            w = [R[i][j] for i in range(k, m)]
            dot_wv = vec_dot(w, v)
            for i in range(k, m):
                R[i][j] -= 2.0 * dot_wv * v[i - k]
        for j in range(m):
            w = [Q[i][j] for i in range(k, m)]
            dot_wv = vec_dot(w, v)
            for i in range(k, m):
                Q[i][j] -= 2.0 * dot_wv * v[i - k]
    Q = mat_transpose(Q)
    return Q, R


def cholesky_decompose(A):
    rows, cols = mat_same_shape(A)
    if rows != cols:
        raise DimensionMismatchError("Cholesky requires square matrix")
    n = rows
    for i in range(n):
        for j in range(i + 1, n):
            if abs(A[i][j] - A[j][i]) > 1e-8:
                raise NonPositiveDefiniteError("Matrix is not symmetric (Cholesky requires SPD)")
    L = mat_zeros(n, n)
    for i in range(n):
        for j in range(i + 1):
            s = A[i][j]
            for k in range(j):
                s -= L[i][k] * L[j][k]
            if i == j:
                if s <= 0:
                    raise NonPositiveDefiniteError("Matrix is not positive definite")
                L[i][j] = math.sqrt(s)
            else:
                L[i][j] = s / L[j][j]
    return L


def _hessenberg(A):
    n = len(A)
    H = mat_copy(A)
    for k in range(n - 2):
        x = [H[i][k] for i in range(k + 1, n)]
        norm_x = vec_norm(x)
        if norm_x < EPS:
            continue
        sign = 1.0 if x[0] >= 0 else -1.0
        v = x[:]
        v[0] += sign * norm_x
        v_norm = vec_norm(v)
        if v_norm < EPS:
            continue
        v = [vi / v_norm for vi in v]
        vlen = len(v)
        for j in range(k, n):
            w = [H[i][j] for i in range(k + 1, n)]
            dot_wv = vec_dot(w, v)
            for i in range(k + 1, n):
                H[i][j] -= 2.0 * dot_wv * v[i - (k + 1)]
        for i in range(n):
            w = [H[i][j] for j in range(k + 1, n)]
            dot_wv = vec_dot(w, v)
            for j in range(k + 1, n):
                H[i][j] -= 2.0 * dot_wv * v[j - (k + 1)]
    return H


def eigenvalues(A, max_iter=200, tol=1e-10):
    rows, cols = mat_same_shape(A)
    if rows != cols:
        raise DimensionMismatchError("Eigenvalues require square matrix")
    n = rows
    if n == 1:
        return [A[0][0]], mat_identity(1)
    H = _hessenberg(A)
    V = mat_identity(n)
    for iteration in range(max_iter):
        done = True
        for i in range(n - 1):
            if abs(H[i+1][i]) > tol * (abs(H[i][i]) + abs(H[i+1][i+1])):
                done = False
                break
        if done:
            break
        shift = H[n-1][n-1]
        for i in range(n):
            H[i][i] -= shift
        Q, R = qr_decompose(H)
        H = mat_mult(R, Q)
        V = mat_mult(V, Q)
        for i in range(n):
            H[i][i] += shift
        for i in range(n - 1):
            for j in range(n):
                if abs(i - j) > 1:
                    H[i][j] = 0.0
    eigs = []
    i = 0
    while i < n:
        if i == n - 1 or abs(H[i+1][i]) < tol:
            eigs.append(H[i][i])
            i += 1
        else:
            a = H[i][i]
            b = H[i][i+1]
            c = H[i+1][i]
            d = H[i+1][i+1]
            tr = a + d
            det = a * d - b * c
            disc = tr * tr - 4 * det
            if disc < 0:
                real_part = tr / 2.0
                imag_part = math.sqrt(-disc) / 2.0
                eigs.append(complex(real_part, imag_part))
                eigs.append(complex(real_part, -imag_part))
            else:
                sqrt_disc = math.sqrt(disc)
                eigs.append((tr + sqrt_disc) / 2.0)
                eigs.append((tr - sqrt_disc) / 2.0)
            i += 2
    eigvecs = mat_transpose(V)
    return eigs, eigvecs


def solve_tridiagonal(a, b, c, d):
    n = len(d)
    if len(a) != n - 1 or len(b) != n or len(c) != n - 1:
        raise DimensionMismatchError("Tridiagonal system dimension mismatch")
    cc = c[:] + [0.0]
    dd = d[:]
    bb = b[:]
    for i in range(1, n):
        m = a[i-1] / bb[i-1]
        bb[i] -= m * cc[i-1]
        dd[i] -= m * dd[i-1]
    x = [0.0] * n
    x[n-1] = dd[n-1] / bb[n-1]
    for i in range(n - 2, -1, -1):
        x[i] = (dd[i] - cc[i] * x[i+1]) / bb[i]
    return x
