import math


class DimensionError(ValueError):
    pass


class SingularMatrixError(ValueError):
    pass


class NonPositiveDefiniteError(ValueError):
    pass


def _check_matrix(m, name="Matrix"):
    if not isinstance(m, list):
        raise TypeError(f"{name} must be a list of lists")
    if len(m) == 0:
        raise DimensionError(f"{name} cannot be empty")
    if not all(isinstance(row, list) for row in m):
        raise TypeError(f"{name} must be a list of lists")
    cols = len(m[0])
    if cols == 0:
        raise DimensionError(f"{name} rows cannot be empty")
    for i, row in enumerate(m):
        if len(row) != cols:
            raise DimensionError(f"{name} row {i} has length {len(row)}, expected {cols}")
        for val in row:
            if not isinstance(val, (int, float)):
                raise TypeError(f"{name} contains non-numeric value: {val}")
    return len(m), cols


def _check_vector(v, name="Vector"):
    if not isinstance(v, list):
        raise TypeError(f"{name} must be a list")
    if len(v) == 0:
        raise DimensionError(f"{name} cannot be empty")
    for val in v:
        if not isinstance(val, (int, float)):
            raise TypeError(f"{name} contains non-numeric value: {val}")
    return len(v)


def _copy_matrix(m):
    return [row[:] for row in m]


def _identity(n):
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def transpose(m):
    rows, cols = _check_matrix(m)
    return [[m[i][j] for i in range(rows)] for j in range(cols)]


def scalar_multiply(m, c):
    rows, cols = _check_matrix(m)
    if not isinstance(c, (int, float)):
        raise TypeError("Scalar must be a number")
    return [[m[i][j] * c for j in range(cols)] for i in range(rows)]


def add(m1, m2):
    r1, c1 = _check_matrix(m1, "Matrix 1")
    r2, c2 = _check_matrix(m2, "Matrix 2")
    if r1 != r2 or c1 != c2:
        raise DimensionError(f"Matrices have incompatible dimensions: ({r1},{c1}) vs ({r2},{c2})")
    return [[m1[i][j] + m2[i][j] for j in range(c1)] for i in range(r1)]


def subtract(m1, m2):
    r1, c1 = _check_matrix(m1, "Matrix 1")
    r2, c2 = _check_matrix(m2, "Matrix 2")
    if r1 != r2 or c1 != c2:
        raise DimensionError(f"Matrices have incompatible dimensions: ({r1},{c1}) vs ({r2},{c2})")
    return [[m1[i][j] - m2[i][j] for j in range(c1)] for i in range(r1)]


def multiply(m1, m2):
    r1, c1 = _check_matrix(m1, "Matrix 1")
    r2, c2 = _check_matrix(m2, "Matrix 2")
    if c1 != r2:
        raise DimensionError(f"Matrices have incompatible dimensions for multiplication: ({r1},{c1}) * ({r2},{c2})")
    result = [[0.0 for _ in range(c2)] for _ in range(r1)]
    for i in range(r1):
        for k in range(c1):
            if m1[i][k] != 0:
                for j in range(c2):
                    result[i][j] += m1[i][k] * m2[k][j]
    return result


def mat_vec_multiply(m, v):
    rows, cols = _check_matrix(m)
    n = _check_vector(v)
    if cols != n:
        raise DimensionError(f"Matrix columns ({cols}) != vector length ({n})")
    return [sum(m[i][j] * v[j] for j in range(cols)) for i in range(rows)]


def row_echelon(m, max_pivot_cols=None):
    rows, cols = _check_matrix(m)
    if max_pivot_cols is None:
        max_pivot_cols = cols
    A = _copy_matrix(m)
    pivot_cols = []
    current_row = 0
    eps = 1e-12
    for j in range(min(cols, max_pivot_cols)):
        max_val = 0.0
        max_row = current_row
        for i in range(current_row, rows):
            if abs(A[i][j]) > abs(max_val):
                max_val = A[i][j]
                max_row = i
        if abs(max_val) < eps:
            continue
        if max_row != current_row:
            A[current_row], A[max_row] = A[max_row], A[current_row]
        pivot_val = A[current_row][j]
        for i in range(current_row + 1, rows):
            factor = A[i][j] / pivot_val
            for k in range(j, cols):
                A[i][k] -= factor * A[current_row][k]
        pivot_cols.append(j)
        current_row += 1
        if current_row >= rows:
            break
    return A, pivot_cols


def reduced_row_echelon(m, max_pivot_cols=None):
    rows, cols = _check_matrix(m)
    if max_pivot_cols is None:
        max_pivot_cols = cols
    A = _copy_matrix(m)
    current_row = 0
    eps = 1e-12
    pivot_info = []
    for j in range(min(cols, max_pivot_cols)):
        max_val = 0.0
        max_row = current_row
        for i in range(current_row, rows):
            if abs(A[i][j]) > abs(max_val):
                max_val = A[i][j]
                max_row = i
        if abs(max_val) < eps:
            continue
        if max_row != current_row:
            A[current_row], A[max_row] = A[max_row], A[current_row]
        pivot_val = A[current_row][j]
        for k in range(j, cols):
            A[current_row][k] /= pivot_val
        for i in range(rows):
            if i != current_row and abs(A[i][j]) > eps:
                factor = A[i][j]
                for k in range(j, cols):
                    A[i][k] -= factor * A[current_row][k]
        pivot_info.append((current_row, j))
        current_row += 1
        if current_row >= rows:
            break
    return A, pivot_info


def solve(A, b):
    n, m = _check_matrix(A)
    nb = _check_vector(b)
    if n != m:
        raise DimensionError(f"Coefficient matrix must be square, got ({n},{m})")
    if n != nb:
        raise DimensionError(f"Matrix rows ({n}) != vector length ({nb})")
    Aug = [A[i][:] + [b[i]] for i in range(n)]
    R, pivots = reduced_row_echelon(Aug, max_pivot_cols=n)
    eps = 1e-12
    for i in range(len(pivots), n):
        if abs(R[i][-1]) > eps:
            raise SingularMatrixError("System is inconsistent (no solution)")
    rank = len(pivots)
    if rank < n:
        raise SingularMatrixError("Matrix is singular, system may have infinitely many solutions")
    x = [0.0] * n
    for row, col in pivots:
        x[col] = R[row][-1]
    return x


def determinant(m):
    n, c = _check_matrix(m)
    if n != c:
        raise DimensionError(f"Determinant requires square matrix, got ({n},{c})")
    A = _copy_matrix(m)
    det_sign = 1.0
    eps = 1e-12
    for j in range(n):
        max_val = 0.0
        max_row = j
        for i in range(j, n):
            if abs(A[i][j]) > abs(max_val):
                max_val = A[i][j]
                max_row = i
        if abs(max_val) < eps:
            return 0.0
        if max_row != j:
            A[j], A[max_row] = A[max_row], A[j]
            det_sign *= -1.0
        pivot_val = A[j][j]
        for i in range(j + 1, n):
            factor = A[i][j] / pivot_val
            for k in range(j, n):
                A[i][k] -= factor * A[j][k]
    det = det_sign
    for i in range(n):
        det *= A[i][i]
    return det


def inverse(m):
    n, c = _check_matrix(m)
    if n != c:
        raise DimensionError(f"Inverse requires square matrix, got ({n},{c})")
    Aug = [m[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    R, pivots = reduced_row_echelon(Aug, max_pivot_cols=n)
    eps = 1e-12
    if len(pivots) < n:
        raise SingularMatrixError("Matrix is singular, cannot compute inverse")
    inv = [[R[i][j + n] for j in range(n)] for i in range(n)]
    return inv


def lu_decompose(m, partial_pivoting=True):
    n, c = _check_matrix(m)
    if n != c:
        raise DimensionError(f"LU decomposition requires square matrix, got ({n},{c})")
    U = _copy_matrix(m)
    L = _identity(n)
    P = _identity(n)
    eps = 1e-12
    for j in range(n):
        pivot_row = j
        if partial_pivoting:
            max_val = abs(U[j][j])
            for i in range(j + 1, n):
                if abs(U[i][j]) > max_val:
                    max_val = abs(U[i][j])
                    pivot_row = i
            if max_val < eps:
                raise SingularMatrixError("Matrix is singular, LU decomposition failed")
            if pivot_row != j:
                U[j], U[pivot_row] = U[pivot_row], U[j]
                P[j], P[pivot_row] = P[pivot_row], P[j]
                for k in range(j):
                    L[j][k], L[pivot_row][k] = L[pivot_row][k], L[j][k]
        else:
            if abs(U[j][j]) < eps:
                raise SingularMatrixError("Zero pivot encountered without partial pivoting")
        for i in range(j + 1, n):
            factor = U[i][j] / U[j][j]
            L[i][j] = factor
            for k in range(j, n):
                U[i][k] -= factor * U[j][k]
    return L, U, P


def _norm2(v):
    return math.sqrt(sum(x * x for x in v))


def _householder(v):
    n = len(v)
    v = v[:]
    sigma = sum(v[i] * v[i] for i in range(1, n))
    v_vec = [0.0] * n
    for i in range(n):
        v_vec[i] = v[i]
    if sigma < 1e-24:
        beta = 0.0
    else:
        mu = math.sqrt(v[0] * v[0] + sigma)
        if v[0] <= 0:
            v_vec[0] = v[0] - mu
        else:
            v_vec[0] = -sigma / (v[0] + mu)
        v_norm = _norm2(v_vec)
        for i in range(n):
            v_vec[i] /= v_norm
        beta = 2.0
    return v_vec, beta


def qr_decompose(m, method="householder"):
    rows, cols = _check_matrix(m)
    if method not in ("householder", "gram-schmidt"):
        raise ValueError("Method must be 'householder' or 'gram-schmidt'")
    if method == "gram-schmidt":
        return _qr_gram_schmidt(m)
    return _qr_householder(m)


def _qr_householder(m):
    rows, cols = _check_matrix(m)
    R = _copy_matrix(m)
    Q = _identity(rows)
    n = min(rows - 1, cols)
    for k in range(n):
        x = [R[i][k] for i in range(k, rows)]
        v, beta = _householder(x)
        for j in range(k, cols):
            w = sum(v[i - k] * R[i][j] for i in range(k, rows))
            for i in range(k, rows):
                R[i][j] -= beta * v[i - k] * w
        for j in range(rows):
            w = sum(v[i - k] * Q[i][j] for i in range(k, rows))
            for i in range(k, rows):
                Q[i][j] -= beta * v[i - k] * w
    Q = transpose(Q)
    R = [[R[i][j] for j in range(cols)] for i in range(rows)]
    return Q, R


def _qr_gram_schmidt(m):
    rows, cols = _check_matrix(m)
    Q = [[0.0 for _ in range(cols)] for _ in range(rows)]
    R = [[0.0 for _ in range(cols)] for _ in range(cols)]
    eps = 1e-12
    for j in range(cols):
        v = [m[i][j] for i in range(rows)]
        for i in range(j):
            R[i][j] = sum(Q[k][i] * m[k][j] for k in range(rows))
            for k in range(rows):
                v[k] -= R[i][j] * Q[k][i]
        R[j][j] = _norm2(v)
        if R[j][j] < eps:
            raise SingularMatrixError("Columns are linearly dependent, QR decomposition failed")
        for k in range(rows):
            Q[k][j] = v[k] / R[j][j]
    return Q, R


def cholesky(m):
    n, c = _check_matrix(m)
    if n != c:
        raise DimensionError(f"Cholesky decomposition requires square matrix, got ({n},{c})")
    eps = 1e-12
    for i in range(n):
        for j in range(i + 1, n):
            if abs(m[i][j] - m[j][i]) > eps:
                raise NonPositiveDefiniteError("Matrix is not symmetric")
    L = [[0.0 for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                val = m[i][i] - s
                if val <= eps:
                    raise NonPositiveDefiniteError("Matrix is not positive definite")
                L[i][j] = math.sqrt(val)
            else:
                L[i][j] = (m[i][j] - s) / L[j][j]
    return L


def _hessenberg(m):
    n, c = _check_matrix(m)
    if n != c:
        raise DimensionError("Hessenberg form requires square matrix")
    H = _copy_matrix(m)
    for k in range(n - 2):
        x = [H[i][k] for i in range(k + 1, n)]
        v, beta = _householder(x)
        for j in range(k, n):
            w = sum(v[i - (k + 1)] * H[i][j] for i in range(k + 1, n))
            for i in range(k + 1, n):
                H[i][j] -= beta * v[i - (k + 1)] * w
        for i in range(n):
            w = sum(v[j - (k + 1)] * H[i][j] for j in range(k + 1, n))
            for j in range(k + 1, n):
                H[i][j] -= beta * v[j - (k + 1)] * w
    return H


def _qr_algorithm_simple(A, max_iter=2000, tol=1e-10):
    n = len(A)
    T = [row[:] for row in A]
    V = _identity(n)
    for _ in range(max_iter):
        off_diag = sum(abs(T[i][j]) for i in range(n) for j in range(n) if i != j)
        if off_diag < tol * n * n:
            break
        Q, R = _qr_householder(T)
        T = multiply(R, Q)
        V = multiply(V, Q)
    eigenvalues = [T[i][i] for i in range(n)]
    return eigenvalues, V


def _null_space_vector(M, eps=1e-8):
    n = len(M)
    A = [row[:] for row in M]
    pivot_cols = []
    current_row = 0
    for j in range(n):
        max_val = 0.0
        max_row = current_row
        for i in range(current_row, n):
            if abs(A[i][j]) > abs(max_val):
                max_val = A[i][j]
                max_row = i
        if abs(max_val) < eps:
            continue
        if max_row != current_row:
            A[current_row], A[max_row] = A[max_row], A[current_row]
        pivot_val = A[current_row][j]
        for k in range(j, n):
            A[current_row][k] /= pivot_val
        for i in range(n):
            if i != current_row:
                factor = A[i][j]
                for k in range(j, n):
                    A[i][k] -= factor * A[current_row][k]
        pivot_cols.append((current_row, j))
        current_row += 1
    pivot_set = set(p for _, p in pivot_cols)
    free_cols = [j for j in range(n) if j not in pivot_set]
    if not free_cols:
        for i in range(n):
            row_norm = math.sqrt(sum(A[i][j]**2 for j in range(n)))
            if row_norm < eps:
                x = [0.0] * n
                x[i] = 1.0
                return x
        x = [1.0] * n
        norm = math.sqrt(sum(v*v for v in x))
        return [v/norm for v in x]
    fc = free_cols[0]
    x = [0.0] * n
    x[fc] = 1.0
    for row, col in reversed(pivot_cols):
        s = sum(A[row][k] * x[k] for k in range(col + 1, n))
        x[col] = -s
    norm = math.sqrt(sum(v * v for v in x))
    if norm < eps:
        x = [1.0 if i == fc else 0.0 for i in range(n)]
        norm = 1.0
    return [v / norm for v in x]


def eig(m, max_iter=2000, tol=1e-10):
    n, c = _check_matrix(m)
    if n != c:
        raise DimensionError(f"Eigenvalues require square matrix, got ({n},{c})")
    eigenvalues, V = _qr_algorithm_simple(m, max_iter, tol)
    eigenvectors = transpose(V)
    for i in range(n):
        norm = math.sqrt(sum(x*x for x in eigenvectors[i]))
        if norm > 1e-15:
            eigenvectors[i] = [x/norm for x in eigenvectors[i]]
    return eigenvalues, eigenvectors
