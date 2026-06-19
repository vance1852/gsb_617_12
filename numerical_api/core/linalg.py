import math


class LinAlgError(Exception):
    pass


EPS = 1e-12


def mat_zeros(n: int, m: int = None) -> list:
    if m is None:
        m = n
    return [[0.0] * m for _ in range(n)]


def mat_identity(n: int) -> list:
    I = mat_zeros(n)
    for i in range(n):
        I[i][i] = 1.0
    return I


def mat_copy(A: list) -> list:
    return [row[:] for row in A]


def mat_shape(A: list) -> tuple:
    n = len(A)
    if n == 0:
        return (0, 0)
    return (n, len(A[0]))


def mat_mul(A: list, B: list) -> list:
    n, k1 = mat_shape(A)
    k2, m = mat_shape(B)
    if k1 != k2:
        raise LinAlgError(f"矩阵维度不匹配: ({n},{k1}) * ({k2},{m})")
    C = mat_zeros(n, m)
    for i in range(n):
        Ai = A[i]
        Ci = C[i]
        for k in range(k1):
            aik = Ai[k]
            if abs(aik) < EPS:
                continue
            Bk = B[k]
            for j in range(m):
                Ci[j] += aik * Bk[j]
    return C


def mat_vec_mul(A: list, x: list) -> list:
    n, m = mat_shape(A)
    if len(x) != m:
        raise LinAlgError("向量维度不匹配")
    y = [0.0] * n
    for i in range(n):
        s = 0.0
        for j in range(m):
            s += A[i][j] * x[j]
        y[i] = s
    return y


def vec_dot(a: list, b: list) -> float:
    n = len(a)
    if len(b) != n:
        raise LinAlgError("向量长度不匹配")
    s = 0.0
    for i in range(n):
        s += a[i] * b[i]
    return s


def vec_norm2(v: list) -> float:
    return math.sqrt(vec_dot(v, v))


def transpose(A: list) -> list:
    n, m = mat_shape(A)
    T = mat_zeros(m, n)
    for i in range(n):
        for j in range(m):
            T[j][i] = A[i][j]
    return T


def lu_decomp(A: list) -> tuple:
    n, m = mat_shape(A)
    if n != m:
        raise LinAlgError("LU分解要求方阵")
    LU = mat_copy(A)
    P = list(range(n))
    sign = 1
    for k in range(n):
        max_val = abs(LU[k][k])
        max_row = k
        for i in range(k + 1, n):
            if abs(LU[i][k]) > max_val:
                max_val = abs(LU[i][k])
                max_row = i
        if max_val < EPS:
            raise LinAlgError("矩阵奇异，LU分解失败")
        if max_row != k:
            LU[k], LU[max_row] = LU[max_row], LU[k]
            P[k], P[max_row] = P[max_row], P[k]
            sign = -sign
        pivot = LU[k][k]
        for i in range(k + 1, n):
            factor = LU[i][k] / pivot
            LU[i][k] = factor
            for j in range(k + 1, n):
                LU[i][j] -= factor * LU[k][j]
    L = mat_identity(n)
    U = mat_zeros(n)
    for i in range(n):
        for j in range(n):
            if i > j:
                L[i][j] = LU[i][j]
            else:
                U[i][j] = LU[i][j]
    return L, U, P, sign


def determinant(A: list) -> float:
    _, _, _, sign = lu_decomp(A)
    n = len(A)
    LU = mat_copy(A)
    L, U, P, sign = lu_decomp(A)
    det = sign
    for i in range(n):
        det *= U[i][i]
    return det


def solve_lower(L: list, b: list) -> list:
    n = len(L)
    y = [0.0] * n
    for i in range(n):
        s = b[i]
        for j in range(i):
            s -= L[i][j] * y[j]
        y[i] = s / L[i][i]
    return y


def solve_upper(U: list, y: list) -> list:
    n = len(U)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = y[i]
        for j in range(i + 1, n):
            s -= U[i][j] * x[j]
        x[i] = s / U[i][i]
    return x


def solve_linear(A: list, b: list) -> list:
    n, m = mat_shape(A)
    if n != m:
        raise LinAlgError("系数矩阵必须是方阵")
    if len(b) != n:
        raise LinAlgError("右端向量维度不匹配")
    L, U, P, _ = lu_decomp(A)
    Pb = [b[P[i]] for i in range(n)]
    y = solve_lower(L, Pb)
    x = solve_upper(U, y)
    return x


def inverse(A: list) -> list:
    n = len(A)
    L, U, P, _ = lu_decomp(A)
    Ainv = mat_zeros(n)
    for j in range(n):
        e = [0.0] * n
        e[j] = 1.0
        Pe = [e[P[i]] for i in range(n)]
        y = solve_lower(L, Pe)
        x = solve_upper(U, y)
        for i in range(n):
            Ainv[i][j] = x[i]
    return Ainv


def cholesky(A: list) -> list:
    n, m = mat_shape(A)
    if n != m:
        raise LinAlgError("Cholesky分解要求方阵")
    L = mat_zeros(n)
    for i in range(n):
        for j in range(i + 1):
            s = A[i][j]
            for k in range(j):
                s -= L[i][k] * L[j][k]
            if i == j:
                if s <= 0:
                    raise LinAlgError("矩阵非正定，Cholesky分解失败")
                L[i][j] = math.sqrt(s)
            else:
                L[i][j] = s / L[j][j]
    return L


def qr_decomp(A: list) -> tuple:
    n, m = mat_shape(A)
    R = mat_copy(A)
    Q = mat_identity(n)
    for k in range(min(n - 1, m)):
        x = [R[i][k] for i in range(k, n)]
        norm_x = vec_norm2(x)
        if norm_x < EPS:
            raise LinAlgError("QR分解遇到零列")
        sign = 1.0 if x[0] >= 0 else -1.0
        v = x[:]
        v[0] += sign * norm_x
        norm_v = vec_norm2(v)
        if norm_v < EPS:
            continue
        v = [vi / norm_v for vi in v]
        for j in range(k, m):
            col = [R[i][j] for i in range(k, n)]
            dot = vec_dot(v, col)
            for i in range(k, n):
                R[i][j] -= 2.0 * dot * v[i - k]
        for j in range(n):
            col = [Q[i][j] for i in range(k, n)]
            dot = vec_dot(v, col)
            for i in range(k, n):
                Q[i][j] -= 2.0 * dot * v[i - k]
    Q = transpose(Q)
    return Q, R


def qr_eigen(A: list, max_iter: int = 1000, tol: float = 1e-10) -> tuple:
    n, m = mat_shape(A)
    if n != m:
        raise LinAlgError("特征值计算要求方阵")
    T = mat_copy(A)
    for _ in range(max_iter):
        off_diag = 0.0
        for i in range(n):
            for j in range(n):
                if i != j:
                    off_diag += T[i][j] ** 2
        if math.sqrt(off_diag) < tol:
            break
        b = T[n-1][n-2]
        if n >= 2:
            d = (T[n-2][n-2] - T[n-1][n-1]) / 2.0
            if abs(d) < EPS:
                mu1 = T[n-1][n-1] + abs(b)
                mu2 = T[n-1][n-1] - abs(b)
                shift = mu1 if abs(mu1 - T[n-1][n-1]) < abs(mu2 - T[n-1][n-1]) else mu2
            else:
                sgn = 1.0 if d >= 0 else -1.0
                shift = T[n-1][n-1] + d - sgn * math.sqrt(d*d + b*b)
        else:
            shift = 0.0
        Ashift = [[T[i][j] - (shift if i == j else 0.0) for j in range(n)] for i in range(n)]
        Q, R = qr_decomp(Ashift)
        T = mat_mul(R, Q)
        for i in range(n):
            T[i][i] += shift
    eigenvalues = [T[i][i] for i in range(n)]
    eigenvectors = []
    for lam in eigenvalues:
        I = mat_identity(n)
        Amat = [[A[i][j] - (lam if i == j else 0.0) for j in range(n)] for i in range(n)]
        v = [1.0] * n
        for _ in range(100):
            try:
                w = solve_linear(Amat, v)
            except LinAlgError:
                break
            nw = vec_norm2(w)
            if nw < EPS:
                break
            v = [wi / nw for wi in w]
        nv = vec_norm2(v)
        if nv > EPS:
            v = [vi / nv for vi in v]
        eigenvectors.append(v)
    return eigenvalues, eigenvectors


def least_squares(A: list, b: list) -> list:
    Q, R = qr_decomp(A)
    Qtb = mat_vec_mul(transpose(Q), b)
    n, m = mat_shape(R)
    Rsub = [row[:m] for row in R[:m]]
    ysub = Qtb[:m]
    x = solve_upper(Rsub, ysub)
    return x
