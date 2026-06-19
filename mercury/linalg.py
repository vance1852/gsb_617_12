"""Pure-Python linear algebra primitives.

Matrices are represented as ``list[list[float]]`` (row-major), vectors as
``list[float]``. No external numerical libraries are used.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Matrix = List[List[float]]
Vector = List[float]


class LinAlgError(ValueError):
    """Raised on invalid matrix shapes or singular matrices."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _shape(A: Sequence[Sequence[float]]) -> Tuple[int, int]:
    if not isinstance(A, (list, tuple)) or len(A) == 0:
        raise LinAlgError("Matrix must be a non-empty 2D list")
    m = len(A)
    if not isinstance(A[0], (list, tuple)):
        raise LinAlgError("Matrix must be a 2D list")
    n = len(A[0])
    if n == 0:
        raise LinAlgError("Matrix has zero columns")
    for row in A:
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise LinAlgError("All matrix rows must have equal length")
    return m, n


def _copy(A: Sequence[Sequence[float]]) -> Matrix:
    return [[float(x) for x in row] for row in A]


def identity(n: int) -> Matrix:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def transpose(A: Sequence[Sequence[float]]) -> Matrix:
    m, n = _shape(A)
    return [[float(A[i][j]) for i in range(m)] for j in range(n)]


def matmul(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> Matrix:
    m, n = _shape(A)
    p, q = _shape(B)
    if n != p:
        raise LinAlgError(f"matmul shape mismatch: ({m}x{n}) * ({p}x{q})")
    result: Matrix = [[0.0] * q for _ in range(m)]
    for i in range(m):
        Ai = A[i]
        Ri = result[i]
        for k in range(n):
            aik = Ai[k]
            if aik == 0.0:
                continue
            Bk = B[k]
            for j in range(q):
                Ri[j] += aik * Bk[j]
    return result


def matvec(A: Sequence[Sequence[float]], x: Sequence[float]) -> Vector:
    m, n = _shape(A)
    if len(x) != n:
        raise LinAlgError(f"matvec shape mismatch: ({m}x{n}) * ({len(x)})")
    return [sum(A[i][j] * x[j] for j in range(n)) for i in range(m)]


def vec_norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(float(x) * float(x) for x in v))


def mat_frob(A: Sequence[Sequence[float]]) -> float:
    m, n = _shape(A)
    s = 0.0
    for i in range(m):
        for j in range(n):
            s += A[i][j] * A[i][j]
    return math.sqrt(s)


# ---------------------------------------------------------------------------
# LU decomposition with partial pivoting
# ---------------------------------------------------------------------------

def lu_decompose(A: Sequence[Sequence[float]]) -> Tuple[Matrix, Matrix, List[int], int]:
    """Return (L, U, piv, sign) such that A[piv] = L @ U.

    `piv` is a permutation list, `sign` is +/-1 (sign of the permutation), useful
    for determinant computation.
    """
    m, n = _shape(A)
    if m != n:
        raise LinAlgError("LU decomposition requires a square matrix")
    U = _copy(A)
    L = identity(n)
    piv = list(range(n))
    sign = 1
    for k in range(n):
        # Partial pivoting: find row with max |U[i][k]|
        max_val = abs(U[k][k])
        max_row = k
        for i in range(k + 1, n):
            if abs(U[i][k]) > max_val:
                max_val = abs(U[i][k])
                max_row = i
        if max_val < 1e-15:
            raise LinAlgError("Matrix is singular to working precision")
        if max_row != k:
            U[k], U[max_row] = U[max_row], U[k]
            piv[k], piv[max_row] = piv[max_row], piv[k]
            sign = -sign
            for j in range(k):
                L[k][j], L[max_row][j] = L[max_row][j], L[k][j]
        pivot = U[k][k]
        for i in range(k + 1, n):
            factor = U[i][k] / pivot
            L[i][k] = factor
            for j in range(k, n):
                U[i][j] -= factor * U[k][j]
    return L, U, piv, sign


def determinant(A: Sequence[Sequence[float]]) -> float:
    try:
        _, U, _, sign = lu_decompose(A)
    except LinAlgError:
        return 0.0
    det = float(sign)
    for i in range(len(U)):
        det *= U[i][i]
    return det


def _forward_substitute(L: Matrix, b: Vector) -> Vector:
    n = len(L)
    y = [0.0] * n
    for i in range(n):
        s = b[i]
        for j in range(i):
            s -= L[i][j] * y[j]
        y[i] = s / L[i][i]
    return y


def _back_substitute(U: Matrix, y: Vector) -> Vector:
    n = len(U)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = y[i]
        for j in range(i + 1, n):
            s -= U[i][j] * x[j]
        if abs(U[i][i]) < 1e-15:
            raise LinAlgError("Matrix is singular to working precision")
        x[i] = s / U[i][i]
    return x


def solve(A: Sequence[Sequence[float]], b: Sequence[float]) -> Vector:
    m, n = _shape(A)
    if m != n:
        raise LinAlgError("solve requires a square matrix")
    if len(b) != n:
        raise LinAlgError("solve: dimension mismatch between A and b")
    L, U, piv, _ = lu_decompose(A)
    bp = [float(b[piv[i]]) for i in range(n)]
    y = _forward_substitute(L, bp)
    return _back_substitute(U, y)


def inverse(A: Sequence[Sequence[float]]) -> Matrix:
    m, n = _shape(A)
    if m != n:
        raise LinAlgError("inverse requires a square matrix")
    L, U, piv, _ = lu_decompose(A)
    inv: Matrix = [[0.0] * n for _ in range(n)]
    for col in range(n):
        e = [0.0] * n
        e[col] = 1.0
        bp = [e[piv[i]] for i in range(n)]
        y = _forward_substitute(L, bp)
        x = _back_substitute(U, y)
        for i in range(n):
            inv[i][col] = x[i]
    return inv


# ---------------------------------------------------------------------------
# QR (modified Gram-Schmidt)
# ---------------------------------------------------------------------------

def qr_decompose(A: Sequence[Sequence[float]]) -> Tuple[Matrix, Matrix]:
    m, n = _shape(A)
    if m < n:
        raise LinAlgError("QR requires m >= n")
    Q: Matrix = [[0.0] * n for _ in range(m)]
    R: Matrix = [[0.0] * n for _ in range(n)]
    # work on columns of A
    cols = [[float(A[i][j]) for i in range(m)] for j in range(n)]
    for j in range(n):
        v = list(cols[j])
        for i in range(j):
            qi = [Q[k][i] for k in range(m)]
            r = sum(qi[k] * v[k] for k in range(m))
            R[i][j] = r
            for k in range(m):
                v[k] -= r * qi[k]
        norm = math.sqrt(sum(x * x for x in v))
        if norm < 1e-15:
            raise LinAlgError("QR: matrix has linearly dependent columns")
        R[j][j] = norm
        for k in range(m):
            Q[k][j] = v[k] / norm
    return Q, R


# ---------------------------------------------------------------------------
# Cholesky
# ---------------------------------------------------------------------------

def cholesky(A: Sequence[Sequence[float]]) -> Matrix:
    m, n = _shape(A)
    if m != n:
        raise LinAlgError("Cholesky requires a square matrix")
    # Symmetry check
    for i in range(n):
        for j in range(i + 1, n):
            if abs(A[i][j] - A[j][i]) > 1e-9 * (1.0 + abs(A[i][j])):
                raise LinAlgError("Cholesky requires a symmetric matrix")
    L: Matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = float(A[i][j])
            for k in range(j):
                s -= L[i][k] * L[j][k]
            if i == j:
                if s <= 0.0:
                    raise LinAlgError("Cholesky requires a positive-definite matrix")
                L[i][j] = math.sqrt(s)
            else:
                L[i][j] = s / L[j][j]
    return L


# ---------------------------------------------------------------------------
# Eigenvalues via QR iteration with shifts
# ---------------------------------------------------------------------------

def _hessenberg(A: Sequence[Sequence[float]]) -> Matrix:
    """Reduce square matrix to upper Hessenberg via Householder."""
    n = len(A)
    H = _copy(A)
    for k in range(n - 2):
        # column vector x = H[k+1:, k]
        x = [H[i][k] for i in range(k + 1, n)]
        sigma = math.sqrt(sum(v * v for v in x))
        if sigma == 0.0:
            continue
        if x[0] >= 0:
            sigma = -sigma
        v0 = x[0] - sigma
        v = [v0] + x[1:]
        vn = math.sqrt(sum(vi * vi for vi in v))
        if vn == 0.0:
            continue
        v = [vi / vn for vi in v]
        # apply H = (I - 2 v v^T) on the left of H[k+1:, k:]
        # and on the right of H[:, k+1:]
        # Left
        for j in range(k, n):
            s = 0.0
            for i in range(len(v)):
                s += v[i] * H[k + 1 + i][j]
            s *= 2.0
            for i in range(len(v)):
                H[k + 1 + i][j] -= s * v[i]
        # Right
        for i in range(n):
            s = 0.0
            for j in range(len(v)):
                s += v[j] * H[i][k + 1 + j]
            s *= 2.0
            for j in range(len(v)):
                H[i][k + 1 + j] -= s * v[j]
    return H


def eigenvalues(A: Sequence[Sequence[float]], max_iter: int = 500, tol: float = 1e-10) -> List[complex]:
    """Compute eigenvalues of a real square matrix via shifted QR on Hessenberg.

    Returns possibly complex eigenvalues (as Python `complex`).
    """
    m, n = _shape(A)
    if m != n:
        raise LinAlgError("eigenvalues requires a square matrix")
    H = _hessenberg(A)
    eigs: List[complex] = []
    p = n
    iters = 0
    while p > 1 and iters < max_iter * n:
        iters += 1
        # Look for small sub-diagonal
        q = p - 1
        # Wilkinson shift
        a = H[p - 2][p - 2]
        b = H[p - 2][p - 1]
        c = H[p - 1][p - 2]
        d = H[p - 1][p - 1]
        # Check for 1x1 block
        if abs(c) < tol * (abs(a) + abs(d) + 1e-30):
            eigs.append(complex(d))
            p -= 1
            # shrink H
            H = [row[:p] for row in H[:p]]
            continue
        # Check 2x2 block (complex pair)
        if p >= 2 and (p == 2 or abs(H[p - 2][p - 3]) < tol * (abs(H[p - 3][p - 3]) + abs(a) + 1e-30)):
            # compute eigenvalues of [[a,b],[c,d]]
            tr = a + d
            det = a * d - b * c
            disc = tr * tr - 4 * det
            if disc >= 0:
                sq = math.sqrt(disc)
                eigs.append(complex((tr + sq) / 2))
                eigs.append(complex((tr - sq) / 2))
            else:
                sq = math.sqrt(-disc)
                eigs.append(complex(tr / 2, sq / 2))
                eigs.append(complex(tr / 2, -sq / 2))
            p -= 2
            if p <= 0:
                break
            H = [row[:p] for row in H[:p]]
            continue
        # Wilkinson shift
        tr = a + d
        det = a * d - b * c
        disc = tr * tr - 4 * det
        if disc >= 0:
            sq = math.sqrt(disc)
            mu1 = (tr + sq) / 2
            mu2 = (tr - sq) / 2
            shift = mu1 if abs(mu1 - d) < abs(mu2 - d) else mu2
        else:
            shift = d  # fallback
        # H - shift*I
        for i in range(p):
            H[i][i] -= shift
        try:
            Q, R = qr_decompose(H)
        except LinAlgError:
            # perturb slightly
            for i in range(p):
                H[i][i] += shift
            shift = 0.0
            try:
                Q, R = qr_decompose(H)
            except LinAlgError:
                break
        H = matmul(R, Q)
        for i in range(p):
            H[i][i] += shift
    if p == 1:
        eigs.append(complex(H[0][0]))
    return eigs


def eigen(A: Sequence[Sequence[float]], max_iter: int = 500, tol: float = 1e-10):
    """Eigenvalues + eigenvectors via inverse iteration (real eigenvalues only).

    For complex eigenvalues, only the eigenvalue is returned and the corresponding
    eigenvector is omitted (None).
    """
    eigs = eigenvalues(A, max_iter=max_iter, tol=tol)
    n = len(A)
    vecs: List = []
    for lam in eigs:
        if abs(lam.imag) > 1e-8:
            vecs.append(None)
            continue
        mu = lam.real
        # Inverse iteration with shift mu + tiny perturbation
        eps = 1e-8
        M = [[float(A[i][j]) - (mu + eps if i == j else 0.0) for j in range(n)] for i in range(n)]
        # initial vector
        x = [1.0 / math.sqrt(n)] * n
        try:
            L, U, piv, _ = lu_decompose(M)
        except LinAlgError:
            vecs.append(None)
            continue
        for _ in range(50):
            bp = [x[piv[i]] for i in range(n)]
            y = _forward_substitute(L, bp)
            try:
                z = _back_substitute(U, y)
            except LinAlgError:
                z = x
                break
            nrm = vec_norm(z)
            if nrm == 0:
                break
            x_new = [v / nrm for v in z]
            diff = sum((x_new[i] - x[i]) ** 2 for i in range(n))
            x = x_new
            if diff < 1e-20:
                break
        vecs.append(x)
    return eigs, vecs
