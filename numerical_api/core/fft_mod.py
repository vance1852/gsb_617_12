import math
import cmath


class FFTError(Exception):
    pass


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _bit_reverse(a: list) -> list:
    n = len(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    return a


def fft(x: list, inverse: bool = False) -> list:
    n = len(x)
    if not _is_power_of_two(n):
        raise FFTError(f"FFT长度必须是2的幂，得到{n}")
    a = [complex(xi) for xi in x]
    a = _bit_reverse(a)
    logn = int(math.log2(n))
    for s in range(1, logn + 1):
        m = 1 << s
        w_m = cmath.exp((-1 if not inverse else 1) * 2j * math.pi / m)
        for k in range(0, n, m):
            w = 1.0 + 0j
            for j in range(m // 2):
                t = w * a[k + j + m // 2]
                u = a[k + j]
                a[k + j] = u + t
                a[k + j + m // 2] = u - t
                w *= w_m
    if inverse:
        a = [xi / n for xi in a]
    return a


def ifft(x: list) -> list:
    return fft(x, inverse=True)


def fft_real(x: list, inverse: bool = False) -> dict:
    result = fft(x, inverse)
    return {
        'real': [z.real for z in result],
        'imag': [z.imag for z in result],
        'magnitude': [abs(z) for z in result],
        'phase': [cmath.phase(z) for z in result]
    }
