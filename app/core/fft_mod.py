import math
from .errors import FFTShapeError, InvalidInputError


def _next_power_of_two(n):
    if n <= 0:
        raise InvalidInputError(f"FFT size must be positive, got {n}")
    p = 1
    while p < n:
        p <<= 1
    return p


def _bit_reverse(n):
    bits = n.bit_length() - 1
    result = [0] * n
    for i in range(n):
        rev = 0
        x = i
        for _ in range(bits):
            rev = (rev << 1) | (x & 1)
            x >>= 1
        result[i] = rev
    return result


def fft(signal, inverse=False):
    n = len(signal)
    if n <= 0:
        raise InvalidInputError("Signal must be non-empty")
    n_padded = n
    if n & (n - 1) != 0:
        n_padded = _next_power_of_two(n)
    N = n_padded
    re = []
    im = []
    for i in range(N):
        if i < n:
            v = signal[i]
            if isinstance(v, complex):
                re.append(v.real)
                im.append(v.imag)
            else:
                re.append(float(v))
                im.append(0.0)
        else:
            re.append(0.0)
            im.append(0.0)
    rev = _bit_reverse(N)
    for i in range(N):
        if i < rev[i]:
            re[i], re[rev[i]] = re[rev[i]], re[i]
            im[i], im[rev[i]] = im[rev[i]], im[i]
    angle_sign = 1.0 if inverse else -1.0
    length = 2
    while length <= N:
        half = length // 2
        ang = angle_sign * 2.0 * math.pi / length
        wlen_re = math.cos(ang)
        wlen_im = math.sin(ang)
        for i in range(0, N, length):
            w_re = 1.0
            w_im = 0.0
            for j in range(half):
                u_re = re[i + j]
                u_im = im[i + j]
                v_re = re[i + j + half] * w_re - im[i + j + half] * w_im
                v_im = re[i + j + half] * w_im + im[i + j + half] * w_re
                re[i + j] = u_re + v_re
                im[i + j] = u_im + v_im
                re[i + j + half] = u_re - v_re
                im[i + j + half] = u_im - v_im
                new_w_re = w_re * wlen_re - w_im * wlen_im
                new_w_im = w_re * wlen_im + w_im * wlen_re
                w_re, w_im = new_w_re, new_w_im
        length <<= 1
    if inverse:
        inv_n = 1.0 / N
        re = [x * inv_n for x in re]
        im = [x * inv_n for x in im]
    result = [complex(re[i], im[i]) for i in range(N)]
    return result


def ifft(spectrum):
    return fft(spectrum, inverse=True)
