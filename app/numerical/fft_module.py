import math
from typing import List, Union


class FFTError(Exception):
    pass


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _validate_input(x) -> List[complex]:
    if not isinstance(x, (list, tuple)):
        raise FFTError("Input must be a list or tuple")
    if len(x) == 0:
        raise FFTError("Input array must not be empty")
    n = len(x)
    if not _is_power_of_two(n):
        raise FFTError(
            f"Input length must be a power of 2 for radix-2 FFT, got {n}. "
            f"Valid lengths: 2, 4, 8, 16, 32, ..."
        )
    try:
        return [complex(v) for v in x]
    except Exception as e:
        raise FFTError(f"Input elements must be numeric: {str(e)}")


def _fft_recursive(x: List[complex], inverse: bool = False) -> List[complex]:
    n = len(x)
    if n == 1:
        return [x[0]]

    even = _fft_recursive(x[0::2], inverse)
    odd = _fft_recursive(x[1::2], inverse)

    result = [0j] * n
    sign = 1.0 if inverse else -1.0
    for k in range(n // 2):
        angle = sign * 2.0 * math.pi * k / n
        w = complex(math.cos(angle), math.sin(angle))
        wk = w * odd[k]
        result[k] = even[k] + wk
        result[k + n // 2] = even[k] - wk

    return result


def fft_radix2(x: List[Union[int, float, complex]]) -> List[complex]:
    xc = _validate_input(x)
    return _fft_recursive(xc, inverse=False)


def ifft_radix2(x: List[Union[int, float, complex]]) -> List[complex]:
    xc = _validate_input(x)
    n = len(xc)
    result = _fft_recursive(xc, inverse=True)
    return [v / n for v in result]
