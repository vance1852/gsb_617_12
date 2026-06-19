class NumericalError(Exception):
    pass

class DimensionMismatchError(NumericalError):
    pass

class SingularMatrixError(NumericalError):
    pass

class NonPositiveDefiniteError(NumericalError):
    pass

class ConvergenceError(NumericalError):
    pass

class InvalidIntervalError(NumericalError):
    pass

class InvalidInputError(NumericalError):
    pass

class DuplicateNodesError(NumericalError):
    pass

class FFTShapeError(NumericalError):
    pass

class ParseError(NumericalError):
    pass
