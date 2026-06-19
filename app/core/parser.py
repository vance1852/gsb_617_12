import math
from .errors import ParseError

FUNCTIONS = {
    'sin': math.sin, 'cos': math.cos, 'tan': math.tan,
    'asin': math.asin, 'acos': math.acos, 'atan': math.atan,
    'sinh': math.sinh, 'cosh': math.cosh, 'tanh': math.tanh,
    'exp': math.exp, 'log': math.log, 'ln': math.log,
    'log10': math.log10, 'sqrt': math.sqrt, 'abs': abs,
    'floor': math.floor, 'ceil': math.ceil, 'sign': lambda x: 1.0 if x > 0 else (-1.0 if x < 0 else 0.0),
}

CONSTANTS = {
    'pi': math.pi, 'e': math.e, 'PI': math.pi, 'E': math.e,
}

TOKEN_NUMBER = 'NUMBER'
TOKEN_IDENT = 'IDENT'
TOKEN_OP = 'OP'
TOKEN_LPAREN = 'LPAREN'
TOKEN_RPAREN = 'RPAREN'
TOKEN_COMMA = 'COMMA'
TOKEN_EOF = 'EOF'


def tokenize(expr_str):
    tokens = []
    i = 0
    s = expr_str
    n = len(s)
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
            continue
        if c.isdigit() or c == '.':
            j = i
            has_dot = (c == '.')
            if c == '.':
                if i + 1 >= n or not s[i+1].isdigit():
                    raise ParseError(f"Invalid number at position {i}")
            j = i + 1
            while j < n and (s[j].isdigit() or (s[j] == '.' and not has_dot)):
                if s[j] == '.':
                    has_dot = True
                j += 1
            if j < n and (s[j] == 'e' or s[j] == 'E'):
                j += 1
                if j < n and (s[j] == '+' or s[j] == '-'):
                    j += 1
                while j < n and s[j].isdigit():
                    j += 1
            num_str = s[i:j]
            try:
                val = float(num_str)
            except ValueError:
                raise ParseError(f"Invalid number '{num_str}' at position {i}")
            tokens.append((TOKEN_NUMBER, val, i))
            i = j
        elif c.isalpha() or c == '_':
            j = i + 1
            while j < n and (s[j].isalnum() or s[j] == '_'):
                j += 1
            name = s[i:j]
            tokens.append((TOKEN_IDENT, name, i))
            i = j
        elif c in '+-*/^':
            tokens.append((TOKEN_OP, c, i))
            i += 1
        elif c == '(':
            tokens.append((TOKEN_LPAREN, '(', i))
            i += 1
        elif c == ')':
            tokens.append((TOKEN_RPAREN, ')', i))
            i += 1
        elif c == ',':
            tokens.append((TOKEN_COMMA, ',', i))
            i += 1
        else:
            raise ParseError(f"Unexpected character '{c}' at position {i}")
    tokens.append((TOKEN_EOF, None, n))
    return tokens


def insert_implicit_mul(tokens):
    result = []
    for i in range(len(tokens) - 1):
        t = tokens[i]
        tn = tokens[i + 1]
        result.append(t)
        if t[0] == TOKEN_NUMBER and tn[0] in (TOKEN_IDENT, TOKEN_LPAREN):
            result.append((TOKEN_OP, '*', t[2]))
        elif t[0] == TOKEN_RPAREN and tn[0] in (TOKEN_NUMBER, TOKEN_IDENT, TOKEN_LPAREN):
            result.append((TOKEN_OP, '*', t[2]))
        elif t[0] == TOKEN_IDENT and tn[0] == TOKEN_LPAREN:
            name = t[1]
            if name not in FUNCTIONS and name not in CONSTANTS:
                result.append((TOKEN_OP, '*', t[2]))
        elif t[0] == TOKEN_IDENT and tn[0] == TOKEN_NUMBER:
            result.append((TOKEN_OP, '*', t[2]))
    result.append(tokens[-1])
    return result


class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0
        self.vars_found = set()

    def peek(self):
        return self.tokens[self.pos]

    def advance(self):
        t = self.tokens[self.pos]
        self.pos += 1
        return t

    def expect(self, typ, val=None):
        t = self.peek()
        if t[0] != typ or (val is not None and t[1] != val):
            raise ParseError(f"Expected {typ} {val if val else ''} but got {t[0]} '{t[1]}' at position {t[2]}")
        return self.advance()

    def parse(self):
        node = self.expr()
        if self.peek()[0] != TOKEN_EOF:
            t = self.peek()
            raise ParseError(f"Unexpected token '{t[1]}' at position {t[2]}")
        return node

    def expr(self):
        left = self.term()
        while self.peek()[0] == TOKEN_OP and self.peek()[1] in '+-':
            op = self.advance()[1]
            right = self.term()
            if op == '+':
                left = _make_binop(left, right, lambda a, b: a + b)
            else:
                left = _make_binop(left, right, lambda a, b: a - b)
        return left

    def term(self):
        left = self.factor()
        while self.peek()[0] == TOKEN_OP and self.peek()[1] in '*/':
            op = self.advance()[1]
            right = self.factor()
            if op == '*':
                left = _make_binop(left, right, lambda a, b: a * b)
            else:
                left = _make_binop(left, right, _safe_div)
        return left

    def factor(self):
        t = self.peek()
        if t[0] == TOKEN_OP and t[1] == '+':
            self.advance()
            return self.factor()
        if t[0] == TOKEN_OP and t[1] == '-':
            self.advance()
            child = self.factor()
            return _make_neg(child)
        return self.power()

    def power(self):
        base = self.atom()
        if self.peek()[0] == TOKEN_OP and self.peek()[1] == '^':
            self.advance()
            exp = self.factor()
            return _make_binop(base, exp, _safe_pow)
        return base

    def atom(self):
        t = self.peek()
        if t[0] == TOKEN_NUMBER:
            self.advance()
            v = t[1]
            return lambda vars: v
        if t[0] == TOKEN_IDENT:
            name = t[1]
            self.advance()
            if name in CONSTANTS:
                cv = CONSTANTS[name]
                return lambda vars, c=cv: c
            if self.peek()[0] == TOKEN_LPAREN and name in FUNCTIONS:
                self.advance()
                args = []
                if self.peek()[0] != TOKEN_RPAREN:
                    args.append(self.expr())
                    while self.peek()[0] == TOKEN_COMMA:
                        self.advance()
                        args.append(self.expr())
                self.expect(TOKEN_RPAREN)
                fn = FUNCTIONS[name]
                arg_count = len(args)
                if arg_count == 1:
                    a0 = args[0]
                    return lambda vars, f=fn, a=a0: f(a(vars))
                elif arg_count == 2 and name == 'atan':
                    a0, a1 = args
                    return lambda vars, f=math.atan2, a=a0, b=a1: f(a(vars), b(vars))
                else:
                    return lambda vars, f=fn, aa=args: f(*[a(vars) for a in aa])
            self.vars_found.add(name)
            return lambda vars, n=name: _get_var(vars, n)
        if t[0] == TOKEN_LPAREN:
            self.advance()
            node = self.expr()
            self.expect(TOKEN_RPAREN)
            return node
        raise ParseError(f"Unexpected token '{t[1]}' at position {t[2]}")


def _safe_div(a, b):
    if abs(b) < 1e-300:
        if a == 0:
            return float('nan')
        return float('inf') if a > 0 else float('-inf')
    return a / b


def _safe_pow(a, b):
    if a == 0 and b < 0:
        return float('inf')
    if a < 0 and abs(b - round(b)) > 1e-12:
        return float('nan')
    try:
        return math.pow(a, b) if not (isinstance(a, float) and a < 0 and b == round(b) and abs(b) < 1e15) else (a ** int(round(b)))
    except (ValueError, OverflowError):
        return float('nan')


def _make_binop(left, right, op):
    return lambda vars, l=left, r=right, o=op: o(l(vars), r(vars))


def _make_neg(child):
    return lambda vars, c=child: -c(vars)


def _get_var(vars_dict, name):
    if name not in vars_dict:
        raise ParseError(f"Undefined variable: '{name}'")
    v = vars_dict[name]
    return float(v)


def compile_expression(expr_str):
    if not isinstance(expr_str, str) or not expr_str.strip():
        raise ParseError("Expression must be a non-empty string")
    tokens = tokenize(expr_str)
    tokens = insert_implicit_mul(tokens)
    parser = Parser(tokens)
    fn = parser.parse()
    return fn, parser.vars_found


def evaluate(expr_str, vars_dict=None):
    fn, vf = compile_expression(expr_str)
    if vars_dict is None:
        vars_dict = {}
    return fn(vars_dict)


def make_unary_function(expr_str, var_name='x'):
    fn, vf = compile_expression(expr_str)
    if len(vf) == 0:
        return lambda x: fn({var_name: x})
    if len(vf) == 1:
        vn = next(iter(vf))
        return lambda x, n=vn: fn({n: x})
    return lambda x, v=list(vf): fn({vv: x for vv in v})


def make_binary_function(expr_str, var1='x', var2='y'):
    fn, vf = compile_expression(expr_str)
    return lambda x, y: fn({var1: x, var2: y})
