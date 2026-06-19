import math
from typing import Callable, Dict, List, Union


class ExprError(Exception):
    pass


CONSTANTS = {
    'pi': math.pi,
    'e': math.e,
}

FUNCTIONS = {
    'sin': math.sin,
    'cos': math.cos,
    'tan': math.tan,
    'asin': math.asin,
    'acos': math.acos,
    'atan': math.atan,
    'sinh': math.sinh,
    'cosh': math.cosh,
    'tanh': math.tanh,
    'exp': math.exp,
    'log': math.log,
    'ln': math.log,
    'log10': math.log10,
    'sqrt': math.sqrt,
    'abs': abs,
    'floor': math.floor,
    'ceil': math.ceil,
}


class TokenType:
    NUMBER = 'NUMBER'
    VAR = 'VAR'
    CONST = 'CONST'
    FUNC = 'FUNC'
    PLUS = 'PLUS'
    MINUS = 'MINUS'
    MUL = 'MUL'
    DIV = 'DIV'
    POW = 'POW'
    LPAREN = 'LPAREN'
    RPAREN = 'RPAREN'
    COMMA = 'COMMA'
    EOF = 'EOF'


class Token:
    def __init__(self, type_: str, value=None, pos: int = 0):
        self.type = type_
        self.value = value
        self.pos = pos


def tokenize(expr: str) -> List[Token]:
    tokens = []
    i = 0
    n = len(expr)
    while i < n:
        c = expr[i]
        if c.isspace():
            i += 1
            continue
        if c.isdigit() or c == '.':
            j = i
            while j < n and (expr[j].isdigit() or expr[j] == '.'):
                j += 1
            num_str = expr[i:j]
            try:
                val = float(num_str)
            except ValueError:
                raise ExprError(f"无效的数字 '{num_str}' 在位置 {i}")
            tokens.append(Token(TokenType.NUMBER, val, i))
            i = j
            continue
        if c.isalpha() or c == '_':
            j = i
            while j < n and (expr[j].isalnum() or expr[j] == '_'):
                j += 1
            name = expr[i:j]
            if name in FUNCTIONS:
                tokens.append(Token(TokenType.FUNC, name, i))
            elif name in CONSTANTS:
                tokens.append(Token(TokenType.CONST, name, i))
            else:
                tokens.append(Token(TokenType.VAR, name, i))
            i = j
            continue
        if c == '+':
            tokens.append(Token(TokenType.PLUS, None, i))
        elif c == '-':
            tokens.append(Token(TokenType.MINUS, None, i))
        elif c == '*':
            if i + 1 < n and expr[i + 1] == '*':
                tokens.append(Token(TokenType.POW, None, i))
                i += 1
            else:
                tokens.append(Token(TokenType.MUL, None, i))
        elif c == '/':
            tokens.append(Token(TokenType.DIV, None, i))
        elif c == '^':
            tokens.append(Token(TokenType.POW, None, i))
        elif c == '(':
            tokens.append(Token(TokenType.LPAREN, None, i))
        elif c == ')':
            tokens.append(Token(TokenType.RPAREN, None, i))
        elif c == ',':
            tokens.append(Token(TokenType.COMMA, None, i))
        else:
            raise ExprError(f"未知字符 '{c}' 在位置 {i}")
        i += 1
    tokens.append(Token(TokenType.EOF, None, n))
    return tokens


class Parser:
    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> Token:
        return self.tokens[self.pos]

    def consume(self) -> Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def expect(self, type_: str) -> Token:
        tok = self.consume()
        if tok.type != type_:
            raise ExprError(f"期望 {type_} 在位置 {tok.pos}, 得到 {tok.type}")
        return tok

    def parse(self):
        node = self.expr()
        if self.peek().type != TokenType.EOF:
            raise ExprError(f"意外的 token {self.peek().type} 在位置 {self.peek().pos}")
        return node

    def expr(self):
        node = self.term()
        while self.peek().type in (TokenType.PLUS, TokenType.MINUS):
            op = self.consume()
            right = self.term()
            if op.type == TokenType.PLUS:
                node = ('add', node, right)
            else:
                node = ('sub', node, right)
        return node

    def term(self):
        node = self.unary()
        while self.peek().type in (TokenType.MUL, TokenType.DIV):
            op = self.consume()
            right = self.unary()
            if op.type == TokenType.MUL:
                node = ('mul', node, right)
            else:
                node = ('div', node, right)
        return node

    def unary(self):
        if self.peek().type == TokenType.PLUS:
            self.consume()
            return self.unary()
        if self.peek().type == TokenType.MINUS:
            self.consume()
            node = self.unary()
            return ('neg', node)
        return self.power()

    def power(self):
        node = self.primary()
        while self.peek().type == TokenType.POW:
            self.consume()
            right = self.unary()
            node = ('pow', node, right)
        return node

    def primary(self):
        tok = self.peek()
        if tok.type == TokenType.NUMBER:
            self.consume()
            return ('num', tok.value)
        if tok.type == TokenType.CONST:
            self.consume()
            return ('const', tok.value)
        if tok.type == TokenType.VAR:
            self.consume()
            return ('var', tok.value)
        if tok.type == TokenType.FUNC:
            fname = tok.value
            self.consume()
            self.expect(TokenType.LPAREN)
            arg = self.expr()
            self.expect(TokenType.RPAREN)
            return ('func', fname, arg)
        if tok.type == TokenType.LPAREN:
            self.consume()
            node = self.expr()
            self.expect(TokenType.RPAREN)
            return node
        raise ExprError(f"意外的 token {tok.type} 在位置 {tok.pos}")


def evaluate_ast(node, vars_: Dict[str, float]) -> float:
    t = node[0]
    if t == 'num':
        return node[1]
    if t == 'const':
        return CONSTANTS[node[1]]
    if t == 'var':
        name = node[1]
        if name not in vars_:
            raise ExprError(f"未定义的变量 '{name}'")
        return vars_[name]
    if t == 'neg':
        return -evaluate_ast(node[1], vars_)
    if t == 'add':
        return evaluate_ast(node[1], vars_) + evaluate_ast(node[2], vars_)
    if t == 'sub':
        return evaluate_ast(node[1], vars_) - evaluate_ast(node[2], vars_)
    if t == 'mul':
        return evaluate_ast(node[1], vars_) * evaluate_ast(node[2], vars_)
    if t == 'div':
        b = evaluate_ast(node[2], vars_)
        if abs(b) < 1e-300:
            raise ExprError("除零错误")
        return evaluate_ast(node[1], vars_) / b
    if t == 'pow':
        return evaluate_ast(node[1], vars_) ** evaluate_ast(node[2], vars_)
    if t == 'func':
        fname = node[1]
        arg = evaluate_ast(node[2], vars_)
        try:
            return FUNCTIONS[fname](arg)
        except ValueError as e:
            raise ExprError(f"函数 {fname} 定义域错误: {e}")
    raise ExprError(f"未知AST节点: {t}")


def collect_vars(node, vars_set: set):
    t = node[0]
    if t == 'var':
        vars_set.add(node[1])
    elif t in ('neg', 'func'):
        collect_vars(node[1], vars_set) if t == 'neg' else collect_vars(node[2], vars_set)
    elif t in ('add', 'sub', 'mul', 'div', 'pow'):
        collect_vars(node[1], vars_set)
        collect_vars(node[2], vars_set)


def parse(expr_str: str):
    tokens = tokenize(expr_str)
    parser = Parser(tokens)
    ast = parser.parse()
    vars_set = set()
    collect_vars(ast, vars_set)
    return ast, vars_set


def evaluate(expr_str: str, vars_: Dict[str, float] = None) -> float:
    if vars_ is None:
        vars_ = {}
    ast, _ = parse(expr_str)
    return evaluate_ast(ast, vars_)


def compile_expr(expr_str: str) -> Callable:
    ast, vars_set = parse(expr_str)
    var_names = sorted(vars_set)

    def f(**kwargs):
        for v in var_names:
            if v not in kwargs:
                raise ExprError(f"缺少变量 '{v}'")
        return evaluate_ast(ast, kwargs)

    f.vars = var_names
    return f
