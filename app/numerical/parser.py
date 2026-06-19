import math
from typing import Dict, Callable, List, Optional


class ExpressionError(Exception):
    pass


class Token:
    def __init__(self, type_: str, value: str, pos: int):
        self.type = type_
        self.value = value
        self.pos = pos


class Tokenizer:
    def __init__(self, expr: str):
        self.expr = expr.replace(' ', '')
        self.pos = 0
        self.tokens: List[Token] = []
        self.tokenize()

    def tokenize(self):
        while self.pos < len(self.expr):
            ch = self.expr[self.pos]
            if ch.isdigit() or ch == '.':
                start = self.pos
                while self.pos < len(self.expr) and (self.expr[self.pos].isdigit() or self.expr[self.pos] == '.'):
                    self.pos += 1
                self.tokens.append(Token('NUMBER', self.expr[start:self.pos], start))
            elif ch.isalpha():
                start = self.pos
                while self.pos < len(self.expr) and self.expr[self.pos].isalnum():
                    self.pos += 1
                self.tokens.append(Token('IDENT', self.expr[start:self.pos], start))
            elif ch in '+-*/^(),':
                self.tokens.append(Token(ch, ch, self.pos))
                self.pos += 1
            else:
                raise ExpressionError(f"Invalid character '{ch}' at position {self.pos}")


class ASTNode:
    pass


class NumberNode(ASTNode):
    def __init__(self, value: float):
        self.value = value


class VariableNode(ASTNode):
    def __init__(self, name: str):
        self.name = name


class UnaryOpNode(ASTNode):
    def __init__(self, op: str, operand: ASTNode):
        self.op = op
        self.operand = operand


class BinaryOpNode(ASTNode):
    def __init__(self, op: str, left: ASTNode, right: ASTNode):
        self.op = op
        self.left = left
        self.right = right


class FunctionCallNode(ASTNode):
    def __init__(self, name: str, args: List[ASTNode]):
        self.name = name
        self.args = args


class Parser:
    CONSTANTS = {
        'pi': math.pi,
        'e': math.e,
    }

    FUNCTIONS: Dict[str, Callable] = {
        'sin': math.sin,
        'cos': math.cos,
        'tan': math.tan,
        'asin': math.asin,
        'acos': math.acos,
        'atan': math.atan,
        'atan2': math.atan2,
        'sinh': math.sinh,
        'cosh': math.cosh,
        'tanh': math.tanh,
        'exp': math.exp,
        'log': math.log,
        'log10': math.log10,
        'log2': lambda x: math.log(x, 2),
        'sqrt': math.sqrt,
        'abs': abs,
        'floor': math.floor,
        'ceil': math.ceil,
        'pow': math.pow,
        'min': min,
        'max': max,
    }

    def __init__(self, expr: str):
        self.tokenizer = Tokenizer(expr)
        self.tokens = self.tokenizer.tokens
        self.pos = 0
        self.variables = set()

    def current(self) -> Optional[Token]:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def consume(self) -> Token:
        tok = self.current()
        self.pos += 1
        return tok

    def expect(self, type_: str):
        tok = self.current()
        if tok is None or tok.type != type_:
            raise ExpressionError(f"Expected '{type_}' at position {tok.pos if tok else 'end'}")
        return self.consume()

    def parse(self) -> ASTNode:
        node = self.parse_expr()
        if self.pos < len(self.tokens):
            tok = self.tokens[self.pos]
            raise ExpressionError(f"Unexpected token '{tok.value}' at position {tok.pos}")
        return node

    def parse_expr(self) -> ASTNode:
        return self.parse_additive()

    def parse_additive(self) -> ASTNode:
        node = self.parse_multiplicative()
        while self.current() and self.current().type in '+-':
            op = self.consume().value
            right = self.parse_multiplicative()
            node = BinaryOpNode(op, node, right)
        return node

    def parse_multiplicative(self) -> ASTNode:
        node = self.parse_unary()
        while self.current() and self.current().type in '*/':
            op = self.consume().value
            right = self.parse_unary()
            node = BinaryOpNode(op, node, right)
        return node

    def parse_unary(self) -> ASTNode:
        if self.current() and self.current().type in '+-':
            op = self.consume().value
            operand = self.parse_unary()
            return UnaryOpNode(op, operand)
        return self.parse_power()

    def parse_power(self) -> ASTNode:
        node = self.parse_postfix()
        if self.current() and self.current().type == '^':
            self.consume()
            right = self.parse_unary()
            node = BinaryOpNode('^', node, right)
        return node

    def parse_postfix(self) -> ASTNode:
        node = self.parse_primary()
        return node

    def parse_primary(self) -> ASTNode:
        tok = self.current()
        if tok is None:
            raise ExpressionError("Unexpected end of expression")
        if tok.type == 'NUMBER':
            self.consume()
            return NumberNode(float(tok.value))
        if tok.type == 'IDENT':
            self.consume()
            name = tok.value.lower()
            if self.current() and self.current().type == '(':
                self.consume()
                args = []
                if self.current() and self.current().type != ')':
                    args.append(self.parse_expr())
                    while self.current() and self.current().type == ',':
                        self.consume()
                        args.append(self.parse_expr())
                self.expect(')')
                if name not in self.FUNCTIONS:
                    raise ExpressionError(f"Unknown function '{tok.value}' at position {tok.pos}")
                return FunctionCallNode(name, args)
            if name in self.CONSTANTS:
                return NumberNode(self.CONSTANTS[name])
            self.variables.add(tok.value)
            return VariableNode(tok.value)
        if tok.type == '(':
            self.consume()
            node = self.parse_expr()
            self.expect(')')
            return node
        raise ExpressionError(f"Unexpected token '{tok.value}' at position {tok.pos}")


class CompiledExpression:
    def __init__(self, ast: ASTNode, variables: set, functions: dict):
        self.ast = ast
        self.variables = sorted(list(variables))
        self.functions = functions

    def evaluate(self, **kwargs) -> float:
        env = {v: 0.0 for v in self.variables}
        for k, v in kwargs.items():
            if k in env:
                env[k] = float(v)
        return self._eval(self.ast, env)

    def _eval(self, node: ASTNode, env: Dict[str, float]) -> float:
        if isinstance(node, NumberNode):
            return node.value
        if isinstance(node, VariableNode):
            if node.name not in env:
                raise ExpressionError(f"Undefined variable '{node.name}'")
            return env[node.name]
        if isinstance(node, UnaryOpNode):
            val = self._eval(node.operand, env)
            if node.op == '-':
                return -val
            return val
        if isinstance(node, BinaryOpNode):
            left = self._eval(node.left, env)
            right = self._eval(node.right, env)
            if node.op == '+':
                return left + right
            if node.op == '-':
                return left - right
            if node.op == '*':
                return left * right
            if node.op == '/':
                if abs(right) < 1e-300:
                    raise ExpressionError("Division by zero")
                return left / right
            if node.op == '^':
                return left ** right
        if isinstance(node, FunctionCallNode):
            func = self.functions.get(node.name)
            if not func:
                raise ExpressionError(f"Unknown function '{node.name}'")
            args = [self._eval(a, env) for a in node.args]
            try:
                return func(*args)
            except Exception as e:
                raise ExpressionError(f"Error evaluating {node.name}: {str(e)}")
        raise ExpressionError("Invalid AST node")


def parse_expression(expr_str: str) -> CompiledExpression:
    parser = Parser(expr_str)
    ast = parser.parse()
    return CompiledExpression(ast, parser.variables, parser.FUNCTIONS)
