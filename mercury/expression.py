"""Safe mathematical expression parser & evaluator.

Implements a tokenizer + recursive-descent parser that compiles expressions
into a small AST, which can then be evaluated against a variable mapping.
No use of `eval`, `exec`, or `compile`.

Supported syntax:
  - Numbers (integers / floats / scientific notation)
  - Identifiers: variable names, constants `pi`, `e`
  - Operators: + - * / ^ (** also accepted), unary +/-
  - Function calls: f(arg1, arg2, ...)
  - Built-in functions: sin, cos, tan, asin, acos, atan, atan2,
        sinh, cosh, tanh, exp, log (natural), ln, log10, log2,
        sqrt, abs, floor, ceil, sign, pow, min, max, mod
  - Parentheses for grouping
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple, Union


class ExpressionError(ValueError):
    """Raised on lexer / parser / evaluation errors."""


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

TOKEN_NUMBER = "NUMBER"
TOKEN_IDENT = "IDENT"
TOKEN_OP = "OP"
TOKEN_LPAREN = "LPAREN"
TOKEN_RPAREN = "RPAREN"
TOKEN_COMMA = "COMMA"
TOKEN_EOF = "EOF"


@dataclass
class Token:
    type: str
    value: Union[str, float]
    pos: int


def _tokenize(src: str) -> List[Token]:
    tokens: List[Token] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c.isspace():
            i += 1
            continue
        if c.isdigit() or (c == "." and i + 1 < n and src[i + 1].isdigit()):
            j = i
            seen_dot = False
            seen_exp = False
            while j < n:
                ch = src[j]
                if ch.isdigit():
                    j += 1
                elif ch == "." and not seen_dot and not seen_exp:
                    seen_dot = True
                    j += 1
                elif ch in ("e", "E") and not seen_exp:
                    seen_exp = True
                    j += 1
                    if j < n and src[j] in ("+", "-"):
                        j += 1
                else:
                    break
            text = src[i:j]
            try:
                value = float(text)
            except ValueError as exc:
                raise ExpressionError(f"Invalid number literal '{text}' at {i}") from exc
            tokens.append(Token(TOKEN_NUMBER, value, i))
            i = j
            continue
        if c.isalpha() or c == "_":
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            tokens.append(Token(TOKEN_IDENT, src[i:j], i))
            i = j
            continue
        if c == "(":
            tokens.append(Token(TOKEN_LPAREN, c, i)); i += 1; continue
        if c == ")":
            tokens.append(Token(TOKEN_RPAREN, c, i)); i += 1; continue
        if c == ",":
            tokens.append(Token(TOKEN_COMMA, c, i)); i += 1; continue
        if c == "*" and i + 1 < n and src[i + 1] == "*":
            tokens.append(Token(TOKEN_OP, "^", i)); i += 2; continue
        if c in "+-*/^":
            tokens.append(Token(TOKEN_OP, c, i)); i += 1; continue
        raise ExpressionError(f"Unexpected character '{c}' at position {i}")
    tokens.append(Token(TOKEN_EOF, "", n))
    return tokens


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------

class Node:
    def eval(self, env: Dict[str, float]) -> float:  # pragma: no cover - abstract
        raise NotImplementedError


@dataclass
class NumNode(Node):
    value: float

    def eval(self, env: Dict[str, float]) -> float:
        return self.value


@dataclass
class VarNode(Node):
    name: str

    def eval(self, env: Dict[str, float]) -> float:
        if self.name in _CONSTANTS:
            return _CONSTANTS[self.name]
        if self.name in env:
            return float(env[self.name])
        raise ExpressionError(f"Unknown identifier '{self.name}'")


@dataclass
class UnaryNode(Node):
    op: str
    operand: Node

    def eval(self, env: Dict[str, float]) -> float:
        v = self.operand.eval(env)
        if self.op == "+":
            return +v
        if self.op == "-":
            return -v
        raise ExpressionError(f"Unknown unary operator '{self.op}'")


@dataclass
class BinNode(Node):
    op: str
    left: Node
    right: Node

    def eval(self, env: Dict[str, float]) -> float:
        a = self.left.eval(env)
        b = self.right.eval(env)
        if self.op == "+": return a + b
        if self.op == "-": return a - b
        if self.op == "*": return a * b
        if self.op == "/":
            if b == 0:
                raise ExpressionError("Division by zero")
            return a / b
        if self.op == "^":
            try:
                return math.pow(a, b)
            except (ValueError, OverflowError) as exc:
                raise ExpressionError(f"Power error: {exc}") from exc
        raise ExpressionError(f"Unknown binary operator '{self.op}'")


@dataclass
class CallNode(Node):
    name: str
    args: List[Node]

    def eval(self, env: Dict[str, float]) -> float:
        if self.name not in _FUNCTIONS:
            raise ExpressionError(f"Unknown function '{self.name}'")
        fn, arity = _FUNCTIONS[self.name]
        if arity is not None and len(self.args) != arity:
            raise ExpressionError(
                f"Function '{self.name}' expects {arity} argument(s), got {len(self.args)}"
            )
        vals = [a.eval(env) for a in self.args]
        try:
            return float(fn(*vals))
        except ExpressionError:
            raise
        except (ValueError, ZeroDivisionError, OverflowError) as exc:
            raise ExpressionError(f"Error in function '{self.name}': {exc}") from exc


# ---------------------------------------------------------------------------
# Built-in functions & constants
# ---------------------------------------------------------------------------

_CONSTANTS: Dict[str, float] = {
    "pi": math.pi,
    "PI": math.pi,
    "e": math.e,
    "E": math.e,
    "tau": math.tau,
}


def _safe_log(x: float, base: float = math.e) -> float:
    if x <= 0:
        raise ExpressionError("log domain error: argument must be > 0")
    if base == math.e:
        return math.log(x)
    if base <= 0 or base == 1:
        raise ExpressionError("log base must be > 0 and != 1")
    return math.log(x) / math.log(base)


def _sign(x: float) -> float:
    if x > 0: return 1.0
    if x < 0: return -1.0
    return 0.0


_FUNCTIONS: Dict[str, Tuple[Callable[..., float], Union[int, None]]] = {
    "sin": (math.sin, 1),
    "cos": (math.cos, 1),
    "tan": (math.tan, 1),
    "asin": (math.asin, 1),
    "acos": (math.acos, 1),
    "atan": (math.atan, 1),
    "atan2": (math.atan2, 2),
    "sinh": (math.sinh, 1),
    "cosh": (math.cosh, 1),
    "tanh": (math.tanh, 1),
    "exp": (math.exp, 1),
    "log": (_safe_log, None),  # log(x) or log(x, base)
    "ln": (lambda x: _safe_log(x), 1),
    "log10": (lambda x: _safe_log(x, 10.0), 1),
    "log2": (lambda x: _safe_log(x, 2.0), 1),
    "sqrt": (lambda x: math.sqrt(x) if x >= 0 else (_ for _ in ()).throw(
        ExpressionError("sqrt domain error")), 1),
    "abs": (abs, 1),
    "floor": (math.floor, 1),
    "ceil": (math.ceil, 1),
    "sign": (_sign, 1),
    "pow": (math.pow, 2),
    "min": (min, None),
    "max": (max, None),
    "mod": (math.fmod, 2),
}


# ---------------------------------------------------------------------------
# Parser (Pratt / recursive descent)
# ---------------------------------------------------------------------------

class _Parser:
    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> Token:
        return self.tokens[self.pos]

    def eat(self, type_: str, value: Union[str, None] = None) -> Token:
        tok = self.peek()
        if tok.type != type_ or (value is not None and tok.value != value):
            raise ExpressionError(
                f"Expected {type_}{'/' + str(value) if value else ''} "
                f"but got {tok.type}('{tok.value}') at position {tok.pos}"
            )
        self.pos += 1
        return tok

    def parse(self) -> Node:
        node = self.parse_expr()
        if self.peek().type != TOKEN_EOF:
            tok = self.peek()
            raise ExpressionError(f"Unexpected token '{tok.value}' at position {tok.pos}")
        return node

    # expression : term (('+'|'-') term)*
    def parse_expr(self) -> Node:
        node = self.parse_term()
        while self.peek().type == TOKEN_OP and self.peek().value in ("+", "-"):
            op = self.eat(TOKEN_OP).value
            right = self.parse_term()
            node = BinNode(op, node, right)
        return node

    # term : factor (('*'|'/') factor)*
    def parse_term(self) -> Node:
        node = self.parse_factor()
        while self.peek().type == TOKEN_OP and self.peek().value in ("*", "/"):
            op = self.eat(TOKEN_OP).value
            right = self.parse_factor()
            node = BinNode(op, node, right)
        return node

    # factor : ('+'|'-') factor | power
    def parse_factor(self) -> Node:
        if self.peek().type == TOKEN_OP and self.peek().value in ("+", "-"):
            op = self.eat(TOKEN_OP).value
            return UnaryNode(op, self.parse_factor())
        return self.parse_power()

    # power : atom ('^' factor)?  (right associative; '^' binds tighter than unary)
    def parse_power(self) -> Node:
        node = self.parse_atom()
        if self.peek().type == TOKEN_OP and self.peek().value == "^":
            self.eat(TOKEN_OP)
            right = self.parse_factor()
            node = BinNode("^", node, right)
        return node

    # atom : NUMBER | IDENT | IDENT '(' args ')' | '(' expr ')'
    def parse_atom(self) -> Node:
        tok = self.peek()
        if tok.type == TOKEN_NUMBER:
            self.eat(TOKEN_NUMBER)
            return NumNode(float(tok.value))
        if tok.type == TOKEN_IDENT:
            self.eat(TOKEN_IDENT)
            if self.peek().type == TOKEN_LPAREN:
                self.eat(TOKEN_LPAREN)
                args: List[Node] = []
                if self.peek().type != TOKEN_RPAREN:
                    args.append(self.parse_expr())
                    while self.peek().type == TOKEN_COMMA:
                        self.eat(TOKEN_COMMA)
                        args.append(self.parse_expr())
                self.eat(TOKEN_RPAREN)
                return CallNode(str(tok.value), args)
            return VarNode(str(tok.value))
        if tok.type == TOKEN_LPAREN:
            self.eat(TOKEN_LPAREN)
            node = self.parse_expr()
            self.eat(TOKEN_RPAREN)
            return node
        raise ExpressionError(
            f"Unexpected token {tok.type}('{tok.value}') at position {tok.pos}"
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class Expression:
    """A compiled, reusable expression."""

    __slots__ = ("source", "ast", "variables")

    def __init__(self, source: str, ast: Node, variables: Sequence[str]):
        self.source = source
        self.ast = ast
        self.variables = tuple(variables)

    def eval(self, env: Dict[str, float]) -> float:
        return self.ast.eval(env)

    def __call__(self, *args: float, **kwargs: float) -> float:
        if args and not kwargs:
            if len(args) != len(self.variables):
                raise ExpressionError(
                    f"Expected {len(self.variables)} positional arg(s), got {len(args)}"
                )
            env = dict(zip(self.variables, args))
        else:
            env = dict(kwargs)
        return self.eval(env)


def parse(source: str, variables: Sequence[str] = ("x",)) -> Expression:
    """Parse `source` into an :class:`Expression` bound to the given ordered vars."""
    if not isinstance(source, str) or not source.strip():
        raise ExpressionError("Empty expression")
    tokens = _tokenize(source)
    ast = _Parser(tokens).parse()
    return Expression(source, ast, list(variables))


def evaluate(source: str, env: Dict[str, float]) -> float:
    """Parse and evaluate `source` once with the given environment."""
    expr = parse(source, list(env.keys()))
    return expr.eval(env)
