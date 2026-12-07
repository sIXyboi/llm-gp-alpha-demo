"""Strongly-typed expression AST with dimensional validation and safe parsing.

Implements a compact textbook operator set over four physical dimensions
(PRICE, VOLUME, RATIO, DIMENSIONLESS) to enforce dimensional consistency at
AST construction time and strictly causal evaluation on panel DataFrames.
"""

from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd


class Dimension(Enum):
    """Physical / statistical dimension of a panel expression."""

    PRICE = "PRICE"
    VOLUME = "VOLUME"
    RATIO = "RATIO"
    DIMENSIONLESS = "DIMENSIONLESS"


class DimensionError(TypeError):
    """Raised when an operator receives dimensionally incompatible operands."""


class ParseError(ValueError):
    """Raised when an expression string violates syntax or operator allowlists."""


FEATURE_DIMENSIONS: dict[str, Dimension] = {
    "open": Dimension.PRICE,
    "close": Dimension.PRICE,
    "volume": Dimension.VOLUME,
    "turnover": Dimension.RATIO,
    "earnings_yield": Dimension.RATIO,
    "book_to_price": Dimension.RATIO,
}

UNARY_TIME_OPS: frozenset[str] = frozenset({"ts_mean", "ts_std", "ts_delta"})
UNARY_CS_OPS: frozenset[str] = frozenset({"cs_rank"})
BINARY_TIME_OPS: frozenset[str] = frozenset({"ts_corr"})
BINARY_OPS: frozenset[str] = frozenset({"add", "sub", "div"})
ALL_OPS: frozenset[str] = UNARY_TIME_OPS | UNARY_CS_OPS | BINARY_TIME_OPS | BINARY_OPS


def _sanitize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Replace non-finite values with NaN without mutating inputs."""
    return df.replace([np.inf, -np.inf], np.nan)


def _validate_window(op: str, window: int, minimum: int) -> None:
    if isinstance(window, bool) or not isinstance(window, int):
        raise ValueError(f"Operator '{op}' requires an integer window, got {window!r}")
    if window < minimum:
        raise ValueError(f"Operator '{op}' requires window >= {minimum}, got {window}")


def infer_binary_dimension(op: str, left_dim: Dimension, right_dim: Dimension) -> Dimension:
    """Infer resulting dimension for binary operators or raise DimensionError."""
    if op in ("add", "sub"):
        if left_dim != right_dim:
            raise DimensionError(
                f"Cannot apply '{op}' to mismatched dimensions: "
                f"{left_dim.value} vs {right_dim.value}"
            )
        return left_dim

    if op == "div":
        if right_dim == Dimension.DIMENSIONLESS:
            return left_dim
        if left_dim == right_dim:
            if left_dim in (Dimension.PRICE, Dimension.VOLUME):
                return Dimension.RATIO
            return Dimension.DIMENSIONLESS
        raise DimensionError(
            f"Cannot apply 'div' to incompatible dimensions: "
            f"{left_dim.value} / {right_dim.value}"
        )

    raise ValueError(f"Unknown binary operator: {op!r}")


class Expr(ABC):
    """Base class for immutable, dimensionally validated expression AST nodes."""

    @abstractmethod
    def dimension(self) -> Dimension:
        """Return the validated physical dimension of this expression."""

    @abstractmethod
    def evaluate(self, panel: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        """Evaluate the expression causally over a feature panel (date x ticker)."""

    @abstractmethod
    def to_str(self) -> str:
        """Return canonical functional syntax for this expression."""

    @abstractmethod
    def depth(self) -> int:
        """Return tree depth (leaf feature has depth 1)."""

    @abstractmethod
    def size(self) -> int:
        """Return total number of AST nodes."""

    @abstractmethod
    def children(self) -> tuple[Expr, ...]:
        """Return direct child expressions."""

    @abstractmethod
    def with_children(self, new_children: tuple[Expr, ...]) -> Expr:
        """Return a new node of the same kind with replaced children."""

    def iter_subtrees(self, prefix: tuple[int, ...] = ()) -> list[tuple[tuple[int, ...], Expr]]:
        """Return (path, subtree) pairs for every node in pre-order traversal."""
        result: list[tuple[tuple[int, ...], Expr]] = [(prefix, self)]
        for idx, child in enumerate(self.children()):
            result.extend(child.iter_subtrees(prefix + (idx,)))
        return result

    def replace_at(self, path: tuple[int, ...], replacement: Expr) -> Expr:
        """Return a new validated AST with the node at `path` replaced."""
        if not path:
            return replacement
        head, tail = path[0], path[1:]
        kids = list(self.children())
        kids[head] = kids[head].replace_at(tail, replacement)
        return self.with_children(tuple(kids))

    def __str__(self) -> str:
        return self.to_str()


@dataclass(frozen=True)
class Feature(Expr):
    """Leaf node referencing a named feature in the synthetic panel."""

    name: str
    dim: Dimension | None = None

    def __post_init__(self) -> None:
        if self.dim is None:
            if self.name not in FEATURE_DIMENSIONS:
                raise ValueError(f"Unknown feature: {self.name!r}")
            object.__setattr__(self, "dim", FEATURE_DIMENSIONS[self.name])
        elif not isinstance(self.dim, Dimension):
            raise TypeError(f"dim must be a Dimension enum, got {type(self.dim).__name__}")

    def dimension(self) -> Dimension:
        assert self.dim is not None
        return self.dim

    def evaluate(self, panel: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        if self.name not in panel:
            raise KeyError(f"Feature {self.name!r} is missing from input panel")
        return panel[self.name].astype(float)

    def to_str(self) -> str:
        return self.name

    def depth(self) -> int:
        return 1

    def size(self) -> int:
        return 1

    def children(self) -> tuple[Expr, ...]:
        return ()

    def with_children(self, new_children: tuple[Expr, ...]) -> Expr:
        if new_children:
            raise ValueError("Feature node takes no children")
        return self


@dataclass(frozen=True)
class UnaryTimeOp(Expr):
    """Causal rolling time-series unary operator: ts_mean, ts_std, ts_delta."""

    op: str
    child: Expr
    window: int

    def __post_init__(self) -> None:
        if self.op not in UNARY_TIME_OPS:
            raise ValueError(f"Unsupported unary time operator: {self.op!r}")
        min_window = 1 if self.op == "ts_delta" else 2
        _validate_window(self.op, self.window, minimum=min_window)
        self.child.dimension()

    def dimension(self) -> Dimension:
        return self.child.dimension()

    def evaluate(self, panel: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        data = self.child.evaluate(panel)
        if self.op == "ts_mean":
            out = data.rolling(self.window, min_periods=self.window).mean()
        elif self.op == "ts_std":
            out = data.rolling(self.window, min_periods=self.window).std(ddof=1)
        elif self.op == "ts_delta":
            out = data - data.shift(self.window)
        else:  # pragma: no cover - guarded in __post_init__
            raise ValueError(f"Unsupported unary time operator: {self.op!r}")
        return _sanitize_frame(out)

    def to_str(self) -> str:
        return f"{self.op}({self.child.to_str()}, {self.window})"

    def depth(self) -> int:
        return 1 + self.child.depth()

    def size(self) -> int:
        return 1 + self.child.size()

    def children(self) -> tuple[Expr, ...]:
        return (self.child,)

    def with_children(self, new_children: tuple[Expr, ...]) -> Expr:
        if len(new_children) != 1:
            raise ValueError("UnaryTimeOp requires exactly 1 child")
        return UnaryTimeOp(self.op, new_children[0], self.window)


@dataclass(frozen=True)
class UnaryCSOp(Expr):
    """Cross-sectional unary operator: cs_rank (maps any dimension to DIMENSIONLESS)."""

    op: str
    child: Expr

    def __post_init__(self) -> None:
        if self.op not in UNARY_CS_OPS:
            raise ValueError(f"Unsupported cross-sectional operator: {self.op!r}")
        self.child.dimension()

    def dimension(self) -> Dimension:
        return Dimension.DIMENSIONLESS

    def evaluate(self, panel: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        data = self.child.evaluate(panel)
        ranked = data.rank(axis=1, pct=True) - 0.5
        return _sanitize_frame(ranked)

    def to_str(self) -> str:
        return f"{self.op}({self.child.to_str()})"

    def depth(self) -> int:
        return 1 + self.child.depth()

    def size(self) -> int:
        return 1 + self.child.size()

    def children(self) -> tuple[Expr, ...]:
        return (self.child,)

    def with_children(self, new_children: tuple[Expr, ...]) -> Expr:
        if len(new_children) != 1:
            raise ValueError("UnaryCSOp requires exactly 1 child")
        return UnaryCSOp(self.op, new_children[0])


@dataclass(frozen=True)
class BinaryTimeOp(Expr):
    """Causal rolling time-series binary operator: ts_corr."""

    op: str
    left: Expr
    right: Expr
    window: int

    def __post_init__(self) -> None:
        if self.op not in BINARY_TIME_OPS:
            raise ValueError(f"Unsupported binary time operator: {self.op!r}")
        _validate_window(self.op, self.window, minimum=3)
        self.left.dimension()
        self.right.dimension()

    def dimension(self) -> Dimension:
        return Dimension.DIMENSIONLESS

    def evaluate(self, panel: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        left_df = self.left.evaluate(panel)
        right_df = self.right.evaluate(panel)
        corr = left_df.rolling(self.window, min_periods=self.window).corr(right_df)
        corr = _sanitize_frame(corr).clip(lower=-1.0, upper=1.0)
        return corr

    def to_str(self) -> str:
        return f"{self.op}({self.left.to_str()}, {self.right.to_str()}, {self.window})"

    def depth(self) -> int:
        return 1 + max(self.left.depth(), self.right.depth())

    def size(self) -> int:
        return 1 + self.left.size() + self.right.size()

    def children(self) -> tuple[Expr, ...]:
        return (self.left, self.right)

    def with_children(self, new_children: tuple[Expr, ...]) -> Expr:
        if len(new_children) != 2:
            raise ValueError("BinaryTimeOp requires exactly 2 children")
        return BinaryTimeOp(self.op, new_children[0], new_children[1], self.window)


@dataclass(frozen=True)
class BinaryOp(Expr):
    """Element-wise binary operator with dimensional enforcement: add, sub, div."""

    op: str
    left: Expr
    right: Expr

    def __post_init__(self) -> None:
        if self.op not in BINARY_OPS:
            raise ValueError(f"Unsupported binary operator: {self.op!r}")
        # Validate dimensions immediately upon AST construction.
        infer_binary_dimension(self.op, self.left.dimension(), self.right.dimension())

    def dimension(self) -> Dimension:
        return infer_binary_dimension(self.op, self.left.dimension(), self.right.dimension())

    def evaluate(self, panel: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        left_df = self.left.evaluate(panel)
        right_df = self.right.evaluate(panel)
        if self.op == "add":
            out = left_df + right_df
        elif self.op == "sub":
            out = left_df - right_df
        elif self.op == "div":
            safe_denom = right_df.where(right_df.abs() > 1e-12)
            out = left_df / safe_denom
        else:  # pragma: no cover - guarded in __post_init__
            raise ValueError(f"Unsupported binary operator: {self.op!r}")
        return _sanitize_frame(out)

    def to_str(self) -> str:
        return f"{self.op}({self.left.to_str()}, {self.right.to_str()})"

    def depth(self) -> int:
        return 1 + max(self.left.depth(), self.right.depth())

    def size(self) -> int:
        return 1 + self.left.size() + self.right.size()

    def children(self) -> tuple[Expr, ...]:
        return (self.left, self.right)

    def with_children(self, new_children: tuple[Expr, ...]) -> Expr:
        if len(new_children) != 2:
            raise ValueError("BinaryOp requires exactly 2 children")
        return BinaryOp(self.op, new_children[0], new_children[1])


# Convenience AST constructors
def feature(name: str, dim: Dimension | None = None) -> Feature:
    return Feature(name=name, dim=dim)


def ts_mean(child: Expr, window: int) -> UnaryTimeOp:
    return UnaryTimeOp(op="ts_mean", child=child, window=window)


def ts_std(child: Expr, window: int) -> UnaryTimeOp:
    return UnaryTimeOp(op="ts_std", child=child, window=window)


def ts_delta(child: Expr, window: int) -> UnaryTimeOp:
    return UnaryTimeOp(op="ts_delta", child=child, window=window)


def ts_corr(left: Expr, right: Expr, window: int) -> BinaryTimeOp:
    return BinaryTimeOp(op="ts_corr", left=left, right=right, window=window)


def cs_rank(child: Expr) -> UnaryCSOp:
    return UnaryCSOp(op="cs_rank", child=child)


def add(left: Expr, right: Expr) -> BinaryOp:
    return BinaryOp(op="add", left=left, right=right)


def sub(left: Expr, right: Expr) -> BinaryOp:
    return BinaryOp(op="sub", left=left, right=right)


def div(left: Expr, right: Expr) -> BinaryOp:
    return BinaryOp(op="div", left=left, right=right)


def validate_expr(expr: Expr) -> Dimension:
    """Explicitly validate an expression tree and return its inferred dimension."""
    if not isinstance(expr, Expr):
        raise TypeError(f"Expected Expr instance, got {type(expr).__name__}")
    return expr.dimension()


def _parse_int_literal(node: ast.AST, op: str) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    raise ParseError(f"Operator '{op}' expects an integer window literal")


def _convert_ast_node(node: ast.AST) -> Expr:
    if isinstance(node, ast.Name):
        if node.id not in FEATURE_DIMENSIONS:
            raise ParseError(f"Unknown or disallowed feature identifier: {node.id!r}")
        return Feature(node.id)

    if isinstance(node, ast.Call):
        if node.keywords:
            raise ParseError("Keyword arguments are not supported in expression syntax")
        if not isinstance(node.func, ast.Name):
            raise ParseError("Only direct whitelisted operator calls are allowed")

        op = node.func.id
        if op not in ALL_OPS:
            raise ParseError(f"Unknown or disallowed operator: {op!r}")

        if op in UNARY_TIME_OPS:
            if len(node.args) != 2:
                raise ParseError(f"Operator '{op}' expects 2 arguments (expr, window)")
            child = _convert_ast_node(node.args[0])
            window = _parse_int_literal(node.args[1], op)
            try:
                return UnaryTimeOp(op=op, child=child, window=window)
            except ValueError as exc:
                raise ParseError(str(exc)) from exc

        if op in UNARY_CS_OPS:
            if len(node.args) != 1:
                raise ParseError(f"Operator '{op}' expects 1 argument (expr)")
            return UnaryCSOp(op=op, child=_convert_ast_node(node.args[0]))

        if op in BINARY_TIME_OPS:
            if len(node.args) != 3:
                raise ParseError(f"Operator '{op}' expects 3 arguments (left, right, window)")
            left = _convert_ast_node(node.args[0])
            right = _convert_ast_node(node.args[1])
            window = _parse_int_literal(node.args[2], op)
            try:
                return BinaryTimeOp(op=op, left=left, right=right, window=window)
            except ValueError as exc:
                raise ParseError(str(exc)) from exc

        if op in BINARY_OPS:
            if len(node.args) != 2:
                raise ParseError(f"Operator '{op}' expects 2 arguments (left, right)")
            left = _convert_ast_node(node.args[0])
            right = _convert_ast_node(node.args[1])
            return BinaryOp(op=op, left=left, right=right)

    raise ParseError(f"Disallowed syntax element in expression: {type(node).__name__}")


def parse_expr(source: str) -> Expr:
    """Safely parse a functional expression string into a validated AST.

    Raises:
        ParseError: For syntax errors, disallowed constructs, or unknown ops/features.
        DimensionError: For dimensionally invalid operator combinations.
    """
    if not isinstance(source, str) or not source.strip():
        raise ParseError("Expression string must be non-empty")
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except SyntaxError as exc:
        raise ParseError(f"Invalid expression syntax: {exc.msg}") from exc
    return _convert_ast_node(tree.body)
