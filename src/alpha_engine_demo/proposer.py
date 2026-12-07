"""Proposer protocol, type-safe Toy GP proposer, and offline LLM stub.

Demonstrates the decoupled interface between candidate generation and downstream
dimensional validation / PIT evaluation without any proprietary prompts or APIs.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .ast_expr import (
    BINARY_OPS,
    BINARY_TIME_OPS,
    BinaryOp,
    BinaryTimeOp,
    Dimension,
    DimensionError,
    Expr,
    FEATURE_DIMENSIONS,
    Feature,
    ParseError,
    UNARY_CS_OPS,
    UNARY_TIME_OPS,
    UnaryCSOp,
    UnaryTimeOp,
    parse_expr,
)

DEFAULT_WINDOWS: tuple[int, ...] = (3, 5, 10, 20)
FEATURES_BY_DIM: dict[Dimension, tuple[str, ...]] = {
    dim: tuple(name for name, fdim in FEATURE_DIMENSIONS.items() if fdim == dim)
    for dim in Dimension
}


@runtime_checkable
class BaseProposer(Protocol):
    """Protocol implemented by any expression proposer (GP, LLM adapter, hybrid)."""

    name: str

    def propose(
        self,
        elites: Sequence[Expr],
        n_candidates: int,
        generation: int,
    ) -> list[Expr]:
        """Generate up to `n_candidates` dimensionally valid AST expressions."""


@dataclass(frozen=True)
class ProposalRecord:
    """Audit record capturing guardrail validation of a structured stub proposal."""

    raw_expr: str
    rationale: str
    accepted: bool
    reason: str
    expr: Expr | None = None


class LLMProposerStub:
    """Offline stub illustrating structured proposal parsing and AST guardrails.

    Contains only textbook synthetic expressions plus intentional invalid cases
    (dimensional mismatches and disallowed syntax) to demonstrate strict rejection
    before evaluation. No external API calls or proprietary prompts are used.
    """

    name: str = "LLMProposerStub"

    _SCRIPTED_PAYLOADS: tuple[tuple[tuple[str, str], ...], ...] = (
        (
            ("earnings_yield", "Baseline PIT synthetic earnings yield"),
            ("book_to_price", "Baseline PIT synthetic book-to-price ratio"),
            ("add(earnings_yield, book_to_price)", "Equal-weight synthetic value composite"),
            ("div(ts_delta(close, 5), ts_mean(close, 20))", "Short-horizon normalized price change"),
            ("sub(ts_mean(close, 10), close)", "Synthetic short-term price mean reversion"),
            ("cs_rank(ts_corr(close, volume, 10))", "Ranked price-volume rolling correlation"),
            ("add(close, volume)", "Intentional invalid sample: PRICE + VOLUME"),
            ("__import__('os')", "Intentional unsafe sample: disallowed call"),
        ),
        (
            ("div(sub(ts_mean(close, 10), close), ts_std(close, 20))", "Volatility-scaled mean reversion"),
            ("add(cs_rank(earnings_yield), cs_rank(book_to_price))", "Rank-combined synthetic value"),
            ("sub(cs_rank(earnings_yield), cs_rank(div(ts_delta(close, 5), ts_mean(close, 20))))", "Value minus short-term momentum in rank space"),
            ("div(ts_mean(volume, 5), ts_mean(volume, 20))", "Short-to-medium volume activity ratio"),
            ("ts_mean(add(cs_rank(earnings_yield), cs_rank(book_to_price)), 10)", "Smoothed low-turnover rank value"),
            ("div(close, volume)", "Intentional invalid sample: PRICE / VOLUME"),
        ),
        (
            ("add(cs_rank(earnings_yield), cs_rank(div(sub(ts_mean(close, 10), close), ts_mean(close, 20))))", "Rank blend of PIT value and mean reversion"),
            ("ts_mean(add(cs_rank(earnings_yield), cs_rank(div(sub(ts_mean(close, 10), close), ts_std(close, 20)))), 5)", "Smoothed value + volatility-scaled reversion"),
            ("sub(cs_rank(add(earnings_yield, book_to_price)), cs_rank(turnover))", "Value minus turnover in rank space"),
            ("ts_mean(cs_rank(earnings_yield), 20)", "Ultra-low-turnover smoothed value rank"),
            ("sub(volume, turnover)", "Intentional invalid sample: VOLUME - RATIO"),
        ),
    )

    def __init__(self) -> None:
        self.last_audit: list[ProposalRecord] = []

    def propose(
        self,
        elites: Sequence[Expr],
        n_candidates: int,
        generation: int,
    ) -> list[Expr]:
        """Parse scripted structured payloads through safe AST and dimensional checks."""
        del elites  # Offline stub uses deterministic scripted demo payloads.
        batch_idx = generation % len(self._SCRIPTED_PAYLOADS)
        payload = self._SCRIPTED_PAYLOADS[batch_idx]

        accepted: list[Expr] = []
        audit: list[ProposalRecord] = []
        seen: set[str] = set()

        for raw_expr, rationale in payload:
            try:
                expr = parse_expr(raw_expr)
            except (ParseError, DimensionError) as exc:
                audit.append(
                    ProposalRecord(
                        raw_expr=raw_expr,
                        rationale=rationale,
                        accepted=False,
                        reason=f"{type(exc).__name__}: {exc}",
                        expr=None,
                    )
                )
                continue

            canonical = expr.to_str()
            if canonical in seen:
                continue
            seen.add(canonical)
            audit.append(
                ProposalRecord(
                    raw_expr=raw_expr,
                    rationale=rationale,
                    accepted=True,
                    reason=f"OK ({expr.dimension().value})",
                    expr=expr,
                )
            )
            if len(accepted) < n_candidates:
                accepted.append(expr)

        self.last_audit = audit
        return accepted


def _has_degenerate_binary(expr: Expr) -> bool:
    """Reject trivial identical-operand binary nodes such as add(x, x) or sub(x, x)."""
    if isinstance(expr, (BinaryOp, BinaryTimeOp)) and expr.left.to_str() == expr.right.to_str():
        return True
    return any(_has_degenerate_binary(child) for child in expr.children())


class ToyGPProposer:
    """Minimal strongly-typed genetic programming proposer over the toy AST.

    Supports type-safe random tree generation, dimension-preserving subtree
    mutation, window mutation, and dimension-compatible subtree crossover.
    """

    name: str = "ToyGPProposer"

    def __init__(
        self,
        seed: int = 7,
        max_depth: int = 4,
        windows: Sequence[int] = DEFAULT_WINDOWS,
    ) -> None:
        self._rng = random.Random(seed)
        self.max_depth = max(2, int(max_depth))
        self.windows = tuple(int(w) for w in windows)

    def _random_feature(self, target_dim: Dimension | None = None) -> Feature:
        if target_dim is not None and FEATURES_BY_DIM.get(target_dim):
            name = self._rng.choice(FEATURES_BY_DIM[target_dim])
            return Feature(name)
        name = self._rng.choice(tuple(FEATURE_DIMENSIONS.keys()))
        return Feature(name)

    def random_expr(self, target_dim: Dimension | None = None, max_depth: int = 3) -> Expr:
        """Build a guaranteed dimension-valid random AST of `target_dim`."""
        dim = target_dim or self._rng.choice(tuple(Dimension))

        # Base case: leaf feature (or cs_rank(feature) for DIMENSIONLESS)
        if max_depth <= 1:
            if FEATURES_BY_DIM.get(dim):
                return self._random_feature(dim)
            return UnaryCSOp("cs_rank", self._random_feature())

        # Randomly terminate early when a direct leaf feature exists
        if FEATURES_BY_DIM.get(dim) and self._rng.random() < 0.30:
            return self._random_feature(dim)

        next_depth = max_depth - 1

        if dim == Dimension.DIMENSIONLESS:
            choice = self._rng.choice(("cs_rank", "ts_corr", "ts_unary", "binary_same"))
            if choice == "cs_rank":
                return UnaryCSOp("cs_rank", self.random_expr(None, next_depth))
            if choice == "ts_corr":
                left = self.random_expr(None, next_depth)
                right = self.random_expr(None, next_depth)
                window = self._rng.choice([w for w in self.windows if w >= 3] or [5])
                return BinaryTimeOp("ts_corr", left, right, window)
            if choice == "ts_unary":
                op = self._rng.choice(tuple(sorted(UNARY_TIME_OPS)))
                window = self._rng.choice(self.windows)
                return UnaryTimeOp(op, self.random_expr(Dimension.DIMENSIONLESS, next_depth), window)
            op = self._rng.choice(("add", "sub"))
            return BinaryOp(
                op,
                self.random_expr(Dimension.DIMENSIONLESS, next_depth),
                self.random_expr(Dimension.DIMENSIONLESS, next_depth),
            )

        if dim == Dimension.RATIO:
            choice = self._rng.choice(("div_same", "ts_unary", "binary_same", "leaf"))
            if choice == "div_same":
                base_dim = self._rng.choice((Dimension.PRICE, Dimension.VOLUME))
                return BinaryOp(
                    "div",
                    self.random_expr(base_dim, next_depth),
                    self.random_expr(base_dim, next_depth),
                )
            if choice == "ts_unary":
                op = self._rng.choice(tuple(sorted(UNARY_TIME_OPS)))
                window = self._rng.choice(self.windows)
                return UnaryTimeOp(op, self.random_expr(Dimension.RATIO, next_depth), window)
            if choice == "binary_same":
                op = self._rng.choice(("add", "sub"))
                return BinaryOp(
                    op,
                    self.random_expr(Dimension.RATIO, next_depth),
                    self.random_expr(Dimension.RATIO, next_depth),
                )
            return self._random_feature(Dimension.RATIO)

        # PRICE or VOLUME
        choice = self._rng.choice(("ts_unary", "binary_same", "leaf"))
        if choice == "ts_unary":
            op = self._rng.choice(tuple(sorted(UNARY_TIME_OPS)))
            window = self._rng.choice(self.windows)
            return UnaryTimeOp(op, self.random_expr(dim, next_depth), window)
        if choice == "binary_same":
            op = self._rng.choice(("add", "sub"))
            return BinaryOp(op, self.random_expr(dim, next_depth), self.random_expr(dim, next_depth))
        return self._random_feature(dim)

    def mutate(self, parent: Expr) -> Expr:
        """Apply dimension-preserving subtree or window mutation to `parent`."""
        nodes = parent.iter_subtrees()
        path, target = self._rng.choice(nodes)

        # Occasionally mutate only the lookback window on time-series nodes
        if isinstance(target, (UnaryTimeOp, BinaryTimeOp)) and self._rng.random() < 0.45:
            min_w = 3 if isinstance(target, BinaryTimeOp) else 2
            alt_windows = [w for w in self.windows if w >= min_w and w != target.window]
            if alt_windows:
                new_w = self._rng.choice(alt_windows)
                if isinstance(target, UnaryTimeOp):
                    mutated_node: Expr = UnaryTimeOp(target.op, target.child, new_w)
                else:
                    mutated_node = BinaryTimeOp(target.op, target.left, target.right, new_w)
                return parent.replace_at(path, mutated_node)

        remaining_depth = max(1, self.max_depth - len(path))
        replacement = self.random_expr(target_dim=target.dimension(), max_depth=remaining_depth)
        return parent.replace_at(path, replacement)

    def crossover(self, parent_a: Expr, parent_b: Expr) -> Expr:
        """Swap a subtree in `parent_a` with a dimension-compatible subtree from `parent_b`."""
        nodes_a = parent_a.iter_subtrees()
        nodes_b = parent_b.iter_subtrees()
        self._rng.shuffle(nodes_a)

        for path_a, sub_a in nodes_a:
            target_dim = sub_a.dimension()
            max_sub_depth = self.max_depth - len(path_a)
            compatible = [
                sub_b
                for _, sub_b in nodes_b
                if sub_b.dimension() == target_dim
                and sub_b.depth() <= max_sub_depth
                and sub_b.to_str() != sub_a.to_str()
            ]
            if compatible:
                donor = self._rng.choice(compatible)
                return parent_a.replace_at(path_a, donor)

        return self.mutate(parent_a)

    def propose(
        self,
        elites: Sequence[Expr],
        n_candidates: int,
        generation: int,
    ) -> list[Expr]:
        """Generate `n_candidates` unique, dimensionally valid expressions."""
        del generation
        proposals: list[Expr] = []
        seen: set[str] = {e.to_str() for e in elites}
        attempts = 0
        max_attempts = max(n_candidates * 12, 40)

        while len(proposals) < n_candidates and attempts < max_attempts:
            attempts += 1
            if not elites or self._rng.random() < 0.25:
                cand = self.random_expr(max_depth=min(3, self.max_depth))
            elif len(elites) >= 2 and self._rng.random() < 0.45:
                parent_a, parent_b = self._rng.sample(list(elites), 2)
                cand = self.crossover(parent_a, parent_b)
            else:
                parent = self._rng.choice(list(elites))
                cand = self.mutate(parent)

            if cand.depth() > self.max_depth or _has_degenerate_binary(cand):
                continue
            canonical = cand.to_str()
            if canonical in seen:
                continue
            seen.add(canonical)
            proposals.append(cand)

        return proposals
