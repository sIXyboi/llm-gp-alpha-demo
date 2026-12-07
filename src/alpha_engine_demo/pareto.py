"""Textbook NSGA-II non-dominated sorting and crowding distance selection.

Reference:
    Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. (2002).
    A fast and elitist multiobjective genetic algorithm: NSGA-II.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class ParetoCandidate(Generic[T]):
    """Selected candidate annotated with its Pareto front rank and crowding distance."""

    item: T
    objectives: tuple[float, ...]
    rank: int
    crowding_distance: float


def _normalize_maximize(n_obj: int, maximize: Sequence[bool] | None) -> tuple[bool, ...]:
    if maximize is None:
        return (True,) * n_obj
    if len(maximize) != n_obj:
        raise ValueError(f"maximize length ({len(maximize)}) must match objective count ({n_obj})")
    return tuple(bool(flag) for flag in maximize)


def dominates(
    a: Sequence[float],
    b: Sequence[float],
    maximize: Sequence[bool] | None = None,
) -> bool:
    """Return True iff objective vector `a` Pareto-dominates `b`."""
    if len(a) != len(b):
        raise ValueError("Objective vectors must have the same length")
    flags = _normalize_maximize(len(a), maximize)

    strictly_better = False
    for va, vb, is_max in zip(a, b, flags):
        if is_max:
            if va < vb:
                return False
            if va > vb:
                strictly_better = True
        else:
            if va > vb:
                return False
            if va < vb:
                strictly_better = True
    return strictly_better


def fast_non_dominated_sort(
    objectives: Sequence[Sequence[float]],
    maximize: Sequence[bool] | None = None,
) -> list[list[int]]:
    """Partition candidate indices into Pareto fronts `[F_0, F_1, ...]`.

    Front `0` contains all globally non-dominated candidates; front `k` contains
    candidates dominated only by members of fronts `< k`.
    """
    n = len(objectives)
    if n == 0:
        return []

    n_obj = len(objectives[0])
    flags = _normalize_maximize(n_obj, maximize)
    for vec in objectives:
        if len(vec) != n_obj:
            raise ValueError("All objective vectors must share the same dimensionality")

    dominated_sets: list[list[int]] = [[] for _ in range(n)]
    domination_counts: list[int] = [0] * n
    fronts: list[list[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(objectives[p], objectives[q], flags):
                dominated_sets[p].append(q)
            elif dominates(objectives[q], objectives[p], flags):
                domination_counts[p] += 1
        if domination_counts[p] == 0:
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: list[int] = []
        for p in fronts[i]:
            for q in dominated_sets[p]:
                domination_counts[q] -= 1
                if domination_counts[q] == 0:
                    next_front.append(q)
        if next_front:
            fronts.append(next_front)
        i += 1

    return fronts


def compute_crowding_distance(
    front: Sequence[int],
    objectives: Sequence[Sequence[float]],
) -> dict[int, float]:
    """Compute NSGA-II crowding distance for all indices within a single front."""
    size = len(front)
    if size == 0:
        return {}
    if size <= 2:
        return {idx: math.inf for idx in front}

    distances: dict[int, float] = {idx: 0.0 for idx in front}
    n_obj = len(objectives[front[0]])

    for m in range(n_obj):
        ordered = sorted(front, key=lambda idx: (objectives[idx][m], idx))
        min_val = objectives[ordered[0]][m]
        max_val = objectives[ordered[-1]][m]
        distances[ordered[0]] = math.inf
        distances[ordered[-1]] = math.inf

        span = max_val - min_val
        if span <= 1e-12:
            continue

        for pos in range(1, size - 1):
            idx = ordered[pos]
            if math.isinf(distances[idx]):
                continue
            prev_val = objectives[ordered[pos - 1]][m]
            next_val = objectives[ordered[pos + 1]][m]
            distances[idx] += (next_val - prev_val) / span

    return distances


def nsga2_select(
    items: Sequence[T],
    objectives: Sequence[Sequence[float]],
    k: int,
    maximize: Sequence[bool] | None = None,
) -> list[ParetoCandidate[T]]:
    """Select top `k` items using NSGA-II front rank and crowding distance."""
    if len(items) != len(objectives):
        raise ValueError("items and objectives must have equal length")
    if k <= 0 or not items:
        return []

    target_k = min(k, len(items))
    fronts = fast_non_dominated_sort(objectives, maximize=maximize)
    selected: list[ParetoCandidate[T]] = []

    for rank, front in enumerate(fronts):
        distances = compute_crowding_distance(front, objectives)
        ordered = sorted(front, key=lambda idx: (-distances[idx], idx))
        remaining = target_k - len(selected)
        chosen = ordered if len(ordered) <= remaining else ordered[:remaining]
        for idx in chosen:
            selected.append(
                ParetoCandidate(
                    item=items[idx],
                    objectives=tuple(float(v) for v in objectives[idx]),
                    rank=rank,
                    crowding_distance=distances[idx],
                )
            )
        if len(selected) >= target_k:
            break

    return selected
