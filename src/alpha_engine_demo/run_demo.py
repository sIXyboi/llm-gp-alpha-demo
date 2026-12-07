"""End-to-end 3-generation demo CLI on deterministic synthetic panel data.

Run with:
    PYTHONPATH=src python -m alpha_engine_demo.run_demo
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

from .ast_expr import Expr
from .evaluator import EvalConfig, EvalMetrics, evaluate_expression
from .pareto import ParetoCandidate, nsga2_select
from .proposer import LLMProposerStub, ToyGPProposer
from .synthetic_data import generate_synthetic_panel


@dataclass(frozen=True)
class DemoResult:
    """Structured output of a complete multi-generation demo run."""

    elites: list[ParetoCandidate[tuple[Expr, EvalMetrics]]]
    total_evaluated: int
    total_rejected: int
    horizon: int
    cost_bps: float
    elapsed_seconds: float
    generation_logs: list[str]


def _objective_vector(metrics: EvalMetrics) -> tuple[float, float, float, float]:
    """4-objective vector: maximize (Rank IC, HAC t-stat, Net Return, -Turnover)."""
    return (
        metrics.rank_ic,
        metrics.hac_tstat,
        metrics.net_excess_return,
        -metrics.turnover,
    )


def run_evolution_demo(
    generations: int = 3,
    gp_per_gen: int = 10,
    llm_per_gen: int = 6,
    elite_size: int = 6,
    seed: int = 42,
    cost_bps: float = 15.0,
    horizon: int = 5,
) -> DemoResult:
    """Execute a deterministic multi-generation alpha search on synthetic data."""
    t0 = time.perf_counter()
    panel = generate_synthetic_panel(n_assets=60, n_days=260, seed=seed)
    eval_cfg = EvalConfig(horizon=horizon, cost_bps=cost_bps)

    llm_stub = LLMProposerStub()
    gp_proposer = ToyGPProposer(seed=seed + 100, max_depth=4)

    evaluated_cache: dict[str, tuple[Expr, EvalMetrics]] = {}
    elites: list[ParetoCandidate[tuple[Expr, EvalMetrics]]] = []
    generation_logs: list[str] = []
    total_rejected = 0

    for gen in range(generations):
        elite_exprs = [cand.item[0] for cand in elites]
        llm_candidates = llm_stub.propose(elite_exprs, n_candidates=llm_per_gen, generation=gen)
        gp_candidates = gp_proposer.propose(elite_exprs, n_candidates=gp_per_gen, generation=gen)

        rejected_this_gen = [rec for rec in llm_stub.last_audit if not rec.accepted]
        total_rejected += len(rejected_this_gen)

        new_count = 0
        for expr in [*llm_candidates, *gp_candidates]:
            key = expr.to_str()
            if key in evaluated_cache:
                continue
            metrics = evaluate_expression(expr, panel, config=eval_cfg)
            evaluated_cache[key] = (expr, metrics)
            new_count += 1

        pool_items = list(evaluated_cache.values())
        pool_objectives = [_objective_vector(metrics) for _, metrics in pool_items]
        elites = nsga2_select(
            items=pool_items,
            objectives=pool_objectives,
            k=elite_size,
            maximize=(True, True, True, True),
        )

        front0_count = sum(1 for cand in elites if cand.rank == 0)
        best_ic = max(cand.item[1].rank_ic for cand in elites) if elites else 0.0
        best_net = max(cand.item[1].net_excess_return for cand in elites) if elites else 0.0
        generation_logs.append(
            f"Gen {gen + 1}/{generations} | new={new_count:2d} | pool={len(pool_items):2d} | "
            f"guardrail_rejected={len(rejected_this_gen)} | front0={front0_count} | "
            f"best_IC={best_ic:+.4f} | best_NetRet={best_net:+.2%}"
        )

    elapsed = time.perf_counter() - t0
    return DemoResult(
        elites=elites,
        total_evaluated=len(evaluated_cache),
        total_rejected=total_rejected,
        horizon=horizon,
        cost_bps=cost_bps,
        elapsed_seconds=elapsed,
        generation_logs=generation_logs,
    )


def format_demo_report(result: DemoResult) -> str:
    """Format a clean ASCII summary table of the Pareto elite candidates."""
    lines: list[str] = [
        "=== Strongly-Typed LLM-GP Alpha Engine (Clean-Room Synthetic Demo) ===",
        (
            f"Panel: 60 synthetic tickers (SYN0001..SYN0060) x 260 business days | "
            f"horizon={result.horizon}d | cost={result.cost_bps:.0f}bps"
        ),
        "",
        "Generation Progress:",
    ]
    lines.extend(f"  {entry}" for entry in result.generation_logs)
    lines.extend(
        [
            "",
            f"Evaluated {result.total_evaluated} unique valid ASTs "
            f"(guardrail rejected {result.total_rejected} invalid/unsafe proposals).",
            "",
            "Pareto Elite Front (NSGA-II: max Rank IC, max HAC t-stat, max Net Ret, min Turnover):",
            f"{'Front':<6} {'Dim':<13} {'RankIC':>8} {'ICIR':>7} {'HAC_t':>7} "
            f"{'Mono':>7} {'Turn':>7} {'NetRet':>8}  Expression",
            "-" * 116,
        ]
    )

    sorted_elites = sorted(
        result.elites,
        key=lambda c: (c.rank, -c.item[1].rank_ic, c.item[1].turnover),
    )
    for cand in sorted_elites:
        _, m = cand.item
        lines.append(
            f"F{cand.rank:<5} {m.dimension:<13} {m.rank_ic:>+8.4f} {m.rank_icir:>+7.3f} "
            f"{m.hac_tstat:>+7.2f} {m.monotonicity:>+7.3f} {m.turnover:>7.3f} "
            f"{m.net_excess_return:>+8.2%}  {m.expr_str}"
        )

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the 3-generation clean-room LLM-GP alpha engine demo on synthetic data."
    )
    parser.add_argument("--generations", type=int, default=3, help="Number of search generations.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--cost-bps", type=float, default=15.0, help="Two-way transaction cost (bps).")
    parser.add_argument("--horizon", type=int, default=5, help="Forward return horizon in trading days.")
    args = parser.parse_args(argv)

    result = run_evolution_demo(
        generations=args.generations,
        seed=args.seed,
        cost_bps=args.cost_bps,
        horizon=args.horizon,
    )
    print(format_demo_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
