"""Comprehensive test suite for the clean-room LLM-GP alpha engine demo."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from alpha_engine_demo.ast_expr import (
    Dimension,
    DimensionError,
    ParseError,
    add,
    cs_rank,
    div,
    feature,
    parse_expr,
    sub,
    ts_corr,
    ts_delta,
    ts_mean,
    ts_std,
    validate_expr,
)
from alpha_engine_demo.evaluator import (
    EvalConfig,
    compute_signal,
    evaluate_expression,
    evaluate_series,
    newey_west_tstat,
)
from alpha_engine_demo.pareto import (
    compute_crowding_distance,
    dominates,
    fast_non_dominated_sort,
    nsga2_select,
)
from alpha_engine_demo.proposer import BaseProposer, LLMProposerStub, ToyGPProposer
from alpha_engine_demo.run_demo import format_demo_report, run_evolution_demo
from alpha_engine_demo.synthetic_data import generate_synthetic_panel


# ---------------------------------------------------------------------------
# 1. Strongly-typed AST & Dimensional Validation
# ---------------------------------------------------------------------------


def test_dimensional_validator_accepts_valid_expressions() -> None:
    close = feature("close")
    volume = feature("volume")
    ey = feature("earnings_yield")
    bp = feature("book_to_price")

    norm_ret = div(ts_delta(close, 5), ts_mean(close, 20))
    assert validate_expr(norm_ret) == Dimension.RATIO

    pv_corr = cs_rank(ts_corr(close, volume, 10))
    assert validate_expr(pv_corr) == Dimension.DIMENSIONLESS

    value_sum = add(ey, bp)
    assert validate_expr(value_sum) == Dimension.RATIO

    rank_diff = sub(cs_rank(close), cs_rank(volume))
    assert validate_expr(rank_diff) == Dimension.DIMENSIONLESS

    scaled_price = div(ts_std(close, 10), cs_rank(volume))
    assert validate_expr(scaled_price) == Dimension.PRICE

    vol_ratio = div(ts_mean(volume, 5), ts_mean(volume, 20))
    assert validate_expr(vol_ratio) == Dimension.RATIO


@pytest.mark.parametrize(
    "builder",
    [
        lambda: add(feature("close"), feature("volume")),
        lambda: sub(feature("close"), feature("earnings_yield")),
        lambda: add(feature("volume"), feature("turnover")),
        lambda: div(feature("close"), feature("volume")),
        lambda: div(feature("volume"), feature("close")),
        lambda: div(feature("earnings_yield"), feature("close")),
        lambda: add(cs_rank(feature("close")), feature("close")),
    ],
)
def test_dimensional_validator_rejects_invalid_combinations(builder) -> None:
    with pytest.raises(DimensionError):
        builder()


def test_safe_parser_round_trip_and_guardrails() -> None:
    expr = parse_expr("div(ts_delta(close, 5), ts_mean(close, 20))")
    assert expr.dimension() == Dimension.RATIO
    assert expr.to_str() == "div(ts_delta(close, 5), ts_mean(close, 20))"

    with pytest.raises(DimensionError):
        parse_expr("add(close, volume)")

    for bad_input in (
        "",
        "__import__('os')",
        "close + open",
        "close.mean()",
        "unknown_op(close, 5)",
        "ts_mean(close, 1)",
        "ts_corr(close, volume, 2)",
        "unknown_feature",
    ):
        with pytest.raises(ParseError):
            parse_expr(bad_input)


# ---------------------------------------------------------------------------
# 2. Strict PIT Evaluation & Zero Look-Ahead Invariance
# ---------------------------------------------------------------------------


def test_strict_pit_invariance_to_future_perturbation() -> None:
    panel = generate_synthetic_panel(n_assets=40, n_days=160, seed=11)
    t_cut = 100
    horizon = 5
    cfg = EvalConfig(horizon=horizon, cost_bps=15.0, min_assets=20)

    # Create a copy where all prices and features strictly after `t_cut` are heavily perturbed
    rng = np.random.default_rng(909)
    perturbed = panel.copy()
    for name, df in perturbed.features.items():
        noise = rng.uniform(0.2, 5.0, size=df.iloc[t_cut + 1 :].shape)
        df.iloc[t_cut + 1 :] = df.iloc[t_cut + 1 :] * noise + 3.5

    expressions = [
        parse_expr("div(ts_delta(close, 5), ts_mean(close, 20))"),
        parse_expr("div(sub(ts_mean(close, 10), close), ts_std(close, 20))"),
        parse_expr("cs_rank(ts_corr(close, volume, 10))"),
        parse_expr("add(cs_rank(earnings_yield), cs_rank(book_to_price))"),
        parse_expr("sub(cs_rank(div(ts_mean(volume, 5), ts_mean(volume, 20))), cs_rank(turnover))"),
    ]

    for expr in expressions:
        # 1) Signal up to and including t_cut must be bitwise identical
        sig_orig = compute_signal(expr, panel)
        sig_pert = compute_signal(expr, perturbed)
        pd.testing.assert_frame_equal(
            sig_orig.iloc[: t_cut + 1],
            sig_pert.iloc[: t_cut + 1],
            check_exact=True,
        )

        # 2) Realized Rank IC for dates whose [t, t+horizon] finishes <= t_cut must match
        ser_orig = evaluate_series(expr, panel, config=cfg)
        ser_pert = evaluate_series(expr, perturbed, config=cfg)
        last_realized_ic_date = panel.dates[t_cut - horizon]
        pd.testing.assert_series_equal(
            ser_orig.rank_ic_series.loc[:last_realized_ic_date],
            ser_pert.rank_ic_series.loc[:last_realized_ic_date],
            check_exact=False,
            rtol=1e-12,
            atol=1e-12,
        )

        # 3) Realized daily net returns for trades [t, t+1] finishing <= t_cut must match
        last_realized_ret_date = panel.dates[t_cut - 1]
        pd.testing.assert_series_equal(
            ser_orig.daily_net_return.loc[:last_realized_ret_date],
            ser_pert.daily_net_return.loc[:last_realized_ret_date],
            check_exact=False,
            rtol=1e-12,
            atol=1e-12,
        )

        # 4) Aggregate evaluation on panels sliced at t_cut must be identical
        m_orig = evaluate_expression(expr, panel.slice_until(t_cut), config=cfg)
        m_pert = evaluate_expression(expr, perturbed.slice_until(t_cut), config=cfg)
        assert m_orig == m_pert


def test_rank_ic_matches_scipy_spearmanr() -> None:
    panel = generate_synthetic_panel(n_assets=35, n_days=100, seed=21)
    expr = parse_expr("div(ts_delta(close, 5), ts_mean(close, 15))")
    cfg = EvalConfig(horizon=5, min_assets=15)
    series = evaluate_series(expr, panel, config=cfg)

    for dt in series.rank_ic_series.index[::10]:
        s_row = series.signal.loc[dt]
        r_row = series.forward_returns.loc[dt]
        mask = s_row.notna() & r_row.notna()
        expected, _ = spearmanr(s_row[mask], r_row[mask])
        assert series.rank_ic_series.loc[dt] == pytest.approx(expected, rel=1e-11, abs=1e-11)


def test_newey_west_hac_tstat_matches_direct_formula() -> None:
    rng = np.random.default_rng(123)
    eps = rng.normal(0.0, 1.0, size=120)
    # Construct positively autocorrelated series with non-zero mean
    x = np.zeros_like(eps)
    x[0] = 0.25 + eps[0]
    for i in range(1, len(eps)):
        x[i] = 0.25 + 0.5 * (x[i - 1] - 0.25) + eps[i]

    lags = 4
    mean = x.mean()
    e = x - mean
    n = len(x)
    lrv = float(np.dot(e, e) / n)
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)
        lrv += 2.0 * w * float(np.dot(e[k:], e[:-k]) / n)
    expected_t = mean / math.sqrt(lrv / n)

    assert newey_west_tstat(x, max_lags=lags) == pytest.approx(expected_t, rel=1e-12, abs=1e-12)


def test_transaction_cost_reduces_net_return_linearly() -> None:
    panel = generate_synthetic_panel(n_assets=40, n_days=120, seed=31)
    expr = parse_expr("sub(ts_mean(close, 10), close)")

    m_zero = evaluate_expression(expr, panel, config=EvalConfig(horizon=5, cost_bps=0.0))
    m_cost = evaluate_expression(expr, panel, config=EvalConfig(horizon=5, cost_bps=20.0))

    assert m_zero.gross_excess_return == pytest.approx(m_zero.net_excess_return, abs=1e-12)
    expected_drag = 0.5 * m_cost.turnover * (20.0 / 10_000.0) * 252.0
    assert m_zero.net_excess_return - m_cost.net_excess_return == pytest.approx(
        expected_drag, rel=1e-10, abs=1e-10
    )


# ---------------------------------------------------------------------------
# 3. NSGA-II Non-Dominated Sorting & Crowding Distance
# ---------------------------------------------------------------------------


def test_nsga2_fronts_and_crowding_distance() -> None:
    # Maximize both objectives:
    # Front 0: (5, 1), (4, 3), (2, 5), (1, 6)
    # Front 1: (3, 2), (2, 3)
    # Front 2: (1, 1)
    points = [
        (5.0, 1.0),  # 0 -> F0 boundary
        (4.0, 3.0),  # 1 -> F0 interior
        (2.0, 5.0),  # 2 -> F0 interior
        (1.0, 6.0),  # 3 -> F0 boundary
        (3.0, 2.0),  # 4 -> F1
        (2.0, 3.0),  # 5 -> F1
        (1.0, 1.0),  # 6 -> F2
    ]

    assert dominates(points[1], points[4])
    assert not dominates(points[0], points[1])
    assert not dominates(points[1], points[0])

    fronts = fast_non_dominated_sort(points, maximize=(True, True))
    assert [set(f) for f in fronts] == [{0, 1, 2, 3}, {4, 5}, {6}]

    cd = compute_crowding_distance(fronts[0], points)
    assert math.isinf(cd[0])
    assert math.isinf(cd[3])
    # Point 1: obj0 neighbors (2, 5) span 4 -> 3/4 = 0.75; obj1 neighbors (1, 5) span 5 -> 4/5 = 0.80 => 1.55
    assert cd[1] == pytest.approx(0.75 + 0.80, rel=1e-12)
    # Point 2: obj0 neighbors (1, 4) span 4 -> 3/4 = 0.75; obj1 neighbors (3, 6) span 5 -> 3/5 = 0.60 => 1.35
    assert cd[2] == pytest.approx(0.75 + 0.60, rel=1e-12)

    # Selecting top 3 must pick the two boundary points (0, 3) plus point 1 (larger crowding distance than 2)
    labels = [f"cand_{i}" for i in range(len(points))]
    selected = nsga2_select(labels, points, k=3, maximize=(True, True))
    assert [c.item for c in selected] == ["cand_0", "cand_3", "cand_1"]
    assert all(c.rank == 0 for c in selected)

    # Selecting top 5 must include all 4 of F0 plus 1 from F1
    selected5 = nsga2_select(labels, points, k=5, maximize=(True, True))
    assert {c.item for c in selected5[:4]} == {"cand_0", "cand_1", "cand_2", "cand_3"}
    assert selected5[4].rank == 1


def test_nsga2_mixed_maximize_and_minimize() -> None:
    # Maximize obj0 (IC), minimize obj1 (turnover)
    objectives = [
        (0.05, 0.20),  # 0: dominates 2
        (0.03, 0.05),  # 1: non-dominated (lower turnover)
        (0.04, 0.25),  # 2: dominated by 0
    ]
    fronts = fast_non_dominated_sort(objectives, maximize=(True, False))
    assert [set(f) for f in fronts] == [{0, 1}, {2}]


# ---------------------------------------------------------------------------
# 4. Proposers & Deterministic End-to-End Synthetic Demo
# ---------------------------------------------------------------------------


def test_proposers_protocol_and_guardrails() -> None:
    llm = LLMProposerStub()
    gp = ToyGPProposer(seed=17, max_depth=4)
    assert isinstance(llm, BaseProposer)
    assert isinstance(gp, BaseProposer)

    llm_exprs = llm.propose([], n_candidates=10, generation=0)
    assert len(llm_exprs) >= 4
    rejected = [r for r in llm.last_audit if not r.accepted]
    assert len(rejected) >= 2  # add(close, volume) and __import__('os')
    for expr in llm_exprs:
        assert isinstance(validate_expr(expr), Dimension)

    gp_exprs = gp.propose(llm_exprs, n_candidates=12, generation=1)
    assert len(gp_exprs) == 12
    for expr in gp_exprs:
        assert isinstance(validate_expr(expr), Dimension)
        assert expr.depth() <= gp.max_depth


def test_deterministic_end_to_end_demo_run() -> None:
    res_a = run_evolution_demo(generations=3, seed=42)
    res_b = run_evolution_demo(generations=3, seed=42)

    assert res_a.total_evaluated == res_b.total_evaluated
    assert res_a.total_rejected == res_b.total_rejected
    assert res_a.total_rejected >= 4
    assert len(res_a.elites) == 6
    assert [c.item[1] for c in res_a.elites] == [c.item[1] for c in res_b.elites]
    assert [c.rank for c in res_a.elites] == [c.rank for c in res_b.elites]

    for cand in res_a.elites:
        _, m = cand.item
        assert math.isfinite(m.rank_ic)
        assert math.isfinite(m.rank_icir)
        assert math.isfinite(m.hac_tstat)
        assert math.isfinite(m.monotonicity)
        assert math.isfinite(m.turnover)
        assert math.isfinite(m.net_excess_return)

    report = format_demo_report(res_a)
    assert "Pareto Elite Front" in report
    assert "SYN0001..SYN0060" in report
