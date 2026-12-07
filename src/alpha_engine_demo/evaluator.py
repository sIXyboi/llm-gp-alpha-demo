"""Strict point-in-time (PIT) cross-sectional panel evaluator.

Computes Rank IC, Rank ICIR, Newey-West HAC t-statistic, decile monotonicity,
two-way portfolio turnover, and net excess return under strict `t -> t+horizon`
forward-return alignment with zero look-ahead.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .ast_expr import Expr
from .synthetic_data import SyntheticPanel


@dataclass(frozen=True)
class EvalConfig:
    """Configuration for cross-sectional PIT evaluation."""

    horizon: int = 5
    cost_bps: float = 15.0
    n_quantiles: int = 10
    min_assets: int = 20
    hac_lags: int | None = None

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError("horizon must be >= 1")
        if self.cost_bps < 0.0:
            raise ValueError("cost_bps must be >= 0")
        if self.n_quantiles < 2:
            raise ValueError("n_quantiles must be >= 2")
        if self.min_assets < 2:
            raise ValueError("min_assets must be >= 2")


@dataclass(frozen=True)
class EvalMetrics:
    """Summary evaluation metrics for a single candidate alpha expression."""

    expr_str: str
    dimension: str
    rank_ic: float
    rank_icir: float
    hac_tstat: float
    monotonicity: float
    turnover: float
    gross_excess_return: float
    net_excess_return: float
    coverage: float
    n_periods: int


@dataclass(frozen=True)
class EvalSeries:
    """Date-aligned intermediate series produced during PIT evaluation."""

    signal: pd.DataFrame
    forward_returns: pd.DataFrame
    rank_ic_series: pd.Series
    daily_turnover: pd.Series
    daily_gross_return: pd.Series
    daily_net_return: pd.Series
    decile_returns: pd.Series


def _extract_features(panel: SyntheticPanel | Mapping[str, pd.DataFrame]) -> Mapping[str, pd.DataFrame]:
    return panel.features if isinstance(panel, SyntheticPanel) else panel


def compute_signal(
    expr: Expr,
    panel: SyntheticPanel | Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Evaluate an expression strictly causally on the given panel."""
    features = _extract_features(panel)
    return expr.evaluate(features)


def compute_forward_returns(close: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Compute strict `t -> t+horizon` forward returns aligned to signal date `t`.

    Row `t` equals `close[t + horizon] / close[t] - 1.0`. The final `horizon`
    rows are NaN and excluded from realized IC/decile statistics.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    fwd = close.shift(-horizon) / close - 1.0
    return fwd.replace([np.inf, -np.inf], np.nan)


def newey_west_tstat(values: np.ndarray | pd.Series, max_lags: int = 4) -> float:
    """Compute the Newey-West HAC t-statistic of the sample mean (Bartlett kernel)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n < 3:
        return 0.0

    mean = float(np.mean(arr))
    centered = arr - mean
    gamma0 = float(np.dot(centered, centered) / n)

    lags = min(max(int(max_lags), 0), n - 1)
    lrv = gamma0
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        gamma_l = float(np.dot(centered[lag:], centered[:-lag]) / n)
        lrv += 2.0 * weight * gamma_l

    if lrv <= 1e-18:
        return 0.0
    se = float(np.sqrt(lrv / n))
    return mean / se


def _cross_sectional_rank_ic(
    signal: pd.DataFrame,
    fwd_ret: pd.DataFrame,
    min_assets: int,
) -> pd.Series:
    """Vectorized cross-sectional Spearman rank correlation at each date `t`."""
    valid = signal.notna() & fwd_ret.notna()
    valid_counts = valid.sum(axis=1)

    sig_masked = signal.where(valid)
    ret_masked = fwd_ret.where(valid)

    sig_ranks = sig_masked.rank(axis=1, method="average")
    ret_ranks = ret_masked.rank(axis=1, method="average")

    sig_centered = sig_ranks.sub(sig_ranks.mean(axis=1), axis=0)
    ret_centered = ret_ranks.sub(ret_ranks.mean(axis=1), axis=0)

    cov = (sig_centered * ret_centered).sum(axis=1, min_count=min_assets)
    denom = np.sqrt(
        (sig_centered * sig_centered).sum(axis=1, min_count=min_assets)
        * (ret_centered * ret_centered).sum(axis=1, min_count=min_assets)
    )

    ic = cov / denom.where(denom > 1e-12)
    ic = ic.where(valid_counts >= min_assets)
    return ic.dropna()


def _compute_decile_returns(
    signal: pd.DataFrame,
    fwd_ret: pd.DataFrame,
    n_quantiles: int,
    min_assets: int,
) -> pd.Series:
    """Compute mean forward return per cross-sectional signal quantile."""
    valid = signal.notna() & fwd_ret.notna()
    valid_dates = valid.sum(axis=1) >= max(min_assets, n_quantiles)
    if not valid_dates.any():
        return pd.Series(dtype=float)

    sig_v = signal.loc[valid_dates].where(valid.loc[valid_dates])
    ret_v = fwd_ret.loc[valid_dates].where(valid.loc[valid_dates])

    pct_rank = sig_v.rank(axis=1, pct=True, method="first")
    bucket_vals = np.floor((pct_rank.to_numpy() - 1e-12) * n_quantiles)
    bucket_vals = np.clip(bucket_vals, 0, n_quantiles - 1)
    ret_vals = ret_v.to_numpy()
    mask = np.isfinite(bucket_vals) & np.isfinite(ret_vals)

    means: list[float] = []
    for q in range(n_quantiles):
        q_mask = mask & (bucket_vals == q)
        if np.any(q_mask):
            means.append(float(np.mean(ret_vals[q_mask])))
        else:
            means.append(np.nan)
    return pd.Series(means, index=pd.Index(range(1, n_quantiles + 1), name="quantile"))


def _compute_dollar_neutral_portfolio(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    horizon: int,
    cost_bps: float,
    min_assets: int,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute causal dollar-neutral long-short turnover, gross, and net daily returns.

    Target weights at date `t` are cross-sectionally rank-centered and L1-normalized
    (unit gross exposure, zero net exposure). Held weights average causally over the
    most recent `horizon` target weight vectors (`1/horizon` daily tranche rebalancing).

    Two-way turnover is `sum(|w_t - w_{t-1}|)`. With two-way round-trip transaction
    cost `cost_bps`, daily trading cost equals `0.5 * two_way_turnover * (cost_bps / 1e4)`.
    """
    valid_row = signal.notna().sum(axis=1) >= min_assets
    ranked = signal.where(valid_row, axis=0).rank(axis=1, pct=True)
    centered = ranked.sub(ranked.mean(axis=1), axis=0)
    l1 = centered.abs().sum(axis=1)
    target_w = centered.div(l1.where(l1 > 1e-12), axis=0)

    # Causal tranche smoothing matching the signal horizon
    held_raw = target_w.rolling(horizon, min_periods=1).mean()
    held_l1 = held_raw.abs().sum(axis=1)
    held_w = held_raw.div(held_l1.where(held_l1 > 1e-12), axis=0)

    # Strict next-day return `t -> t+1`
    next_ret = compute_forward_returns(close, horizon=1)
    active = held_w.notna().any(axis=1) & next_ret.notna().any(axis=1)

    w_filled = held_w.loc[active].fillna(0.0)
    r_filled = next_ret.loc[active].fillna(0.0)

    if len(w_filled) < 2:
        empty = pd.Series(dtype=float)
        return empty, empty, empty

    gross = (w_filled * r_filled).sum(axis=1)
    two_way_to = w_filled.diff().abs().sum(axis=1)
    # Drop the initial formation day from steady-state turnover/return series
    gross = gross.iloc[1:]
    two_way_to = two_way_to.iloc[1:]
    cost = 0.5 * two_way_to * (cost_bps / 10_000.0)
    net = gross - cost
    return two_way_to, gross, net


def evaluate_series(
    expr: Expr,
    panel: SyntheticPanel | Mapping[str, pd.DataFrame],
    config: EvalConfig | None = None,
) -> EvalSeries:
    """Run strict PIT evaluation and return full date-aligned series."""
    cfg = config or EvalConfig()
    features = _extract_features(panel)
    close = features["close"]

    signal = compute_signal(expr, features)
    fwd_ret = compute_forward_returns(close, horizon=cfg.horizon)
    ic_series = _cross_sectional_rank_ic(signal, fwd_ret, min_assets=cfg.min_assets)
    decile_rets = _compute_decile_returns(
        signal, fwd_ret, n_quantiles=cfg.n_quantiles, min_assets=cfg.min_assets
    )
    daily_to, daily_gross, daily_net = _compute_dollar_neutral_portfolio(
        signal=signal,
        close=close,
        horizon=cfg.horizon,
        cost_bps=cfg.cost_bps,
        min_assets=cfg.min_assets,
    )
    return EvalSeries(
        signal=signal,
        forward_returns=fwd_ret,
        rank_ic_series=ic_series,
        daily_turnover=daily_to,
        daily_gross_return=daily_gross,
        daily_net_return=daily_net,
        decile_returns=decile_rets,
    )


def evaluate_expression(
    expr: Expr,
    panel: SyntheticPanel | Mapping[str, pd.DataFrame],
    config: EvalConfig | None = None,
) -> EvalMetrics:
    """Evaluate a validated expression and return aggregate PIT performance metrics."""
    cfg = config or EvalConfig()
    series = evaluate_series(expr, panel, config=cfg)

    ic = series.rank_ic_series
    n_periods = int(len(ic))
    if n_periods < 3:
        return EvalMetrics(
            expr_str=expr.to_str(),
            dimension=expr.dimension().value,
            rank_ic=0.0,
            rank_icir=0.0,
            hac_tstat=0.0,
            monotonicity=0.0,
            turnover=1.0,
            gross_excess_return=0.0,
            net_excess_return=0.0,
            coverage=0.0,
            n_periods=n_periods,
        )

    rank_ic = float(ic.mean())
    ic_std = float(ic.std(ddof=1))
    rank_icir = rank_ic / ic_std if ic_std > 1e-12 else 0.0

    hac_lags = cfg.hac_lags if cfg.hac_lags is not None else max(cfg.horizon - 1, 1)
    hac_t = newey_west_tstat(ic.to_numpy(), max_lags=hac_lags)

    valid_deciles = series.decile_returns.dropna()
    if len(valid_deciles) >= 3 and float(valid_deciles.std(ddof=0)) > 1e-12:
        mono_corr, _ = spearmanr(valid_deciles.index.to_numpy(), valid_deciles.to_numpy())
        monotonicity = float(mono_corr) if np.isfinite(mono_corr) else 0.0
    else:
        monotonicity = 0.0

    mean_turnover = float(series.daily_turnover.mean()) if len(series.daily_turnover) else 1.0
    gross_ann = float(series.daily_gross_return.mean() * 252.0) if len(series.daily_gross_return) else 0.0
    net_ann = float(series.daily_net_return.mean() * 252.0) if len(series.daily_net_return) else 0.0

    total_cells = max(series.signal.size, 1)
    coverage = float(series.signal.notna().to_numpy().sum() / total_cells)

    return EvalMetrics(
        expr_str=expr.to_str(),
        dimension=expr.dimension().value,
        rank_ic=rank_ic,
        rank_icir=rank_icir,
        hac_tstat=hac_t,
        monotonicity=monotonicity,
        turnover=mean_turnover,
        gross_excess_return=gross_ann,
        net_excess_return=net_ann,
        coverage=coverage,
        n_periods=n_periods,
    )
