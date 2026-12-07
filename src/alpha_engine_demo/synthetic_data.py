"""Deterministic synthetic multi-asset panel generator with PIT fundamentals.

Produces purely synthetic price, volume, turnover, and quarterly point-in-time
(PIT) fundamental ratio DataFrames for self-contained engineering demos and tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticPanel:
    """Container for an aligned synthetic cross-sectional panel (date x ticker)."""

    dates: pd.DatetimeIndex
    tickers: tuple[str, ...]
    features: dict[str, pd.DataFrame]

    def __getitem__(self, key: str) -> pd.DataFrame:
        return self.features[key]

    def copy(self) -> SyntheticPanel:
        """Return a deep copy of all feature DataFrames."""
        return SyntheticPanel(
            dates=self.dates.copy(),
            tickers=self.tickers,
            features={name: df.copy() for name, df in self.features.items()},
        )

    def slice_until(self, end_date: pd.Timestamp | int) -> SyntheticPanel:
        """Return a panel truncated inclusively at `end_date` (timestamp or iloc index)."""
        if isinstance(end_date, int):
            sliced_dates = self.dates[: end_date + 1]
            sliced_features = {
                name: df.iloc[: end_date + 1].copy() for name, df in self.features.items()
            }
        else:
            ts = pd.Timestamp(end_date)
            sliced_dates = self.dates[self.dates <= ts]
            sliced_features = {
                name: df.loc[:ts].copy() for name, df in self.features.items()
            }
        return SyntheticPanel(dates=sliced_dates, tickers=self.tickers, features=sliced_features)


def generate_synthetic_panel(
    n_assets: int = 60,
    n_days: int = 260,
    seed: int = 42,
    quarter_length: int = 65,
    announcement_lag: int = 15,
) -> SyntheticPanel:
    """Generate a deterministic synthetic panel (`SYN0001`..`SYN0060`, 260 days).

    All price, volume, turnover, and fundamental series are synthetic NumPy
    simulations. Quarterly earnings and book-value snapshots only become visible
    strictly on or after `quarter_end + announcement_lag` (point-in-time).
    """
    if n_assets < 10:
        raise ValueError("n_assets must be at least 10")
    if n_days < 60:
        raise ValueError("n_days must be at least 60")

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    tickers = tuple(f"SYN{i:04d}" for i in range(1, n_assets + 1))

    # Synthetic sector structure and asset-level baseline parameters
    n_sectors = 4
    sector_ids = np.arange(n_assets) % n_sectors
    betas = rng.uniform(0.75, 1.25, size=n_assets)
    idio_vol = rng.uniform(0.011, 0.022, size=n_assets)

    # Persistent synthetic fundamental quality/value characteristics
    base_value_score = rng.normal(0.0, 1.0, size=n_assets)
    base_eps_ratio = np.clip(0.055 + 0.022 * base_value_score + rng.normal(0.0, 0.008, n_assets), 0.012, 0.14)
    base_bps_ratio = np.clip(0.65 + 0.22 * base_value_score + rng.normal(0.0, 0.08, n_assets), 0.18, 1.60)

    # Generate initial price levels and shares outstanding
    init_close = rng.uniform(18.0, 95.0, size=n_assets)
    shares_out = rng.uniform(4.0e7, 2.5e8, size=n_assets)

    # Simulate quarterly fundamentals with strict announcement lag.
    # Start with a pre-period report already published prior to day 0.
    quarter_ends = list(range(0, n_days, quarter_length))
    published_eps = np.zeros((n_days, n_assets), dtype=float)
    published_bps = np.zeros((n_days, n_assets), dtype=float)

    current_eps = init_close * base_eps_ratio
    current_bps = init_close * base_bps_ratio
    pending_reports: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    # Market & sector return shocks
    mkt_ret = rng.normal(0.0003, 0.0095, size=n_days)
    sector_ret = rng.normal(0.0, 0.0055, size=(n_days, n_sectors))

    # Simulate causal return, open/close, volume, and PIT fundamentals step by step
    close_arr = np.zeros((n_days, n_assets), dtype=float)
    open_arr = np.zeros((n_days, n_assets), dtype=float)
    volume_arr = np.zeros((n_days, n_assets), dtype=float)

    close_arr[0] = init_close
    open_arr[0] = init_close * np.exp(rng.normal(0.0, 0.003, size=n_assets))
    base_daily_turnover = rng.uniform(0.008, 0.032, size=n_assets)
    volume_arr[0] = shares_out * base_daily_turnover

    published_eps[0] = current_eps
    published_bps[0] = current_bps

    # Latent short-term liquidity shock state (mean-reverts causally over ~5 days)
    liquidity_shock = rng.normal(0.0, 0.012, size=n_assets)
    # Latent medium-term drift state correlated with volume flow
    flow_state = rng.normal(0.0, 0.003, size=n_assets)

    for t in range(1, n_days):
        # Release any quarterly fundamental report whose announcement day is t
        if t in pending_reports:
            current_eps, current_bps = pending_reports[t]
        published_eps[t] = current_eps
        published_bps[t] = current_bps

        # Strictly causal synthetic expected return components from state at t-1
        prev_ey = current_eps / close_arr[t - 1]
        prev_ey_z = (prev_ey - prev_ey.mean()) / (prev_ey.std() + 1e-12)

        prev_bp = current_bps / close_arr[t - 1]
        prev_bp_z = (prev_bp - prev_bp.mean()) / (prev_bp.std() + 1e-12)

        # Value drift (low turnover) + liquidity reversal (higher turnover) + flow drift
        alpha_drift = (
            0.00042 * prev_ey_z
            + 0.00028 * prev_bp_z
            - 0.24 * liquidity_shock
            + 0.16 * flow_state
        )

        # Fresh shocks at day t
        fresh_liq = rng.normal(0.0, 0.012, size=n_assets)
        fresh_idio = rng.normal(0.0, idio_vol, size=n_assets)
        day_ret = (
            betas * mkt_ret[t]
            + sector_ret[t, sector_ids]
            + alpha_drift
            + fresh_liq
            + fresh_idio
        )
        day_ret = np.clip(day_ret, -0.095, 0.095)

        overnight_gap = rng.normal(0.0, 0.0035, size=n_assets)
        open_arr[t] = np.maximum(close_arr[t - 1] * (1.0 + overnight_gap), 1.0)
        close_arr[t] = np.maximum(close_arr[t - 1] * (1.0 + day_ret), 1.0)

        # Volume responds causally to absolute return activity and flow shock
        vol_mult = np.exp(
            0.35 * np.abs(day_ret) / (idio_vol + 1e-6)
            + 20.0 * flow_state
            + rng.normal(0.0, 0.28, size=n_assets)
        )
        volume_arr[t] = np.maximum(shares_out * base_daily_turnover * vol_mult, 1.0e4)

        # Update causal latent states for t+1
        liquidity_shock = 0.65 * liquidity_shock + fresh_liq
        flow_state = 0.78 * flow_state + rng.normal(0.0, 0.0014, size=n_assets)

        # Snapshot quarterly report at quarter end, scheduled strictly at t + announcement_lag
        if t in quarter_ends:
            eps_growth = np.exp(rng.normal(0.008, 0.06, size=n_assets))
            bps_growth = np.exp(rng.normal(0.010, 0.03, size=n_assets))
            next_eps = np.maximum(current_eps * eps_growth, 0.05)
            next_bps = np.maximum(current_bps * bps_growth, 0.50)
            release_day = t + announcement_lag
            if release_day < n_days:
                pending_reports[release_day] = (next_eps, next_bps)

    turnover_arr = volume_arr / shares_out
    earnings_yield_arr = published_eps / close_arr
    book_to_price_arr = published_bps / close_arr

    def _to_df(arr: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(arr, index=dates, columns=tickers, dtype=float)

    features = {
        "open": _to_df(open_arr),
        "close": _to_df(close_arr),
        "volume": _to_df(volume_arr),
        "turnover": _to_df(turnover_arr),
        "earnings_yield": _to_df(earnings_yield_arr),
        "book_to_price": _to_df(book_to_price_arr),
    }
    return SyntheticPanel(dates=dates, tickers=tickers, features=features)
