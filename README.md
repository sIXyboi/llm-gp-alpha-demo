<div align="center">

# Strongly-Typed LLM-GP Alpha Engine (Lite Demo)

**English** | [简体中文](README_zh.md)

*An iterative dual-track (Price-Volume & Fundamental) A-share alpha mining framework featuring LLM structural hypotheses, strongly-typed genetic programming, dimensional AST guardrails, strict PIT evaluation, and NSGA-II Pareto selection.*

</div>

---

> **Desensitization & Scope Disclaimer**
>
> This repository is a **minimal, self-contained clean-room engineering demo** built for architectural illustration. The runnable package executes entirely on **deterministic NumPy synthetic data** (`SYN0001`..`SYN0060`) with **8 textbook toy operators**. Proprietary LLM prompt templates, full production operator libraries (80 PV / 45 Fundamental), discovered factor libraries, search heuristics, and real A-share market/financial datasets are intentionally omitted.

---

## System Architecture

The full research engine operates as a closed-loop **LLM + Strongly-Typed GP** evolutionary pipeline shared across both Price-Volume and Fundamental tracks, governed by strict Point-in-Time (PIT) validation and periodic style/diversity feedback:

```mermaid
flowchart TB
    subgraph DATA["1. Dual-Track Data & PIT Alignment Layer"]
        direction LR
        PV_IN["Price-Volume Track<br/>8 Market Fields (OHLC, Vol, Turnover)<br/>Limit-Up/Down Tradable Exit<br/>5-Day Industry & Size Residual Label"]
        FD_IN["Fundamental Track<br/>763 Financial Statement Items<br/>Strict Announcement-Date PIT Alignment<br/>10-Day Return + Size Neutralization"]
    end

    subgraph PROP["2. Hybrid Proposal Engine (5,000 Candidates / Gen)"]
        direction LR
        LLM["LLM Structural Proposer<br/>20 PV Mechanisms / 8 Fundamental Themes<br/>6 Targeted Rewrite Strategies"]
        GP["Strongly-Typed GP Engine<br/>80 PV Ops / 45 Fundamental Ops<br/>Type-Safe Crossover, Mutation & Param Tuning"]
    end

    subgraph GUARD["3. Guardrail Compiler & Strict PIT Evaluator"]
        direction LR
        AST["Dimensional AST Validator<br/>PRICE / VOLUME / RATIO / DIMENSIONLESS<br/>Safe Parser, Structural Dedup & Pre-Filter"]
        EVAL["Rolling 5Y Walk-Forward Evaluator<br/>4Y Train / 1Y OOS Validation<br/>4 IC Metrics + 5 Long Metrics + 10G Mono + Complexity"]
    end

    subgraph SEL["4. Multi-Objective Selection & Pool Governance"]
        direction LR
        NSGA["NSGA-II Pareto Selector<br/>Non-Dominated Sorting & Crowding Distance<br/>1,000 Elite Parents"]
        POOL["Alpha Pool & Orthogonal Purification<br/>Admission: Rank Corr |r| <= 0.70<br/>Core Pool: |r| < 0.35 & Barra |Exp| < 0.55"]
    end

    FEED["Periodic Feedback Controller (Every 5 Gens)<br/>Performance, Barra Style Drift & Redundancy Audit<br/>Prompt Update + Operator Quota Rebalancing"]

    DATA --> PROP
    LLM --> AST
    GP --> AST
    AST -.->|"DimensionError / ParseError"| REJ["Guardrail Rejection Log"]
    AST -->|"Valid Typed ASTs"| EVAL
    EVAL --> NSGA
    NSGA -->|"Elite Seed Pool"| GP
    NSGA --> POOL
    POOL --> FEED
    FEED -->|"Debias Style Drift & Explore New Mechanisms"| LLM
    FEED -->|"Quota Reallocation by Pass Rate & Yield"| GP

    classDef data fill:#eef6ff,stroke:#2b6cb0,color:#1a365d
    classDef prop fill:#f0fff4,stroke:#2f855a,color:#1c4532
    classDef guard fill:#fffaf0,stroke:#c05621,color:#652b19
    classDef sel fill:#faf5ff,stroke:#6b46c1,color:#322659
    classDef feed fill:#fff5f5,stroke:#c53030,color:#63171b

    class PV_IN,FD_IN data
    class LLM,GP prop
    class AST,EVAL guard
    class NSGA,POOL sel
    class FEED,REJ feed
```

---

## Price-Volume vs. Fundamental Dual-Track Design

Although both tracks share the same dimensional AST compiler, NSGA-II Pareto engine, and periodic LLM feedback controller, **data frequency, accounting semantics, tradability mechanics, and signal decay differ substantially**. The table below summarizes the key design contrasts between the two tracks:

| Dimension | Price-Volume Track (量价轨道) | Fundamental Track (基本面轨道) |
| --- | --- | --- |
| **Raw Input Schema** | 8 daily market fields (`Open`, `High`, `Low`, `Close`, `Volume`, `Amount`, `Turnover`, `VWAP`) | 763 items spanning Balance Sheet, Income Statement & Cash Flow statements |
| **Point-in-Time (PIT) Guard** | Post-close market visibility; strict `T -> T+1 open` execution alignment | Strict **announcement-date PIT alignment**; zero restatement or reporting-period look-ahead |
| **Operator Vocabulary** | 80 operators (rolling momentum, volatility, volume-price correlation, rank/decay, intraday bar ratios) | 45 operators (accounting ratios, YoY/QoQ growth, TTM margins, multi-quarter stability & accruals) |
| **Tradability & Target Label** | Excludes open limit-up buys; delays open limit-down exits to first sellable day; predicts **5-day industry & size residual return** | Predicts **10-day forward return** with cross-sectional **size neutralization** applied at the factor level |
| **LLM Hypothesis Space** | 20 behavioral & microstructure themes (reversal, liquidity shock, vol compression, volume-price divergence, etc.) | 8 economic themes (profitability quality, cash-flow conversion, earnings acceleration, leverage/solvency, etc.) |
| **Rebalancing & Turnover** | Higher-frequency **5-day rebalance** (~26%–29% period turnover); requires strict cost-aware net return evaluation | Lower-frequency **10-day rebalance** (~16%–17% period turnover); slower alpha decay and higher capacity |
| **Walk-Forward Split** | Rolling 5-year anchor windows (**4Y train / 1Y OOS validation**) | Rolling 5-year anchor windows (**4Y train / 1Y OOS validation**) |
| **Multi-Objective Fitness** | 4 IC metrics + 5 long-only metrics + 10-decile monotonicity + novelty + expression complexity (NSGA-II) | Same unified Pareto framework balancing predictive power, net long stability, low turnover & parsimony |
| **Admission & Core Purification** | Pool admission `|r| <= 0.70`; greedy orthogonal core selection `|r| < 0.35`, Barra `|exp| < 0.55` | Same orthogonal governance ensuring pure fundamental signals stay decoupled from size & price-volume beta |

> **What This Lite Demo Implements**: To remain lightweight, fast, and 100% desensitized, the code under `src/alpha_engine_demo/` implements the exact core systems backbone—**dimensional AST validation**, **synthetic dual-track data (both price-volume bars and announcement-lagged PIT fundamentals)**, **strict PIT rolling evaluation with Newey-West HAC inference**, **NSGA-II non-dominated sorting & crowding distance**, and **pluggable LLM/GP proposers**—using 8 textbook operators on synthetic tickers `SYN0001`..`SYN0060`.

---

## Core Modules in This Demo

| File | Responsibility |
| --- | --- |
| `src/alpha_engine_demo/ast_expr.py` | Immutable expression AST enforcing physical dimensions (`PRICE`, `VOLUME`, `RATIO`, `DIMENSIONLESS`) across 8 textbook operators (`ts_mean`, `ts_std`, `ts_delta`, `ts_corr`, `cs_rank`, `add`, `sub`, `div`) plus a strict allowlisted parser (no `eval`). |
| `src/alpha_engine_demo/synthetic_data.py` | Pure deterministic NumPy synthetic panel generator (`SYN0001`..`SYN0060`, 260 business days) producing both price-volume bars (`open`, `close`, `volume`, `turnover`) and announcement-lagged PIT fundamentals (`earnings_yield`, `book_to_price`). |
| `src/alpha_engine_demo/evaluator.py` | Strict PIT cross-sectional evaluator computing vectorized `Rank IC`, `Rank ICIR`, Bartlett-kernel `Newey-West HAC t-stat`, `decile monotonicity`, two-way `turnover`, and net excess return under `t -> t+horizon` shifting with zero look-ahead. |
| `src/alpha_engine_demo/pareto.py` | Deb et al. (2002) NSGA-II fast non-dominated sorting and crowding distance selector supporting mixed maximization/minimization objectives. |
| `src/alpha_engine_demo/proposer.py` | Decoupled `BaseProposer` protocol, dimension-preserving `ToyGPProposer` (type-safe subtree mutation & crossover), and offline `LLMProposerStub` demonstrating structured payload parsing and guardrail rejection. |
| `src/alpha_engine_demo/run_demo.py` | End-to-end 3-generation synthetic CLI demo summarizing per-generation progress, guardrail rejections, and the final NSGA-II Pareto elite frontier. |
| `tests/test_engine.py` | `pytest` verification suite covering dimensional checks, safe parsing, strict future-perturbation PIT invariance, HAC math, NSGA-II fronts/crowding distance, and deterministic end-to-end execution. |

---

## Dimensional Type Rules

Dimensional checks execute at AST construction time (`DimensionError` is raised immediately on invalid combinations such as `add(close, volume)` or `div(close, volume)`):

| Operator | Signature / Rule |
| --- | --- |
| `ts_mean(x, w)`, `ts_std(x, w)`, `ts_delta(x, w)` | `D -> D` (strictly causal rolling window) |
| `cs_rank(x)` | `D -> DIMENSIONLESS` (cross-sectional percentile rank at date `t`) |
| `ts_corr(x, y, w)` | `(D1, D2) -> DIMENSIONLESS` (scale-invariant causal rolling correlation) |
| `add(x, y)`, `sub(x, y)` | `(D, D) -> D` (mismatched dimensions raise `DimensionError`) |
| `div(x, y)` | `PRICE/PRICE -> RATIO`, `VOLUME/VOLUME -> RATIO`, `RATIO/RATIO -> DIMENSIONLESS`, `D/DIMENSIONLESS -> D`; other pairs raise `DimensionError` |

---

## Quickstart

Requires Python 3.10+ with `numpy`, `pandas`, `scipy` (and `pytest` for tests).

```bash
# Optional editable install
pip install -e ".[dev]"

# Run the 3-generation synthetic demo directly (Linux / macOS)
PYTHONPATH=src python -m alpha_engine_demo.run_demo

# Run on Windows PowerShell
$env:PYTHONPATH = "src"; python -m alpha_engine_demo.run_demo

# Run the test suite
pytest -v
```

---

## Sample CLI Output

Captured verbatim from `PYTHONPATH=src python -m alpha_engine_demo.run_demo` (Python 3.11, synthetic seed `42`):

```text
=== Strongly-Typed LLM-GP Alpha Engine (Clean-Room Synthetic Demo) ===
Panel: 60 synthetic tickers (SYN0001..SYN0060) x 260 business days | horizon=5d | cost=15bps

Generation Progress:
  Gen 1/3 | new=16 | pool=16 | guardrail_rejected=2 | front0=4 | best_IC=+0.0828 | best_NetRet=+20.32%
  Gen 2/3 | new=14 | pool=30 | guardrail_rejected=1 | front0=6 | best_IC=+0.1038 | best_NetRet=+25.85%
  Gen 3/3 | new=12 | pool=42 | guardrail_rejected=1 | front0=6 | best_IC=+0.1061 | best_NetRet=+26.58%

Evaluated 42 unique valid ASTs (guardrail rejected 4 invalid/unsafe proposals).

Pareto Elite Front (NSGA-II: max Rank IC, max HAC t-stat, max Net Ret, min Turnover):
Front  Dim             RankIC    ICIR   HAC_t    Mono    Turn   NetRet  Expression
--------------------------------------------------------------------------------------------------------------------
F0     DIMENSIONLESS  +0.1061  +0.819   +7.61  +1.000   0.196  +26.58%  add(cs_rank(earnings_yield), cs_rank(div(sub(ts_mean(close, 10), close), ts_mean(close, 20))))
F0     RATIO          +0.0894  +0.624   +5.35  +0.927   0.026  +22.26%  add(ts_std(turnover, 20), book_to_price)
F0     DIMENSIONLESS  +0.0810  +0.613   +5.55  +0.939   0.151  +18.30%  ts_mean(add(cs_rank(earnings_yield), cs_rank(div(sub(ts_mean(close, 10), close), ts_std(close, 20)))), 5)
F0     DIMENSIONLESS  +0.0773  +0.556   +4.81  +0.855   0.016  +19.01%  ts_mean(add(cs_rank(earnings_yield), cs_rank(book_to_price)), 10)
F0     DIMENSIONLESS  +0.0701  +0.541   +4.83  +0.903   0.020  +16.70%  cs_rank(earnings_yield)
F0     DIMENSIONLESS  +0.0650  +0.498   +4.21  +0.879   0.010  +15.93%  ts_mean(cs_rank(earnings_yield), 20)
```

---

## License

MIT License — see [LICENSE](LICENSE).
