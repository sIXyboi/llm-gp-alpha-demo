# Strongly-Typed LLM-GP Alpha Engine (Lite Demo)

> **强类型 LLM-GP 因子搜索引擎最小工程演示版（纯合成数据 · 脱敏开源示例）**

A clean-room, self-contained Python 3.10+ engineering reference demonstrating the core systems architecture behind a strongly-typed evolutionary / LLM-assisted alpha search loop: **dimensional AST validation**, **strict point-in-time (PIT) panel evaluation**, **Newey-West HAC statistical inference**, and **NSGA-II multi-objective Pareto selection**.

> **Desensitization & Scope Disclaimer**
>
> This repository is a **minimal clean-room engineering demo** built exclusively for architectural illustration. It runs entirely on **deterministic NumPy synthetic data** (`SYN0001`..`SYN0060`) with **8 textbook toy operators**. All proprietary prompt templates, production operator libraries, discovered alpha formulas, search heuristics, and real market/financial datasets are intentionally omitted.

---

## Architecture

```mermaid
flowchart LR
    A["Proposal Interface (LLM Stub / Toy GP)"] -->|"Candidate ASTs / Strings"| B["Strongly-Typed AST & Dimensional Validator"]
    B -->|"Validated Expressions"| C["PIT Rolling Panel Evaluator"]
    B -.->|"DimensionError / ParseError"| X["Guardrail Rejection Log"]
    C -->|"Rank IC, HAC t-stat, Net Return, Turnover"| D["NSGA-II Pareto Selector"]
    D -->|"Pareto Elite Seed Pool"| A
```

### Core Modules

| File | Responsibility |
| --- | --- |
| `src/alpha_engine_demo/ast_expr.py` | Immutable expression AST enforcing physical dimensions (`PRICE`, `VOLUME`, `RATIO`, `DIMENSIONLESS`) across 8 textbook operators (`ts_mean`, `ts_std`, `ts_delta`, `ts_corr`, `cs_rank`, `add`, `sub`, `div`) plus a strict allowlisted AST parser (no `eval`). |
| `src/alpha_engine_demo/synthetic_data.py` | Pure deterministic NumPy synthetic panel generator (`SYN0001`..`SYN0060`, 260 business days) producing `open`, `close`, `volume`, `turnover`, and announcement-lagged PIT `earnings_yield` and `book_to_price`. |
| `src/alpha_engine_demo/evaluator.py` | Strict PIT cross-sectional evaluator computing vectorized `Rank IC`, `Rank ICIR`, Bartlett-kernel `Newey-West HAC t-stat`, `decile monotonicity`, two-way `turnover`, and net excess return under `t -> t+horizon` shifting with zero look-ahead. |
| `src/alpha_engine_demo/pareto.py` | Textbook Deb et al. (2002) NSGA-II fast non-dominated sorting and crowding distance selector supporting mixed maximization/minimization objectives. |
| `src/alpha_engine_demo/proposer.py` | Decoupled `BaseProposer` protocol, dimension-preserving `ToyGPProposer` (type-safe subtree mutation & crossover), and offline `LLMProposerStub` demonstrating structured payload parsing and guardrail rejection. |
| `src/alpha_engine_demo/run_demo.py` | End-to-end 3-generation synthetic CLI demo summarizing per-generation progress, guardrail rejections, and the final NSGA-II Pareto elite frontier. |
| `tests/test_engine.py` | `pytest` verification suite covering dimensional checks, safe parsing, strict future-perturbation PIT invariance, HAC math, NSGA-II fronts/crowding distance, and deterministic end-to-end execution. |

---

## Dimensional Type Rules

Dimensional checks execute at AST construction time (`DimensionError` is raised immediately on incompatible combinations such as `add(close, volume)` or `div(close, volume)`):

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
