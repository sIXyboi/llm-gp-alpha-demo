<div align="center">

# 强类型 LLM-GP 双轨 Alpha 因子挖掘引擎（脱敏演示版）

[English](README.md) | **简体中文**

*面向 A 股量价与基本面双轨的可迭代 Alpha 挖掘架构：融合 LLM 结构化假设、强类型遗传规划（GP）、物理量纲 AST 校验、严格 Point-in-Time 滚动评估与 NSGA-II 多目标 Pareto 选优。*

</div>

---

> **脱敏与演示范围声明**
>
> 本仓库为仅用于展示核心工程架构的**最小化净室演示版本**。可运行代码全部基于**确定性 NumPy 合成面板数据**（`SYN0001`..`SYN0060`）与 **8 个教学级基础算子**构建；完整生产级提示词模板、全量算子库（量价 80 算子 / 基本面 45 算子）、实盘挖掘因子库、搜索启发式超参以及真实 A 股行情与财务数据均已剥离。

---

## 系统架构

完整研究引擎在量价与基本面双轨上共享同一套 **LLM + 强类型 GP** 闭环演化框架，通过严格的 Point-in-Time（PIT）样本外滚动评估与定期风格／同质化反馈机制，避免传统 GP 的种群早熟收敛与风格漂移：

```mermaid
flowchart TB
    subgraph DATA["1. 双轨数据与 Point-in-Time 对齐层"]
        direction LR
        PV_IN["量价轨道<br/>8 个行情字段（OHLC、成交量、换手率等）<br/>开盘涨停剔除 + 跌停顺延可卖日<br/>预测未来 5 日行业与市值残差收益"]
        FD_IN["基本面轨道<br/>三大财务报表等 763 项指标<br/>严格按公告时点（PIT）对齐防重述泄露<br/>预测未来 10 日收益 + 因子市值中性化"]
    end

    subgraph PROP["2. 混合候选生成层（每代 5,000 条候选）"]
        direction LR
        LLM["LLM 结构化生成器<br/>20 类量价机制 / 8 类基本面主题<br/>6 类定向改写与变异策略"]
        GP["强类型 GP 演化引擎<br/>量价 80 算子 / 基本面 45 算子<br/>类型安全子树交叉、变异与参数调优"]
    end

    subgraph GUARD["3. 量纲编译护栏与严格 PIT 评估层"]
        direction LR
        AST["强类型量纲 AST 编译器<br/>PRICE / VOLUME / RATIO / DIMENSIONLESS<br/>白名单安全解析、结构去重与快速预筛"]
        EVAL["五年滚动前推评估器<br/>前 4 年训练 / 后 1 年样本外验证<br/>4 项 IC + 5 项多头 + 十分组单调性 + 复杂度"]
    end

    subgraph SEL["4. 多目标选优与因子池治理层"]
        direction LR
        NSGA["NSGA-II Pareto 选择器<br/>快速非支配分层与拥挤距离<br/>选留 1,000 个精英父代"]
        POOL["因子入库与正交提纯<br/>入库门控：截面秩相关 |r| <= 0.70<br/>核心池提纯：|r| < 0.35 且 Barra 暴露 < 0.55"]
    end

    FEED["定期反馈调控器（每 5 代触发）<br/>复核因子表现、Barra 风格漂移与结构重复度<br/>更新 LLM 提示词 + 按通过率与产出重分配配额"]

    DATA --> PROP
    LLM --> AST
    GP --> AST
    AST -.->|"量纲冲突 / 解析拦截"| REJ["护栏拦截日志"]
    AST -->|"合法类型化 AST"| EVAL
    EVAL --> NSGA
    NSGA -->|"精英父代种子池"| GP
    NSGA --> POOL
    POOL --> FEED
    FEED -->|"定向纠偏风格漂移、探索低相关新机制"| LLM
    FEED -->|"动态调整操作配额、缓解种群同质化"| GP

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

## 量价轨道 vs. 基本面轨道核心设计对比

量价与基本面虽然共用量纲编译器、NSGA-II 多目标框架与定期反馈闭环，但在**数据更新频率、会计语义、可交易性标签及换手特征**上存在本质差异。下表系统梳理了双轨的差异化工程设计：

| 设计维度 | 量价轨道（Price-Volume Track） | 基本面轨道（Fundamental Track） |
| --- | --- | --- |
| **原始输入字段** | 日频 `OHLC`、成交量、成交额、换手率、VWAP 等 **8 个核心量价字段** | 覆盖资产负债表、利润表与现金流量表等共 **763 项财务指标** |
| **Point-in-Time 防泄露** | 严格盘后可见口径，执行 `T 日信号 -> T+1 开盘建仓` 对齐 | 严格按**财报公告时点（PIT）对齐**，杜绝财报重述与报告期前视偏差 |
| **算子库设计** | **80 个算子**：侧重滚动动量反转、波动率、量价相关性、截面排序与衰减平滑 | **45 个算子**：侧重财务比率、同比／环比增速、TTM 质量、多季稳定性与应计项 |
| **交易约束与收益标签** | 剔除开盘涨停无法买入样本，开盘跌停顺延至首个可卖日（超期剔除）；预测**未来 5 日行业与市值残差收益** | 预测**未来 10 日收益**，并对候选因子执行截面**市值中性化** |
| **LLM 主题先验空间** | **20 类量价机制**（反转、流动性冲击、波动压缩、量价背离、日内结构等） | **8 类基本面主题**（盈利质量、现金流兑现、业绩加速、偿债杠杆、估值性价比等） |
| **调仓周期与换手特性** | **5 日调仓**，信号响应快、换手相对较高（约 26%–29%），更强调扣费后净超额表现 | **10 日调仓**，信号衰减慢、换手更低（约 16%–17%），组合容量更大 |
| **滚动验证切分** | 五年窗逐年滚动（**前 4 年训练、后 1 年样本外验证**） | 五年窗逐年滚动（**前 4 年训练、后 1 年样本外验证**） |
| **多目标适应度评估** | 4 项 IC 指标 + 5 项多头指标 + 十分组单调性 + 新颖性与表达式复杂度（NSGA-II） | 同框架统一权衡预测力、扣费收益稳健性、低换手与表达式简洁度 |
| **入库与正交提纯** | 入库要求与已入库因子截面秩相关 `|r| <= 0.70`；贪心提纯核心池要求 `|r| < 0.35` 且 Barra 绝对暴露 `< 0.55` | 同一套正交治理流程，确保纯基本面核心因子与市值及量价风格解耦 |

> **演示仓实现说明**：为保持轻量、快速复现且 100% 脱敏，`src/alpha_engine_demo/` 完整实现了上述系统的核心骨架——包括**物理量纲 AST 校验**、**同时包含量价行情与公告滞后 PIT 财务字段的合成数据生成**、**零泄露滚动 PIT 评估与 Newey-West HAC 检验**、**NSGA-II 非支配排序与拥挤距离**以及**可插拔 LLM/GP 生成接口**，在合成股票池 `SYN0001`..`SYN0060` 上可直接端到端跑通。

---

## 核心代码模块

| 文件路径 | 模块职责 |
| --- | --- |
| `src/alpha_engine_demo/ast_expr.py` | 不可变表达式 AST，在 8 个基础算子（`ts_mean`、`ts_std`、`ts_delta`、`ts_corr`、`cs_rank`、`add`、`sub`、`div`）上强制校验物理量纲（`PRICE`、`VOLUME`、`RATIO`、`DIMENSIONLESS`），内置白名单安全解析器（无 `eval`）。 |
| `src/alpha_engine_demo/synthetic_data.py` | 纯 NumPy 确定性合成面板生成器（`SYN0001`..`SYN0060`，260 个交易日），同时生成量价行情（`open`、`close`、`volume`、`turnover`）与公告日滞后 PIT 基本面（`earnings_yield`、`book_to_price`）。 |
| `src/alpha_engine_demo/evaluator.py` | 严格 PIT 截面评估器，向量化计算 `Rank IC`、`Rank ICIR`、Bartlett 核 `Newey-West HAC t` 值、十分组单调性、双边换手率与扣费后净超额收益，零前视偏差。 |
| `src/alpha_engine_demo/pareto.py` | 标准 Deb et al. (2002) NSGA-II 快速非支配排序与拥挤距离选择器，支持最大化／最小化混合多目标。 |
| `src/alpha_engine_demo/proposer.py` | 解耦的 `BaseProposer` 协议、保量纲的 `ToyGPProposer`（类型安全子树变异与交叉）以及离线 `LLMProposerStub`（演示结构化载荷解析与护栏拦截）。 |
| `src/alpha_engine_demo/run_demo.py` | 3 代端到端合成演化 CLI 演示入口，输出每代进度、护栏拦截统计与最终 NSGA-II Pareto 精英前沿。 |
| `tests/test_engine.py` | `pytest` 验证套件，覆盖量纲类型规则、安全解析、未来扰动零泄露不变性、HAC 统计校验、NSGA-II 分层／拥挤距离与端到端复现测试。 |

---

## 物理量纲类型规则

量纲检查在 AST 构造期即时触发，对物理意义非法组合（如 `add(close, volume)` 或 `div(close, volume)`）直接抛出 `DimensionError`：

| 算子 | 量纲签名与规则 |
| --- | --- |
| `ts_mean(x, w)`、`ts_std(x, w)`、`ts_delta(x, w)` | `D -> D`（严格因果滚动窗口） |
| `cs_rank(x)` | `D -> DIMENSIONLESS`（截面 `t` 日百分位排序） |
| `ts_corr(x, y, w)` | `(D1, D2) -> DIMENSIONLESS`（尺度不变因果滚动相关系数） |
| `add(x, y)`、`sub(x, y)` | `(D, D) -> D`（量纲不一致直接触发 `DimensionError`） |
| `div(x, y)` | `PRICE/PRICE -> RATIO`、`VOLUME/VOLUME -> RATIO`、`RATIO/RATIO -> DIMENSIONLESS`、`D/DIMENSIONLESS -> D`；其余组合拦截 |

---

## 快速运行

需 Python 3.10+ 及 `numpy`、`pandas`、`scipy`（运行测试另需 `pytest`）。

```bash
# 可选：以可编辑模式安装
pip install -e ".[dev]"

# Linux / macOS 直接运行 3 代合成演化演示
PYTHONPATH=src python -m alpha_engine_demo.run_demo

# Windows PowerShell 运行
$env:PYTHONPATH = "src"; python -m alpha_engine_demo.run_demo

# 运行完整单元测试套件
pytest -v
```

---

## 示例运行输出

以下为 Python 3.11 环境（合成种子 `42`）下执行 `PYTHONPATH=src python -m alpha_engine_demo.run_demo` 的实测输出：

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

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
