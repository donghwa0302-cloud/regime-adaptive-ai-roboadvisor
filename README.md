# REGIME AI | Regime-adaptive equity research

[한국어 README](README_KR.md)

## Project Overview

REGIME AI is a Korean equity research and dashboard project. It combines macro-regime filtering, point-in-time-oriented factors, temporal stock ranking and portfolio allocation. The reported results are historical simulations.

**Stack** · Python, pandas, NumPy, scikit-learn, hmmlearn, PyTorch and Streamlit

**Research scale** · 26 factors and 26 missingness masks, 8 quarterly models, 7,497 OOS ranking rows, 22 monthly rebalances and 9 selection–allocation combinations.

**Result at a glance** · Hysteresis EW returned **+86.48% Net** versus **+78.42%** for approximate Mixed TR. The strategy comparison reused the same OOS period.

## Research Motivation

The project asks whether selection and allocation rules change observed risk, turnover and performance under a common execution setup. It also evaluates how to preserve a reproducible relationship between model signals and the portfolio ledger.

## System Architecture

~~~mermaid
flowchart LR
  Macro[Eight macro series] --> HMM[Three-state Gaussian HMM]
  PIT[Historical universe and dated filings] --> Factor[26 standardized factors and 26 masks]
  HMM --> Soft[Probability-weighted factor groups]
  Factor --> Soft
  Soft --> T[Temporal Transformer]
  T --> Selection[Top20 / Hysteresis / Loyalty]
  Selection --> Weights[EW / MVO / constrained HRP]
  Weights --> Book[Monthly execution and accounting]
  Book --> View[OOS evaluation and dashboard]
~~~

## Data and Point-in-Time Processing

The private pipeline aligns filings and revisions by availability, historical membership, and trading sessions. Historical unit corrections and macro vintages leave residual PIT limitations. Vendor rows, model inputs and weights are omitted from this publication candidate.

## Factor Engineering

The frozen pipeline applies cross-sectional winsorization and z-scores to 26 factors in eight groups. A separate set of 26 missingness masks distinguishes observed zeroes from missing values replaced by zero. Cross-sectional normalization is not sector-neutral.

## HMM and Soft Switching

The three-state diagonal Gaussian HMM filters eight macro series into Expansion, Neutral and Contraction probabilities. A probability-weighted blend of economic-prior group weights is applied once to the stock factor inputs. 

![Historical HMM regime probabilities](figures/hmm_regimes.png)

## Transformer Architecture

~~~mermaid
flowchart LR
  A["60 sessions × 52 inputs"] --> B["Linear projection 52 → 64"]
  B --> C["Fixed sinusoidal position encoding"]
  C --> D["2 pre-norm encoder layers · 4 temporal heads × 16"]
  D --> E["Last historical token"]
  E --> F["Regression head 64 → 32 → 1"]
~~~

The selected T01 architecture has 72,577 trainable parameters, FFN width 128 and dropout 0.10. Self-attention acts within each stock's 60 historical sessions. The model predicts one 20-trading-day return per stock. See the [model implementation](src/transformer_model.py) and [frozen research settings](final_research_config.json). [config.py](config.py) preserves the early development defaults for historical use. The [configuration comparison](validation/legacy_config_comparison.csv) records differences and fields whose final equivalents could not be verified.

## Walk-forward Training

The development splits were 2018–2022 training and 2023–2024 validation. The OOS process used eight quarterly expanding-window models with matured labels and the frozen configuration. T01 is the selected development experiment and historical snapshot. Q4 is a later quarterly model; its November 30 snapshot was reconstructed retrospectively. Historical training and replay entry points are in notebooks/ and scripts/.

## Stock Selection Policies

Top20 selects the original ranking leaders. Hysteresis retains eligible existing holdings through rank 30 and prefers new candidates from the Top20. Loyalty adds a 0.03 selection-score bonus based on actual holdings. Allocation is computed separately.

## Portfolio Optimization

EW sets equal target weights. MVO combines calibrated expected returns and Ledoit–Wolf covariance. HRP clusters the correlation structure, uses recursive risk allocation and projects the standard HRP solution onto the project constraints. The MVO and constrained HRP targets are long-only with 10% stock and 30% sector caps.

## Backtesting Methodology

Signals are set at month end and executed at the next trading-session open. The OOS ledger spans **2025-01-02 to 2026-11-30**, 465 sessions and 22 rebalances. Fractional adjusted-price units and modelled charges are research assumptions. Corporate actions use approximate research settlement. Gross and Net are distinct paths with potentially distinct holdings.

## Empirical Results

**Cumulative return, Net / Gross** · 2025-01-02 to 2026-11-30

| Selection | EW Net / Gross | MVO Net / Gross | HRP Net / Gross |
|---|---:|---:|---:|
| Top20 | +75.73% / +85.47% | +51.86% / +61.12% | +62.16% / +71.62% |
| Hysteresis | +86.48% / +94.73% | +46.33% / +53.77% | +68.94% / +76.85% |
| Loyalty | +77.76% / +85.82% | +44.01% / +51.48% | +64.76% / +72.67% |

![Nine-strategy Net return matrix](figures/04_return_matrix_3x3.png)

| Benchmark | Cumulative return |
|---|---:|
| Universe EW Net | +44.39% |
| KOSPI200 EW Net | +51.45% |
| KOSDAQ150 EW Net | +32.39% |
| Mixed EW 50:50 Net | +43.05% |
| Inference-eligible universe EW Net | +44.68% |
| Mixed TR 50:50 (approximate) | +78.42% |

Mixed TR uses an approximate total-return series and a different cost basis. See the [18 frozen paths](results/14_performance_summary.csv) and [benchmark aggregates](results/benchmark_aggregate.csv).

![Net cumulative NAV by strategy](figures/01_integrated_net_nav.png)

![Net peak-to-trough drawdown by strategy](figures/03_integrated_drawdown.png)

## Transaction Cost Analysis

Compared with Top20 EW, Hysteresis EW reduced average monthly two-way turnover from **122.52% to 98.42%** (19.67% relative reduction) and modeled transaction costs from **KRW 8,980,099 to KRW 7,531,868**. The Net ledger models commission, slippage and year-specific sell tax. Two-way turnover uses buy and sell reference notionals before slippage over pre-open NAV. The Net/Gross wealth difference also reflects compounding and path effects.

![Average monthly turnover comparison](figures/08_turnover_matrix_3x3.png)

![Total modeled transaction costs](figures/09_transaction_cost_matrix_3x3.png)

## Streamlit Dashboard

The original seven-menu Streamlit source is included in app.py and dashboard/. It needs the private approved artifacts. The standalone demo_app.py shows explicitly synthetic regime inputs and a separate viewer for frozen aggregate results. Browser screenshot coverage is recorded in the [validation audit](validation/final_polish_validation.json).

## Installation and Usage

Use Windows CMD with Python 3.12 x64. Run setup.bat, then:

~~~cmd
.venv\Scripts\python.exe -m streamlit run demo_app.py --server.address 127.0.0.1
.venv\Scripts\python.exe validation\smoke_public.py
~~~

The optional research-model modules additionally require the matching CPU PyTorch build (2.15.0+cpu in the audited environment) and may require separately licensed artifacts and collection dependencies. Use the authorized private project for the full app and historical reruns.

## Repository Structure

- src/ contains the modelling, selection, portfolio and ledger code.
- notebooks/ contains sanitized historical development source. Colab paths were replaced with workspace placeholders; outputs and session metadata were removed.
- scripts/ contains historical verification and strategy entry points requiring private dependencies.
- dashboard/ contains the original presentation code.
- examples/, results/, figures/ and validation/ hold synthetic examples, aggregates, images and evidence summaries.

## Validation and Reproducibility

The approved research checkpoint recorded 41 passes and one manual browser check for Cell 92. Earlier strict reproduction failures and conditional approvals remain separate in validation/approved_summary.json. Public-package smoke tests cover the demo and its Net/Gross views. See PUBLIC_RELEASE_AUDIT.md for the scope of the current check.

## Research Limitations

Policy comparisons reused the same OOS period after prior results were known. Independent post-design validation is needed. The research did not compare alternative time-series models or run controlled tests removing the HMM or soft switching. Financial PIT alignment has residual limitations and macroeconomic vintages were unavailable. Commission, slippage, taxes and approximate corporate-action settlements model execution under simplified assumptions. All reported returns are historical simulations. The public demo uses synthetic regime inputs and separately displays frozen aggregates. Private source data and trained weights are excluded, which limits full-study reproduction.

## References

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Method and provenance notes are available in the frozen research code, figures/SOURCES.csv and validation/approved_summary.json. Verify any additional literature references before publishing.
