# SynthFin — *SN Computer Science* Journal Reproducibility Guide

This guide documents how to reproduce every table, figure, statistical test, and numerical audit reported in the extended *SN Computer Science* manuscript:
> **SynthFin: A Walk-Forward Machine Learning Framework for Risk- and Turnover-Aware Equity Portfolio Construction**  
> Sharvari Chawade, Himanshu Kakwani\*, Pradnya Saval  
> Extended journal version of accepted ICCSDI 2026 paper (`ICCSDI2026-244`).

## 1. Data Provenance & Snapshot
- **Source:** Yahoo Finance (`yfinance`, `auto_adjust=True`, split- and dividend-adjusted OHLCV).
- **Date range:** `2018-01-01` through `2025-12-30` (queried through `2025-12-31`).
- **Fixed contemporary universes (selected as of December 2025; delisted stocks excluded):**
  - Primary 20-stock NSE universe: `data/universe.csv` (`data/processed/*.csv`, 1,975 clean daily rows/stock).
  - Expanded 50-stock NSE universe: `data/universe_50.csv` (`data/processed_50/*.csv`).

## 2. Reproducing All Results (Zero External Dependencies for Journal Extensions)

### A. Original Walk-Forward & Baseline Pipeline (Python 3.10+, `requirements.txt`)
```bash
pip install -r requirements.txt
python research/experiments/prediction.py
python research/experiments/final_unified_2025.py
python research/experiments/revision_analysis.py
python research/experiments/expanded_universe_robustness.py
```

### B. Extended Journal Benchmarks, Exact Convex Solver Audit, & Horizon-Consistent Covariance (Python 3 stdlib only)
```bash
python3 research/experiments/journal_extensions.py
python3 research/experiments/journal_audit_v2.py
python3 research/experiments/journal_execution_timing.py
```

## 3. Output CSV Manifest

| File (`results/tables/`) | Contents |
|---|---|
| `JOURNAL_RIDGE_AND_FORECAST_BENCHMARK.csv` | Protocol 1 four-model benchmark (`Naive`, `Ridge`, `RF`, `XGBoost`) on `N = 14,661` rows |
| `JOURNAL_IC_HAC_CI.csv` | Protocol 1 cross-sectional Spearman IC (`733` dates) with both i.i.d. bootstrap and lag-5 Newey–West HAC 95% CIs |
| `JOURNAL_SOLVER_VERIFICATION.csv` | Exact convex solver audit comparing tight scaled ADMM vs. independent Chambolle–Pock PDHG (`max \|dw\|`, `max \|dJ\|`, simplex/cap violations, cap-pinning rates) |
| `JOURNAL_HORIZON_SCALED_2025.csv` | Unified 2025 (`N = 48`) performance across unscaled daily, horizon-consistent 5-day (`5*S`), and Ledoit–Wolf 5-day covariance for Conservative, Moderate, and Aggressive profiles |
| `JOURNAL_HORIZON_SCALED_POOLED.csv` | Full 4-year pooled OOS (`2022–2025`, `N = 196`) CAGRs, Sharpes, and circular block-bootstrap 95% CIs (`b = 4`) |
| `JOURNAL_HORIZON_SCALED_SIG.csv` | Paired portfolio significance (`N = 48` and `N = 196`) with Cohen's $d_z$, circular block-bootstrap 95% CIs, paired $t$, lag-4 HAC $t$, and Holm–Bonferroni adjusted $p$-values ($m = 4$ family) |
| `JOURNAL_HORIZON_SCALED_ROBUST.csv` | 50-stock 2025, yearly `2022–2025` (Moderate), Top-$K$ (`K = 5, 10, 15`), rebalancing cadence (`h = 1, 5, 10`d), 0–50 bps cost sweep (Moderate), and square-root market-impact sweep (`0–2,000M` INR AUM) |
| `JOURNAL_NESTED_GAMMA.csv` | Strictly nested expanding $\gamma$ calibration (`2023–2025` OOS) vs. frozen $\gamma = 0.02$ |
| `JOURNAL_NEXTDAY_OPEN_EXECUTION.csv` | Strictly causal next-day open (`O_{t+1} -> O_{t+h+1}`) execution robustness across 2025 (`N = 48`) and pooled `2022–2025` (`N = 196`) |
| `JOURNAL_NEXTDAY_OPEN_SIG.csv` | Paired statistical significance ($m = 4$ family, block-bootstrap CIs, paired $t$, lag-4 HAC, Holm–Bonferroni) under next-day open execution |

## 4. Release Tagging Before Journal Submission
Before submitting the final manuscript, commit the new scripts and CSVs to `https://github.com/HimanshuKakwani/SynthFin` and tag the exact submission commit:
```bash
git add research/experiments/journal_extensions.py research/experiments/journal_audit_v2.py \
        results/tables/JOURNAL_*.csv JOURNAL_REPRODUCIBILITY.md
git commit -m "Add SN Computer Science journal extensions, exact convex solver audit, and horizon-consistent covariance experiments"
git tag -a v2.0-sncs-submission -m "SN Computer Science submission snapshot"
git push origin main --tags
```
Then replace `<COMMIT_SHA>` in `sn-article.tex` (Data, materials, and code availability) with the output of `git rev-parse --short HEAD`.
