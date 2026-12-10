"""
SynthFin — Next-Day Open Execution Timing Robustness Audit (SN Computer Science)
================================================================================
Tests whether replacing same-day close-to-close execution (C_t -> C_{t+h}) with
strictly causal next-day open execution (signal formed after close of date t,
orders executed at opening price O_{t+1}, held non-overlapping to O_{t+h+1})
alters portfolio performance or statistical conclusions across:
  - 2025 holdout (20-stock universe, 10 bps, exact ADMM/FISTA, 5d covariance)
  - 4-year pooled OOS 2022--2025 (20-stock universe, 10 bps, circular block-bootstrap CIs)
  - Paired statistical significance across the pre-specified m=4 testing family.

Zero external dependencies (Python 3 stdlib only); reuses exact solvers and
statistics from journal_extensions.py and journal_audit_v2.py.
"""

import csv
import math
import pathlib
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
TABLES_DIR = ROOT / "results" / "tables"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import journal_extensions as je
import journal_audit_v2 as ja


def load_open_prices(universe):
    """Load split- and dividend-adjusted Open prices from data/processed/*.csv."""
    open_map = defaultdict(dict)
    for t in universe:
        p = ROOT / "data" / "processed" / f"{t}.csv"
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                d = r["Date"][:10]
                op = float(r["Open"])
                if op > 0:
                    open_map[d][t] = op
    return open_map


def backtest_nextday_open(
    pred_by_date, dates_all, ret_map, open_map, universe, eval_dates,
    strategy, profile="moderate", k=10, holding_days=5,
    cost_bps=10.0, gamma=0.02, max_w=0.20, cov_mode="horizon_scaled"
):
    """Strictly causal next-day open execution backtest.

    Signal and weights w_t are computed strictly from data available at close of
    rebalance date t (features through close of t; trailing 60d covariance strictly
    before t). Orders execute at next trading day's open O_{t+1} and hold without
    overlap until the subsequent rebalance execution at O_{t+h+1}.
    """
    ra_map = {"conservative": 5.0, "moderate": 2.0, "aggressive": 0.5}
    lam = ra_map[profile]
    date_to_idx = {d: i for i, d in enumerate(dates_all)}
    rebal_dates = eval_dates[::holding_days]

    prev_w = None
    capital = 1.0
    history = []

    for d in rebal_dates:
        pos = eval_dates.index(d)
        if pos + holding_days >= len(eval_dates):
            continue
        idx = date_to_idx[d]
        entry_idx = idx + 1
        exit_idx = idx + 1 + holding_days
        if exit_idx >= len(dates_all):
            continue
        entry_date = dates_all[entry_idx]
        exit_date = dates_all[exit_idx]

        day_preds = pred_by_date.get(d, {})
        if not day_preds:
            continue
        recent_dates = dates_all[max(0, idx - 60): idx]
        if not recent_dates:
            continue

        if strategy == "BuyHold":
            if prev_w is None:
                weights = {t: 1.0 / len(universe) for t in universe}
            else:
                weights = dict(prev_w)
        elif strategy == "EqualWeight":
            weights = {t: 1.0 / len(universe) for t in universe}
        elif strategy == "RiskOnly":
            vols = {}
            for t in universe:
                vals = [ret_map[rd][t] for rd in recent_dates if t in ret_map[rd]]
                if len(vals) >= 20:
                    sd = je.std_sample(vals)
                    if sd > 1e-12:
                        vols[t] = sd
            sel = sorted(vols.keys(), key=lambda t: vols[t])[:k]
            inv = {t: 1.0 / vols[t] for t in sel}
            weights = je.cap_weights(inv, max_w=max_w)
        else:
            ranked = sorted(day_preds.keys(), key=lambda t: day_preds[t], reverse=True)[:k]
            if not ranked:
                continue
            if strategy == "XGB_EqualWeight":
                weights = {t: 1.0 / len(ranked) for t in ranked}
            else:
                valid = [t for t in ranked if sum(1 for rd in recent_dates if t in ret_map[rd]) >= 20]
                if not valid:
                    continue
                r_hat = [day_preds[t] for t in valid]
                cov = ja.compute_covariance(recent_dates, valid, ret_map, mode=cov_mode, horizon=holding_days)
                pw_vec = [0.0] * len(valid) if prev_w is None else [prev_w.get(t, 0.0) for t in valid]
                eff_gamma = 0.0 if strategy == "XGB_Risk" else gamma
                w_vec = ja.solve_admm_tight(
                    r_hat, cov, pw_vec, risk_aversion=lam, gamma=eff_gamma, max_w=max_w, tight=False
                )
                weights = {t: w_vec[i] for i, t in enumerate(valid)}

        to = je.calc_turnover(prev_w, weights)
        total_cost = (cost_bps / 10000.0) * to

        # Non-overlapping open-to-open return from O_{t+1} to O_{t+h+1}
        grown = {}
        gross_mult = 0.0
        for t, wt in weights.items():
            o_in = open_map[entry_date].get(t)
            o_out = open_map[exit_date].get(t)
            mult = (o_out / o_in) if (o_in and o_out and o_in > 0) else 1.0
            val = wt * mult
            grown[t] = val
            gross_mult += val

        gross_r = gross_mult - 1.0
        net_r = (1.0 - total_cost) * (1.0 + gross_r) - 1.0
        capital *= (1.0 + net_r)
        cur_w = {t: v / gross_mult for t, v in grown.items()} if gross_mult > 0 else dict(weights)

        history.append({
            "Date": d, "EntryDate": entry_date, "ExitDate": exit_date,
            "Gross": gross_r, "Net": net_r,
            "Turnover": to, "Cost": total_cost, "Impact": 0.0, "Capital": capital,
        })
        prev_w = cur_w

    return history


def main():
    u20 = ja.load_universe(ROOT / "data" / "universe.csv")
    dates_all, ret_map, _ = ja.load_prices_from_dir(u20, ROOT / "data" / "processed")
    open_map = load_open_prices(u20)
    pred20 = ja.load_wf_predictions(TABLES_DIR / "walk_forward_predictions.csv")

    eval_2025 = sorted(d for d in pred20.keys() if d.startswith("2025-"))
    eval_pooled = sorted(d for d in pred20.keys() if "2022-01-01" <= d <= "2025-12-31")

    strategies = [
        ("BuyHold", "baseline"),
        ("EqualWeight", "baseline"),
        ("RiskOnly", "baseline"),
        ("XGB_EqualWeight", "baseline"),
        ("XGB_Risk", "horizon_scaled"),
        ("XGB_TurnoverAware", "horizon_scaled"),
    ]

    perf_rows = []
    sig_rows = []

    for sample_name, eval_dates in [("2025", eval_2025), ("Pooled_2022_2025", eval_pooled)]:
        hists_open = {}
        print(f"\n=== NEXT-DAY OPEN EXECUTION: {sample_name} (20-stock, 10 bps, Mod., 5d Cov.) ===")
        for strat, cmode in strategies:
            h_open = backtest_nextday_open(
                pred20, dates_all, ret_map, open_map, u20, eval_dates,
                strat, profile="moderate", k=10, holding_days=5,
                cost_bps=10.0, gamma=0.02, cov_mode=cmode
            )
            hists_open[strat] = h_open
            s = ja.summarize_hist(h_open, holding_days=5)

            # Block-bootstrap 95% CIs for annualized CAGR & Sharpe on pooled
            cagr_lo = cagr_hi = sh_lo = sh_hi = ""
            if sample_name == "Pooled_2022_2025":
                nets = [x["Net"] for x in h_open]
                s_lo, s_hi, c_lo, c_hi = je.circular_block_bootstrap_sharpe_cagr(
                    nets, periods_per_year=252.0 / 5.0, block_len=4, n_boot=5000, seed=42
                )
                cagr_lo, cagr_hi = round(c_lo * 100.0, 2), round(c_hi * 100.0, 2)
                sh_lo, sh_hi = round(s_lo, 2), round(s_hi, 2)

            perf_rows.append({
                "Sample": sample_name,
                "Execution": "NextDay_Open",
                "Strategy": strat,
                "N": s["N"],
                "CAGR_pct": round(s["CAGR_pct"], 2),
                "Vol_pct": round(s["Vol_pct"], 2),
                "Sharpe": round(s["Sharpe"], 3),
                "Sortino": round(s["Sortino"], 3),
                "MaxDD_pct": round(s["MaxDD_pct"], 2),
                "Turn_pct": round(s["Turn_pct"], 2),
                "Cost_pct": round(s["Cost_pct"], 2),
                "CAGR_CI_Lo": cagr_lo,
                "CAGR_CI_Hi": cagr_hi,
                "Sharpe_CI_Lo": sh_lo,
                "Sharpe_CI_Hi": sh_hi,
            })
            ci_str = f"  CAGR CI=[{cagr_lo}, {cagr_hi}] Sharpe CI=[{sh_lo}, {sh_hi}]" if sample_name == "Pooled_2022_2025" else ""
            print(f"  {strat:18s} N={s['N']:3d} CAGR={s['CAGR_pct']:6.2f}% Vol={s['Vol_pct']:5.2f}% Sharpe={s['Sharpe']:6.3f} MaxDD={s['MaxDD_pct']:6.2f}% Turn={s['Turn_pct']:6.2f}% Cost={s['Cost_pct']:5.2f}%{ci_str}")

        # Pre-specified m=4 paired testing family
        pairs = [
            ("XGB_EqualWeight", "EqualWeight", "XGB EW - EqualWeight"),
            ("XGB_Risk", "RiskOnly", "XGB Risk - RiskOnly"),
            ("XGB_Risk", "BuyHold", "XGB Risk - BuyHold"),
            ("XGB_TurnoverAware", "XGB_Risk", "XGB TO - XGB Risk"),
        ]
        raw_ps, hac_ps, tmp = [], [], []
        for a, b, label in pairs:
            st = ja.paired_stats_block(hists_open[a], hists_open[b], block_len=4, hac_lags=4)
            raw_ps.append(st["Raw_p"])
            hac_ps.append(st["HAC_p"])
            tmp.append((label, st))
        holm_raw = je.holm_bonferroni(raw_ps)
        holm_hac = je.holm_bonferroni(hac_ps)

        print(f"  --- Paired Significance ({sample_name}, Next-Day Open, m=4 family) ---")
        for (label, st), hr, hh in zip(tmp, holm_raw, holm_hac):
            sig_rows.append({
                "Sample": sample_name,
                "Execution": "NextDay_Open",
                "Comparison": label,
                "N": st["N"],
                "Mean_Diff": round(st["Mean_Diff"], 6),
                "Cohens_dz": round(st["Cohens_dz"], 3),
                "Block_CI_Low": round(st["Block_CI_Low"], 6),
                "Block_CI_High": round(st["Block_CI_High"], 6),
                "Paired_t": round(st["Paired_t"], 3),
                "Raw_p": round(st["Raw_p"], 3),
                "HAC_p": round(st["HAC_p"], 3),
                "Holm_Raw_p": round(hr, 3),
                "Holm_HAC_p": round(hh, 3),
            })
            print(f"  {label:24s} N={st['N']:3d} diff={st['Mean_Diff']:+.6f} dz={st['Cohens_dz']:+.3f} CI=[{st['Block_CI_Low']:+.6f},{st['Block_CI_High']:+.6f}] t={st['Paired_t']:+.3f} p={st['Raw_p']:.3f} HAC_p={st['HAC_p']:.3f} Holm={hr:.3f} (HAC_Holm={hh:.3f})")

    out_perf = TABLES_DIR / "JOURNAL_NEXTDAY_OPEN_EXECUTION.csv"
    with open(out_perf, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(perf_rows[0].keys()))
        w.writeheader()
        w.writerows(perf_rows)

    out_sig = TABLES_DIR / "JOURNAL_NEXTDAY_OPEN_SIG.csv"
    with open(out_sig, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sig_rows[0].keys()))
        w.writeheader()
        w.writerows(sig_rows)

    print(f"\nWrote {out_perf.name} and {out_sig.name}")


if __name__ == "__main__":
    main()
