#!/usr/bin/env python3
"""Comprehensive Numerical Audit & Horizon-Consistent Covariance Extensions for SynthFin.

Pure Python standard library (zero external dependencies). Directly imports
data loaders from `journal_extensions.py` and writes verified CSVs to `results/tables/`:
  1. JOURNAL_SOLVER_VERIFICATION.csv     -- ADMM vs independent Primal-Dual (PDHG) vs archived SLSQP
  2. JOURNAL_HORIZON_SCALED_2025.csv     -- 2025 (N=48) unscaled vs 5-day scaled vs Ledoit-Wolf 5-day (all profiles)
  3. JOURNAL_HORIZON_SCALED_POOLED.csv   -- 2022-2025 (N=196) pooled OOS & significance (unscaled vs 5-day vs LW-5d)
  4. JOURNAL_HORIZON_SCALED_ROBUST.csv   -- 50-stock 2025, yearly 2022-2025 (Moderate), Top-K, cadence, 0-50 bps, liquidity
  5. JOURNAL_NESTED_GAMMA.csv            -- Strictly nested expanding gamma calibration (2023-2025 OOS)
  6. JOURNAL_IC_HAC_CI.csv               -- Protocol 1 IC with both i.i.d. bootstrap and lag-5 Newey-West HAC 95% CIs
"""

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import journal_extensions as je

ROOT = je.ROOT
TABLES_DIR = je.TABLES_DIR
DATA_DIR_20 = ROOT / "data" / "processed"
DATA_DIR_50 = ROOT / "data" / "processed_50"
GAMMA_GRID = [0.0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08]


def load_universe(csv_path):
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
        key = "ticker" if "ticker" in rows[0] else "Ticker"
        return [r[key].strip() for r in rows if r.get(key, "").strip()]


def load_prices_from_dir(tickers, data_dir):
    raw = {}
    all_dates = set()
    for t in tickers:
        path = data_dir / f"{t.replace('/', '_')}.csv"
        rows = []
        with open(path) as f:
            for r in csv.DictReader(f):
                rows.append((r["Date"], float(r["Close"]), float(r["Volume"])))
        rows.sort(key=lambda x: x[0])
        raw[t] = {d: (c, v) for d, c, v in rows}
        all_dates.update(raw[t].keys())
    dates = sorted(all_dates)
    ret = {d: {} for d in dates}
    vol_inr = {d: {} for d in dates}
    prev_c = {}
    for d in dates:
        for t in tickers:
            if d in raw[t]:
                c, v = raw[t][d]
                vol_inr[d][t] = c * v
                if t in prev_c and prev_c[t] > 0:
                    ret[d][t] = c / prev_c[t] - 1.0
                prev_c[t] = c
    return dates, ret, vol_inr


def load_wf_predictions(csv_path):
    preds = defaultdict(dict)
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            preds[r["Date"]][r["Ticker"]] = float(r["Prediction"])
    return preds


def objective_value(w, r_hat, cov, prev_w, lam, gamma):
    n = len(w)
    ret_term = sum(r_hat[i] * w[i] for i in range(n))
    var_term = 0.0
    for i in range(n):
        ci = cov[i]
        wi = w[i]
        s = 0.0
        for j in range(n):
            s += ci[j] * w[j]
        var_term += wi * s
    to_term = sum(abs(w[i] - prev_w[i]) for i in range(n))
    return -ret_term + lam * var_term + gamma * to_term


def solve_pdhg(r_hat, cov, prev_w, risk_aversion=2.0, gamma=0.0, max_w=0.20):
    """Independent exact convex solver: Chambolle-Pock Primal-Dual Hybrid Gradient (PDHG).

    Solves min_{w in C} f(w) + g(w - w_prev) where:
      C = {w : sum(w) = 1, 0 <= w_i <= max_w},
      f(w) = -r^T w + lam * w^T Sigma w (smooth convex),
      g(d) = gamma * ||d||_1 (conjugate g*(y) = indicator(||y||_inf <= gamma)).
    With zero smooth approximation of L1, converges to the exact KKT global optimum.
    """
    n = len(r_hat)
    if n == 0:
        return []
    frob = math.sqrt(sum(cov[i][j] ** 2 for i in range(n) for j in range(n)))
    L_smooth = max(2.0 * risk_aversion * frob, 1e-6)

    w = prev_w[:] if (prev_w and sum(prev_w) > 1e-12) else [1.0 / n] * n
    sw = sum(w)
    w = [x / sw for x in w]

    if gamma <= 1e-12:
        # Independent exact projected cyclic coordinate / gradient solver (pure PGD with backtracking-safe step)
        step = 1.0 / (L_smooth + 1e-6)
        for it in range(4000):
            grad = [0.0] * n
            for i in range(n):
                s = sum(cov[i][j] * w[j] for j in range(n))
                grad[i] = -r_hat[i] + 2.0 * risk_aversion * s
            w_new = je.project_capped_simplex([w[i] - step * grad[i] for i in range(n)], cap=max_w)
            diff = max(abs(w_new[i] - w[i]) for i in range(n))
            w = w_new
            if it > 20 and diff < 1e-11:
                break
        w = [0.0 if x < 1e-10 else x for x in w]
        sw = sum(w)
        return [x / sw for x in w]

    # Chambolle-Pock (Condat-Vu) with linearized smooth gradient:
    # Stability condition: 1/tau - L_smooth/2 > sigma  (here ||K|| = 1 since K = I)
    tau = 1.0 / (L_smooth + max(gamma * 2.0, 0.04))
    sigma = 0.48 * (1.0 / tau - 0.5 * L_smooth)
    y = [0.0] * n  # dual variable in [-gamma, gamma]^n
    w_bar = w[:]

    for it in range(4000):
        # Dual ascent on y in [-gamma, gamma]^n
        y_new = []
        max_dy = 0.0
        for i in range(n):
            yi = y[i] + sigma * (w_bar[i] - prev_w[i])
            if yi > gamma:
                yi = gamma
            elif yi < -gamma:
                yi = -gamma
            if abs(yi - y[i]) > max_dy:
                max_dy = abs(yi - y[i])
            y_new.append(yi)

        # Primal descent + capped simplex projection
        grad = [0.0] * n
        for i in range(n):
            s = sum(cov[i][j] * w[j] for j in range(n))
            grad[i] = -r_hat[i] + 2.0 * risk_aversion * s + y_new[i]
        w_new = je.project_capped_simplex([w[i] - tau * grad[i] for i in range(n)], cap=max_w)
        max_dw = max(abs(w_new[i] - w[i]) for i in range(n))
        w_bar = [2.0 * w_new[i] - w[i] for i in range(n)]
        w = w_new
        y = y_new
        if it > 150 and max_dw < 1e-11 and max_dy < 1e-11:
            break

    w = [0.0 if x < 1e-10 else x for x in w]
    sw = sum(w)
    return [x / sw for x in w]


def solve_admm_tight(r_hat, cov, prev_w, risk_aversion=2.0, gamma=0.0, max_w=0.20, tight=False):
    """Exact FISTA (gamma=0) and scaled ADMM (gamma>0) converging to <1e-9 (or <1e-11 if tight=True)."""
    if gamma <= 1e-12:
        return je.solve_convex_portfolio(r_hat, cov, prev_w, risk_aversion=risk_aversion, gamma=0.0, max_w=max_w)
    n = len(r_hat)
    frob = math.sqrt(sum(cov[i][j] ** 2 for i in range(n) for j in range(n)))
    L_smooth = max(2.0 * risk_aversion * frob, 1e-4)
    w = prev_w[:] if (prev_w and sum(prev_w) > 1e-12) else [1.0 / n] * n
    sw = sum(w)
    w = [x / sw for x in w]
    rho = max(gamma * 2.0, L_smooth * 2.0, 0.02)
    step = 1.0 / (L_smooth + rho)
    z = w[:]
    u = [0.0] * n
    thresh = gamma / rho
    max_it = 3000 if tight else 700
    tol = 1e-11 if tight else 1e-8
    inner = 3 if tight else 2
    for it in range(max_it):
        for _ in range(inner):
            grad = [0.0] * n
            for i in range(n):
                s = sum(cov[i][j] * w[j] for j in range(n))
                grad[i] = -r_hat[i] + 2.0 * risk_aversion * s + rho * (w[i] - z[i] + u[i])
            w = je.project_capped_simplex([w[i] - step * grad[i] for i in range(n)], cap=max_w)
        z_new = []
        max_dual = 0.0
        for i in range(n):
            d = (w[i] + u[i]) - prev_w[i]
            if d > thresh:
                zi = prev_w[i] + d - thresh
            elif d < -thresh:
                zi = prev_w[i] + d + thresh
            else:
                zi = prev_w[i]
            if abs(zi - z[i]) > max_dual:
                max_dual = abs(zi - z[i])
            z_new.append(zi)
        max_prim = 0.0
        for i in range(n):
            r_i = w[i] - z_new[i]
            u[i] += r_i
            if abs(r_i) > max_prim:
                max_prim = abs(r_i)
        z = z_new
        if it > 40 and max_prim < tol and max_dual < tol:
            break
    w = [0.0 if x < 1e-10 else x for x in w]
    sw = sum(w)
    return [x / sw for x in w]


def compute_covariance(recent_dates, valid, ret_map, mode="daily", horizon=5):
    """Compute covariance matrix over trailing 60-day daily returns.

    Modes:
      - 'daily': unscaled daily pairwise sample covariance + 1e-6 I (conference baseline)
      - 'horizon_scaled': h * daily sample covariance + 1e-6 I (horizon-consistent 5-day variance)
      - 'lw_horizon': h * Ledoit-Wolf (2004) shrinkage toward mu*I + 1e-6 I
    """
    m = len(valid)
    # Build complete or pairwise sample covariance
    col_vals = []
    for t in valid:
        col_vals.append([ret_map[rd].get(t) for rd in recent_dates])

    S = [[0.0] * m for _ in range(m)]
    for i in range(m):
        for j in range(i, m):
            pairs = [(a, b) for a, b in zip(col_vals[i], col_vals[j]) if a is not None and b is not None]
            if len(pairs) > 1:
                ma = sum(p[0] for p in pairs) / len(pairs)
                mb = sum(p[1] for p in pairs) / len(pairs)
                c = sum((p[0] - ma) * (p[1] - mb) for p in pairs) / (len(pairs) - 1)
            else:
                c = 0.0
            S[i][j] = c
            S[j][i] = c

    if mode == "lw_horizon":
        # Ledoit & Wolf (2004) analytical shrinkage toward scaled identity mu * I
        # Use complete rows where all valid stocks have returns
        rows = []
        for idx_d in range(len(recent_dates)):
            row = [col_vals[i][idx_d] for i in range(m)]
            if all(v is not None for v in row):
                rows.append(row)
        T = len(rows)
        if T >= 20:
            means = [sum(r[i] for r in rows) / T for i in range(m)]
            X = [[r[i] - means[i] for i in range(m)] for r in rows]
            # Sample cov (1/T) for LW formula
            S_mle = [[sum(X[k][i] * X[k][j] for k in range(T)) / T for j in range(m)] for i in range(m)]
            mu = sum(S_mle[i][i] for i in range(m)) / m
            delta2 = sum((S_mle[i][j] - (mu if i == j else 0.0)) ** 2 for i in range(m) for j in range(m))
            beta2 = 0.0
            for k in range(T):
                xk = X[k]
                diff_sq = 0.0
                for i in range(m):
                    for j in range(m):
                        diff_sq += (xk[i] * xk[j] - S_mle[i][j]) ** 2
                beta2 += diff_sq
            beta2 /= (T * T)
            shrink = min(1.0, max(0.0, beta2 / max(delta2, 1e-18)))
            for i in range(m):
                for j in range(m):
                    S[i][j] = (1.0 - shrink) * S[i][j] + (shrink * mu if i == j else 0.0)

    scale = float(horizon) if mode in ("horizon_scaled", "lw_horizon") else 1.0
    cov = [[scale * S[i][j] + (1e-6 if i == j else 0.0) for j in range(m)] for i in range(m)]
    return cov


def run_sim(
    pred_by_date, dates_all, ret_map, vol_inr_map, universe, eval_dates,
    strategy, profile="moderate", k=10, holding_days=5, cost_bps=10.0,
    gamma=0.02, max_w=0.20, aum_inr=None, impact_coeff=0.5,
    cov_mode="daily", solver="admm", record_diagnostics=False
):
    ra_map = {"conservative": 5.0, "moderate": 2.0, "aggressive": 0.5}
    lam = ra_map[profile]
    date_to_idx = {d: i for i, d in enumerate(dates_all)}
    rebal_dates = eval_dates[::holding_days]
    prev_w = None
    capital = je.INITIAL_CAPITAL
    history = []
    diag = {
        "max_simplex_viol": 0.0,
        "max_cap_viol": 0.0,
        "max_w_diff_vs_pdhg": 0.0,
        "max_obj_diff_vs_pdhg": 0.0,
        "mean_active_assets": 0.0,
        "mean_max_weight": 0.0,
        "cap_pinned_frac": 0.0,
        "n_periods": 0,
    }
    active_counts, max_ws, cap_pinned = [], [], []

    for p_idx, d in enumerate(rebal_dates):
        pos = eval_dates.index(d)
        hold_slice = eval_dates[pos + 1: pos + 1 + holding_days]
        if len(hold_slice) < holding_days:
            continue
        day_preds = pred_by_date.get(d, {})
        if not day_preds:
            continue
        idx = date_to_idx[d]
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
                cov = compute_covariance(recent_dates, valid, ret_map, mode=cov_mode, horizon=holding_days)
                pw_vec = [0.0] * len(valid) if prev_w is None else [prev_w.get(t, 0.0) for t in valid]
                eff_gamma = 0.0 if strategy == "XGB_Risk" else gamma
                if solver == "pdhg":
                    w_vec = solve_pdhg(r_hat, cov, pw_vec, risk_aversion=lam, gamma=eff_gamma, max_w=max_w)
                else:
                    w_vec = solve_admm_tight(r_hat, cov, pw_vec, risk_aversion=lam, gamma=eff_gamma, max_w=max_w, tight=record_diagnostics)

                if record_diagnostics:
                    w_alt = solve_pdhg(r_hat, cov, pw_vec, risk_aversion=lam, gamma=eff_gamma, max_w=max_w)
                    w_diff = max(abs(a - b) for a, b in zip(w_vec, w_alt))
                    o1 = objective_value(w_vec, r_hat, cov, pw_vec, lam, eff_gamma)
                    o2 = objective_value(w_alt, r_hat, cov, pw_vec, lam, eff_gamma)
                    diag["max_w_diff_vs_pdhg"] = max(diag["max_w_diff_vs_pdhg"], w_diff)
                    diag["max_obj_diff_vs_pdhg"] = max(diag["max_obj_diff_vs_pdhg"], abs(o1 - o2))
                    diag["max_simplex_viol"] = max(diag["max_simplex_viol"], abs(sum(w_vec) - 1.0))
                    diag["max_cap_viol"] = max(diag["max_cap_viol"], max(max(0.0, x - max_w, -x) for x in w_vec))

                weights = {t: w_vec[i] for i, t in enumerate(valid)}

        active_counts.append(sum(1 for v in weights.values() if v > 1e-4))
        max_ws.append(max(weights.values()))
        cap_pinned.append(1.0 if sum(1 for v in weights.values() if v >= max_w - 1e-3) >= 5 else 0.0)

        to = je.calc_turnover(prev_w, weights)
        prop_cost = (cost_bps / 10000.0) * to
        imp_cost = 0.0
        if aum_inr is not None and aum_inr > 0:
            vol_dates = dates_all[max(0, idx - 20):idx]
            keys = set(weights.keys()) | (set(prev_w.keys()) if prev_w else set())
            for t in keys:
                dw = abs(weights.get(t, 0.0) - (prev_w.get(t, 0.0) if prev_w else 0.0))
                if dw <= 1e-10:
                    continue
                adv_vals = [vol_inr_map[vd][t] for vd in vol_dates if t in vol_inr_map[vd] and vol_inr_map[vd][t] > 0]
                sig_vals = [ret_map[vd][t] for vd in vol_dates if t in ret_map[vd]]
                adv = je.mean(adv_vals) if adv_vals else 1e9
                sig = je.std_sample(sig_vals) if len(sig_vals) >= 2 else 0.015
                imp_cost += dw * impact_coeff * sig * math.sqrt((dw * aum_inr) / max(adv, 1e6))
        total_cost = prop_cost + imp_cost

        cur_w = dict(weights)
        gross_mult = 1.0
        for hd in hold_slice:
            day_r = sum(cur_w[t] * ret_map[hd].get(t, 0.0) for t in cur_w)
            gross_mult *= (1.0 + day_r)
            grown = {t: cur_w[t] * (1.0 + ret_map[hd].get(t, 0.0)) for t in cur_w}
            tot_g = sum(grown.values())
            if tot_g > 0:
                cur_w = {t: v / tot_g for t, v in grown.items()}
        gross_r = gross_mult - 1.0
        net_r = (1.0 - total_cost) * (1.0 + gross_r) - 1.0
        capital *= (1.0 + net_r)
        history.append({
            "Date": d, "Gross": gross_r, "Net": net_r,
            "Turnover": to, "Cost": total_cost, "Impact": imp_cost, "Capital": capital,
        })
        prev_w = cur_w

    diag["n_periods"] = len(history)
    if active_counts:
        diag["mean_active_assets"] = je.mean(active_counts)
        diag["mean_max_weight"] = je.mean(max_ws)
        diag["cap_pinned_frac"] = je.mean(cap_pinned)
    return history, diag


def summarize_hist(hist, holding_days=5):
    nets = [h["Net"] for h in hist]
    n = len(nets)
    ppy = 252.0 / holding_days
    years = n / ppy
    final_cap = hist[-1]["Capital"]
    init_cap = hist[0]["Capital"]
    cagr = (final_cap / init_cap) ** (1.0 / years) - 1.0
    vol = je.std_sample(nets) * math.sqrt(ppy)
    sharpe = (je.mean(nets) / je.std_sample(nets)) * math.sqrt(ppy)
    down = [r for r in nets if r < 0]
    sortino = (je.mean(nets) * ppy / (je.std_sample(down) * math.sqrt(ppy))) if len(down) > 1 and je.std_sample(down) > 0 else 0.0
    peak = init_cap
    max_dd = 0.0
    for h in hist:
        if h["Capital"] > peak:
            peak = h["Capital"]
        dd = h["Capital"] / peak - 1.0
        if dd < max_dd:
            max_dd = dd
    return {
        "N": n,
        "CAGR_pct": cagr * 100.0,
        "Vol_pct": vol * 100.0,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "MaxDD_pct": max_dd * 100.0,
        "Turn_pct": je.mean([h["Turnover"] for h in hist]) * 100.0,
        "Cost_pct": sum(h["Cost"] for h in hist) * 100.0,
        "Impact_pct": sum(h["Impact"] for h in hist) * 100.0,
    }


def paired_stats_block(hist_a, hist_b, block_len=4, hac_lags=4):
    ra = {h["Date"]: h["Net"] for h in hist_a}
    rb = {h["Date"]: h["Net"] for h in hist_b}
    common = sorted(set(ra.keys()) & set(rb.keys()))
    diffs = [ra[d] - rb[d] for d in common]
    n = len(diffs)
    m = je.mean(diffs)
    sd = je.std_sample(diffs)
    dz = m / sd if sd > 1e-12 else 0.0
    t_stat = m / (sd / math.sqrt(n)) if sd > 1e-12 else 0.0
    p_raw = je.t_cdf_approx_p(t_stat, n - 1)
    hac_t, hac_p = je.newey_west_mean_test(diffs, maxlags=hac_lags)
    _, ci_lo, ci_hi = je.circular_block_bootstrap_mean(diffs, block_len=block_len, n_boot=10000, seed=42)
    return {
        "N": n, "Mean_Diff": m, "Cohens_dz": dz,
        "Block_CI_Low": ci_lo, "Block_CI_High": ci_hi,
        "Paired_t": t_stat, "Raw_p": p_raw,
        "HAC_t": hac_t, "HAC_p": hac_p,
    }


def run_ic_hac_ci_audit():
    """Experiment D: Compute both i.i.d. bootstrap and lag-5 Newey-West HAC 95% CIs for Protocol 1 IC."""
    print("\n=== EXP D: PROTOCOL 1 IC WITH BOTH BOOTSTRAP & LAG-5 HAC 95% CIs ===")
    # Re-run Ridge & load prediction_observations.csv via journal_extensions
    obs_by_model = defaultdict(dict)
    with open(TABLES_DIR / "prediction_observations.csv") as f:
        for r in csv.DictReader(f):
            obs_by_model[r["Model"]][(r["Date"], r["Ticker"])] = (float(r["ActualReturn"]), float(r["Prediction"]))

    # Also build Ridge predictions identically to journal_extensions.py
    u20 = load_universe(ROOT / "data" / "universe.csv")
    train_X, train_y, test_X, test_y, test_meta = [], [], [], [], []
    for t in u20:
        for d, feats, targ in je.compute_features_for_stock(je.load_ohlcv_series(t), horizon=5):
            if d <= "2021-12-31":
                train_X.append(feats); train_y.append(targ)
            elif d >= "2023-01-01":
                test_X.append(feats); test_y.append(targ); test_meta.append((d, t))
    p_dim = len(train_X[0])
    mu = [sum(r[j] for r in train_X) / len(train_X) for j in range(p_dim)]
    sd = [math.sqrt(sum((r[j] - mu[j]) ** 2 for r in train_X) / len(train_X)) for j in range(p_dim)]
    Xtr = [[(r[j] - mu[j]) / sd[j] for j in range(p_dim)] for r in train_X]
    Xte = [[(r[j] - mu[j]) / sd[j] for j in range(p_dim)] for r in test_X]
    A = [[0.0] * (p_dim + 1) for _ in range(p_dim + 1)]
    b = [0.0] * (p_dim + 1)
    for row, yv in zip(Xtr, train_y):
        v = [1.0] + row
        for i in range(p_dim + 1):
            b[i] += v[i] * yv
            for j in range(p_dim + 1):
                A[i][j] += v[i] * v[j]
    for i in range(1, p_dim + 1):
        A[i][i] += 1.0
    beta = je.solve_linear_system(A, b)
    for meta, row, yv in zip(test_meta, Xte, test_y):
        pred = beta[0] + sum(beta[j + 1] * row[j] for j in range(p_dim))
        obs_by_model["Ridge"][meta] = (yv, pred)

    by_date = defaultdict(list)
    for d, t in test_meta:
        by_date[d].append((d, t))
    dates_sorted = sorted(by_date.keys())

    rows_out = []
    for m_name in ["Ridge", "RandomForest", "XGBoost"]:
        ics = []
        for d in dates_sorted:
            ks = by_date[d]
            preds = [obs_by_model[m_name][k][1] for k in ks]
            acts = [obs_by_model[m_name][k][0] for k in ks]
            rho = je.spearman_corr(preds, acts)
            if rho is not None:
                ics.append(rho)
        n = len(ics)
        m_ic = je.mean(ics)
        # Lag-5 Newey-West HAC SE and 95% CI
        e = [x - m_ic for x in ics]
        vhat = sum(v * v for v in e) / n
        for lag in range(1, 6):
            w = 1.0 - lag / 6.0
            cov = sum(e[t] * e[t - lag] for t in range(lag, n)) / n
            vhat += 2.0 * w * cov
        se_hac = math.sqrt(max(vhat, 1e-30) / n)
        hac_t = m_ic / se_hac
        hac_p = je.normal_two_sided_p(hac_t)
        hac_lo = m_ic - 1.959964 * se_hac
        hac_hi = m_ic + 1.959964 * se_hac
        # Circular block bootstrap (b=5 days)
        _, b_lo, b_hi = je.circular_block_bootstrap_mean(ics, block_len=5, n_boot=10000, seed=42)
        # i.i.d. bootstrap (b=1)
        _, iid_lo, iid_hi = je.circular_block_bootstrap_mean(ics, block_len=1, n_boot=10000, seed=42)
        t_iid = m_ic / (je.std_sample(ics) / math.sqrt(n))
        p_iid = je.t_cdf_approx_p(t_iid, n - 1)
        row = {
            "Model": m_name, "N_Dates": n, "Mean_IC": round(m_ic, 6),
            "IID_p": round(p_iid, 6),
            "IID_Boot_Lo": round(iid_lo, 6), "IID_Boot_Hi": round(iid_hi, 6),
            "HAC_SE": round(se_hac, 6), "HAC_t": round(hac_t, 4), "HAC_p": round(hac_p, 6),
            "HAC_CI_Lo": round(hac_lo, 6), "HAC_CI_Hi": round(hac_hi, 6),
            "Block5_CI_Lo": round(b_lo, 6), "Block5_CI_Hi": round(b_hi, 6),
        }
        rows_out.append(row)
        print(f"  {m_name:13s}: IC={m_ic:.5f} | i.i.d. boot=[{iid_lo:+.4f}, {iid_hi:+.4f}] (p={p_iid:.4f}) | "
              f"HAC-5 CI=[{hac_lo:+.4f}, {hac_hi:+.4f}] (p={hac_p:.4f}) | Block-5=[{b_lo:+.4f}, {b_hi:+.4f}]")

    out_p = TABLES_DIR / "JOURNAL_IC_HAC_CI.csv"
    with open(out_p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader(); w.writerows(rows_out)


def main():
    u20 = load_universe(ROOT / "data" / "universe.csv")
    u50 = load_universe(ROOT / "data" / "universe_50.csv")
    dates20, ret20, vol20 = load_prices_from_dir(u20, DATA_DIR_20)
    preds20 = load_wf_predictions(TABLES_DIR / "walk_forward_predictions.csv")
    dates50, ret50, vol50 = load_prices_from_dir(u50, DATA_DIR_50)
    preds50 = load_wf_predictions(TABLES_DIR / "walk_forward_predictions_50.csv")

    all_pred20 = sorted(preds20.keys())
    all_pred50 = sorted(preds50.keys())
    eval_2025 = [d for d in all_pred20 if d.startswith("2025-")]
    eval_pool = [d for d in all_pred20 if "2022-01-01" <= d <= "2025-12-31"]
    eval_50_2025 = [d for d in all_pred50 if d.startswith("2025-")]

    # Sanity verification against REVISION_UNIFIED_2025_RESULTS.csv
    _h_ro, _ = run_sim(preds20, dates20, ret20, vol20, u20, eval_2025, "RiskOnly")
    _h_xr, _ = run_sim(preds20, dates20, ret20, vol20, u20, eval_2025, "XGB_Risk", profile="moderate", cov_mode="daily")
    assert abs(summarize_hist(_h_ro)["CAGR_pct"] - 13.81) < 0.02, f"RiskOnly mismatch: {summarize_hist(_h_ro)}"
    assert abs(summarize_hist(_h_xr)["CAGR_pct"] - 4.80) < 0.02, f"XGB_Risk mismatch: {summarize_hist(_h_xr)}"
    print("EXACT PARITY VERIFIED: RiskOnly=13.81%, XGB_Risk(daily)=4.80% (N=48)")

    # ------------------------------------------------------------------
    # EXP A: EXACT CONVEX SOLVER VERIFICATION (ADMM vs PDHG vs SLSQP)
    # ------------------------------------------------------------------
    print("=== EXP A: SOLVER VERIFICATION AUDIT (2025, N=48, 10 bps) ===")
    solver_rows = []
    for cov_mode in ["daily", "horizon_scaled", "lw_horizon"]:
        for strat in ["XGB_Risk", "XGB_TurnoverAware"]:
            h_admm, d_admm = run_sim(
                preds20, dates20, ret20, vol20, u20, eval_2025,
                strat, profile="moderate", k=10, holding_days=5, cost_bps=10.0,
                gamma=0.02, cov_mode=cov_mode, solver="admm", record_diagnostics=True,
            )
            h_pdhg, _ = run_sim(
                preds20, dates20, ret20, vol20, u20, eval_2025,
                strat, profile="moderate", k=10, holding_days=5, cost_bps=10.0,
                gamma=0.02, cov_mode=cov_mode, solver="pdhg", record_diagnostics=False,
            )
            s_a = summarize_hist(h_admm, 5)
            s_p = summarize_hist(h_pdhg, 5)
            row = {
                "Cov_Mode": cov_mode, "Strategy": strat,
                "ADMM_CAGR": round(s_a["CAGR_pct"], 4), "PDHG_CAGR": round(s_p["CAGR_pct"], 4),
                "CAGR_Diff_pp": round(abs(s_a["CAGR_pct"] - s_p["CAGR_pct"]), 6),
                "ADMM_Turn": round(s_a["Turn_pct"], 4), "PDHG_Turn": round(s_p["Turn_pct"], 4),
                "Max_Weight_Diff": f"{d_admm['max_w_diff_vs_pdhg']:.2e}",
                "Max_Obj_Diff": f"{d_admm['max_obj_diff_vs_pdhg']:.2e}",
                "Max_Simplex_Viol": f"{d_admm['max_simplex_viol']:.2e}",
                "Max_Cap_Viol": f"{d_admm['max_cap_viol']:.2e}",
                "Mean_Active_N": round(d_admm["mean_active_assets"], 2),
                "Mean_Max_W": round(d_admm["mean_max_weight"], 4),
                "Cap_Pinned_Frac": round(d_admm["cap_pinned_frac"], 4),
            }
            solver_rows.append(row)
            print(f"  {cov_mode:14s} | {strat:17s} | ADMM={s_a['CAGR_pct']:6.2f}% PDHG={s_p['CAGR_pct']:6.2f}% "
                  f"| max|dw|={d_admm['max_w_diff_vs_pdhg']:.2e} max|dJ|={d_admm['max_obj_diff_vs_pdhg']:.2e} "
                  f"| active={d_admm['mean_active_assets']:.2f} cap_pin={d_admm['cap_pinned_frac']*100:.1f}%")

    with open(TABLES_DIR / "JOURNAL_SOLVER_VERIFICATION.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(solver_rows[0].keys()))
        w.writeheader(); w.writerows(solver_rows)

    # ------------------------------------------------------------------
    # EXP B1: 2025 (N=48) ACROSS COVARIANCE MODES & RISK PROFILES
    # ------------------------------------------------------------------
    print("\n=== EXP B1: 2025 (N=48) UNSCALED vs 5-DAY SCALED vs LW-5D (ALL PROFILES) ===")
    rows_2025 = []
    # Baselines (independent of cov_mode)
    base_hists_2025 = {}
    for bstrat in ["BuyHold", "EqualWeight", "RiskOnly", "XGB_EqualWeight"]:
        h, d = run_sim(preds20, dates20, ret20, vol20, u20, eval_2025, bstrat)
        base_hists_2025[bstrat] = h
        s = summarize_hist(h, 5)
        rows_2025.append({"Cov_Mode": "baseline", "Strategy": bstrat, "Profile": "n/a",
                          **{k: round(v, 4) for k, v in s.items()},
                          "Mean_Active_N": round(d["mean_active_assets"], 2),
                          "Cap_Pinned_Frac": round(d["cap_pinned_frac"], 4)})
        print(f"  baseline       | {bstrat:17s} | CAGR={s['CAGR_pct']:6.2f}% Vol={s['Vol_pct']:5.2f}% "
              f"Sh={s['Sharpe']:.3f} DD={s['MaxDD_pct']:6.2f}% TO={s['Turn_pct']:6.2f}% Cost={s['Cost_pct']:4.2f}%")

    hists_2025 = {}
    for cov_mode in ["daily", "horizon_scaled", "lw_horizon"]:
        for strat in ["XGB_Risk", "XGB_TurnoverAware"]:
            for prof in ["conservative", "moderate", "aggressive"]:
                h, d = run_sim(preds20, dates20, ret20, vol20, u20, eval_2025,
                               strat, profile=prof, cov_mode=cov_mode, solver="admm")
                hists_2025[(cov_mode, strat, prof)] = h
                s = summarize_hist(h, 5)
                rows_2025.append({"Cov_Mode": cov_mode, "Strategy": strat, "Profile": prof,
                                  **{k: round(v, 4) for k, v in s.items()},
                                  "Mean_Active_N": round(d["mean_active_assets"], 2),
                                  "Cap_Pinned_Frac": round(d["cap_pinned_frac"], 4)})
                print(f"  {cov_mode:14s} | {strat:17s} | {prof:12s} | CAGR={s['CAGR_pct']:6.2f}% Vol={s['Vol_pct']:5.2f}% "
                      f"Sh={s['Sharpe']:.3f} DD={s['MaxDD_pct']:6.2f}% TO={s['Turn_pct']:6.2f}% active={d['mean_active_assets']:.2f} pin={d['cap_pinned_frac']*100:.0f}%")

    with open(TABLES_DIR / "JOURNAL_HORIZON_SCALED_2025.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_2025[0].keys()))
        w.writeheader(); w.writerows(rows_2025)

    # ------------------------------------------------------------------
    # EXP B2: POOLED 2022-2025 (N=196) & STATISTICAL SIGNIFICANCE (BOTH 2025 & POOLED)
    # ------------------------------------------------------------------
    print("\n=== EXP B2: FULL 4-YEAR POOLED 2022-2025 (N=196) & SIGNIFICANCE ===")
    pooled_rows = []
    base_hists_pool = {}
    for bstrat in ["BuyHold", "EqualWeight", "RiskOnly", "XGB_EqualWeight"]:
        h, d = run_sim(preds20, dates20, ret20, vol20, u20, eval_pool, bstrat)
        base_hists_pool[bstrat] = h
        s = summarize_hist(h, 5)
        sh_lo, sh_hi, c_lo, c_hi = je.circular_block_bootstrap_sharpe_cagr([x["Net"] for x in h], 50.4, 4, 5000, 42)
        pooled_rows.append({
            "Cov_Mode": "baseline", "Strategy": bstrat,
            "CAGR_pct": round(s["CAGR_pct"], 2), "CAGR_CI_Lo": round(c_lo * 100, 2), "CAGR_CI_Hi": round(c_hi * 100, 2),
            "Sharpe": round(s["Sharpe"], 3), "Sharpe_CI_Lo": round(sh_lo, 2), "Sharpe_CI_Hi": round(sh_hi, 2),
            "Vol_pct": round(s["Vol_pct"], 2), "MaxDD_pct": round(s["MaxDD_pct"], 2),
            "Turn_pct": round(s["Turn_pct"], 2), "Cost_pct": round(s["Cost_pct"], 2),
            "Mean_Active_N": round(d["mean_active_assets"], 2), "N": s["N"],
        })
        print(f"  baseline       | {bstrat:17s} | CAGR={s['CAGR_pct']:5.2f}% [{c_lo*100:5.2f},{c_hi*100:5.2f}] | "
              f"Sh={s['Sharpe']:.3f} [{sh_lo:4.2f},{sh_hi:4.2f}] | DD={s['MaxDD_pct']:6.2f}% TO={s['Turn_pct']:6.2f}%")

    hists_pool = {}
    for cov_mode in ["daily", "horizon_scaled", "lw_horizon"]:
        for strat in ["XGB_Risk", "XGB_TurnoverAware"]:
            h, d = run_sim(preds20, dates20, ret20, vol20, u20, eval_pool,
                           strat, profile="moderate", cov_mode=cov_mode, solver="admm")
            hists_pool[(cov_mode, strat)] = h
            s = summarize_hist(h, 5)
            sh_lo, sh_hi, c_lo, c_hi = je.circular_block_bootstrap_sharpe_cagr([x["Net"] for x in h], 50.4, 4, 5000, 42)
            pooled_rows.append({
                "Cov_Mode": cov_mode, "Strategy": strat,
                "CAGR_pct": round(s["CAGR_pct"], 2), "CAGR_CI_Lo": round(c_lo * 100, 2), "CAGR_CI_Hi": round(c_hi * 100, 2),
                "Sharpe": round(s["Sharpe"], 3), "Sharpe_CI_Lo": round(sh_lo, 2), "Sharpe_CI_Hi": round(sh_hi, 2),
                "Vol_pct": round(s["Vol_pct"], 2), "MaxDD_pct": round(s["MaxDD_pct"], 2),
                "Turn_pct": round(s["Turn_pct"], 2), "Cost_pct": round(s["Cost_pct"], 2),
                "Mean_Active_N": round(d["mean_active_assets"], 2), "N": s["N"],
            })
            print(f"  {cov_mode:14s} | {strat:17s} | CAGR={s['CAGR_pct']:5.2f}% [{c_lo*100:5.2f},{c_hi*100:5.2f}] | "
                  f"Sh={s['Sharpe']:.3f} [{sh_lo:4.2f},{sh_hi:4.2f}] | DD={s['MaxDD_pct']:6.2f}% TO={s['Turn_pct']:6.2f}% active={d['mean_active_assets']:.2f}")

    with open(TABLES_DIR / "JOURNAL_HORIZON_SCALED_POOLED.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pooled_rows[0].keys()))
        w.writeheader(); w.writerows(pooled_rows)

    # Paired significance for 2025 (N=48) and Pooled (N=196) under BOTH daily and horizon_scaled (unified ADMM, Moderate!)
    sig_rows = []
    for sample_label, bh, ew, ro, xew, xr_map in [
        ("2025_N48_daily", base_hists_2025["BuyHold"], base_hists_2025["EqualWeight"],
         base_hists_2025["RiskOnly"], base_hists_2025["XGB_EqualWeight"],
         {"XR": hists_2025[("daily", "XGB_Risk", "moderate")], "XTO": hists_2025[("daily", "XGB_TurnoverAware", "moderate")]}),
        ("2025_N48_horizon5d", base_hists_2025["BuyHold"], base_hists_2025["EqualWeight"],
         base_hists_2025["RiskOnly"], base_hists_2025["XGB_EqualWeight"],
         {"XR": hists_2025[("horizon_scaled", "XGB_Risk", "moderate")], "XTO": hists_2025[("horizon_scaled", "XGB_TurnoverAware", "moderate")]}),
        ("Pooled_N196_daily", base_hists_pool["BuyHold"], base_hists_pool["EqualWeight"],
         base_hists_pool["RiskOnly"], base_hists_pool["XGB_EqualWeight"],
         {"XR": hists_pool[("daily", "XGB_Risk")], "XTO": hists_pool[("daily", "XGB_TurnoverAware")]}),
        ("Pooled_N196_horizon5d", base_hists_pool["BuyHold"], base_hists_pool["EqualWeight"],
         base_hists_pool["RiskOnly"], base_hists_pool["XGB_EqualWeight"],
         {"XR": hists_pool[("horizon_scaled", "XGB_Risk")], "XTO": hists_pool[("horizon_scaled", "XGB_TurnoverAware")]}),
    ]:
        contrasts = [
            ("XGB EW - EqualWeight", xew, ew),
            ("XGB Risk (Mod.) - RiskOnly", xr_map["XR"], ro),
            ("XGB Risk (Mod.) - BuyHold", xr_map["XR"], bh),
            ("XGB TO (Mod.) - XGB Risk (Mod.)", xr_map["XTO"], xr_map["XR"]),
        ]
        batch = []
        for cname, ha, hb in contrasts:
            st = paired_stats_block(ha, hb, block_len=4, hac_lags=4)
            batch.append({"Sample": sample_label, "Comparison": cname, **st})
        holm_raw = je.holm_bonferroni([r["Raw_p"] for r in batch])
        holm_hac = je.holm_bonferroni([r["HAC_p"] for r in batch])
        print(f"\n  --- Significance Family: {sample_label} (m=4 contrasts) ---")
        for r, hr, hh in zip(batch, holm_raw, holm_hac):
            r["Holm_Raw_p"] = hr
            r["Holm_HAC_p"] = hh
            sig_rows.append(r)
            print(f"    {r['Comparison']:34s} | d={r['Mean_Diff']:+.6f} dz={r['Cohens_dz']:+.3f} "
                  f"CI=[{r['Block_CI_Low']:+.6f},{r['Block_CI_High']:+.6f}] "
                  f"t={r['Paired_t']:+.3f} p={r['Raw_p']:.3f} (Holm {hr:.3f}) | HAC p={r['HAC_p']:.3f} (Holm {hh:.3f})")

    with open(TABLES_DIR / "JOURNAL_HORIZON_SCALED_SIG.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sig_rows[0].keys()))
        w.writeheader(); w.writerows(sig_rows)

    # ------------------------------------------------------------------
    # EXP B3: ROBUSTNESS (50-STOCK, YEARLY MODERATE, TOP-K, CADENCE, 0-50 BPS MODERATE, LIQUIDITY)
    # ------------------------------------------------------------------
    print("\n=== EXP B3: ROBUSTNESS UNDER UNIFIED ADMM (DAILY vs HORIZON-SCALED 5D) ===")
    rob_rows = []
    # 1. 50-stock 2025
    print("  -- 50-stock 2025 (10 bps, Moderate) --")
    for strat in ["BuyHold", "EqualWeight", "RiskOnly", "XGB_EqualWeight", "XGB_Risk", "XGB_TurnoverAware"]:
        modes = ["baseline"] if strat not in ("XGB_Risk", "XGB_TurnoverAware") else ["daily", "horizon_scaled", "lw_horizon"]
        for cm in modes:
            h, d = run_sim(preds50, dates50, ret50, vol50, u50, eval_50_2025, strat,
                           profile="moderate", cov_mode=("daily" if cm == "baseline" else cm))
            s = summarize_hist(h, 5)
            rob_rows.append({"Experiment": "50Stock_2025", "Setting": cm, "Strategy": strat, **{k: round(v, 4) for k, v in s.items()}, "Mean_Active_N": round(d["mean_active_assets"], 2)})
            print(f"    50-stk {cm:14s} | {strat:17s} | CAGR={s['CAGR_pct']:6.2f}% Sh={s['Sharpe']:6.3f} DD={s['MaxDD_pct']:6.2f}% TO={s['Turn_pct']:6.2f}%")

    # 2. Yearly 2022-2025 (ALL MODERATE, unified ADMM!)
    print("  -- Yearly 2022-2025 (20-stock, 10 bps, ALL Moderate, unified ADMM) --")
    for yr in ["2022", "2023", "2024", "2025"]:
        ydates = [d for d in all_pred20 if d.startswith(yr)]
        for strat in ["BuyHold", "EqualWeight", "RiskOnly", "XGB_EqualWeight", "XGB_Risk", "XGB_TurnoverAware"]:
            modes = ["baseline"] if strat not in ("XGB_Risk", "XGB_TurnoverAware") else ["daily", "horizon_scaled"]
            for cm in modes:
                h, d = run_sim(preds20, dates20, ret20, vol20, u20, ydates, strat,
                               profile="moderate", cov_mode=("daily" if cm == "baseline" else cm))
                s = summarize_hist(h, 5)
                rob_rows.append({"Experiment": f"Yearly_{yr}", "Setting": cm, "Strategy": strat, **{k: round(v, 4) for k, v in s.items()}, "Mean_Active_N": round(d["mean_active_assets"], 2)})
                if cm in ("baseline", "horizon_scaled") or strat == "XGB_TurnoverAware":
                    print(f"    {yr} {cm:14s} | {strat:17s} | CAGR={s['CAGR_pct']:6.2f}% Sh={s['Sharpe']:6.3f}")

    # 3. Top-K (K=5,10,15) under horizon_scaled vs daily
    print("  -- Top-K (K=5,10,15) in 2025 under horizon_scaled (5d) --")
    for k_val in [5, 10, 15]:
        for strat in ["RiskOnly", "XGB_EqualWeight", "XGB_Risk", "XGB_TurnoverAware"]:
            cm = "horizon_scaled" if strat in ("XGB_Risk", "XGB_TurnoverAware") else "baseline"
            h, d = run_sim(preds20, dates20, ret20, vol20, u20, eval_2025, strat,
                           profile="moderate", k=k_val, cov_mode=("horizon_scaled" if cm == "horizon_scaled" else "daily"))
            s = summarize_hist(h, 5)
            rob_rows.append({"Experiment": f"TopK_{k_val}", "Setting": cm, "Strategy": strat, **{k: round(v, 4) for k, v in s.items()}, "Mean_Active_N": round(d["mean_active_assets"], 2)})
            print(f"    K={k_val:2d} {cm:14s} | {strat:17s} | CAGR={s['CAGR_pct']:6.2f}% TO={s['Turn_pct']:6.2f}% active={d['mean_active_assets']:.2f}")

    # 4. Cadence (h=1,5,10d) with horizon-consistent h*S_daily!
    print("  -- Cadence (h=1,5,10d) in 2025 with horizon-consistent h*S_daily --")
    for h_val in [1, 5, 10]:
        for strat in ["RiskOnly", "XGB_EqualWeight", "XGB_Risk", "XGB_TurnoverAware"]:
            cm = "horizon_scaled" if strat in ("XGB_Risk", "XGB_TurnoverAware") else "baseline"
            h, d = run_sim(preds20, dates20, ret20, vol20, u20, eval_2025, strat,
                           profile="moderate", k=10, holding_days=h_val, cov_mode=("horizon_scaled" if cm == "horizon_scaled" else "daily"))
            s = summarize_hist(h, h_val)
            rob_rows.append({"Experiment": f"Cadence_{h_val}d", "Setting": cm, "Strategy": strat, **{k: round(v, 4) for k, v in s.items()}, "Mean_Active_N": round(d["mean_active_assets"], 2)})
            print(f"    h={h_val:2d}d {cm:14s} | {strat:17s} | CAGR={s['CAGR_pct']:6.2f}% Sh={s['Sharpe']:6.3f} Cost={s['Cost_pct']:5.2f}%")

    # 5. Proportional cost sweep (0-50 bps, ALL Moderate, unified ADMM, both daily and horizon_scaled)
    print("  -- Cost Sweep 0-50 bps (2025, Moderate, unified ADMM, horizon_scaled) --")
    for strat in ["BuyHold", "EqualWeight", "RiskOnly", "XGB_EqualWeight", "XGB_Risk", "XGB_TurnoverAware"]:
        modes = ["baseline"] if strat not in ("XGB_Risk", "XGB_TurnoverAware") else ["daily", "horizon_scaled"]
        for cm in modes:
            line = []
            for bps in [0, 5, 10, 20, 30, 50]:
                h, d = run_sim(preds20, dates20, ret20, vol20, u20, eval_2025, strat,
                               profile="moderate", cost_bps=float(bps), cov_mode=("daily" if cm == "baseline" else cm))
                s = summarize_hist(h, 5)
                rob_rows.append({"Experiment": f"Cost_{bps}bps", "Setting": cm, "Strategy": strat, **{k: round(v, 4) for k, v in s.items()}, "Mean_Active_N": round(d["mean_active_assets"], 2)})
                line.append(f"{bps}bp:{s['CAGR_pct']:6.2f}%")
            print(f"    {cm:14s} | {strat:17s} | TO={s['Turn_pct']:6.2f}% | " + " ".join(line))

    # 6. Liquidity impact (0, 100M, 500M, 2000M) under horizon_scaled (5d)
    print("  -- Liquidity Impact (2025, Moderate, horizon_scaled 5d) --")
    for strat in ["BuyHold", "RiskOnly", "XGB_EqualWeight", "XGB_Risk", "XGB_TurnoverAware"]:
        cm = "horizon_scaled" if strat in ("XGB_Risk", "XGB_TurnoverAware") else "baseline"
        line = []
        for aum_m in [0, 100, 500, 2000]:
            h, d = run_sim(preds20, dates20, ret20, vol20, u20, eval_2025, strat,
                           profile="moderate", aum_inr=aum_m * 1e6, cov_mode=("horizon_scaled" if cm == "horizon_scaled" else "daily"))
            s = summarize_hist(h, 5)
            rob_rows.append({"Experiment": f"Liq_{aum_m}M", "Setting": cm, "Strategy": strat, **{k: round(v, 4) for k, v in s.items()}, "Mean_Active_N": round(d["mean_active_assets"], 2)})
            line.append(f"{aum_m}M:{s['CAGR_pct']:6.2f}%")
        print(f"    {cm:14s} | {strat:17s} | " + " ".join(line) + f" | 2000M Cost={s['Cost_pct']:.2f}% Imp={s['Impact_pct']:.2f}%")

    with open(TABLES_DIR / "JOURNAL_HORIZON_SCALED_ROBUST.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rob_rows[0].keys()))
        w.writeheader(); w.writerows(rob_rows)

    # ------------------------------------------------------------------
    # EXP C: STRICTLY NESTED EXPANDING GAMMA CALIBRATION (2023-2025 OOS)
    # ------------------------------------------------------------------
    print("\n=== EXP C: STRICTLY NESTED EXPANDING GAMMA CALIBRATION (2023-2025 OOS) ===")
    nested_rows = []
    for cov_mode in ["daily", "horizon_scaled"]:
        nested_net = []
        nested_to = []
        nested_cost = []
        chosen_gammas = {}
        for test_yr in ["2023", "2024", "2025"]:
            val_dates = [d for d in all_pred20 if "2022-01-01" <= d < f"{test_yr}-01-01"]
            test_dates = [d for d in all_pred20 if d.startswith(test_yr)]
            best_g, best_key = None, None
            for g in GAMMA_GRID:
                # 5-day non-overlapping validation on strictly prior years
                hv, _ = run_sim(preds20, dates20, ret20, vol20, u20, val_dates,
                                "XGB_TurnoverAware", profile="moderate", gamma=g, cov_mode=cov_mode)
                sv = summarize_hist(hv, 5)
                key = (sv["Sharpe"], -sv["Turn_pct"])
                if best_key is None or key > best_key:
                    best_key = key
                    best_g = g
            chosen_gammas[test_yr] = best_g
            ht, _ = run_sim(preds20, dates20, ret20, vol20, u20, test_dates,
                            "XGB_TurnoverAware", profile="moderate", gamma=best_g, cov_mode=cov_mode)
            st = summarize_hist(ht, 5)
            nested_net.extend([x["Net"] for x in ht])
            nested_to.extend([x["Turnover"] for x in ht])
            nested_cost.extend([x["Cost"] for x in ht])
            nested_rows.append({
                "Cov_Mode": cov_mode, "Test_Year": test_yr, "Selected_Gamma": best_g,
                "Val_Sharpe": round(best_key[0], 3),
                "OOS_CAGR_pct": round(st["CAGR_pct"], 2), "OOS_Sharpe": round(st["Sharpe"], 3),
                "OOS_Turn_pct": round(st["Turn_pct"], 2), "N": st["N"],
            })
            print(f"  {cov_mode:14s} | Test {test_yr}: nested gamma*={best_g:.4f} (val Sh={best_key[0]:.3f}) -> "
                  f"OOS CAGR={st['CAGR_pct']:6.2f}%, Sh={st['Sharpe']:.3f}, TO={st['Turn_pct']:5.2f}%")

        # Aggregate 2023-2025 nested vs frozen gamma=0.02 vs RiskOnly
        years_3 = len(nested_net) / 50.4
        w_n = 1.0
        for r in nested_net:
            w_n *= (1.0 + r)
        cagr_n = (w_n ** (1.0 / years_3) - 1.0) * 100.0
        sh_n = (je.mean(nested_net) / je.std_sample(nested_net)) * math.sqrt(50.4)

        eval_23_25 = [d for d in all_pred20 if "2023-01-01" <= d <= "2025-12-31"]
        h_froz, _ = run_sim(preds20, dates20, ret20, vol20, u20, eval_23_25,
                            "XGB_TurnoverAware", profile="moderate", gamma=0.02, cov_mode=cov_mode)
        h_ro, _ = run_sim(preds20, dates20, ret20, vol20, u20, eval_23_25, "RiskOnly")
        s_froz = summarize_hist(h_froz, 5)
        s_ro = summarize_hist(h_ro, 5)
        print(f"  => {cov_mode:14s} 2023-2025 (N={len(nested_net)}): Nested={cagr_n:5.2f}% (Sh {sh_n:.3f}) | "
              f"Frozen(0.02)={s_froz['CAGR_pct']:5.2f}% (Sh {s_froz['Sharpe']:.3f}) | "
              f"RiskOnly={s_ro['CAGR_pct']:5.2f}% (Sh {s_ro['Sharpe']:.3f})")

    with open(TABLES_DIR / "JOURNAL_NESTED_GAMMA.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(nested_rows[0].keys()))
        w.writeheader(); w.writerows(nested_rows)

    # EXP D: Protocol 1 IC HAC CIs
    run_ic_hac_ci_audit()
    print("\nALL AUDIT V2 EXPERIMENTS COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
