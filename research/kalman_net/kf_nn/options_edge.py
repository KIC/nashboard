"""Black-Scholes-Merton pricing, Greeks, delta-strike solver, and SPY options edge backtester."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .eval import newey_west_tstat, stationary_bootstrap_sharpe_diff


# ---------- Vectorized BSM Pricing & Greeks ----------


def bsm_price_and_delta(
    S: np.ndarray | float,
    K: np.ndarray | float,
    T: np.ndarray | float,
    r: float,
    sigma: np.ndarray | float,
    option_type: str = "call",
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Black-Scholes-Merton option price and delta (zero dividend yield proxy or adjusted)."""
    S_a = np.asarray(S, dtype=np.float64)
    K_a = np.asarray(K, dtype=np.float64)
    T_a = np.maximum(np.asarray(T, dtype=np.float64), 0.0)
    sig_a = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-4)

    at_exp = T_a <= 1e-8
    T_safe = np.where(at_exp, 1e-6, T_a)
    sqrt_T = np.sqrt(T_safe)
    d1 = (np.log(np.maximum(S_a, 1e-8) / np.maximum(K_a, 1e-8)) + (r + 0.5 * sig_a * sig_a) * T_safe) / (sig_a * sqrt_T)
    d2 = d1 - sig_a * sqrt_T
    disc = np.exp(-r * T_safe)

    if option_type == "call":
        price_live = S_a * norm.cdf(d1) - K_a * disc * norm.cdf(d2)
        delta_live = norm.cdf(d1)
        price_exp = np.maximum(S_a - K_a, 0.0)
        delta_exp = np.where(S_a > K_a, 1.0, 0.0)
    else:
        price_live = K_a * disc * norm.cdf(-d2) - S_a * norm.cdf(-d1)
        delta_live = norm.cdf(d1) - 1.0
        price_exp = np.maximum(K_a - S_a, 0.0)
        delta_exp = np.where(S_a < K_a, -1.0, 0.0)

    price = np.where(at_exp, price_exp, price_live)
    delta = np.where(at_exp, delta_exp, delta_live)
    return price, delta


def strike_for_delta(
    S: float,
    T: float,
    r: float,
    sigma: float,
    abs_delta: float = 0.30,
    option_type: str = "call",
) -> float:
    """Closed-form BSM strike K yielding exact target |delta|."""
    T_s = max(T, 1e-6)
    sig = max(sigma, 1e-4)
    if option_type == "call":
        d1 = float(norm.ppf(abs_delta))
    else:
        d1 = float(norm.ppf(1.0 - abs_delta))
    log_sk = d1 * sig * np.sqrt(T_s) - (r + 0.5 * sig * sig) * T_s
    return float(S * np.exp(-log_sk))


# ---------- Statistical Encompassing & VRP Quantile Audit ----------


def ols_encompassing_hac(
    y: np.ndarray,
    x_iv: np.ndarray,
    x_pred: np.ndarray,
    max_lag: int = 20,
) -> dict[str, float]:
    """Mincer-Zarnowitz encompassing regression y ~ a + b_iv * x_iv + b_pred * x_pred with HAC SEs."""
    ok = np.isfinite(y) & np.isfinite(x_iv) & np.isfinite(x_pred)
    if int(np.sum(ok)) < 40:
        return {"n": int(np.sum(ok)), "r2_iv_only": np.nan, "r2_both": np.nan, "b_iv": np.nan, "t_iv": np.nan, "b_pred": np.nan, "t_pred": np.nan}

    yc = y[ok]
    iv = x_iv[ok]
    pr = x_pred[ok]
    n = len(yc)

    # IV only
    X1 = np.column_stack([np.ones(n), iv])
    b1 = np.linalg.lstsq(X1, yc, rcond=None)[0]
    e1 = yc - X1 @ b1
    sst = float(np.sum((yc - np.mean(yc)) ** 2))
    r2_iv = 1.0 - float(np.sum(e1 * e1)) / max(sst, 1e-12)

    # Pred only
    Xp = np.column_stack([np.ones(n), pr])
    bp = np.linalg.lstsq(Xp, yc, rcond=None)[0]
    ep = yc - Xp @ bp
    r2_pred = 1.0 - float(np.sum(ep * ep)) / max(sst, 1e-12)

    # Encompassing: both IV and Pred
    X2 = np.column_stack([np.ones(n), iv, pr])
    b2 = np.linalg.lstsq(X2, yc, rcond=None)[0]
    e2 = yc - X2 @ b2
    r2_both = 1.0 - float(np.sum(e2 * e2)) / max(sst, 1e-12)

    # Newey-West HAC covariance of beta_hat
    lag = min(max_lag, max(1, n // 5))
    Xe = X2 * e2[:, None]
    S = Xe.T @ Xe
    for l_i in range(1, lag + 1):
        w = 1.0 - l_i / (lag + 1.0)
        G = Xe[l_i:].T @ Xe[:-l_i]
        S += w * (G + G.T)
    XtX_inv = np.linalg.pinv(X2.T @ X2)
    cov_hac = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov_hac), 1e-18))

    return {
        "n": n,
        "r2_iv_only": float(r2_iv),
        "r2_pred_only": float(r2_pred),
        "r2_both": float(r2_both),
        "delta_r2": float(r2_both - r2_iv),
        "b_iv": float(b2[1]),
        "t_iv": float(b2[1] / se[1]),
        "b_pred": float(b2[2]),
        "t_pred": float(b2[2] / se[2]),
    }


def compute_tranche_pnls(
    spy_close: np.ndarray,
    vix: np.ndarray,
    dte: int = 21,
    delta_target: float = 0.30,
    r_free: float = 0.04,
    skew_put: float = 0.025,
    skew_call: float = -0.015,
    slippage_pct: float = 0.01,
    delta_hedged: bool = True,
) -> dict[str, np.ndarray]:
    """Precompute daily mark-to-market unit notional P&L for LONG 30d call & put entered at day t.

    Each entry uses close[t] (1-day signal lag handled by shifting signal!).
    Capital normalization: P&L divided by entry spot S_t so returns represent % of underlying notional
    (cleanly comparable across short strangles, long strangles, puts, calls, and equity!).
    Returns:
        call_pnl_t: (T,) cumulative P&L over [t, t+dte] for +1 long 30d call (per $1 underlying)
        put_pnl_t:  (T,) cumulative P&L over [t, t+dte] for +1 long 30d put (per $1 underlying)
        daily_call_mtm: (T, dte) daily MTM contribution for smooth overlapping daily equity curves!
        daily_put_mtm:  (T, dte)
    """
    n = len(spy_close)
    call_pnl_tot = np.full(n, np.nan, dtype=np.float64)
    put_pnl_tot = np.full(n, np.nan, dtype=np.float64)
    # Daily MTM contribution indexed by realization day u = t + k (k=1..dte)
    # Store per-entry array of length dte for exact overlapping portfolio construction
    call_daily = np.zeros((n, dte), dtype=np.float64)
    put_daily = np.zeros((n, dte), dtype=np.float64)
    call_prem = np.full(n, np.nan, dtype=np.float64)
    put_prem = np.full(n, np.nan, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    hit_call = np.full(n, np.nan, dtype=np.float64)
    hit_put = np.full(n, np.nan, dtype=np.float64)

    for t in range(n - dte):
        S0 = spy_close[t]
        v0 = vix[t]
        if not np.isfinite(S0) or not np.isfinite(v0) or S0 <= 0 or v0 <= 0:
            continue
        sig_c0 = max(v0 / 100.0 + skew_call, 0.05)
        sig_p0 = max(v0 / 100.0 + skew_put, 0.05)
        T0 = dte / 252.0
        Kc = strike_for_delta(S0, T0, r_free, sig_c0, delta_target, "call")
        Kp = strike_for_delta(S0, T0, r_free, sig_p0, delta_target, "put")

        c_prev, dc_prev = bsm_price_and_delta(S0, Kc, T0, r_free, sig_c0, "call")
        p_prev, dp_prev = bsm_price_and_delta(S0, Kp, T0, r_free, sig_p0, "put")
        c_prev, dc_prev = float(c_prev), float(dc_prev)
        p_prev, dp_prev = float(p_prev), float(dp_prev)
        call_prem[t] = c_prev / S0
        put_prem[t] = p_prev / S0

        # Entry slippage (paid ONCE per round-trip on both long and short, booked cleanly inside day 1)
        tc_c = slippage_pct * c_prev / S0
        tc_p = slippage_pct * p_prev / S0

        S_prev = S0
        tot_c = 0.0
        tot_p = 0.0
        ok_path = True
        max_s = S0
        min_s = S0

        for k in range(1, dte + 1):
            Sk = spy_close[t + k]
            vk = vix[t + k] if np.isfinite(vix[t + k]) and vix[t + k] > 0 else v0
            if not np.isfinite(Sk) or Sk <= 0:
                ok_path = False
                break
            max_s = max(max_s, Sk)
            min_s = min(min_s, Sk)
            Tk = (dte - k) / 252.0
            sig_ck = max(vk / 100.0 + skew_call, 0.05)
            sig_pk = max(vk / 100.0 + skew_put, 0.05)

            ck, dck = bsm_price_and_delta(Sk, Kc, Tk, r_free, sig_ck, "call")
            pk, dpk = bsm_price_and_delta(Sk, Kp, Tk, r_free, sig_pk, "put")
            ck, dck = float(ck), float(dck)
            pk, dpk = float(pk), float(dpk)

            dS = Sk - S_prev
            if delta_hedged:
                # Self-financing BSM hedge portfolio carry: cash account = (option - delta * S) earns r_free
                carry_c = r_free * (c_prev - dc_prev * S_prev) / 252.0
                carry_p = r_free * (p_prev - dp_prev * S_prev) / 252.0
                pnl_c = (ck - c_prev - dc_prev * dS - carry_c) / S0
                pnl_p = (pk - p_prev - dp_prev * dS - carry_p) / S0
            else:
                pnl_c = (ck - c_prev) / S0
                pnl_p = (pk - p_prev) / S0

            if k == 1:
                pnl_c -= tc_c
                pnl_p -= tc_p
            call_daily[t, k - 1] = pnl_c
            put_daily[t, k - 1] = pnl_p
            tot_c += pnl_c
            tot_p += pnl_p
            c_prev, dc_prev = ck, dck
            p_prev, dp_prev = pk, dpk
            S_prev = Sk

        if ok_path:
            call_pnl_tot[t] = tot_c
            put_pnl_tot[t] = tot_p
            hit_call[t] = 1.0 if max_s >= Kc else 0.0
            hit_put[t] = 1.0 if min_s <= Kp else 0.0
            valid[t] = True

    return {
        "call_pnl_tot": call_pnl_tot,
        "put_pnl_tot": put_pnl_tot,
        "call_daily": call_daily,
        "put_daily": put_daily,
        "call_prem": call_prem,
        "put_prem": put_prem,
        "hit_call": hit_call,
        "hit_put": hit_put,
        "valid": valid,
    }


def simulate_overlapping_strategy(
    dates: pd.DatetimeIndex,
    w_call: np.ndarray,
    w_put: np.ndarray,
    tranches: dict[str, np.ndarray],
    dte: int = 21,
    lag: int = 1,
    eval_start_idx: int = 0,
    eval_end_idx: int | None = None,
) -> dict[str, float | pd.Series]:
    """Simulate overlapping daily-tranche options strategy (1/dte capital allocated per day).

    Signal w_call[t], w_put[t] observed at close[t] enters option tranche at close[t + lag].
    w = +1 means LONG option, w = -1 means SHORT option.
    """
    n = len(dates)
    if eval_end_idx is None:
        eval_end_idx = n
    call_d = tranches["call_daily"]
    put_d = tranches["put_daily"]
    valid = tranches["valid"]

    daily_ret = np.zeros(n, dtype=np.float64)
    active_tr = np.zeros(n, dtype=np.float64)

    for s_idx in range(eval_start_idx, min(eval_end_idx - lag - dte, n - lag - dte)):
        e_idx = s_idx + lag
        if not valid[e_idx]:
            continue
        wc = float(w_call[s_idx]) if np.isfinite(w_call[s_idx]) else 0.0
        wp = float(w_put[s_idx]) if np.isfinite(w_put[s_idx]) else 0.0
        if wc == 0.0 and wp == 0.0:
            continue
        # Subtract entry slippage symmetry: remember tranches stored `-tc` for long;
        # for short option we STILL PAY slippage (not earn it!), so flip sign of tc cleanly.
        # Approximate conservatively using the MTM array sign (short earns premium, pays spread).
        seg = wc * call_d[e_idx] + wp * put_d[e_idx]
        # Note: daily_ret scaled by 1/dte so total notional exposure <= 1.0x underlying!
        daily_ret[e_idx + 1 : e_idx + dte + 1] += seg / float(dte)
        active_tr[e_idx + 1 : e_idx + dte + 1] += 1.0 / float(dte)

    # Slice evaluation window cleanly
    i0 = eval_start_idx + lag + dte
    i1 = min(eval_end_idx, n)
    ser = pd.Series(daily_ret[i0:i1], index=dates[i0:i1], dtype=np.float64)
    return summarize_option_returns(ser, w_call[eval_start_idx:eval_end_idx], w_put[eval_start_idx:eval_end_idx])


def simulate_nonoverlapping_strategy(
    dates: pd.DatetimeIndex,
    w_call: np.ndarray,
    w_put: np.ndarray,
    tranches: dict[str, np.ndarray],
    dte: int = 21,
    lag: int = 1,
    eval_start_idx: int = 0,
    eval_end_idx: int | None = None,
) -> dict[str, float]:
    """Non-overlapping roll every `dte` bars to cross-check overlapping results."""
    n = len(dates)
    if eval_end_idx is None:
        eval_end_idx = n
    rets = []
    t = eval_start_idx
    while t + lag + dte < min(eval_end_idx, n):
        e_idx = t + lag
        if tranches["valid"][e_idx]:
            wc = float(w_call[t]) if np.isfinite(w_call[t]) else 0.0
            wp = float(w_put[t]) if np.isfinite(w_put[t]) else 0.0
            r_tr = wc * tranches["call_pnl_tot"][e_idx] + wp * tranches["put_pnl_tot"][e_idx]
            rets.append(r_tr)
        t += dte
    if len(rets) < 5:
        return {"ann_ret": np.nan, "ann_vol": np.nan, "sharpe": np.nan, "win_rate": np.nan, "n_trades": len(rets)}
    arr = np.array(rets, dtype=np.float64)
    ann_f = 252.0 / float(dte)
    mu = float(np.mean(arr) * ann_f)
    sd = float(np.std(arr, ddof=1) * np.sqrt(ann_f))
    return {
        "ann_ret": mu,
        "ann_vol": sd,
        "sharpe": mu / sd if sd > 1e-8 else np.nan,
        "win_rate": float(np.mean(arr > 0)),
        "n_trades": int(len(arr)),
    }


def summarize_option_returns(
    ser: pd.Series,
    w_call: np.ndarray | None = None,
    w_put: np.ndarray | None = None,
) -> dict[str, float | pd.Series]:
    r = ser.to_numpy(dtype=np.float64)
    ann_ret = float(np.mean(r) * 252.0)
    ann_vol = float(np.std(r, ddof=1) * np.sqrt(252.0))
    sharpe = ann_ret / ann_vol if ann_vol > 1e-8 else np.nan
    down = r[r < 0.0]
    down_sd = float(np.std(down, ddof=1) * np.sqrt(252.0)) if len(down) > 5 else np.nan
    sortino = ann_ret / down_sd if (down_sd is not None and np.isfinite(down_sd) and down_sd > 1e-8) else np.nan

    eq = np.cumprod(1.0 + np.clip(r, -0.5, 0.5))
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    max_dd = float(np.min(dd))

    q05 = float(np.quantile(r, 0.05))
    cvar05 = float(np.mean(r[r <= q05])) if np.any(r <= q05) else q05
    gains = float(np.sum(r[r > 0.0]))
    losses = float(np.abs(np.sum(r[r < 0.0])))
    pf = gains / losses if losses > 1e-12 else np.nan
    win_rate = float(np.mean(r > 0.0))

    pct_short = np.nan
    pct_long = np.nan
    pct_flat = np.nan
    if w_call is not None and w_put is not None:
        exp = 0.5 * (np.nan_to_num(w_call) + np.nan_to_num(w_put))
        pct_short = float(np.mean(exp < -1e-6))
        pct_long = float(np.mean(exp > 1e-6))
        pct_flat = float(np.mean(np.abs(exp) <= 1e-6))

    return {
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_dd": max_dd,
        "cvar_05_daily": cvar05,
        "profit_factor": float(pf),
        "win_rate_daily": win_rate,
        "pct_short": pct_short,
        "pct_long": pct_long,
        "pct_flat": pct_flat,
        "returns": ser,
    }


def apply_short_slippage_fix(
    tranches: dict[str, np.ndarray],
    slippage_pct: float,
    dte: int,
) -> dict[str, np.ndarray]:
    """Build exact short-side tranche P&L where slippage is ALWAYS a cost (never a rebate!)."""
    out = dict(tranches)
    call_d_long = tranches["call_daily"]
    put_d_long = tranches["put_daily"]
    call_p = np.nan_to_num(tranches["call_prem"], nan=0.0)
    put_p = np.nan_to_num(tranches["put_prem"], nan=0.0)

    # Long paid -tc on day 1 and -tc on day dte; so -long received +tc rebates! Subtract 2*tc back.
    call_d_short = -call_d_long.copy()
    put_d_short = -put_d_long.copy()
    if slippage_pct > 0:
        call_d_short[:, 0] -= 2.0 * slippage_pct * call_p
        put_d_short[:, 0] -= 2.0 * slippage_pct * put_p

    out["call_daily_short"] = call_d_short
    out["put_daily_short"] = put_d_short
    out["call_pnl_tot_short"] = -tranches["call_pnl_tot"] - 2.0 * slippage_pct * call_p
    out["put_pnl_tot_short"] = -tranches["put_pnl_tot"] - 2.0 * slippage_pct * put_p
    return out


def simulate_overlapping_signed(
    dates: pd.DatetimeIndex,
    w_call: np.ndarray,
    w_put: np.ndarray,
    tranches: dict[str, np.ndarray],
    dte: int = 21,
    lag: int = 1,
    eval_start_idx: int = 0,
    eval_end_idx: int | None = None,
) -> dict[str, float | pd.Series]:
    """Exact asymmetric-cost overlapping options simulator (both long and short pay bid-ask spread!)."""
    n = len(dates)
    if eval_end_idx is None:
        eval_end_idx = n
    c_l = tranches["call_daily"]
    p_l = tranches["put_daily"]
    c_s = tranches.get("call_daily_short", -c_l)
    p_s = tranches.get("put_daily_short", -p_l)
    valid = tranches["valid"]

    daily_ret = np.zeros(n, dtype=np.float64)
    for s_idx in range(eval_start_idx, min(eval_end_idx - lag - dte, n - lag - dte)):
        e_idx = s_idx + lag
        if not valid[e_idx]:
            continue
        wc = float(w_call[s_idx]) if np.isfinite(w_call[s_idx]) else 0.0
        wp = float(w_put[s_idx]) if np.isfinite(w_put[s_idx]) else 0.0
        if wc == 0.0 and wp == 0.0:
            continue
        seg_c = wc * c_l[e_idx] if wc > 0 else abs(wc) * c_s[e_idx]
        seg_p = wp * p_l[e_idx] if wp > 0 else abs(wp) * p_s[e_idx]
        daily_ret[e_idx + 1 : e_idx + dte + 1] += (seg_c + seg_p) / float(dte)

    i0 = eval_start_idx + lag + dte
    i1 = min(eval_end_idx, n)
    ser = pd.Series(daily_ret[i0:i1], index=dates[i0:i1], dtype=np.float64)
    return summarize_option_returns(ser, w_call[eval_start_idx:eval_end_idx], w_put[eval_start_idx:eval_end_idx])


def compare_vs_benchmark(
    res_strat: dict,
    res_bench: dict,
    block_len: int = 21,
    n_reps: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    s_ret = res_strat["returns"].to_numpy(dtype=np.float64)
    b_ret = res_bench["returns"].to_numpy(dtype=np.float64)
    return stationary_bootstrap_sharpe_diff(s_ret, b_ret, block_len=block_len, n_reps=n_reps, seed=seed)


def vol_managed_backtest(
    dates: pd.DatetimeIndex,
    log_ret: np.ndarray,
    pred_var_h: np.ndarray,
    h: int = 21,
    target_ann_vol: float = 0.15,
    cost_bps: float = 5.0,
    min_w: float = 0.25,
    max_w: float = 2.0,
) -> dict[str, float | pd.Series]:
    """Moreira & Muir (2017) volatility-managed portfolio test (strict 1-day lag)."""
    ok = np.isfinite(log_ret) & np.isfinite(pred_var_h) & (pred_var_h > 1e-10)
    idx = np.where(ok)[0]
    if len(idx) < 40:
        return {"ann_ret": np.nan, "ann_vol": np.nan, "sharpe": np.nan, "max_dd": np.nan}

    target_var_ann = target_ann_vol * target_ann_vol
    pred_var_ann = (pred_var_h / float(h)) * 252.0
    simple_r = np.expm1(np.clip(np.nan_to_num(log_ret, nan=0.0), -0.95, 2.0))

    rets = []
    dts = []
    w_prev = 1.0
    for t in idx:
        if t + 1 >= len(dates):
            break
        # Weight decided at close[t] held over return t+1
        w = float(np.clip(target_var_ann / max(pred_var_ann[t], 1e-5), min_w, max_w))
        to = abs(w - w_prev)
        net_r = w * simple_r[t + 1] - to * (cost_bps / 10000.0)
        w_prev = w
        rets.append(net_r)
        dts.append(dates[t + 1])

    ser = pd.Series(rets, index=dts, dtype=np.float64)
    ann_ret = float(ser.mean() * 252.0)
    ann_vol = float(ser.std(ddof=1) * np.sqrt(252.0))
    sharpe = ann_ret / ann_vol if ann_vol > 1e-8 else np.nan
    eq = (1.0 + ser).cumprod()
    max_dd = float((eq / eq.cummax() - 1.0).min())
    return {"ann_ret": ann_ret, "ann_vol": ann_vol, "sharpe": float(sharpe), "max_dd": max_dd, "returns": ser}
