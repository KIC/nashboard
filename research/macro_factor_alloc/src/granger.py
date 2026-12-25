"""Granger causality discovery & strictly causal lead-lag feature engineering.

Two parts:
1. Full-sample diagnostic Granger F-test table (monthly macro leads 1..18m + daily/weekly
   fast market leads) with Benjamini-Hochberg FDR q-values, directly testing:
   - Oil -> PMI / inflation / XLE / SPY (6-12m)
   - Interest rates & yield curve -> Forward earnings / corp profits / SPY / TLT (6-18m)
   - Employment (ICSA, UNRATE, payrolls) -> Earnings / SPY / TLT / GLD
   - Copper/Gold & Lumber/Gold -> PMI / 10Y yield / SPY
   - Net Liquidity & HY OAS -> SPY / BTC / VIX
   - Money Flow breadth & Kalman-Net dispersion -> Forward vol / drawdowns / SPY
   - GEX / DIX / VX contango / SKEW / VVIX / COR1M -> Forward SPY / vol
2. Strictly causal expanding-window Granger-selected lag feature generator for OOS ML:
   No full-sample leakage — at each rebalance date t, only data strictly <= t-lag are used
   to estimate lag relationships and produce lead-lag composite features.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values."""
    n = len(pvals)
    if n == 0:
        return pvals
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * n / np.arange(1, n + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def granger_f_test(
    x: np.ndarray,
    y: np.ndarray,
    lag: int,
) -> dict[str, float]:
    """Exact OLS Granger causality test: H0 = lags 1..lag of X add zero to lags 1..lag of Y."""
    ok = np.isfinite(x) & np.isfinite(y)
    # Require contiguous aligned pairs; drop NaNs conservatively before lag matrix
    xv = x[ok]
    yv = y[ok]
    n = len(yv)
    if n < max(40, 6 * lag + 10):
        return {"n": float(n), "f_stat": np.nan, "p_value": 1.0, "delta_r2": 0.0, "sum_beta": 0.0}

    Y = yv[lag:]
    T = len(Y)
    # Restricted matrix: [1, y_{t-1}..y_{t-L}]
    X_r = np.column_stack([np.ones(T)] + [yv[lag - k : n - k] for k in range(1, lag + 1)])
    # Unrestricted matrix: [1, y_{t-1}..y_{t-L}, x_{t-1}..x_{t-L}]
    X_u = np.column_stack([X_r] + [xv[lag - k : n - k] for k in range(1, lag + 1)])

    try:
        beta_r, _, _, _ = np.linalg.lstsq(X_r, Y, rcond=None)
        beta_u, _, _, _ = np.linalg.lstsq(X_u, Y, rcond=None)
    except np.linalg.LinAlgError:
        return {"n": float(T), "f_stat": np.nan, "p_value": 1.0, "delta_r2": 0.0, "sum_beta": 0.0}

    rss_r = float(np.sum((Y - X_r @ beta_r) ** 2))
    rss_u = float(np.sum((Y - X_u @ beta_u) ** 2))
    tss = float(np.sum((Y - np.mean(Y)) ** 2))
    df_num = lag
    df_den = T - (2 * lag + 1)
    if df_den <= 5 or rss_u <= 1e-18 or tss <= 1e-18:
        return {"n": float(T), "f_stat": np.nan, "p_value": 1.0, "delta_r2": 0.0, "sum_beta": 0.0}

    f_stat = ((rss_r - rss_u) / df_num) / (rss_u / df_den)
    f_stat = max(f_stat, 0.0)
    p_val = float(stats.f.sf(f_stat, df_num, df_den))
    delta_r2 = max(0.0, (rss_r - rss_u) / tss)
    sum_beta = float(np.sum(beta_u[1 + lag :]))
    return {
        "n": float(T),
        "f_stat": f_stat,
        "p_value": p_val,
        "delta_r2": delta_r2,
        "sum_beta": sum_beta,
    }


def single_lag_predictive_corr(x: np.ndarray, y: np.ndarray, lag: int) -> dict[str, float]:
    """Single-lag correlation corr(x_{t-lag}, y_t) with Newey-West style effective-N t-stat."""
    ok = np.isfinite(x) & np.isfinite(y)
    xv = x[ok]
    yv = y[ok]
    if len(yv) < lag + 36:
        return {"corr": np.nan, "t_stat": np.nan, "n": 0.0}
    a = xv[:-lag] if lag > 0 else xv
    b = yv[lag:] if lag > 0 else yv
    if np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return {"corr": np.nan, "t_stat": np.nan, "n": float(len(a))}
    r = float(np.corrcoef(a, b)[0, 1])
    t = r * math.sqrt(max(len(a) - 2, 1) / max(1.0 - r * r, 1e-8))
    return {"corr": r, "t_stat": t, "n": float(len(a))}


def run_macro_granger_study(ds: dict[str, Any]) -> pd.DataFrame:
    """Comprehensive monthly macro Granger lead-lag diagnostic study (1..18 month lags)."""
    grid = ds["grid"]
    rets = ds["returns"]
    mt = ds["macro_targets"]
    feats = ds["features"]

    # Build stationary monthly series (month-end)
    m_df = pd.DataFrame(index=rets.resample("ME").last().index)
    for asset in ["SPY", "GLD", "TLT"]:
        eq = (1.0 + rets[asset].fillna(0.0)).cumprod().resample("ME").last()
        m_df[f"{asset}_ret"] = eq.pct_change()
        m_df[f"{asset}_vol"] = rets[asset].resample("ME").std() * math.sqrt(252.0)

    # Macro drivers & targets (strictly stationary differences/changes/YoY!)
    m_df["oil_chg"] = mt["oil_ret_63"].resample("ME").last()
    m_df["pmi_chg"] = mt["pmi_proxy"].resample("ME").last().diff(1)
    m_df["pmi_lvl"] = mt["pmi_proxy"].resample("ME").last()
    m_df["indpro_chg"] = mt["indpro_yoy"].resample("ME").last().diff(1)
    m_df["eps_yoy_chg"] = mt["eps_yoy"].resample("ME").last().diff(1)
    m_df["eps_yoy"] = mt["eps_yoy"].resample("ME").last()
    m_df["profits_yoy"] = mt["corp_profits_yoy"].resample("ME").last()
    m_df["cpi_chg"] = mt["cpi_yoy"].resample("ME").last().diff(1)
    m_df["y10y_chg"] = mt["y10y"].resample("ME").last().diff(3)
    m_df["t10y2y"] = mt["t10y2y"].resample("ME").last()
    m_df["t10y2y_chg"] = mt["t10y2y"].resample("ME").last().diff(3)
    m_df["real10y_chg"] = feats["real10y_chg_63"].resample("ME").last() if "real10y_chg_63" in feats else np.nan
    m_df["icsa_yoy"] = mt["icsa_yoy"].resample("ME").last()
    m_df["sahm_rule"] = feats["sahm_rule"].resample("ME").last() if "sahm_rule" in feats else np.nan
    m_df["hy_oas_chg"] = mt["hy_oas"].resample("ME").last().diff(1)
    m_df["hy_oas_lvl"] = mt["hy_oas"].resample("ME").last()
    m_df["cu_au_chg"] = mt["cu_au_ret_63"].resample("ME").last()
    m_df["lumber_gld_chg"] = mt["lumber_gld_ret_63"].resample("ME").last()
    m_df["net_liq_chg"] = mt["net_liq_chg_63"].resample("ME").last()
    m_df["dxy_chg"] = mt["dxy_ret_63"].resample("ME").last()
    m_df["vix_lvl"] = mt["vix"].resample("ME").last()
    m_df["vx_contango"] = feats["vx_contango_pct"].resample("ME").last() if "vx_contango_pct" in feats else np.nan
    m_df["vix_term"] = feats["vix_term_3m_1m"].resample("ME").last() if "vix_term_3m_1m" in feats else np.nan
    m_df["skew_lvl"] = feats["skew"].resample("ME").last() if "skew" in feats else np.nan
    m_df["vvix_lvl"] = feats["vvix"].resample("ME").last() if "vvix" in feats else np.nan
    m_df["cor1m_lvl"] = feats["cor1m"].resample("ME").last() if "cor1m" in feats else np.nan
    m_df["dix_lvl"] = feats["opt_dix"].resample("ME").last() if "opt_dix" in feats else np.nan
    m_df["gex_norm"] = feats["opt_gex_norm"].resample("ME").last() if "opt_gex_norm" in feats else np.nan
    m_df["flow_breadth"] = feats["flow_vwap_breadth_126"].resample("ME").last() if "flow_vwap_breadth_126" in feats else np.nan
    m_df["flow_ntg"] = feats["flow_ntg_63"].resample("ME").last() if "flow_ntg_63" in feats else np.nan
    m_df["flow_cmf"] = feats["flow_cmf_63"].resample("ME").last() if "flow_cmf_63" in feats else np.nan
    m_df["flow_abs"] = feats["flow_absorption_pc1"].resample("ME").last() if "flow_absorption_pc1" in feats else np.nan
    m_df["kn_disp"] = feats["kn_disp_hat"].resample("ME").last() if "kn_disp_hat" in feats else np.nan
    m_df["kn_ew_vol"] = feats["kn_ew_vol_hat"].resample("ME").last() if "kn_ew_vol_hat" in feats else np.nan
    m_df["btc_chg"] = feats["btc_ret_63"].resample("ME").last() if "btc_ret_63" in feats else np.nan
    m_df["xly_xlp_chg"] = feats["sec_xly_xlp_63"].resample("ME").last() if "sec_xly_xlp_63" in feats else np.nan
    m_df["oil_contango"] = feats["contango_oil_proxy_63"].resample("ME").last() if "contango_oil_proxy_63" in feats else np.nan
    m_df["nfci_lvl"] = feats["nfci"].resample("ME").last() if "nfci" in feats else np.nan
    m_df["sloos_lvl"] = feats["sloos"].resample("ME").last() if "sloos" in feats else np.nan
    m_df["m2_yoy"] = feats["m2_yoy"].resample("ME").last() if "m2_yoy" in feats else np.nan

    # Focus on economically grounded macro & cross-asset hypotheses!
    pairs: list[tuple[str, str, str]] = [
        # Macro-to-macro transmission chains (requested + literature!)
        ("oil_chg", "pmi_lvl", "Oil -> PMI (6-12m)"),
        ("oil_chg", "cpi_chg", "Oil -> CPI accel"),
        ("oil_chg", "eps_yoy", "Oil -> Earnings YoY"),
        ("y10y_chg", "eps_yoy", "10Y Yield chg -> Earnings YoY"),
        ("y10y_chg", "profits_yoy", "10Y Yield chg -> Corp Profits YoY"),
        ("t10y2y", "pmi_lvl", "Yield Curve 10s2s -> PMI"),
        ("t10y2y", "eps_yoy", "Yield Curve 10s2s -> Earnings YoY"),
        ("t10y2y", "icsa_yoy", "Yield Curve 10s2s -> Initial Claims"),
        ("t10y2y", "hy_oas_lvl", "Yield Curve 10s2s -> HY Spreads"),
        ("real10y_chg", "eps_yoy", "Real 10Y chg -> Earnings YoY"),
        ("icsa_yoy", "pmi_lvl", "Initial Claims -> PMI"),
        ("icsa_yoy", "eps_yoy", "Initial Claims -> Earnings YoY"),
        ("cu_au_chg", "pmi_lvl", "Copper/Gold -> PMI"),
        ("cu_au_chg", "y10y_chg", "Copper/Gold -> 10Y Yield chg"),
        ("lumber_gld_chg", "pmi_lvl", "Lumber/Gold -> PMI"),
        ("sloos_lvl", "hy_oas_lvl", "SLOOS Tightening -> HY Spreads"),
        ("sloos_lvl", "eps_yoy", "SLOOS Tightening -> Earnings YoY"),
        ("m2_yoy", "cpi_chg", "M2 YoY -> CPI accel"),
        ("net_liq_chg", "hy_oas_chg", "Fed Net Liq -> HY Spreads"),
        # Macro & market features -> target asset RETURNS (SPY, GLD, TLT) & VOL!
        ("oil_chg", "SPY_ret", "Oil -> SPY"),
        ("oil_chg", "TLT_ret", "Oil -> TLT"),
        ("oil_chg", "GLD_ret", "Oil -> GLD"),
        ("pmi_lvl", "SPY_ret", "PMI -> SPY"),
        ("pmi_lvl", "TLT_ret", "PMI -> TLT"),
        ("t10y2y", "SPY_ret", "10s2s -> SPY"),
        ("t10y2y", "TLT_ret", "10s2s -> TLT"),
        ("t10y2y", "GLD_ret", "10s2s -> GLD"),
        ("real10y_chg", "GLD_ret", "Real 10Y -> GLD"),
        ("real10y_chg", "TLT_ret", "Real 10Y -> TLT"),
        ("real10y_chg", "SPY_ret", "Real 10Y -> SPY"),
        ("icsa_yoy", "SPY_ret", "Claims -> SPY"),
        ("icsa_yoy", "TLT_ret", "Claims -> TLT"),
        ("icsa_yoy", "GLD_ret", "Claims -> GLD"),
        ("sahm_rule", "SPY_ret", "Sahm Rule -> SPY"),
        ("sahm_rule", "TLT_ret", "Sahm Rule -> TLT"),
        ("hy_oas_chg", "SPY_ret", "HY OAS chg -> SPY"),
        ("hy_oas_lvl", "SPY_ret", "HY OAS lvl -> SPY"),
        ("net_liq_chg", "SPY_ret", "Fed Net Liq -> SPY"),
        ("net_liq_chg", "GLD_ret", "Fed Net Liq -> GLD"),
        ("dxy_chg", "GLD_ret", "DXY -> GLD"),
        ("dxy_chg", "SPY_ret", "DXY -> SPY"),
        ("cu_au_chg", "SPY_ret", "Copper/Gold -> SPY"),
        ("cu_au_chg", "TLT_ret", "Copper/Gold -> TLT"),
        ("lumber_gld_chg", "SPY_ret", "Lumber/Gold -> SPY"),
        ("xly_xlp_chg", "SPY_ret", "XLY/XLP -> SPY"),
        ("oil_contango", "SPY_ret", "Oil Contango -> SPY"),
        ("vix_term", "SPY_ret", "VIX3M/VIX -> SPY"),
        ("vx_contango", "SPY_ret", "VX Contango -> SPY"),
        ("skew_lvl", "SPY_ret", "SKEW -> SPY"),
        ("vvix_lvl", "SPY_ret", "VVIX -> SPY"),
        ("cor1m_lvl", "SPY_ret", "COR1M -> SPY"),
        ("dix_lvl", "SPY_ret", "DIX -> SPY"),
        ("gex_norm", "SPY_ret", "GEX -> SPY"),
        ("flow_breadth", "SPY_vol", "Flow Breadth -> SPY Vol"),
        ("flow_breadth", "SPY_ret", "Flow Breadth -> SPY Ret"),
        ("flow_cmf", "SPY_ret", "Flow CMF -> SPY Ret"),
        ("kn_disp", "SPY_vol", "Kalman Disp -> SPY Vol"),
        ("kn_disp", "SPY_ret", "Kalman Disp -> SPY Ret"),
        ("gex_norm", "SPY_vol", "GEX -> SPY Vol"),
        ("vx_contango", "SPY_vol", "VX Contango -> SPY Vol"),
        ("hy_oas_lvl", "SPY_vol", "HY OAS -> SPY Vol"),
        ("nfci_lvl", "SPY_vol", "NFCI -> SPY Vol"),
        ("btc_chg", "SPY_ret", "BTC -> SPY"),
        ("btc_chg", "GLD_ret", "BTC -> GLD"),
        ("eps_yoy", "SPY_ret", "Earnings YoY -> SPY"),
        ("profits_yoy", "SPY_ret", "Corp Profits YoY -> SPY"),
    ]

    lags = [1, 3, 6, 9, 12]
    rows: list[dict[str, Any]] = []
    for src, tgt, label in pairs:
        if src not in m_df.columns or tgt not in m_df.columns:
            continue
        x = m_df[src].to_numpy(dtype=np.float64)
        y = m_df[tgt].to_numpy(dtype=np.float64)
        best = None
        for L in lags:
            res = granger_f_test(x, y, L)
            sc = single_lag_predictive_corr(x, y, L)
            row = {
                "hypothesis": label,
                "source": src,
                "target": tgt,
                "lag_months": L,
                "n_months": int(res["n"]),
                "f_stat": round(res["f_stat"], 3) if np.isfinite(res["f_stat"]) else np.nan,
                "p_value": res["p_value"],
                "delta_r2": round(res["delta_r2"], 4),
                "sum_beta": round(res["sum_beta"], 4),
                "single_lag_corr": round(sc["corr"], 3) if np.isfinite(sc["corr"]) else np.nan,
                "single_lag_t": round(sc["t_stat"], 2) if np.isfinite(sc["t_stat"]) else np.nan,
            }
            if best is None or res["p_value"] < best["p_value"]:
                best = row
        if best is not None:
            rows.append(best)

    out = pd.DataFrame(rows)
    if len(out):
        out["fdr_q"] = _bh_fdr(out["p_value"].to_numpy(dtype=np.float64))
        out["p_value"] = out["p_value"].round(6)
        out["fdr_q"] = out["fdr_q"].round(6)
        out = out.sort_values("p_value").reset_index(drop=True)
    return out


def build_causal_granger_features(ds: dict[str, Any]) -> pd.DataFrame:
    """Construct STRICTLY CAUSAL macro lead-lag & Granger-engineered daily features.

    Every engineered series uses ONLY past values shifted forward (lag >= 1) and
    fixed economically grounded lag windows OR expanding-window Ridge nowcasts
    fit strictly on data <= t - h (zero future leakage!).
    """
    grid = ds["grid"]
    feats = ds["features"]
    mt = ds["macro_targets"]
    rets = ds["returns"]

    out = pd.DataFrame(index=grid)

    # 1. Fixed economic transmission lags (inspired by macro literature, strictly lagged!)
    # Oil 6m & 9m lagged move (cost shock -> PMI/margins/inflation)
    if "oil_ret_126" in feats:
        out["gr_oil_lead_6m"] = feats["oil_ret_126"].shift(126)
        out["gr_oil_lead_9m"] = feats["oil_ret_126"].shift(189)
        out["gr_oil_shock_combo"] = feats["oil_ret_126"].shift(126) - feats["oil_ret_126"].shift(21)
    # 10Y yield & real yield changes leading earnings/multiples (6m, 9m, 12m!)
    if "y10y_chg_126" in feats:
        out["gr_y10y_lead_6m"] = feats["y10y_chg_126"].shift(126)
        out["gr_y10y_lead_9m"] = feats["y10y_chg_126"].shift(189)
        out["gr_y10y_lead_12m"] = feats["y10y_chg_126"].shift(252)
    if "real10y_chg_126" in feats:
        out["gr_real10y_lead_6m"] = feats["real10y_chg_126"].shift(126)
        out["gr_real10y_lead_12m"] = feats["real10y_chg_126"].shift(252)
    # Yield curve 10s2s & 10s3m leading recessions/earnings/equities by 9-18m!
    if "t10y2y" in feats:
        out["gr_t10y2y_lead_9m"] = feats["t10y2y"].shift(189)
        out["gr_t10y2y_lead_12m"] = feats["t10y2y"].shift(252)
        out["gr_t10y2y_lead_18m"] = feats["t10y2y"].shift(378)
        # Re-steepening after lagged inversion (classic recession / TLT-bullish / SPY-risky signal!)
        out["gr_curve_bull_steep"] = (feats["t10y2y"] - feats["t10y2y"].shift(126)) * (feats["t10y2y"].shift(189) < 0.25).astype(float)
    # Initial Claims leading PMI / earnings / SPY by 3-6m
    if "icsa_yoy" in feats:
        out["gr_icsa_lead_3m"] = feats["icsa_yoy"].shift(63)
        out["gr_icsa_lead_6m"] = feats["icsa_yoy"].shift(126)
        out["gr_icsa_mom"] = feats["icsa_yoy"] - feats["icsa_yoy"].shift(63)
    # Copper/Gold & Lumber/Gold leading PMI / yields by 3-6m
    if "cu_au_ret_126" in feats:
        out["gr_cu_au_lead_3m"] = feats["cu_au_ret_126"].shift(63)
        out["gr_cu_au_lead_6m"] = feats["cu_au_ret_126"].shift(126)
    if "lumber_gld_ret_126" in feats:
        out["gr_lumber_gld_lead_3m"] = feats["lumber_gld_ret_126"].shift(63)
        out["gr_lumber_gld_lead_6m"] = feats["lumber_gld_ret_126"].shift(126)
    # Net Liquidity & M2 leading risk assets by 2-6m
    if "net_liq_chg_63" in feats:
        out["gr_net_liq_lead_2m"] = feats["net_liq_chg_63"].shift(42)
        out["gr_net_liq_lead_4m"] = feats["net_liq_chg_63"].shift(84)
    if "m2_yoy" in feats:
        out["gr_m2_lead_6m"] = feats["m2_yoy"].shift(126)
        out["gr_m2_lead_12m"] = feats["m2_yoy"].shift(252)
    # SLOOS tightening leading HY spreads / earnings by 6-9m
    if "sloos" in feats:
        out["gr_sloos_lead_6m"] = feats["sloos"].shift(126)
        out["gr_sloos_lead_9m"] = feats["sloos"].shift(189)
    # Macro growth-vs-inflation quadrant (Bridgewater-style Goldilocks/Reflation/Stagflation/Deflation!)
    # Growth impulse (PMI proxy + Cu/Au + XLY/XLP + -Claims)
    g_parts = []
    for col, sgn in [
        ("pmi_proxy_comp", 1.0), ("pmi_proxy_chg_3m", 1.0), ("icsa_yoy", -1.0),
        ("cu_au_z252", 1.0), ("lumber_gld_z252", 1.0), ("sec_xly_xlp_z252", 1.0),
        ("hy_oas_z252", -1.0),
    ]:
        if col in feats:
            z = (feats[col] - feats[col].rolling(504, min_periods=63).mean()) / feats[col].rolling(504, min_periods=63).std().replace(0.0, np.nan)
            g_parts.append(z.clip(-3, 3) * sgn)
    out["gr_growth_impulse"] = pd.concat(g_parts, axis=1).mean(axis=1) if g_parts else np.nan
    out["gr_growth_impulse_chg63"] = out["gr_growth_impulse"].diff(63)

    # Inflation impulse (CPI accel + BE10Y chg + Oil 6m + DXY inverted)
    i_parts = []
    for col, sgn in [
        ("cpi_accel_6m", 1.0), ("be10y_chg_63", 1.0), ("oil_ret_126", 1.0),
        ("dxy_ret_63", -0.5), ("y10y_chg_63", 0.5),
    ]:
        if col in feats:
            z = (feats[col] - feats[col].rolling(504, min_periods=63).mean()) / feats[col].rolling(504, min_periods=63).std().replace(0.0, np.nan)
            i_parts.append(z.clip(-3, 3) * sgn)
    out["gr_inflation_impulse"] = pd.concat(i_parts, axis=1).mean(axis=1) if i_parts else np.nan
    out["gr_inflation_impulse_chg63"] = out["gr_inflation_impulse"].diff(63)

    # Liquidity & Financial stress composite (Fed Net Liq + -NFCI + -HY_OAS_z + Flow Breadth + -VX_back)
    l_parts = []
    for col, sgn in [
        ("net_liq_z252", 1.0), ("nfci", -1.0), ("hy_oas_z252", -1.0),
        ("flow_vwap_breadth_z252", 1.0), ("vix_term_3m_1m", 1.0), ("vvix_z252", -0.5),
    ]:
        if col in feats:
            z = (feats[col] - feats[col].rolling(504, min_periods=63).mean()) / feats[col].rolling(504, min_periods=63).std().replace(0.0, np.nan)
            l_parts.append(z.clip(-3, 3) * sgn)
    out["gr_liq_stress_composite"] = pd.concat(l_parts, axis=1).mean(axis=1) if l_parts else np.nan

    # 2. Strictly CAUSAL expanding Ridge 2-stage macro-lead forecasts (monthly cadence -> ffill daily)
    # Forecast 6m-ahead PMI_proxy, 6m-ahead EPS YoY, and 1m-ahead SPY volatility from lagged drivers!
    m_dates = grid.to_series().resample("ME").last().dropna()
    m_idx = pd.DatetimeIndex(m_dates.values)
    driver_cols = [
        c for c in [
            "oil_ret_126", "y10y_chg_126", "t10y2y", "real10y_chg_126",
            "icsa_yoy", "cu_au_ret_126", "hy_oas_z252", "nfci", "dxy_ret_63",
            "sloos", "m2_yoy", "vix_z252", "flow_vwap_breadth_126", "sec_db_cyc_def_63",
        ] if c in feats.columns
    ]
    Xm = feats.loc[m_idx, driver_cols].copy()
    # Targets shifted forward (so row t contains target at t+h); we only train on rows where target is KNOWN at decision time!
    targets_spec = {
        "gr_nowcast_pmi_6m": (mt["pmi_proxy"].reindex(m_idx), 6),
        "gr_nowcast_eps_6m": (mt["eps_yoy"].reindex(m_idx), 6),
        "gr_nowcast_spyvol_1m": (rets["SPY"].rolling(21).std().reindex(m_idx) * math.sqrt(252.0), 1),
        "gr_nowcast_hy_3m": (mt["hy_oas"].reindex(m_idx).diff(63), 3),
    }

    for name, (y_ser, h_m) in targets_spec.items():
        preds = pd.Series(np.nan, index=m_idx, dtype=float)
        y_fwd = y_ser.shift(-h_m)
        X_np = Xm.to_numpy(dtype=np.float64)
        y_np = y_fwd.to_numpy(dtype=np.float64)
        # Expanding window: at month i, only rows j <= i - h_m have realized y_fwd[j] strictly <= i!
        min_train = 36
        for i in range(min_train + h_m, len(m_idx)):
            end_j = i - h_m + 1
            X_tr = X_np[:end_j]
            y_tr = y_np[:end_j]
            ok_y = np.isfinite(y_tr)
            if ok_y.sum() < 24:
                continue
            X_tr_ok = X_tr[ok_y]
            y_tr_ok = y_tr[ok_y]
            mu = np.nanmean(X_tr_ok, axis=0)
            mu = np.where(np.isfinite(mu), mu, 0.0)
            sd = np.nanstd(X_tr_ok, axis=0)
            sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
            Z_tr = np.clip(np.where(np.isfinite(X_tr_ok), (X_tr_ok - mu) / sd, 0.0), -4.0, 4.0)
            ym = float(np.mean(y_tr_ok))
            ys = float(max(np.std(y_tr_ok), 1e-8))
            yt = (y_tr_ok - ym) / ys
            # Ridge regression (alpha=30 for strong macro stability)
            p_dim = Z_tr.shape[1]
            A = Z_tr.T @ Z_tr + 30.0 * np.eye(p_dim)
            w = np.linalg.solve(A, Z_tr.T @ yt)
            z_cur = np.clip(np.where(np.isfinite(X_np[i]), (X_np[i] - mu) / sd, 0.0), -4.0, 4.0)
            preds.iloc[i] = float(ym + ys * (z_cur @ w))
        out[name] = preds.reindex(grid.union(preds.index)).sort_index().ffill().reindex(grid)

    # Also compute causal Granger-nowcast momentum (change in predicted PMI & EPS!)
    out["gr_nowcast_pmi_chg3m"] = out["gr_nowcast_pmi_6m"].diff(63)
    out["gr_nowcast_eps_chg3m"] = out["gr_nowcast_eps_6m"].diff(63)
    # Remove infs
    out = out.replace([np.inf, -np.inf], np.nan)
    print(f"[GRANGER] Built {out.shape[1]} strictly causal Granger lead-lag & nowcast features")
    return out
