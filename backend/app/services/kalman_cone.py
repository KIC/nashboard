"""Pure-NumPy Single-Asset Kalman-Net projection cone inference (zero PyTorch in production)."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from app.models import KalmanConePayload, KalmanConePoint, TimeValuePoint

_WEIGHTS_PATH = Path(__file__).resolve().parents[1] / "assets" / "kalman_single_weights.npz"
_MIN_BARS = 30
_DAMPING_PHI = 0.85


@lru_cache(maxsize=1)
def _load_bundle() -> dict[str, Any] | None:
    if not _WEIGHTS_PATH.exists():
        return None
    raw = np.load(_WEIGHTS_PATH, allow_pickle=False)
    horizons = [int(h) for h in raw["horizons"]]
    n_seeds = int(raw["n_seeds"])
    L = int(raw["L"])
    hid_dim = int(raw["hid_dim"])
    models: dict[int, list[dict[str, np.ndarray]]] = {}
    em_ratios: dict[int, tuple[float, float, float]] = {}
    for h in horizons:
        er = raw[f"h{h}_em_ratios"]
        em_ratios[h] = (float(er[0]), float(er[1]), float(er[2]))
        seed_list: list[dict[str, np.ndarray]] = []
        for si in range(n_seeds):
            p = f"h{h}_s{si}_"
            seed_list.append(
                {
                    "scaler_mean": raw[p + "scaler_mean"].astype(np.float64),
                    "scaler_std": raw[p + "scaler_std"].astype(np.float64),
                    "w_ih": raw[p + "gru_weight_ih"].astype(np.float64),
                    "w_hh": raw[p + "gru_weight_hh"].astype(np.float64),
                    "b_ih": raw[p + "gru_bias_ih"].astype(np.float64),
                    "b_hh": raw[p + "gru_bias_hh"].astype(np.float64),
                    "hq_w": raw[p + "h_q_weight"].astype(np.float64),
                    "hq_b": raw[p + "h_q_bias"].astype(np.float64),
                    "hv_w": raw[p + "h_var_weight"].astype(np.float64),
                    "hv_b": raw[p + "h_var_bias"].astype(np.float64),
                    "htr_w": raw[p + "h_tr_weight"].astype(np.float64),
                    "htr_b": raw[p + "h_tr_bias"].astype(np.float64),
                    "htp_w": raw[p + "h_tp_weight"].astype(np.float64),
                    "htp_b": raw[p + "h_tp_bias"].astype(np.float64),
                }
            )
        models[h] = seed_list
    return {
        "horizons": horizons,
        "n_seeds": n_seeds,
        "L": L,
        "hid_dim": hid_dim,
        "em_ratios": em_ratios,
        "models": models,
    }


def _causal_ewma_var_1d(r: np.ndarray, halflife: float, floor: float = 1e-10) -> np.ndarray:
    n = len(r)
    out = np.full(n, np.nan, dtype=np.float64)
    lam = 0.5 ** (1.0 / halflife)
    alpha = 1.0 - lam
    state = np.nan
    for t in range(n):
        val = r[t]
        if np.isfinite(val):
            r2 = val * val
            state = max(r2, floor) if not np.isfinite(state) else (lam * state + alpha * r2)
        if np.isfinite(state):
            out[t] = max(state, floor)
    return out


def _rolling_mean_np(x: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    for i in range(n):
        s0 = max(0, i - window + 1)
        cnt = i - s0 + 1
        if cnt >= min_periods:
            out[i] = (cs[i + 1] - cs[s0]) / float(cnt)
    return out


def _rolling_skew_np(x: np.ndarray, window: int = 20, min_periods: int = 10) -> np.ndarray:
    """Pandas-compatible Fisher unbiased rolling sample skewness."""
    n = len(x)
    out = np.zeros(n, dtype=np.float64)
    for i in range(min_periods - 1, n):
        s0 = max(0, i - window + 1)
        seg = x[s0 : i + 1]
        m = len(seg)
        if m < min_periods:
            continue
        mu = float(np.mean(seg))
        d = seg - mu
        m2 = float(np.mean(d * d))
        if m2 <= 1e-24:
            out[i] = 0.0
            continue
        m3 = float(np.mean(d * d * d))
        sk = (np.sqrt(m * (m - 1.0)) / (m - 2.0)) * (m3 / (m2 ** 1.5))
        if np.isfinite(sk):
            out[i] = float(np.clip(sk, -5.0, 5.0))
    return out


def _build_static_features_np(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 11 causal static features matching research kf_nn/features.py."""
    n = len(close)
    with np.errstate(invalid="ignore", divide="ignore"):
        y = np.where(close > 0.0, np.log(close), np.nan)
    r = np.full(n, np.nan, dtype=np.float64)
    r[1:] = y[1:] - y[:-1]

    _v5 = _causal_ewma_var_1d(r, 5.0)
    _v20 = _causal_ewma_var_1d(r, 20.0)
    _v60 = _causal_ewma_var_1d(r, 60.0)
    v5 = np.where(np.isfinite(_v5), _v5, 1e-4)
    v20 = np.where(np.isfinite(_v20), _v20, 1e-4)
    v60 = np.where(np.isfinite(_v60), _v60, 1e-4)

    s5 = np.sqrt(np.maximum(v5, 1e-10))
    s20 = np.sqrt(np.maximum(v20, 1e-10))
    s60 = np.sqrt(np.maximum(v60, 1e-10))

    r_clean = np.where(np.isfinite(r), r, 0.0)
    r_scaled = np.clip(r_clean / s20, -8.0, 8.0)
    r_raw_clip = np.clip(r_clean, -0.25, 0.25)
    abs_r_scaled = np.clip(np.abs(r_clean) / s20, 0.0, 8.0)

    log_vol_5 = np.log(s5)
    log_vol_20 = np.log(s20)
    log_vol_60 = np.log(s60)
    vol_ratio_5_20 = np.clip(log_vol_5 - log_vol_20, -2.5, 2.5)
    vol_ratio_20_60 = np.clip(log_vol_20 - log_vol_60, -2.5, 2.5)

    mean_20 = _rolling_mean_np(r_clean, 20, 5)
    mean_20_scaled = np.clip(np.nan_to_num(mean_20, nan=0.0) / s20, -5.0, 5.0)
    skew_20 = _rolling_skew_np(r_clean, 20, 10)

    with np.errstate(invalid="ignore", divide="ignore"):
        ok_hl = (high > 0.0) & (low > 0.0) & (high >= low)
        hl_rng = np.where(
            ok_hl,
            np.log(np.where(ok_hl, high / low, 1.0)) / np.sqrt(4.0 * np.log(2.0)),
            np.abs(r_clean),
        )
    park_20 = _rolling_mean_np(np.where(np.isfinite(hl_rng), hl_rng, 0.0), 20, 5)
    park_20_scaled = np.clip(np.nan_to_num(park_20, nan=0.0) / s20, 0.0, 6.0)

    feats = np.stack(
        [
            r_scaled,
            r_raw_clip,
            abs_r_scaled,
            log_vol_5,
            log_vol_20,
            log_vol_60,
            vol_ratio_5_20,
            vol_ratio_20_60,
            mean_20_scaled,
            skew_20,
            park_20_scaled,
        ],
        axis=1,
    ).astype(np.float64)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats, v20, v60, r


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.minimum(np.maximum(x, -40.0), 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _clamp(v: float, lo: float, hi: float) -> float:
    return min(max(v, lo), hi)


def _run_single_kf_np(
    y_rel: np.ndarray,
    feats_sc: np.ndarray,
    ewma_var: np.ndarray,
    Q0: np.ndarray,
    R0: float,
    params: dict[str, np.ndarray],
    L: int,
    h: int,
    jitter: float = 1e-9,
) -> dict[str, np.ndarray]:
    """Exact float64 NumPy GRUCell + Joseph-form local linear trend Kalman filter."""
    T = len(y_rel)
    hid_dim = params["w_hh"].shape[1]
    w_ih, w_hh = params["w_ih"], params["w_hh"]
    b_ih, b_hh = params["b_ih"], params["b_hh"]
    hq_w, hq_b = params["hq_w"], params["hq_b"]
    hv_w, hv_b = params["hv_w"][0], float(params["hv_b"][0])
    htr_w, htr_b = params["htr_w"][0], float(params["htr_b"][0])
    htp_w, htp_b = params["htp_w"][0], float(params["htp_b"][0])

    x0_v, x1_v = float(y_rel[0]), 0.0
    p00 = max(R0 * 100.0, 1e-4)
    p01 = 0.0
    p11 = max(R0 * 1.0, 1e-6)
    hid = np.zeros(hid_dim, dtype=np.float64)
    s0, s1, s2 = 1.0, 1.0, 1.0
    q00_b, q11_b = float(Q0[0, 0]), float(Q0[1, 1])

    sqrt_L = math.sqrt(L)
    log_h = math.log(h)
    two_h = 2 * hid_dim

    level_out = np.empty(T, dtype=np.float64)
    slope_out = np.empty(T, dtype=np.float64)
    trend_z_out = np.empty(T, dtype=np.float64)
    logvar_out = np.empty(T, dtype=np.float64)
    zhat_out = np.empty(T, dtype=np.float64)
    tp_out = np.empty(T, dtype=np.float64)

    # Precompute static portion of GRU input projection once across all bars
    d_static = feats_sc.shape[1]
    gi_static = feats_sc @ w_ih[:, :d_static].T + b_ih
    w_ih_dyn = w_ih[:, d_static:]
    f_dyn = np.empty(4, dtype=np.float64)
    y_list = y_rel.tolist()
    v_list = ewma_var.tolist()
    sqrt = math.sqrt
    exp = math.exp
    log = math.log
    tanh = np.tanh

    for t in range(T):
        # Predict: F = [[1, 1], [0, 1]]
        xp0 = x0_v + x1_v
        xp1 = x1_v
        pp00 = p00 + 2.0 * p01 + p11 + s0 * q00_b
        pp01 = p01 + p11
        pp11 = p11 + s1 * q11_b
        R = max(s2 * R0, 1e-10)

        # Update: H = [[1, 0]]
        nu = y_list[t] - xp0
        S = max(pp00 + R + jitter, 1e-10)
        k0 = pp00 / S
        k1 = pp01 / S
        x0_v = xp0 + k0 * nu
        x1_v = xp1 + k1 * nu

        # Exact Joseph update: (I - KH) P_p (I - KH)^T + K R K^T + jitter*I
        a = 1.0 - k0
        c = -k1
        m00 = a * pp00
        m01 = a * pp01
        m10 = c * pp00 + pp01
        m11 = c * pp01 + pp11
        np00 = m00 * a + k0 * k0 * R
        np01 = m00 * c + m01 + k0 * k1 * R
        np10 = m10 * a + k1 * k0 * R
        np11 = m10 * c + m11 + k1 * k1 * R
        p00 = np00 + jitter
        p01 = 0.5 * (np01 + np10)
        p11 = np11 + jitter

        v_t = max(v_list[t], 1e-10)
        sigma_hat = sqrt(v_t)
        trend_z = x1_v * sqrt_L / sigma_hat
        p_slp = max(1e-12, p11)
        slope_tstat = x1_v / sqrt(p_slp)

        sqrt_S = sqrt(S)
        f_dyn[0] = _clamp(nu / sqrt_S, -8.0, 8.0)
        f_dyn[1] = _clamp((nu * nu) / S - 1.0, -1.0, 15.0)
        f_dyn[2] = _clamp(trend_z, -6.0, 6.0)
        f_dyn[3] = _clamp(slope_tstat, -6.0, 6.0)

        # GRUCell step matching torch.nn.GRUCell exactly
        gi = gi_static[t] + w_ih_dyn @ f_dyn
        gh = w_hh @ hid + b_hh
        r_g = _sigmoid(gi[:hid_dim] + gh[:hid_dim])
        z_g = _sigmoid(gi[hid_dim:two_h] + gh[hid_dim:two_h])
        n_g = tanh(gi[two_h:] + r_g * gh[two_h:])
        hid = (1.0 - z_g) * n_g + z_g * hid

        raw_q = hq_w @ hid + hq_b
        s0 = exp(_clamp(float(raw_q[0]), -2.0, 2.0))
        s1 = exp(_clamp(float(raw_q[1]), -2.0, 2.0))
        s2 = exp(_clamp(float(raw_q[2]), -2.0, 2.0))

        raw_var = _clamp(float(hv_w @ hid) + hv_b, -3.0, 3.0)
        logvar_t = log_h + log(v_t) + raw_var
        zhat_t = _clamp(float(htr_w @ hid) + htr_b, -5.0, 5.0)
        tp_t = _clamp(float(htp_w @ hid) + htp_b, -10.0, 10.0)

        level_out[t] = x0_v
        slope_out[t] = x1_v
        trend_z_out[t] = trend_z
        logvar_out[t] = logvar_t
        zhat_out[t] = zhat_t
        tp_out[t] = tp_t

    return {
        "level": level_out,
        "slope": slope_out,
        "trend_z": trend_z_out,
        "logvar": logvar_out,
        "z_hat": zhat_out,
        "tp_logit": tp_out,
    }


def compute_kalman_cone(
    raw_bars: list[dict[str, Any]],
    future_times: list[str],
    interval: str = "1d",
    cutoff_time: str | None = None,
) -> KalmanConePayload | None:
    """Compute pure-NumPy Single-Asset Kalman-Net projection cone along Ichimoku forward dates."""
    bundle = _load_bundle()
    if bundle is None or not raw_bars:
        return None

    clean_bars = [b for b in raw_bars if float(b.get("close", 0.0)) > 0.0]
    if len(clean_bars) < _MIN_BARS:
        return None

    times = [str(b["time"]) for b in clean_bars]
    close = np.array([float(b["close"]) for b in clean_bars], dtype=np.float64)
    high = np.array([float(b["high"]) for b in clean_bars], dtype=np.float64)
    low = np.array([float(b["low"]) for b in clean_bars], dtype=np.float64)

    feats, v20, v60, r = _build_static_features_np(close, high, low)
    y = np.log(close)
    y_rel = y - y[0]
    r_fin = r[np.isfinite(r)]
    var0 = max(float(np.var(r_fin[-504:])) if len(r_fin) >= 20 else 2e-4, 1e-7)
    L = int(bundle["L"])

    ens: dict[int, dict[str, np.ndarray]] = {}
    for h in bundle["horizons"]:
        em_r = bundle["em_ratios"][h]
        Q0 = np.diag([max(var0 * em_r[0], 1e-9), max(var0 * em_r[1], 1e-11)])
        R0 = max(var0 * em_r[2], 1e-9)
        seed_models = bundle["models"][h]
        n_s = float(len(seed_models))
        acc_lvl = np.zeros(len(close), dtype=np.float64)
        acc_slp = np.zeros(len(close), dtype=np.float64)
        acc_tz = np.zeros(len(close), dtype=np.float64)
        acc_lv = np.zeros(len(close), dtype=np.float64)
        acc_zh = np.zeros(len(close), dtype=np.float64)
        acc_tp = np.zeros(len(close), dtype=np.float64)
        for p in seed_models:
            f_sc = np.clip((feats - p["scaler_mean"]) / p["scaler_std"], -6.0, 6.0)
            out = _run_single_kf_np(y_rel, f_sc, v20, Q0, R0, p, L=L, h=h)
            acc_lvl += out["level"]
            acc_slp += out["slope"]
            acc_tz += out["trend_z"]
            acc_lv += out["logvar"]
            acc_zh += out["z_hat"]
            acc_tp += out["tp_logit"]
        ens[h] = {
            "level": (acc_lvl / n_s) + y[0],
            "slope": acc_slp / n_s,
            "trend_z": acc_tz / n_s,
            "logvar": acc_lv / n_s,
            "z_hat": acc_zh / n_s,
            "tp_logit": acc_tp / n_s,
        }

    p21 = ens[21]
    p5 = ens[5]
    s2_5_last = float(np.exp(np.clip(p5["logvar"][-1], -25.0, 5.0)))
    s2_21_last = float(np.exp(np.clip(p21["logvar"][-1], -25.0, 5.0)))
    v5 = max(s2_5_last / 5.0, 1e-10)
    v21 = max(s2_21_last / 21.0, 1e-10)
    v_lr = max(float(v60[-1]), 1e-10)
    v20_last = max(float(v20[-1]), 1e-10)

    ann_factor = 52.0 if interval == "1wk" else 252.0
    v21_series = np.maximum(np.exp(np.clip(p21["logvar"], -25.0, 5.0)) / 21.0, 1e-10)
    ev21_ann_pct_series = np.sqrt(v21_series * ann_factor) * 100.0
    pred_vol_5_ann = round(float(np.sqrt(v5 * ann_factor) * 100.0), 2)
    pred_vol_21_ann = round(float(ev21_ann_pct_series[-1]), 2)
    trend_z_last = round(float(p21["trend_z"][-1]), 3)
    tp_prob = round(float(1.0 / (1.0 + np.exp(-float(np.clip(p21["tp_logit"][-1], -20.0, 20.0))))), 3)

    # Historical filtered level & annualized expected volatility (IV-comparable %)
    hist_levels: list[TimeValuePoint] = []
    hist_vols: list[TimeValuePoint] = []
    for t_str, lv, ev_pct in zip(times, p21["level"], ev21_ann_pct_series, strict=False):
        if cutoff_time is not None and t_str < cutoff_time:
            continue
        hist_levels.append(TimeValuePoint(time=t_str, value=round(float(np.exp(lv)), 6)))
        hist_vols.append(TimeValuePoint(time=t_str, value=round(float(ev_pct), 2)))

    # Forward projection cone anchored at final bar close
    p0 = float(close[-1])
    cone: list[KalmanConePoint] = [
        KalmanConePoint(
            time=times[-1],
            median=round(p0, 6),
            upper_1s=round(p0, 6),
            lower_1s=round(p0, 6),
            upper_2s=round(p0, 6),
            lower_2s=round(p0, 6),
        )
    ]

    if future_times:
        h_fwd = len(future_times)
        phi = _DAMPING_PHI
        slope_last = float(p21["slope"][-1])
        z_hat_21 = float(p21["z_hat"][-1])
        drift_21_raw = z_hat_21 * float(np.sqrt(21.0 * v20_last))
        denom_21 = 1.0 - (phi ** 21)

        log_v5, log_v21, log_vlr = float(np.log(v5)), float(np.log(v21)), float(np.log(v_lr))
        log_k5, log_k21 = float(np.log(5.0)), float(np.log(21.0))

        cum_vars = np.empty(h_fwd, dtype=np.float64)
        for idx in range(h_fwd):
            k = idx + 1
            if k <= 5:
                v_k = v5
            elif k <= 21:
                w = (float(np.log(k)) - log_k5) / (log_k21 - log_k5)
                v_k = float(np.exp(log_v5 + w * (log_v21 - log_v5)))
            else:
                alpha = float(np.exp(-(k - 21.0) / 42.0))
                v_k = float(np.exp(alpha * log_v21 + (1.0 - alpha) * log_vlr))
            cum_vars[idx] = float(k) * max(v_k, 1e-10)
        # Enforce monotonic expansion so cone never pinches inward
        cum_vars = np.maximum.accumulate(cum_vars)

        for idx, ft in enumerate(future_times):
            k = idx + 1
            sigma_k = float(np.sqrt(cum_vars[idx]))
            damped_slope_k = slope_last * phi * (1.0 - (phi ** k)) / (1.0 - phi)
            damped_z_k = drift_21_raw * (1.0 - (phi ** k)) / denom_21
            mu_k = 0.5 * damped_slope_k + 0.5 * damped_z_k
            # Softly clamp drift to +/- 1.25 * sigma_k so outliers never distort the cone
            mu_k = float(np.clip(mu_k, -1.25 * sigma_k, 1.25 * sigma_k))

            cone.append(
                KalmanConePoint(
                    time=ft,
                    median=round(p0 * float(np.exp(mu_k)), 6),
                    upper_1s=round(p0 * float(np.exp(mu_k + sigma_k)), 6),
                    lower_1s=round(p0 * float(np.exp(mu_k - sigma_k)), 6),
                    upper_2s=round(p0 * float(np.exp(mu_k + 2.0 * sigma_k)), 6),
                    lower_2s=round(p0 * float(np.exp(mu_k - 2.0 * sigma_k)), 6),
                )
            )

    return KalmanConePayload(
        model_name="Kalman-Net GRU(15→32) · 3-seed · NumPy",
        horizon_bars=len(future_times),
        damping_phi=_DAMPING_PHI,
        pred_vol_5bar_ann_pct=pred_vol_5_ann,
        pred_vol_21bar_ann_pct=pred_vol_21_ann,
        trend_z=trend_z_last,
        turning_point_prob=tp_prob,
        historical_level=hist_levels,
        historical_vol_ann_pct=hist_vols,
        cone=cone,
    )


def compute_single_kalman_h21_features(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
) -> dict[str, np.ndarray] | None:
    """Compute h=21 ensemble (`s2_hat`, `trend_z`, `z_hat`) for Model Portfolio live tail-append.

    Reuses `_load_bundle`, `_build_static_features_np`, and `_run_single_kf_np` directly.
    Uses the expanding-style initial variance anchor (`r[:1260]`) matching `kalman_oos_history.csv.gz`.
    """
    bundle = _load_bundle()
    if bundle is None or len(close) < _MIN_BARS or 21 not in bundle["models"]:
        return None

    close_a = np.asarray(close, dtype=np.float64)
    high_a = np.asarray(high, dtype=np.float64)
    low_a = np.asarray(low, dtype=np.float64)
    feats, v20, _, r = _build_static_features_np(close_a, high_a, low_a)
    y = np.log(np.maximum(close_a, 1e-12))
    y_rel = y - y[0]
    r_fin = r[np.isfinite(r)]
    var0 = max(float(np.var(r_fin[: min(len(r_fin), 1260)])) if len(r_fin) >= 20 else 2e-4, 1e-7)
    er = bundle["em_ratios"][21]
    Q0 = np.diag([max(var0 * er[0], 1e-9), max(var0 * er[1], 1e-11)])
    R0 = max(var0 * er[2], 1e-9)

    seed_models = bundle["models"][21]
    n_s = float(len(seed_models))
    L = int(bundle["L"])
    acc_lv = np.zeros(len(close_a), dtype=np.float64)
    acc_tz = np.zeros(len(close_a), dtype=np.float64)
    acc_zh = np.zeros(len(close_a), dtype=np.float64)
    for p in seed_models:
        f_sc = np.clip((feats - p["scaler_mean"]) / p["scaler_std"], -6.0, 6.0)
        out = _run_single_kf_np(y_rel, f_sc, v20, Q0, R0, p, L=L, h=21)
        acc_lv += np.clip(out["logvar"], -25.0, 5.0)
        acc_tz += out["trend_z"]
        acc_zh += out["z_hat"]

    return {
        "s2_hat": np.exp(acc_lv / n_s),
        "trend_z": acc_tz / n_s,
        "z_hat": acc_zh / n_s,
    }
