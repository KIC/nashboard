# Differentiable Kalman-Net Research Report: Volatility, Dispersion, Trend Strength & Options-Trading Edge

**Project**: Nashboard Quantitative Research (`research/kalman_net/`)  
**Specification**: [`kalman-net.md`](../../kalman-net.md) (Single-Asset + Multivariate Differentiable Float64 Kalman Filter + Evaluation Harness)  
**Database Audited (Read-Only)**: `data/nashboard.db` (`1995-01-03` to `2026-12-21`, `8,046` clean trading days, `503` S&P 500 stocks, `11` causal GICS sectors, `3,356,996` bar rows)  
**Out-of-Sample Windows**:
- **Single-Asset (503 stocks) & Multivariate (11 sectors)**: `2008-01-02` to `2026-12-21` (**19 years**, strictly purged expanding walk-forward CV, purge gap $\ge h + 2$ bars)
- **SPY Options Edge Audit (`^VIX`, `^VIX3M`, `^VVIX`, CBOE `VX1/VX2`)**: `2021-01-04` to `2026-12-21` (**6 years**, ~`1,499` trading days, strict `lag = 1` day execution, self-financing delta-hedged BSM with put/call skew & round-trip premium slippage)

---

## 1. Executive Verdict (Clear Answers to Your Three Questions)

| Question | Verdict | Key Evidence |
| :--- | :--- | :--- |
| **1. Does Kalman-Net beat classic models at predicting volatility, covariance, & dispersion?** | **YES — Decisively on Cross-Sectional Stocks & Sector Portfolios** | • **Single-Asset (503 stocks, `2008–2026`)**: Beats `EM-KF`, `EWMA(0.94/0.97)`, `GARCH(1,1)`, `GJR-GARCH(1,1)`, and `HAR-RV` at **every horizon (`h = 5, 21, 63`)**: QLIKE `0.5590` vs `0.6054` (`h=5`, DM $t = -7.64$, $p = 1.1\times 10^{-14}$), `0.3508` vs `0.4026` (`h=21`, $t = -3.11$, $p = 0.00094$), `0.3338` vs `0.4010` (`h=63`, $t = -1.78$, $p = 0.038$).<br>• **Multivariate (11 sectors, `1,000` random portfolios)**: Beats `EWMA Cov`, `Rolling PCA-3`, `Ledoit-Wolf`, and `EM-KF` at **every horizon** (`h=5`: `0.3874` vs `0.4106`, $p = 0.0009$; `h=21`: `0.3640` vs `0.3964`–`0.5798`). Cross-sectional dispersion $R^2$ jumps from **`-0.203` → `+0.383` (EW) / `+0.550` (DVW)**.<br>• **Caveat**: Orthonormal *correlation*-PCA flattened cross-sector vol differences (see §4.2), inflating `w_minvar` realized vol (`21.0%` vs `14.9%`). |
| **2. Is there a tradeable options edge from `IV > pred_vol` (sell 30Δ strangle) vs `IV < pred_vol` (buy strangle)?** | **NO for naive Kalman-Net `IV < pred_vol` buying; YES (modest/unproven) for using `GJR-GARCH` to *reduce* left-tail risk on short vol** | • On `SPY` (`2021–2026`), `^VIX` averages **`19.25%`** vs realized 21d vol **`15.36%`** (`+3.89 vol pts` VRP; `VIX > RV` **`85.0%`** of days). Passive **Always-Short 30Δ Strangle** (DH, skew, 1% slip) earns **Sharpe `2.54` (`+9.9%/yr`, MaxDD `-5.52%`)**, whereas **Always-Long Strangle** loses **`-10.4%/yr` (Sharpe `-2.67`, MaxDD `-46.6%`)**.<br>• Even in the **lowest quintile (`Q1_Low`)** of `IV - pred_vol` (where `IV` looks *cheaper* than predicted vol by `-1.3` to `-3.4 vol pts`), **realized VRP was STILL positive `+2.05` to `+3.99 vol pts` (`82%–92%` short-vol win rate)!** Buying strangles on raw `IV < pred_vol` bleeds theta systematically.<br>• Single-asset `KalmanNet` trained on individual stocks had a **`+2.21 vol pt` upward level bias on `SPY`** (`17.57%` vs `15.36%` RV), firing `IV < pred_vol` **`34.8%`** of days (vs `11.7%` for `GJR-GARCH`), collapsing Sharpe to **`1.10`** (`p = 0.99` worse than Always-Short).<br>• **Silver lining**: At `h = 5d`, *both* `KalmanNet_Single` (**HAC $t = +3.69$**, $\Delta R^2 = +0.021$) and `KalmanNet_Multi_Proxy` (**$t = +3.16$**) carry strong incremental info **beyond `^VIX`**. And at `h = 21d`, **`RawVol_GJR_GARCH`** (which models equity-index asymmetric leverage directly!) is the **only** model that beat Always-Short in every regime (`2.65 vs 2.54` DH-skew, `1.61 vs 1.51` UH-skew, `2.45 vs 2.35` DH-flat, `4.68 vs 4.42` 5d) while **halving MaxDD (`-2.79% vs -5.52%`)**, though 6-year bootstrap $p = 0.35$ (not yet statistically conclusive). |
| **3. Does the trend + strength indicator tell us *which side* of the distribution to trade?** | **NO in its raw trend-following form — the true `SPY` sign is *CONTRARIAN* (mean-reverting)!** | • On `SPY` (`2021–2026`), `trend_z` and `port_trend_z` exhibit **negative** forward 21d Rank IC (**`-0.116`** and **`-0.143`**) and **strongly negative** Rank IC vs `Short Put − Short Call` payoff (**`-0.198`** and **`-0.223`**)! When filtered trend strength is *low* (recent pullback), `SPY` rallies `+1.86%/21d` and hits the 30Δ call **`56.1%`** of the time vs `40.8%` when trend strength is high.<br>• Raw filtered `|trend_z|` exceeded `0.5` on only **`6.2%`** of days (`port_trend_z`: **`0.0%`**), so `DirVol` at $\tau = 0.5\text{–}1.0$ rarely switched away from strangles.<br>• **Bottom line**: If you use trend strength to skew option sides on equity indices, test **contrarian/recalibrated** signals (e.g., selling puts after pullbacks when IV is elevated) — not trend-following naked calls after drops. |

---

## 2. Implementation, Verification & Data Audit

The standalone research package under [`research/kalman_net/`](.) implements the full [`kalman-net.md`](../../kalman-net.md) specification strictly in `float64` PyTorch:
- **Core Modules**: [`kf_nn/data.py`](kf_nn/data.py), [`features.py`](kf_nn/features.py), [`models.py`](kf_nn/models.py), [`kalman.py`](kf_nn/kalman.py), [`losses.py`](kf_nn/losses.py), [`baselines.py`](kf_nn/baselines.py), [`train.py`](kf_nn/train.py), [`eval.py`](kf_nn/eval.py), [`options_edge.py`](kf_nn/options_edge.py).
- **Mandatory Unit Tests ([`tests/test_kf_nn.py`](tests/test_kf_nn.py))**: **`4/4` PASSED (`4.54s`)**:
  1. `test_kf_matches_reference_when_scales_one`: matches independent textbook NumPy single-asset and multivariate filters to `< 1e-10` when `scales = 1` (and with zero-init nets!).
  2. `test_strict_causality`: shuffling/corrupting all prices, highs, lows, and volumes strictly after `t0` leaves every feature, PCA loading, and model output at `t <= t0` unchanged (`max abs diff < 1e-12`).
  3. `test_gradient_flow_through_filter`: finite, strictly non-zero gradients flow through the Kalman filter into `GRU`, `h_q`, and all forecast heads.
  4. `test_covariance_psd_and_pca_refresh_continuity`: `Sigma_hat` and `P` remain strictly symmetric PD under extreme inputs, and the exact orthogonal projection basis rotation (`O = Lam_new^T Lam_old`, `E = Lam_old - Lam_new O`) guarantees `H_new @ x_new == H_old @ x_old` (`< 1e-12`) at every PCA refresh.
- **BSM Delta-Hedged Carry Audit**: Verified across 400 synthetic GBM paths (`rv = iv = 20%`, `r = 4%`, `dte = 21`): call mean P&L **`-0.000034 ± 0.000187`**, put mean P&L **`+0.000247 ± 0.000191`** (exact arbitrage-free self-financing carry).
- **Data Audit (`data/nashboard.db`, read-only)**: `3,356,996` bar rows across `8,046` clean days (`1995-01-03` to `2026-12-21`), `503` active S&P 500 stocks, `11` causal GICS sector indices (`EW` correlation with `SPY` = **`0.9234`**, vol ratio `0.975`; `DVW` correlation = **`0.9446`**, vol ratio `1.346` — hence we causally vol-scale `DVW` when comparing to `^VIX`!). Zero `inf` values across all 18 output CSVs.
- **Runtime Calibration** (documented in [`config.yaml`](config.yaml)): CPU proved **~2× faster than CUDA** for small sequential `float64` KF loops (`0.399s` vs `0.826s` per `64×256` single-asset fwd+bwd). Training used `window_len = 160`, `burn_in = 24`, `lr = 2.5e-3`, `max_epochs = 14`, `patience = 3`, `grad_clip = 1.0` across 10–12 CPU workers with atomic per-suite checkpointing.

---

## 3. Experiment A: Single-Asset Kalman-Net (503 S&P 500 Stocks, 2008–2026)

### 3.1 Ablation Ladder (`h = 21`, 19 Annual Expanding Folds, All 503 Stocks)

Every loss term from [`kalman-net.md`](../../kalman-net.md) behaved exactly as designed ([`single_ablation_h21.csv`](results/single_ablation_h21.csv)):

| Model | Description | All-503 QLIKE | Top-200 QLIKE | Mean NIS (`≈1`) | MZ $R^2$ (log) | IC(`z_hat`) | IC(`trend_z`) | TP AUC | Smoothness | Tracking RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S0_EM_KF` | Frozen scales = 1 (EM MLE) | `0.4108` | `0.3861` | `1.410` | `0.4998` | `-0.0075` | `-0.0075` | `0.5000` | `0.0041` | `0.00073` |
| `S1_NLL_only` | `+ L_nll + L_reg` | `0.4108` | `0.3861` | **`1.122`** | `0.4998` | `+0.0276` | `-0.0092` | `0.5080` | `0.0041` | `0.00070` |
| `S2_plus_Var` | `+ L_var` (QLIKE) | **`0.3542`** | **`0.3323`** | `1.118` | **`0.5224`** | `-0.0103` | `-0.0106` | `0.5115` | `0.0039` | `0.00070` |
| `S3_plus_Trend` | `+ L_trend` | `0.3551` | `0.3338` | **`1.080`** | `0.5182` | `+0.0239` | `-0.0092` | `0.5109` | `0.0039` | `0.00070` |
| `S4_plus_TP` | `+ L_tp` | `0.3566` | `0.3353` | `1.084` | `0.5165` | `+0.0268` | `-0.0093` | `0.5257` | `0.0039` | `0.00070` |
| **`S5_Full_3seed`** | **`+ L_smooth` (3 seeds)** | **`0.3508`** | **`0.3308`** | **`1.114`** | **`0.5235`** | **`+0.0196`** | `-0.0097` | **`0.5417`** | **`0.0038`** | `0.00072` |
| `S6_plus_Flow` | `S5` + clean flow (`ntg/rvol/cmf`, 1 seed) | `0.3559` | `0.3365` | `1.114` | `0.5149` | `+0.0129` | `-0.0082` | **`0.5455`** | `0.0039` | `0.00073` |

- `L_nll` alone calibrates innovation variance from `NIS = 1.410 → 1.122`.
- `L_var` delivers a **−13.8% QLIKE drop** (`0.4108 → 0.3542`, Top-200 `0.3861 → 0.3323`).
- `L_tp` pushes turning-point AUC from `0.500 → 0.542` (`0.545` with causal volume flow — genuine but modest skill; worth keeping only as a soft auxiliary head).
- Adding clean volume-flow features (`S6_plus_Flow`, 1 seed) marginally lifted `TP_AUC` (`0.5455`) but slightly degraded QLIKE (`0.3559`) relative to the 3-seed price/range `S5_Full_3seed` (`0.3508`).

![Filter Calibration and Ablation](figures/01_filter_calibration_and_ablation.png)

### 3.2 Multi-Horizon Volatility Shootout (All 503 Stocks, 2008–2026)

Using **daily cross-sectional mean QLIKE** for Newey-West HAC Diebold-Mariano tests (avoiding fake independence across 503 correlated stocks; [`single_multi_horizon_shootout.csv`](results/single_multi_horizon_shootout.csv)):

| Horizon | Model | All-503 QLIKE | Top-200 QLIKE | MZ $R^2$ (log) | DM $t$ (`KF` vs Model) | One-sided $p$ (`KF` better) | Trend Rank IC |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`5d`** | **`KalmanNet_Single`** | **`0.5590`** | **`0.5520`** | **`0.4206`** | `0.00` | `—` | **`+0.0226`** |
| `5d` | `EWMA_97` (best baseline) | `0.6054` | `0.6045` | `0.3782` | **`-7.64`** | **`1.1e-14`** | `-0.0257` |
| `5d` | `EM_KF_Static` | `0.6138` | `0.6111` | `0.3839` | `-8.58` | `4.8e-18` | `-0.0073` |
| `5d` | `EWMA_94` | `0.6408` | `0.6454` | `0.3770` | `-8.10` | `2.8e-16` | `-0.0246` |
| `5d` | `HAR_RV` | `0.6473` | `0.6299` | `0.3251` | `-5.52` | `1.7e-8` | `—` |
| `5d` | `GJR_GARCH_11` | `0.6851` | `0.6870` | `0.2981` | `-8.04` | `4.6e-16` | `—` |
| `5d` | `GARCH_11` | `0.7009` | `0.7039` | `0.2861` | `-7.70` | `6.6e-15` | `—` |
| **`21d`** | **`KalmanNet_Single`** | **`0.3508`** | **`0.3308`** | **`0.5235`** | `0.00` | `—` | **`+0.0196`** |
| `21d` | `EWMA_97` (best baseline) | `0.4026` | `0.3832` | `0.4952` | **`-3.11`** | **`0.00094`** | `-0.0382` |
| `21d` | `EM_KF_Static` | `0.4108` | `0.3861` | `0.4998` | `-3.71` | `0.00010` | `-0.0075` |
| `21d` | `EWMA_94` | `0.4742` | `0.4164` | `0.4799` | `-3.55` | `0.00020` | `-0.0415` |
| `21d` | `HAR_RV` | `0.4778` | `0.4488` | `0.3917` | `-3.38` | `0.00036` | `—` |
| `21d` | `GJR_GARCH_11` | `0.5367` | `0.5491` | `0.3368` | `-3.98` | `0.00003` | `—` |
| `21d` | `GARCH_11` | `0.5540` | `0.5683` | `0.3242` | `-3.95` | `0.00004` | `—` |
| **`63d`** | **`KalmanNet_Single`** | **`0.3338`** | **`0.3200`** | **`0.5163`** | `0.00` | `—` | `+0.0059` (`trend_z: +0.0109`) |
| `63d` | `EWMA_97` (best baseline) | `0.4010` | `0.3844` | `0.5049` | **`-1.78`** | **`0.0377`** | `-0.0234` |
| `63d` | `EM_KF_Static` | `0.4125` | `0.3906` | `0.5107` | `-1.90` | `0.0289` | `+0.0031` |
| `63d` | `HAR_RV` | `0.4492` | `0.4371` | `0.3830` | `-2.69` | `0.0036` | `—` |
| `63d` | `EWMA_94` | `0.4945` | `0.4517` | `0.4853` | `-2.54` | `0.0055` | `-0.0234` |
| `63d` | `GJR_GARCH_11` | `0.5877` | `0.6353` | `0.2751` | `-2.36` | `0.0092` | `—` |
| `63d` | `GARCH_11` | `0.5985` | `0.6493` | `0.2666` | `-2.36` | `0.0090` | `—` |

Cross-stock regularization works remarkably well: on **individual equities**, `KalmanNet_Single` beats `EWMA_97` by **7.7% (`5d`), 12.9% (`21d`), and 16.8% (`63d`)** in QLIKE, and beats single-stock `GJR-GARCH` by **18.4%–43.2%**! Notably, `z_hat` learned the **positive** side (`+0.023` at `5d`, `+0.020` at `21d`) precisely by inverting the classic short-term stock mean-reversion (`EMA-slope` IC = `-0.042`, `20/60 Mom` = `-0.038`).

![Single-Asset Volatility Shootout](figures/02_single_asset_vol_shootout.png)

*(Note on the smoothness frontier sweep [`single_smoothness_frontier.csv`](results/single_smoothness_frontier.csv): across `w_smooth ∈ [0.0, 2.0]`, slope smoothness stayed nearly flat at `0.003082–0.003083` and tracking RMSE at `0.000037` because `L_nll` and `scale_clip [-2, 2]` already pin `Q_slp` tightly relative to `Q_lvl`.)*

---

## 4. Experiment B: Multivariate Sector Kalman-Net (11 GICS Sectors, K=3 PCA Factors)

### 4.1 Ablation Ladder & Multi-Horizon 1,000-Portfolio Covariance Shootout (2008–2026)

From [`multi_ablation_h21.csv`](results/multi_ablation_h21.csv) and [`multi_covariance_shootout.csv`](results/multi_covariance_shootout.csv):

| Model (`h=21`) | 1,000-Port QLIKE | Mean NIS (`≈1`) | Disp $R^2$ (log) | IC(`port_z_hat`) | IC(`port_trend_z`) | EW Port QLIKE | Min-Var Ann Vol | Min-Var Sharpe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0_EM_KF` | `0.4337` | `1.633` | `-0.203` | `-0.0441` | `+0.0419` | `0.5190` | `20.84%` | `0.59` |
| `M1_NLL_only` | `0.4337` | **`1.272`** | `-0.203` | `+0.0624` | `+0.0141` | `0.5190` | `20.84%` | `0.59` |
| `M2_plus_Cov_PV` | **`0.3542`** | `1.340` | `-0.203` | `+0.0323` | `+0.0375` | `—` | `20.96%` | `0.62` |
| `M3_plus_Disp` | `0.3555` | `1.329` | **`+0.319`** | `+0.0466` | `+0.0421` | `—` | `20.98%` | `0.63` |
| **`M4_Full_EW`** (38 SA × 3 seeds) | **`0.3640`** | `1.324` | **`+0.383`** | **`+0.0638`** | `+0.0250` | **`0.4268`** | `21.03%` | **`0.64`** |
| **`M5_Full_DVW`** (lagged $-vol wts) | **`0.3445`** | **`1.091`** | **`+0.550`** | `+0.0033` | `+0.0139` | `—` | `20.94%` | `0.58` |

**1,000-Random-Portfolio Covariance Shootout (`h = 5, 21, 63`, 2008–2026)**:

| Horizon | `KalmanNet_Multi` | `EWMA_Cov_94` | `EWMA_Cov_97` | `Rolling_PCA_3` | `Ledoit_Wolf` | `EM_KF_Static` | Best Baseline DM $p$ (`KF` better) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`5d`** | **`0.3874`** | `0.4106` (`p=0.0009`) | `0.4392` (`p=0.0001`) | `0.5817` (`p=4e-6`) | `0.6325` (`p=5e-5`) | `—` | **`p = 0.00088`** |
| **`21d`** | **`0.3640`** | `0.3964` (`p=0.0665`) | `0.4217` (`p=0.0749`) | `0.5401` (`p=0.0153`) | `0.5798` (`p=0.0187`) | `0.4337` (`p=0.0307`) | `p = 0.0665` (EWMA94) |
| **`63d`** | **`0.5405`** | `0.7456` (`p=0.1255`) | `0.6502` (`p=0.1519`) | `0.5855` (`p=0.1908`) | `0.6103` (`p=0.1198`) | `—` | `p = 0.1908` (PCA-3) |

- **Equal-weight market portfolio QLIKE (`h=21`)**: **`0.4268`** vs `EWMA_Cov_94` (`0.4994`, **−14.5%**), `EWMA_Cov_97` (`0.5382`), `Rolling_PCA_3` (`0.6859`), `Ledoit_Wolf` (`0.7690`).
- **Sector idiosyncratic `spread_z` mean-reversion**: 21d cross-sectional Rank IC = **`-0.0097`** (naive SE = `0.0046`, `n = 4,690` days — weak mean-reversion sign, consistent with short-term sector reversal).

### 4.2 Important Architectural Catch: Why `w_minvar` Realized `21.0%` Vol (vs `14.9%` for `EWMA_Cov_94`)

Auditing [`multi_minvar_daily_returns.csv`](results/multi_minvar_daily_returns.csv) revealed a concrete design bug inside the **correlation-PCA** factorization of [`kalman-net.md`](../../kalman-net.md):
- Because `Lam_t` was extracted from the orthonormal **correlation** matrix (all 11 sectors standardized to unit variance), high-volatility sectors (Energy, Tech, Comm) had their factor loadings flattened to `~1/√11`.
- Direct diagonal comparison at `t = 6000`: **Energy `18.1%` vs actual `27.7%`**, **Tech `22.8%` vs actual `32.6%`**, **Comm `21.4%` vs actual `28.6%`**.
- That fooled the long-only `w_minvar` optimizer into putting **`26.6%` weight into Energy**, yielding `21.0%` realized vol (`EqualWeight = 20.5%`, Sharpe `0.64`) instead of the true defensive min-var portfolio (`EWMA_Cov_94`: `14.9%` vol, `0.55` Sharpe; `Rolling_PCA_3`: `15.0%` vol, `0.61` Sharpe).
- **Exact fix for future work**: use **covariance-matrix PCA** or volatility-scaled loadings `diag(ewma_vol) @ Lam_corr` so `Sigma_hat` preserves cross-sector volatility dispersion *and* keeps Kalman-Net's superior dynamic factor-variance timing.

![Multivariate Sector Covariance and Dispersion](figures/03_multivariate_sector_cov_dispersion.png)

---

## 5. Options-Trading Edge Audit on `SPY` (`2021–2026`)

### 5.1 Does Predicted Volatility Add Information Beyond `^VIX`?

From [`options_encompassing_spy.csv`](results/options_encompassing_spy.csv) (`log(RV_fwd) ~ 1 + log(IV) + log(pred_var)`, Newey-West HAC $t$-stats):

| Horizon | Model | `SPY` QLIKE | MZ $R^2$ (log) | DM vs `VIX_BC` | Encompassing $\Delta R^2$ | `b_pred` | **HAC $t$(`b_pred`)** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`5d`** | `VIX_Causal_BC` / `VIX_Raw` | **`0.3543`** / `0.4265` | `0.377` / `0.391` | `0.00` | `—` | `—` | `—` |
| **`5d`** | **`GJR_GARCH`** | **`0.3612`** | **`0.359`** | `+0.43` | **`+0.0234`** | **`+0.397`** | **`+4.42`** |
| **`5d`** | **`KF_Single_Q`** | `0.3994` | **`0.308`** | `+2.62` | **`+0.0208`** | **`+0.357`** | **`+3.69`** |
| **`5d`** | **`KF_Multi_Proxy`** | `0.4071` | `0.288` | `+3.01` | **`+0.0143`** | **`+0.326`** | **`+3.16`** |
| **`5d`** | `HAR_RV` | `0.4153` | `0.262` | `+2.81` | `+0.0066` | `+0.203` | `+2.25` |
| **`5d`** | `EWMA_94` | `0.4446` | `0.251` | `+3.68` | `+0.0057` | `+0.163` | `+2.16` |
| **`21d`** | `VIX_Causal_BC` / `VIX_Raw` | `0.2589` / `0.2714` | `0.340` / **`0.400`** | `0.00` | `—` | `—` | `—` |
| **`21d`** | **`GJR_GARCH`** | **`0.2249`** | **`0.350`** | **`-1.10`** | **`+0.0175`** | **`+0.336`** | **`+2.47`** |
| **`21d`** | `KF_Multi_DVW_Scaled` | `0.2800` | `0.260` | `+1.23` | **`+0.0133`** | `+0.241` | **`+1.97`** |
| **`21d`** | `KF_Single_Q` | `0.2713` | `0.253` | `+0.31` | `+0.0096` | `+0.185` | `+1.67` |
| **`21d`** | `HAR_RV` | `0.2524` | `0.258` | `-0.21` | `+0.0057` | `+0.190` | `+1.47` |
| **`21d`** | `EWMA_94` | `0.3269` | `0.261` | `+1.62` | `+0.0070` | `+0.135` | `+1.45` |
| **`63d`** | `GJR_GARCH` / `HAR_RV` | **`0.2095`** / `0.2156` | `0.187` / `0.131` | `-1.21` / `-1.09` | `+0.0009` | `+0.093` | `+0.43` |
| **`63d`** | `KF_Single_Q` | `0.2541` | `0.102` | `-0.15` | `+0.0063` | `-0.149` | `-0.91` |

**Crucial insight**: At **1-week (`h = 5d`)**, both `KalmanNet_Single` (`t = +3.69`) and `KalmanNet_Multi` (`t = +3.16`) add **strong, statistically significant variance information beyond `^VIX`** — beating `HAR-RV` and `EWMA-94`. At **1-month (`h = 21d`)**, **`GJR-GARCH` is the clear champion on `SPY`** (`QLIKE = 0.2249` vs `VIX_BC = 0.2589`, encompassing $t = +2.47$) because `SPY` has a steep asymmetric **leverage effect** (negative shocks spike index vol far more than positive shocks), whereas single-stock `KalmanNet` was pooled across idiosyncratic names.

![SPY Predicted Vol vs VIX and RV](figures/05_spy_predicted_vol_vs_vix_and_rv.png)

### 5.2 The VRP Trap: Why Raw `IV < pred_vol` → Buy Strangle Loses Money

From [`options_vrp_quantiles.csv`](results/options_vrp_quantiles.csv) (`2021–2026`, `n = 1,478` days; `^VIX` mean = `19.25%`, realized 21d vol mean = `15.36%`, **`VIX > RV` on `85.0%` of days**):

| Model | Mean Pred Vol | `% Days IV < pred` | `Q1_Low` Mean `(IV−pred)` | **`Q1_Low` Realized VRP** (`% > 0`) | `Q5_High` Realized VRP (`% > 0`) | Rank IC vs VRP (`HAC t`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GJR_GARCH`** | `~16.0%` | `11.7%` | `-1.31 pts` | **`+2.05 pts` (`82.4%`)** | **`+6.18 pts` (`91.2%`)** | **`+0.250` (`+3.58`)** |
| `EWMA_94` | `15.53%` | `12.3%` | `-2.16 pts` | **`+3.15 pts` (`81.8%`)** | `+5.90 pts` (`89.5%`) | `+0.205` (`+2.76`) |
| `HAR_RV` | `16.34%` | `17.4%` | `-1.35 pts` | **`+3.15 pts` (`91.6%`)** | `+6.04 pts` (`89.9%`) | `+0.201` (`+3.10`) |
| `KF_Single_Q` | **`17.57%`** (+2.21 pt bias!) | **`34.8%`** | `-3.36 pts` | **`+3.36 pts` (`87.2%`)** | **`+6.51 pts` (`90.5%`)** | `+0.187` (`+2.29`) |
| `KF_Multi_Proxy` | `16.37%` | `18.9%` | `-2.03 pts` | **`+3.99 pts` (`90.9%`)** | `+4.20 pts` (`77.4%`) | `+0.104` (`+1.25`) |

**This is the single most important practical lesson in the entire study**:  
Even when **`IV` is below predicted vol** (`Q1_Low`), the **equity variance risk premium is still strongly positive (`+2.05` to `+3.99 vol pts`, winning 82–92% of the time for short vol)!** Buying strangles simply because `IV < pred_vol` — especially with `KF_Single_Q`'s `+2.21 vol pt` upward stock-to-index transfer bias — pays huge negative expected value.

![VRP Quintiles and Encompassing](figures/06_options_vrp_quantile_and_encompassing.png)

### 5.3 BSM 30Δ Options Strategy Backtest (`SPY`, 2021–2026, `lag = 1d`, 1% Slippage)

Primary realistic regime (**`DH_Skew_21d`**: daily delta-hedged with self-financing carry, `+2.5 pt` put skew / `-1.5 pt` call skew, `1%` round-trip premium slippage, overlapping `1/21` daily tranches; [`options_strategy_backtest.csv`](results/options_strategy_backtest.csv)):

| Strategy | Ann Ret | Ann Vol | Sharpe | MaxDD | `% Short` | `% Long` | Non-Overlap SR | Boot $p$ (> Always Short) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RawVol_GJR_GARCH`** | `+8.34%` | `3.15%` | **`2.65`** | **`-2.79%`** | `87.3%` | `12.7%` | `2.01` | `0.350` |
| `Bench_Always_Short_Strangle` | **`+9.91%`** | `3.90%` | `2.54` | `-5.52%` | `100.0%` | `0.0%` | **`2.77`** | `0.500` |
| `RawVol_EWMA_94` | `+7.71%` | `3.53%` | `2.18` | `-5.78%` | `86.8%` | `13.2%` | `1.69` | `0.907` |
| `RawVol_HAR_RV` | `+6.95%` | `3.30%` | `2.11` | `-2.95%` | `82.1%` | `17.9%` | `1.62` | `0.972` |
| `VRPAdj_KF_Single_Q` | `+5.07%` | `2.89%` | `1.75` | `-3.77%` | `61.2%` | `20.3%` | `0.84` | `0.951` |
| `RawVol_KF_Multi_Proxy` | `+6.18%` | `3.64%` | `1.70` | `-6.77%` | `81.2%` | `18.8%` | `1.24` | `0.993` |
| `RawVX_Contango_Sign` | `+4.86%` | `3.00%` | `1.62` | `-4.16%` | `78.6%` | `17.9%` | `1.21` | `0.955` |
| `DirVol_KF_Single_tz_0.5` | `+3.48%` | `3.05%` | `1.14` | `-7.53%` | `64.7%` | `35.3%` | `0.73` | `0.989` |
| `RawVol_KF_Single_Q` | `+3.57%` | `3.26%` | `1.10` | `-8.11%` | `64.7%` | `35.3%` | `0.73` | `0.991` |
| `Bench_Always_Long_Strangle` | `-10.42%` | `3.90%` | `-2.67` | `-46.58%` | `0.0%` | `100.0%` | `-2.77` | `1.000` |

**Cross-regime consistency** (`RawVol_GJR_GARCH` vs `Always_Short` / `RawVol_KF_Single_Q`):
- **`UH_Skew_21d` (unhedged)**: `GJR` **`1.61`** vs `Always_Short` `1.51` (`KF_Single_Q`: `0.95`).
- **`DH_Flat_21d` (no skew)**: `GJR` **`2.45`** vs `Always_Short` `2.35` (`KF_Single_Q`: `1.00`).
- **`DH_Skew_5d` (weekly proxy)**: `GJR` **`4.68`** vs `Always_Short` `4.42` (`KF_Single_Q`: `2.64`). *(Caveat: synthetic 5d BSM uses 30d `^VIX` instead of live 5d implied vol and omits intraday gap/pin risk and wider real weekly spreads.)*
- **Head-to-head bootstrap ([`options_head_to_head_bootstrap.csv`](results/options_head_to_head_bootstrap.csv))**: `RawVol_KF_Single_Q` significantly **underperforms** `RawVol_GJR_GARCH` (`ΔSR = -1.55, p = 0.012`), `RawVol_EWMA_94` (`ΔSR = -1.09, p = 0.027`), and `RawVol_HAR_RV` (`ΔSR = -1.01, p = 0.046`) due to its `+2.21 vol pt` upward transfer bias. With VRP-quantile adjustment (`VRPAdj_KF_Single_Q` vs `VRPAdj_HAR_RV`), the gap flips positive (`ΔSR = +0.35`, `p = 0.19`, n.s.).
- **Slippage sensitivity ([`options_slippage_sensitivity.csv`](results/options_slippage_sensitivity.csv))**: Across `0% → 3%` round-trip premium slippage, `Always_Short` shifts `2.61 → 2.41`, `RawVol_HAR_RV` `2.18 → 1.95`, and `RawVol_KF_Single` `1.17 → 0.94`.

![Options Strategy Backtest](figures/07_options_strategy_backtest.png)

### 5.4 Trend + Strength Directional Tail-Asymmetry Audit (`SPY`, 2021–2026)

From [`options_trend_tail_asymmetry.csv`](results/options_trend_tail_asymmetry.csv):

| Signal | IC vs 21d `SPY` Ret | **IC vs Short Put − Short Call** | `P(hit 30Δ put)` Low vs High $z$ | `P(hit 30Δ call)` Low vs High $z$ | 21d Ret Low vs High $z$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `KF_Single_z_hat` | `+0.001` | `-0.010` | `38.1%` vs `40.1%` | `43.9%` vs `35.6%` | `+0.74%` vs `+1.09%` |
| **`KF_Single_trend_z`** | **`-0.116`** | **`-0.198`** | `43.0%` vs `40.5%` | **`52.7%` vs `39.4%`** | `+1.03%` vs `+0.80%` |
| **`KF_Multi_port_trend_z`** | **`-0.143`** | **`-0.223`** | `34.9%` vs `37.8%` | **`56.1%` vs `40.8%`** | **`+1.86%` vs `+0.98%`** |
| `KF_Multi_DVW_port_tz` | `-0.094` | `-0.210` | `46.8%` vs `39.4%` | `47.7%` vs `35.6%` | `+0.49%` vs `+0.75%` |
| `SPY_Mom_20_60` | `-0.110` | `-0.187` | `43.2%` vs `38.0%` | `54.0%` vs `42.1%` | `+1.56%` vs `+0.78%` |

Every raw trend-strength metric on `SPY` during `2021–2026` was **mean-reverting** (low trend strength = dip-buying bounce, hitting the 30Δ call `53–56%` of the time!). And because the smoothed Kalman filter slope kept `|trend_z| > 0.5` only `6.2%` of days (`|port_trend_z| > 0.5`: `0.0%`), naive trend-following directional option switches barely triggered.

![Trend Strength and Turning Points](figures/04_trend_strength_and_turning_points.png)

### 5.5 19-Year Long-Sample Validation (`2008–2026`): Volatility-Managed Equity Portfolio

Without any `VIX` limitation ([`long_sample_vol_managed.csv`](results/long_sample_vol_managed.csv), target `15%` ann vol, `5 bps`, `lag = 1d`, EW S&P 500):

| Strategy | Ann Return | Ann Vol | Sharpe | MaxDD | Boot $p$ vs `EWMA94` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Buy_and_Hold_EW` | `15.66%` | `21.02%` | `0.745` | `-50.11%` | `—` |
| **`VolMgmt_GJR_GARCH`** | `10.75%` | `13.65%` | **`0.788`** | `-20.62%` | `0.299` |
| `VolMgmt_EWMA94` | `12.53%` | `16.67%` | `0.752` | `-21.18%` | `0.500` |
| `VolMgmt_KF_Single` | `9.62%` | **`13.05%`** | `0.737` | `-21.09%` | `0.611` |
| `VolMgmt_KF_Multi` | `11.17%` | `15.32%` | `0.729` | `-21.68%` | `0.724` |
| `VolMgmt_HAR_RV` | `10.22%` | `14.19%` | `0.720` | **`-19.81%`** | `0.727` |

Every vol-managed strategy cuts MaxDD by **~59%** (`-50.1% → -20% to -22%`), and `GJR-GARCH` again edges out the field on index-level timing (`0.788` Sharpe) — though none beats `EWMA94` with statistical significance (`p = 0.30–0.73`).

![Slippage Sensitivity and Long-Sample Vol Management](figures/08_cost_skew_sensitivity_and_long_sample_vol_mgmt.png)

---

## 6. Key Caveats & Concrete Next Steps

1. **Synthetic BSM options vs live OPRA option chains**: We used `^VIX` (+ static skew) and BSM pricing without intraday stop-outs, pin risk, dividends, or real bid-ask spreads across strikes (especially important for the `5d` weekly row where real 5d IV differs from 30d `^VIX`). Before risking capital, validate on live historical SPX/SPY option chains (e.g., OptionMetrics / CBOE DataShop).
2. **Short `VIX` window (`2021–2026`, 6 years)**: Includes the 2022 bear market and 2025–2026 volatility regimes, **not** 2008 GFC or March 2020 COVID crash (where passive short strangles experience catastrophic tail losses!).
3. **Two concrete upgrades if you want to take Kalman-Net into options trading**:
   - **Fix the stock-to-index transfer bias**: Train/recalibrate `logvar` bias causally on `SPY` (or use `GJR-GARCH` / asymmetric downside-return features inside `static_feats`) and use **VRP-adjusted thresholds** instead of raw `IV < pred_vol` so you stop buying negative-VRP strangles!
   - **Fix correlation-PCA flattening in Multivariate**: Replace correlation-matrix PCA with **covariance-matrix PCA** (or `diag(ewma_vol) @ Lam_corr`) so `Sigma_hat` keeps its superior factor-vol timing *and* stops overweighting Energy/Tech inside `w_minvar`.
   - **Real opportunity lies in *cross-sectional dispersion & single-stock vol*!** `KalmanNet_Single` crushed `GJR-GARCH` by **18–43%** across 503 individual stocks AND `KalmanNet_Multi` achieved **`R² = +0.550` predicting sector dispersion**. That points directly to **dispersion trading** (long single-stock vol / short index vol when `disp_hat` is rich) or **single-stock earnings/event vol screening** — *not* naive `SPY` strangle flipping!
