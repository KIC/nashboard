# Stage 15–16 Experiment Report: Per-Asset DD Brakes & Dedicated `XLE` Brake Sleeve

- **Branch**: `experiment/individual-breaks`
- **Date**: `2026-12-29`
- **Scope**: Research-only documentation (no production code or config modified; Stage 13 remains deployed).
- **Scripts**:
  - [`src/stage15_per_asset_dd_brake.py`](src/stage15_per_asset_dd_brake.py)
  - [`src/stage15b_per_asset_dd_followup.py`](src/stage15b_per_asset_dd_followup.py)
  - [`src/stage16_xle_dd_brake_sleeve.py`](src/stage16_xle_dd_brake_sleeve.py)
- **Generated CSVs** *(gitignored under `research/**/results/`)*:
  - `results/stage15_per_asset_dd_brake.csv`, `results/stage15_dd_brake_episodes.csv`
  - `results/stage15b_sleeve_plateau.csv`, `results/stage15b_sleeve_noramp_cap.csv`, `results/stage15b_escape_hatch.csv`
  - `results/stage16_xle_standalone_signals.csv`, `results/stage16_xle_dd_brake_matrix.csv`, `results/stage16_xle_episodes.csv`

---

## Executive Summary

With Stage 13's rolling-252d portfolio DD brake (`-12.76%` stop / `-8.70%` release), a single leveraged asset blow-up (such as `GLD` in Jan 2026) locks **100% of the portfolio in Cash for up to ~1 year** (`227d` longest streak; `92.3%` of 2026). We tested two hypotheses aimed at staying invested in stronger-trending assets during those locks:

1. **Stage 15 / 15b — Per-asset DD brakes replacing or blending the portfolio DD brake** (60+ variants + plateau sweep + escape hatches).
2. **Stage 16 — Dedicated `XLE` signal & DD-brake sleeve** (standalone signal audit + 113-spec brake-sleeve matrix + lag stress + 5-asset placebo controls).

### Verdict: **Keep Stage 13 unchanged**

- **Neither Stage 15 nor Stage 16 beat Stage 13's prod-parity baseline (`1.955` Sortino, `-17.40%` MaxDD)** on full-sample Sortino at zero lag.
- **Stage 15 nuance (useful trade-off, not promoted):** Replacing the hard 1-year portfolio cash lock with an **attributed sleeve-equity DD brake (`Slv14–15%`) + the existing portfolio soft-ramp** cut `Cash%` from `32.0% → 12.6%–13.0%` and max cash lock from `227d → 63d–84d`, kept `MaxDD = -17.33%`, and *beat* Stage 13 in `2008–2016` and `ex-2022/2026` (`2.110–2.126` vs `2.076`) — at the cost of `2022` (`-4.0%` vs `+16.4%`) and overall Sortino (`1.883–1.899` vs `1.955`, `p = 0.75–0.81`).
- **Stage 16 (clearly rejected):** Focused `EnergyRidge` (`ER_50/200/500`) had **negative** standalone 21d Rank IC in both halves (`-0.064 to -0.074`), `CausalTrend` (`TR`) had `-0.055`, and every zero-lag `XLE` brake sleeve trailed Stage 13 (`1.732–1.943` vs `1.955`). Crucially, **lagging `XLE_TR` by 63 trading days beat zero-lag** (`1.956` vs `1.894`), `PLACEBO_TLT_TR` beat every `XLE` variant (`1.991`, `p = 0.351`), and `XLE`'s `-10%` trailing stop chopped out of both the `2022` (`+19.2%` B&H → `-1.9%/-3.0%`) and `2026` (`+25.1%` B&H → `+0.1%/+0.7%`) rallies.

---

## Experimental Setup & Parity Note

- **Dataset**: `research/macro_factor_alloc/data/feature_dataset.pkl` & `stage6_outputs.pkl` (`1995-01-03 → 2026-12-23`, backtest window `2008-01-02 → 2026-12-23`).
- **Execution**: Exact Stage 13 stack (`RSP/GLD/TLT` + `XLE` Cash-only fallback + `Pair126_0.10/CPI3Acc` Gated Top-2 + `PE_50` + `-10%` trailing stop `cd=10d` + `0.75×` DSV floor), `5 bps` slippage + `100 bps` borrow spread, `lag=1d`.
- **Prod-parity baseline note**:
  - `stage12.simulate_gated_top2` updates `eq *= (1 - trade_l1 * tx_rate)` without re-assigning `eq_hist[t] = eq` → `SRt = 1.975, CAGR = 22.24%, MaxDD = -17.40%, R22 = +20.5%, R26 = +12.9%`.
  - Production [`backend/app/services/model_portfolio_daily.py`](../../backend/app/services/model_portfolio_daily.py) *does* re-assign `eq_hist[t] = eq` after transaction costs → **`SRt = 1.955, Shp = 1.283, CAGR = 22.00%, MaxDD = -17.40%, Calmar = 1.26, W1d = -14.71%, R22 = +16.4%, R26 = +12.9%`**.
  - All Stage 15 and Stage 16 comparisons use the **prod-parity `1.955` baseline**.
- **Bootstrap**: Circular block bootstrap (`B = 2000`, `block = 21d`, `seed = 42`) vs `BASE_S13`.

---

## Part 1 — Stage 15: Per-Asset vs Portfolio vs Blended DD Brakes

### Families Tested
1. **BASE / REF**: Exact Stage 13 hysteresis (`-12.76% / -8.70%`), `NO_DD_BRAKE` (pure `-10%` trailing stop), soft-ramp-only, wider budgets (`18%`, `22%`), shorter window (`126d`).
2. **Family A (`AssetPx`)**: Per-asset rolling 252d (and 126d) *underlying price* DD brake replacing the portfolio brake (fixed `10%–20%`, vol-normalized `0.75×/1.00×`, soft ramp, no-rotate ablation).
3. **Family B (`SleeveEq`)**: Per-asset rolling 252d (and `126d/189d`) *attributed strategy-equity* DD brake (tracks each asset's own P&L contribution while held by the portfolio — mirrors the leveraged drawdown that hit `GLD` in Jan 2026), plus `PxHeal` early recovery release on new `63d/126d` highs.
4. **Family C1 (`TwoTier`)**: `SleeveEq` or `AssetPx` brake + portfolio soft-ramp / catastrophic portfolio cap (`16%–25%`).
5. **Family C2 (`Blend`)**: Continuous blend `scale_j = α × port_scale + (1 - α) × asset_scale` (`α ∈ {0.30, 0.50, 0.70}`).
6. **Family C3 (`CulpritOnly`)**: On portfolio DD brake, exclude the culprit asset(s) while letting non-culprit assets trade at `0.35×–1.00×` *(note: in `stage15`, exiting the soft ramp could jump scale from `~0.10 → 0.75`, widening MaxDD)*.
7. **Family C4 (`AND`)**: Intersection of portfolio and per-asset brakes.

### Key Results (`stage15_per_asset_dd_brake.csv`)

| Family | Variant | SRt | Δ vs S13 | `p` | Shp | CAGR | MaxDD | Calmar | `08–16` | `17–26` | `ex-26` | `10 bps` | Cash% | MaxCsD | `Csh26%` | `2022` | `2026` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BASE** | **`BASE_S13_PortHyst_88_60`** | **1.955** | 0.000 | 1.000 | **1.283** | 22.00% | -17.40% | **1.26** | 1.789 | **2.093** | **2.074** | **1.852** | 32.0% | 227d | 92.3% | **+16.4%** | +12.9% |
| C3 | `C3_CulpritOnly_Alt0.75x+Cap20%` | 1.902 | -0.053 | 0.637 | 1.258 | 23.05% | -28.81% | 0.80 | 1.969 | 1.845 | 2.029 | 1.787 | 18.2% | 143d | 32.9% | -13.8% | +12.2% |
| C4 | `C4_AND_Port+Slv12.8%` | 1.897 | -0.058 | 0.786 | 1.254 | 21.29% | -17.40% | 1.22 | 1.933 | 1.873 | 2.013 | 1.794 | 31.3% | 227d | 92.3% | +16.4% | +12.7% |
| C2 | `C2_Blend70_Port+Slv12.8%` | 1.891 | -0.064 | 0.680 | 1.262 | 22.76% | -28.46% | 0.80 | 2.041 | 1.766 | 2.040 | 1.789 | **12.4%** | 84d | **25.2%** | -11.2% | +4.7% |
| C1 | `C1_Slv10%+PortCap18%` *(ramp on)* | 1.885 | -0.070 | 0.707 | 1.253 | 21.57% | -22.34% | 0.97 | 1.908 | 1.869 | 1.991 | 1.781 | 15.1% | **63d** | **25.2%** | -3.9% | **+13.4%** |
| REF | `REF_PortSoftRampOnly_NoStop` | 1.809 | -0.146 | 0.988 | 1.202 | 20.60% | -17.53% | 1.18 | 1.692 | 1.909 | 1.922 | 1.703 | 11.5% | 42d | 32.9% | -4.0% | +11.2% |
| REF | `REF_PortHyst_Budget18%` | 1.796 | -0.159 | 0.976 | 1.199 | 21.56% | -21.71% | 0.99 | 1.638 | 1.931 | 1.904 | 1.696 | 20.3% | 159d | 82.9% | -4.2% | +10.3% |
| B | `B_SleeveEq_12.8%_PlusPortRamp` | 1.763 | -0.192 | 0.981 | 1.177 | 19.96% | **-17.33%** | 1.15 | 1.858 | 1.685 | 1.874 | 1.656 | 13.3% | 84d | **25.2%** | -4.0% | +10.7% |
| B | `B_SleeveEq_12.8%_NoPortRamp` | 1.758 | -0.197 | 0.796 | 1.193 | **24.76%** | -51.16% | 0.48 | **2.229** | 1.373 | 1.969 | 1.665 | 15.5% | 84d | 26.8% | -34.4% | -6.3% |
| A | `A_AssetPx_12.8%_PlusPortRamp` | 1.476 | -0.479 | 0.984 | 1.000 | 16.30% | -24.27% | 0.67 | 1.503 | 1.454 | 1.564 | 1.382 | 20.1% | 126d | 25.2% | -9.9% | +10.7% |
| REF | `REF_NO_DD_BRAKE_PureTrail10` | 1.411 | -0.544 | 0.997 | 0.973 | 20.61% | -51.20% | 0.40 | 1.487 | 1.348 | 1.562 | 1.319 | 11.7% | 42d | 32.9% | -28.8% | -4.0% |
| A | `A_AssetPx_12.8%_NoPortRamp` | 1.005 | -0.950 | 1.000 | 0.709 | 14.22% | -52.17% | 0.27 | 1.072 | 0.942 | 1.162 | 0.924 | 19.7% | 126d | 25.2% | -28.2% | -13.6% |

*(In `C1_Slv12.8%+PortCap{16,18,20,22,25}%`, all five caps produced identical metrics `1.763 / -17.33%` because `port_soft_ramp=True` already kept equity DD inside `-17.33%`.)*

### Stage 15 Historical DD-Brake Episodes (What Did Other Assets Do?)

| Start | End | Days | Culprit | `RSP%` | `GLD%` | `TLT%` | `XLE%` | `Cash%` | `S13` | `NoBrk` | `A_Px` | `B_Slv` | `C1_Slv10%` | `C2_Blend70` | `C3_Culprit` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2010-02-04 | 2010-12-06 | 211 | GLD | +18.8 | +28.0 | +10.1 | **+18.3** | +0.1 | +0.1 | +45.8 | +0.9 | +3.8 | +10.5 | +9.9 | +39.2 |
| 2012-03-14 | 2012-08-22 | 112 | GLD | -0.1 | -1.1 | +10.5 | -2.2 | 0.0 | 0.0 | +1.0 | -1.8 | -0.2 | -1.9 | +0.5 | -9.4 |
| 2013-05-15 | 2014-03-28 | 219 | GLD | +16.3 | -9.6 | -3.7 | **+11.5** | 0.0 | 0.0 | -2.9 | +16.6 | +1.2 | +6.5 | +11.8 | +14.0 |
| 2016-01-11 | 2016-08-22 | 155 | RSP | +18.0 | +20.9 | +14.9 | **+25.9** | +0.2 | +0.2 | +6.5 | -1.0 | +6.9 | +9.9 | +7.6 | +3.7 |
| 2022-01-25 | 2022-09-28 | 170 | RSP | -13.8 | -10.1 | -25.8 | **+19.2** | +1.0 | **+1.0** | -27.0 | -1.6 | -3.4 | -3.4 | -7.5 | -10.9 |
| 2023-09-26 | 2024-02-05 | 90 | RSP | +10.0 | +5.6 | +7.3 | -7.0 | +1.9 | +1.9 | +12.2 | +0.9 | +2.9 | +2.9 | +5.4 | +20.2 |
| 2026-01-30 | 2026-12-23 | 226 | GLD | +10.6 | -33.2 | -4.5 | **+25.1** | +3.5 | **+3.4** | -12.1 | +1.6 | +1.6 | +1.6 | -4.1 | +2.7 |

### Stage 15b Follow-Up: `SleeveEq%` Plateau WITH Portfolio Soft-Ramp ON

| Variant | SRt | `p` | Shp | CAGR | MaxDD | `08–16` | `17–26` | `ex-22` | `ex-26` | `ex-22/26` | Cash% | MaxCsD | `Csh26%` | `2022` | `2026` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Slv6.0%+PortRamp` | 1.171 | 0.995 | 0.795 | 12.09% | -19.89% | 0.738 | 1.519 | 1.147 | 1.222 | 1.196 | 24.7% | 109d | 25.2% | +13.9% | +13.4% |
| `Slv8.0%+PortRamp` | 1.550 | 0.942 | 1.051 | 16.93% | -26.69% | 1.582 | 1.523 | 1.598 | 1.631 | 1.685 | 20.0% | 53d | 25.2% | +3.3% | +13.4% |
| `Slv9.0%+PortRamp` | 1.877 | 0.675 | 1.247 | 21.34% | -20.13% | **2.161** | 1.626 | 1.974 | 1.983 | 2.091 | 14.8% | **63d** | 25.2% | -4.0% | +13.4% |
| `Slv10.0%+PortRamp` | 1.885 | 0.707 | 1.253 | 21.57% | -22.34% | 1.908 | 1.869 | 1.982 | 1.991 | 2.099 | 15.1% | **63d** | 25.2% | -3.9% | +13.4% |
| `Slv12.0%+PortRamp` | 1.819 | 0.929 | 1.209 | 20.57% | -17.33% | 1.982 | 1.685 | 1.913 | 1.936 | 2.042 | 12.9% | **63d** | 25.2% | -4.0% | +10.7% |
| `Slv12.8%+PortRamp` | 1.763 | 0.981 | 1.177 | 19.96% | -17.33% | 1.858 | 1.685 | 1.855 | 1.874 | 1.978 | 13.3% | 84d | 25.2% | -4.0% | +10.7% |
| `Slv14.0%+PortRamp` | 1.883 | 0.812 | 1.249 | 21.60% | -17.33% | 1.858 | 1.908 | 1.979 | 2.002 | 2.110 | 13.0% | 84d | 25.2% | -4.0% | +10.9% |
| **`Slv15.0%+PortRamp`** | **1.899** | 0.752 | **1.259** | **21.82%** | **-17.33%** | 1.889 | **1.911** | **1.996** | **2.018** | **2.126** | **12.6%** | **63d** | 26.0% | -4.0% | +11.4% |
| `Slv16.0%+PortRamp` | 1.847 | 0.933 | 1.225 | 21.05% | -17.33% | 1.775 | 1.909 | 1.942 | 1.963 | 2.070 | 13.3% | 84d | 32.9% | -4.0% | +11.2% |

- **2022 diagnostic**: Stage 13 held `RSP 0.044`, `GLD 0.215`, `TLT 0.000`, `XLE 0.053` (`27` XLE days) → `+16.4%`. `Slv10%+PortRamp` stayed partially invested (`RSP 0.070`, `GLD 0.174`, `TLT 0.028`, `XLE 0.008`, `12` XLE days) → `-3.9%`.
- **`NoRamp + Hard PortCap` check** (top cell): `Slv12.8%_NoRamp_Cap20%` hit `1.920` Sortino (`26.09%` CAGR, `2.229` in `08–16`), but widened `MaxDD` to `-34.89%` (`R22 = -17.1%`).
- **Known caveat in `stage15b_per_asset_dd_followup.py` Part 3**: `simulate_escape_hatch` gated entry on `dd_cd == 0`, which resets to `4` every day while `cur_dd >= 12.76%` (so Part 3's escape hatches only fired `0.6%–2.7%` of days). Part 1 and Part 2 (`SleeveEq` plateau and `NoRamp + Cap`) are unaffected. This bug was fixed via a one-shot `brk_entry_cd` in Stage 16.

---

## Part 2 — Stage 16: Dedicated `XLE` Signal & DD-Brake Sleeve

Prompted by `XLE` rallying **`+19.2%` in 2022** and **`+25.1%` in 2026** (plus `+18.3%` in 2010, `+11.5%` in 2013, `+25.9%` in 2016) during Stage 13 cash locks, we ran a 4-part matrix with exact prod-parity Stage 13 (`1.955`) outside the brake and a one-shot `brk_entry_cd = 4` entry cooldown inside the brake.

### 2A. Standalone `XLE` Signal Audit (`2008–2026`, all days — before touching DD brake)

`EnergyRidge` (`ER_50/200/500`) used a focused 32-feature subset already in `feature_dataset.pkl` (`oil_*`, `ovx*`, `contango_oil_proxy_*`, `sec_xle_*`, `cpi_*`, `dxy_*`, `t10y*`, `gr_oil_*`, `gr_t10y2y_*`).

| Signal | `IC_all` | `IC_08_16` | `IC_17_26` | `IC_ex22/26` | `IC_14_16` | `IC_2022` | `IC_2026` | SRt | Shp | CAGR | MaxDD | Duty% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MR`** *(generic MacroRidge)* | **+0.049** | -0.038 | **+0.134** | **+0.044** | -0.108 | -0.013 | **+0.181** | 0.371 | 0.263 | 4.1% | -39.2% | 49.8% |
| `Agree_MR_TR` | +0.032 | -0.014 | +0.065 | +0.005 | -0.071 | -0.147 | +0.039 | **0.398** | **0.282** | 3.2% | **-20.7%** | 18.9% |
| `TR` *(CausalTrend 63/126/252)* | -0.055 | -0.030 | -0.087 | -0.076 | +0.054 | -0.272 | -0.246 | 0.274 | 0.199 | 3.4% | -41.4% | 59.5% |
| `ER_200` *(EnergyRidge α=200)* | -0.069 | -0.083 | -0.057 | -0.054 | -0.222 | -0.013 | -0.508 | 0.029 | 0.021 | 1.1% | -39.2% | 58.1% |
| `ER_50` *(EnergyRidge α=50)* | -0.074 | -0.080 | -0.064 | -0.062 | -0.210 | -0.024 | -0.543 | 0.023 | 0.017 | 1.0% | -39.0% | 52.4% |
| `ER_500` *(EnergyRidge α=500)* | -0.064 | -0.087 | -0.048 | -0.047 | -0.233 | +0.021 | -0.458 | 0.079 | 0.058 | 1.5% | -39.2% | 58.6% |
| `Blend_MR_TR` | -0.001 | -0.053 | +0.039 | -0.022 | -0.044 | -0.270 | -0.026 | 0.196 | 0.143 | 2.5% | -51.0% | 63.9% |
| `Blend_ER_TR` | -0.086 | -0.078 | -0.102 | -0.111 | -0.028 | -0.339 | -0.388 | 0.176 | 0.128 | 2.3% | -40.2% | 62.6% |
| `Blend_3` | -0.013 | -0.074 | +0.034 | -0.029 | -0.135 | -0.232 | -0.202 | 0.248 | 0.180 | 3.0% | -46.8% | 62.2% |

None of the `XLE` signals achieved positive 21d Rank IC in both `2008–2016` and `2017–2026`.

### 2B. DD-Brake Sleeve Matrix Highlights + Lag Stress + Asset Placebos

| Group | Variant | SRt | Δ vs S13 | `p` | Shp | CAGR | MaxDD | Calmar | `08–16` | `17–26` | `ex-22/26` | `10 bps` | Cash% | MaxCsD | `Csh26%` | `2022` | `2026` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PLACEBO** | `PLACEBO_TLT_TR_s0.50_c1.0` | **1.991** | +0.036 | 0.351 | **1.322** | 23.70% | -17.43% | 1.36 | 1.907 | 2.067 | 2.109 | **1.884** | 23.7% | 227d | 92.3% | +16.4% | +12.9% |
| **LAG** | `LAG63d_XLE_TR_s0.50` *(3m stale)* | 1.956 | +0.001 | 0.483 | 1.303 | **23.81%** | **-16.39%** | **1.45** | **2.070** | 1.859 | **2.204** | 1.848 | 13.9% | 143d | 20.3% | +0.3% | +9.9% |
| **BASE** | **`BASE_S13_CashInBrake`** | **1.955** | 0.000 | 1.000 | 1.283 | 22.00% | -17.40% | 1.26 | 1.789 | **2.093** | 2.076 | 1.852 | 32.0% | 227d | 92.3% | **+16.4%** | +12.9% |
| GATE | `XLE_Blend_MR_TR_Oil126>0_s0.50` | 1.943 | -0.012 | 0.552 | 1.288 | 22.95% | -23.61% | 0.97 | 1.876 | 2.002 | 2.112 | 1.835 | 17.6% | 143d | 20.3% | +10.8% | +12.3% |
| GATE | `XLE_ER_200_thr0.50_s0.50` | 1.937 | -0.018 | 0.631 | 1.276 | 22.03% | -17.82% | 1.24 | 1.773 | 2.075 | 2.066 | 1.835 | 27.9% | 219d | 74.4% | +16.4% | +11.7% |
| LAG | `LAG21d_XLE_Blend_MR_TR_s0.50` | 1.920 | -0.035 | 0.610 | 1.279 | 23.20% | -16.89% | 1.37 | 2.013 | 1.841 | 2.180 | 1.812 | 15.5% | 155d | 20.3% | -2.3% | +10.0% |
| GATE | `XLE_Blend_MR_TR_OVXcalm_s0.50` | 1.919 | -0.036 | 0.625 | 1.275 | 22.90% | -21.12% | 1.08 | 1.949 | 1.895 | 2.149 | 1.809 | 16.2% | 143d | 24.0% | -0.3% | +13.1% |
| GUARD | `XLE_Blend_MR_TR_s0.50_stop8%_catCap18%` | 1.916 | -0.039 | 0.603 | 1.275 | 22.90% | -19.90% | 1.15 | 1.955 | 1.886 | 2.151 | 1.807 | 16.1% | 143d | 20.7% | +0.8% | +10.3% |
| SIG | `XLE_Agree_MR_TR_s0.25_c1.0` | 1.909 | -0.046 | 0.714 | 1.260 | 21.67% | -17.40% | 1.25 | 1.850 | 1.963 | 2.105 | 1.804 | 22.3% | 143d | 47.2% | +1.6% | +14.1% |
| SIG | `XLE_Blend_MR_TR_s0.50_c1.0` | 1.907 | -0.048 | 0.632 | 1.268 | 22.71% | -21.12% | 1.08 | 1.949 | 1.874 | 2.149 | 1.799 | 16.0% | 143d | 20.3% | -0.3% | +10.0% |
| SIG | `XLE_TR_s0.50_c1.0` | 1.894 | -0.061 | 0.665 | 1.262 | 22.75% | -21.15% | 1.08 | 1.960 | 1.839 | 2.134 | 1.785 | 14.3% | **80d** | 20.3% | +0.4% | +10.0% |
| SIG | `XLE_MR_s0.50_c1.0` | 1.869 | -0.086 | 0.735 | 1.242 | 22.01% | -19.26% | 1.14 | 1.898 | 1.849 | 2.123 | 1.763 | 19.1% | 105d | 20.3% | -2.3% | +9.4% |
| PLACEBO | `PLACEBO_RSP_TR_s0.50_c1.0` | 1.862 | -0.093 | 0.755 | 1.240 | 22.17% | -25.59% | 0.87 | 1.778 | 1.934 | 2.054 | 1.754 | 16.4% | 141d | **13.4%** | +0.5% | **+15.7%** |
| PLACEBO | `PLACEBO_RSP_MDL_s0.50_c1.0` | 1.850 | -0.105 | 0.776 | 1.239 | 22.36% | -26.58% | 0.84 | 1.768 | 1.923 | 2.045 | 1.741 | 14.4% | 141d | 42.7% | -0.8% | +13.4% |
| PLACEBO | `PLACEBO_TLT_MDL_s0.50_c1.0` | 1.838 | -0.117 | 0.875 | 1.221 | 21.60% | -21.35% | 1.01 | 1.846 | 1.834 | 2.103 | 1.729 | 18.1% | 105d | 26.0% | -4.6% | +6.7% |
| PLACEBO | `PLACEBO_UUP_TR_s0.50_c1.0` | 1.803 | -0.152 | 0.973 | 1.199 | 20.84% | -17.77% | 1.17 | 1.675 | 1.913 | 1.993 | 1.695 | 17.2% | 165d | 29.3% | +0.2% | +13.2% |
| PLACEBO | `PLACEBO_GLD_TR_s0.50_c1.0` | 1.766 | -0.189 | 0.982 | 1.174 | 20.43% | -24.68% | 0.83 | 1.805 | 1.735 | 2.043 | 1.661 | 22.6% | 219d | 76.0% | -8.9% | +4.7% |
| PLACEBO | `PLACEBO_DBC_TR_s0.50_c1.0` | 1.727 | -0.228 | 0.982 | 1.152 | 19.85% | -19.21% | 1.03 | 1.633 | 1.809 | 1.955 | 1.622 | 21.5% | 203d | 22.8% | -2.5% | +12.3% |

### 2C. Return Inside Each of the 7 Stage 13 DD-Brake Episodes

| Start | End | Days | Culprit | `XLE` B&H | `S13` | `XLE_TR` | `XLE_MR` | `XLE_BlMR` | `XLE_ER_200` | `XLE_AgMR` | `P_RSP_TR` | `P_GLD_TR` | `P_TLT_TR` | `P_DBC_TR` | `P_UUP_TR` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2010-02-04 | 2010-12-06 | 211 | GLD | +18.3% | +0.1% | **+25.4%** | +22.9% | +23.4% | **+27.0%** | +7.8% | +31.2% | +15.3% | **+25.4%** | +2.0% | +9.2% |
| 2012-03-14 | 2012-08-22 | 112 | GLD | -2.2% | 0.0% | -2.3% | -4.6% | -2.7% | -0.8% | 0.0% | -9.1% | -0.5% | **+7.4%** | -2.7% | 0.0% |
| 2013-05-15 | 2014-03-28 | 219 | GLD | +11.5% | 0.0% | **+16.0%** | +5.2% | **+16.0%** | +0.7% | +6.0% | +3.4% | 0.0% | +2.0% | -0.5% | -1.8% |
| 2016-01-11 | 2016-08-22 | 155 | RSP | +25.9% | +0.2% | +2.2% | +1.9% | +1.5% | -1.9% | +0.6% | +0.1% | +5.0% | -1.3% | -3.7% | -1.2% |
| 2022-01-25 | 2022-09-28 | 170 | RSP | **+19.2%** | **+1.0%** | **-1.9%** | **-3.0%** | **-2.1%** | -2.1% | -2.9% | -1.7% | -5.8% | +1.0% | -1.4% | -2.1% |
| 2023-09-26 | 2024-02-05 | 90 | RSP | -7.0% | +1.9% | -1.2% | +1.9% | +1.9% | +1.1% | +1.9% | +1.5% | +1.5% | +0.3% | +0.2% | -1.0% |
| 2026-01-30 | 2026-12-23 | 226 | GLD | **+25.1%** | **+3.4%** | **+0.7%** | **+0.1%** | **+0.7%** | +0.5% | +0.4% | +5.9% | -4.1% | +3.4% | +2.8% | +3.7% |

### Why Stage 16 Was Rejected
1. **No standalone `XLE` edge**: `ER_50/200/500` and `TR` were negative IC across both halves; `MR` only worked in `2017–2026` (`-0.038` in `2008–2016`).
2. **Whipsaw under the `-10%` trailing stop**: Even though `XLE` rallied `+19.2%` in `2022` and `+25.1%` in `2026`, violent mid-trend pullbacks stopped the sleeve out (`-1.9% / -3.0%` in 2022, `+0.1% / +0.7%` in 2026 — worse than T-bills).
3. **Stale signals beat live signals**: `LAG63d_XLE_TR_s0.50` (`1.956`, `-16.39%` MaxDD) beat zero-lag `XLE_TR_s0.50` (`1.894`, `-21.15%` MaxDD), confirming 7-episode timing luck.
4. **Placebo check**: `PLACEBO_TLT_TR_s0.50_c1.0` beat every `XLE` variant (`1.991`, `23.70%` CAGR, `-17.43%` MaxDD), though it also fails promotion criteria (`p = 0.351`, only `4.1%` of days, all 3 active episodes pre-2017 during the ZIRP bond bull).

---

## Reproducibility

```bash
research/macro_factor_alloc/.venv/bin/python research/macro_factor_alloc/src/stage15_per_asset_dd_brake.py
research/macro_factor_alloc/.venv/bin/python research/macro_factor_alloc/src/stage15b_per_asset_dd_followup.py
research/macro_factor_alloc/.venv/bin/python research/macro_factor_alloc/src/stage16_xle_dd_brake_sleeve.py
```

## Potential Follow-Ups (Not Tested Yet)
- A **wide-stop or stop-less, low-weight (`0.25×` unlevered) `XLE` sleeve** specifically checking whether removing the `-10%` trailing stop captures `2022`/`2026` without blowing out `2014–2016`.
- Fixing `dd_cd == 0` in `stage15b_per_asset_dd_followup.py` Part 3 (`escape_hatch`) if revisiting non-`XLE` escape hatches.
