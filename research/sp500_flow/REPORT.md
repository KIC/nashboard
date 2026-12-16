# S&P 500 Relative Dollar-Volume Flow: Multi-Horizon Forecasting Research Report

**Project**: Nashboard Quantitative Research (`research/sp500_flow/`)  
**Database Audited (Read-Only)**: `data/nashboard.db` (`1995-01-03` to `2026-12-14`, `8,041` full trading days, `503` constituents, `3,354,984` raw bars)  
**Out-of-Sample Evaluation**: `2003-01` to `2026-12` (`24` years, strictly purged & embargoed expanding walk-forward CV, `1`-day execution lag, `10 bps` one-way stock costs / `5 bps` ETF costs)

---

## 1. Executive Verdict

**Does Nashboard's S&P 500 dollar-volume flow contain genuine predictive signal for future price movement?**  
**Yes — specifically at medium-to-long horizons (`63d`, `126d`, `252d`), in cross-sectional stock selection and GICS sector rotation, AFTER fixing two major hidden statistical traps.** At short horizons (`1d`–`5d`), raw or clean directional flow is weak and easily consumed by trading costs (`5d` pure clean flow L/S Net Sharpe `0.28`, sector-neutral `-0.03`). Over **quarterly to semi-annual (`63d`–`126d`) and annual (`252d`) horizons**, engineered flow signals generate **statistically and economically significant out-of-sample alpha that survives size, volatility, sector, and survivorship controls**:

| Research Track | Verdict | Key Out-of-Sample Metric (2003–2026, 1d lag, net of costs) | Best Horizon |
| :--- | :--- | :--- | :--- |
| **Track A: Cross-Sectional Stock Selection** | **Strong Positive Signal** | Pure Flow (`C_all_flow_only`, *no price/momentum/Amihud*) achieves **Size/Vol-Neutral Rank IC = `0.0306` (`HAC t = 4.61`)** and **Size/Vol-Neutral L/S Net Sharpe = `1.06` (`-10.1%` MaxDD, `2020–26: 1.20`)** vs Price-Only (`IC = 0.0267` / `0.0197`, **Size/Vol-Neutral Sharpe `0.31` / `-0.02`**). Full Engineered (`E_full_engineered`) reaches **Size/Vol-Neutral IC = `0.0337` (`t = 4.14`)**, **Sector-Neutral L/S Net Sharpe = `1.49`**, **Long-Only Q5 Info Ratio = `1.52`**. | **`63d–126d`** (peak orthogonalized flow IC); `252d` for asymmetric accumulation (`t = +4.14`) |
| **Track B: GICS Sector Rotation** | **Clear Incremental Lift** | Adding Flow to Price (`Price_Plus_Flow`) boosts OOS Top-3 vs Bottom-3 Sector Net Sharpe from **`0.41 → 0.63` (`63d`)**, **`0.47 → 0.64` (`126d`)**, and **`0.57 → 0.65` (`252d`, `HAC t = 3.21`, `2020–26: 1.07`)**, while cutting MaxDD (`-39.0% → -26.7%` at `63d`). Dollar-volume share (`sec_dvol_share_63/126`) predicts sector outperformance with `IC = +0.106` (`t = 3.63–4.05`, FDR `q = 0.004`). | **`63d–252d`** |
| **Track C: Aggregate Market Timing & `SPY`/VX Fusion** | **Negative on Return Timing; Positive on Tail-Risk/Vol** | Aggregate flow does **not** beat Buy-and-Hold (`Sharpe 0.85`) or simple `12% Vol Targeting` (`Sharpe 0.99`, `boot p = 0.085`) on raw market returns (`Ridge_Flow_Only` Sharpe `0.59–0.88`, `p = 0.29–1.00`; 2021–26 `SPY` fusion `p = 0.75–0.98`). However, flow breadth (`mkt_vwap_breadth_126`, `mkt_ntg_breadth_63`) strongly forecasts **near-term volatility (`r = -0.55, t = -8.16`) & drawdowns (`t = +4.44`)**, and a causal 3-state GMM Flow-Vol filter halves MaxDD (`-27.0%` vs `-52.1%`, Sharpe `0.95`). | **`5d–10d`** (vol/drawdown risk); no reliable market return timing edge |

---

## 2. Data Audit & Two Critical Methodological Traps Uncovered

Before trusting any backtest, [`src/data.py`](src/data.py) and [`src/exp1_univariate_audit.py`](src/exp1_univariate_audit.py) audited `data/nashboard.db` strictly read-only (`mode=ro`):

1. **Partial Intraday Trailing Bar (`2026-12-15`)**:  
   `2026-12-15` had aggregate cross-sectional volume of `769,163,712` shares vs trailing 20-day median `3,401,047,808` (`22.6%`, an intraday snapshot). Our pipeline automatically dropped `2026-12-15`, leaving `8,041` complete daily bars (`1995-01-03` to `2026-12-14`), masked `7,638` zero-volume cells (`0.23%` of `3.35M` rows), and confirmed only `56` single-day `|ret| > 50%` events across 32 years.

2. **Trap #1 — Static `shares_outstanding` ($S_T$) Lookahead Leakage in Raw `F0`**:  
   Nashboard computes $\text{rel\_vol\_pct}_t = 100 \times \frac{\text{volume}_t}{\text{shares\_outstanding}_T}$ using **today's (`2026-12`)** share count $S_T$ across all 32 historical years. Companies that bought back shares over decades (e.g., `AAPL`, `MSFT`) appear to have artificially inflated historical turnover, whereas share diluters appear artificially depressed.
   - **Empirical Proof** ([exp1_static_shares_leakage.csv](results/exp1_static_shares_leakage.csv), Figure 1): Between `1997–2010`, raw `f0_gross_turn_63` has a **`+0.3715` Rank IC** with *future multi-decade stock appreciation through 2026* (`f0_abs_flow_63` = **`+0.2922`**), manufacturing fake `63d`/`252d` predictive IC (`+0.0455` / `+0.0638`).
   - **Solution (`F1`–`F3`)**: Every primary feature in our study is constructed so $S_T$ **cancels algebraically**: directional efficiency `net_to_gross_W = sum_W(sign*vol)/sum_W(vol)` (`ic_future_apprec = +0.0015`), abnormal turnover `vol / median_252(vol)` (`+0.0515`), volume-weighted return, up/down volume asymmetry, Chaikin Money Flow (CMF), Bulk Volume Classification (BVC), VWAP overhang, Kyle's $\lambda$, causal rolling Spectral PCA residuals, and difference-of-EMA bandpass flow.

3. **Trap #2 — Index-Entry Survivorship Bias via Size, Volatility, & Amihud**:  
   Because `sp500_constituents` contains today's `503` members backfilled to 1995, smaller/illiquid/volatile names from `1998–2015` that later grew into the S&P 500 exhibit huge backfilled returns (`f4_log_dvol_63` `252d` IC = `-0.171` in `2003–09` vs `-0.057` in `2020–26`; `f2_amihud_63` = `+0.193` vs `+0.106`).
   - **Solution**: We excluded `f2_amihud_*` from `C_all_flow_only`, evaluated **every** model on **`size_vol_neutral_ic`** (after cross-sectionally regressing out `f4_log_dvol_63` and `f4_vol_63`), **`ic_top200_largecap`** (top 200 largest dollar-volume stocks), **`2020–2026` low-survivorship era**, and **Size/Vol-Neutralized & Top-200 portfolio backtests** in Experiment 5.

![Static Shares Leakage Audit](figures/01_static_shares_leakage_audit.png)

---

## 3. Experiment 1: Univariate & Orthogonalized Signal Audit

Across `129` features × `6` horizons (`5, 10, 21, 63, 126, 252`), `286` univariate pairs and **`50` orthogonalized flow `(feature, horizon)` pairs** survived Benjamini-Hochberg FDR (`q < 0.05`) after cross-sectionally regressing out `f4_mom_12_1`, `f4_ret_21`, `f4_ret_5`, `f4_vol_63`, and `f4_log_dvol_63` ([exp1_orthogonalized_ic.csv](results/exp1_orthogonalized_ic.csv)):

| Horizon | Top Orthogonalized Flow Feature | Family | Ortho IC | HAC $t$ | FDR $q$ | Sec-Neutral IC | 2020–26 IC |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **5d** | `f2_vwap_dist_63` | Microstructure | `-0.0089` | `-3.57` | `0.0138` | `-0.0075` | `-0.0008` |
| **10d** | `f2_cmf_126` | Microstructure | `-0.0098` | `-3.79` | `0.0109` | `-0.0092` | `-0.0055` |
| **21d** | `f2_cmf_126` | Microstructure | `-0.0137` | `-3.95` | `0.0093` | `-0.0128` | `-0.0097` |
| **21d** | `f2_amihud_63` | Microstructure | `+0.0111` | `+3.58` | `0.0138` | `+0.0120` | `+0.0110` |
| **63d** | `f2_vol_ret_corr_63` | Microstructure | `-0.0169` | **`-4.45`** | **`0.0045`** | `-0.0180` | `-0.0084` |
| **63d** | `f1_vol_wret_63` | Clean Flow | `-0.0171` | `-3.84` | `0.0102` | `-0.0201` | `-0.0113` |
| **63d** | `f2_cmf_126` | Microstructure | `-0.0196` | `-3.70` | `0.0121` | `-0.0177` | `-0.0058` |
| **126d** | `f2_vol_wskew_63` | Microstructure | `-0.0138` | **`-4.02`** | **`0.0093`** | `-0.0124` | `-0.0123` |
| **126d** | `f3_band_63_126` | Spectral/Bandpass | `-0.0135` | `-3.72` | `0.0121` | `-0.0148` | `-0.0069` |
| **126d** | `f2_cmf_252` | Microstructure | `-0.0234` | `-3.37` | `0.0231` | `-0.0171` | `-0.0153` |
| **252d** | `f2_cmf_21` | Microstructure | `-0.0159` | `-3.91` | `0.0093` | `-0.0155` | `-0.0029` |
| **252d** | `f2_vol_absret_corr_126` | Microstructure | `+0.0232` | `+3.19` | `0.0288` | `+0.0075` | `+0.0220` |

**Economic Interpretation of the Sign Structure (Crucial Insight!)**:
- **Over 21d–126d, flow-return coupling & CMF are *contrarian* (exhaustion vs stealth absorption)**: High `f2_cmf_63/126` (closing near daily highs on heavy volume), positive `f2_vol_ret_corr_63` (volume spiking only on up-days), and positive `f2_vol_wskew_63` signal retail/crowded buying exhaustion and underperform by **`-4.2%` to `-7.2%` annualized** (`Q10 - Q1`, `t = -3.02` at `126d` for `f2_cmf_63`, [exp1_deciles.csv](results/exp1_deciles.csv)). Conversely, stocks absorbing heavy volume on down-days or near intraday lows outperform!
- **Over 189d–378d (`9–18` months), sustained directional volume asymmetry turns *positive***: In Experiment 5's 12-horizon scan ([exp5_horizon_decay.csv](results/exp5_horizon_decay.csv)), `f1_up_down_vol_asym_63` flips from near zero at `21d–63d` to **`+0.0197` (`HAC t = +3.95`) at `189d`**, **`+0.0206` (`t = +4.14`) at `252d`**, and **`+0.0221` (`t = +3.92`) at `378d`**, while pure price momentum `f4_mom_12_1` decays to `0.0075` (`t = +0.30`) at `252d`!

![Horizon IC Decay Curve](figures/02_horizon_ic_decay.png)

---

## 4. Experiment 2: Cross-Sectional Multi-Horizon ML / DL Shootout

Using `8` purged 3-year expanding folds (`2003–2026`, purge gap $\ge H + 2$ days) across `5` feature ablation sets and `6` model families (`Ridge`, `PLS`, `LGBM_Reg`, `LGBM_Rank`, PyTorch `GRN_ICNet` with Cosine-IC loss, and `Regime_Ensemble` via 3-state causal GMM), we evaluated **`156` out-of-sample models** ([exp2_ml_ablation.csv](results/exp2_ml_ablation.csv)).

### 4.1 Best Model per Horizon & Feature Set (with Survivorship Controls)

| Horizon | Feature Set | Best Model (by Size/Vol-Neut IC) | Raw OOS IC | **Size/Vol-Neutral IC** (`HAC t`) | Top-200 Large-Cap IC (`HAC t`) | D10–D1 Net Sharpe (`10 bps`) | Sec-Neutral Net Sharpe | Long-Only Q5 Info Ratio |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5d** | `A_price_only` | `Regime_Ensemble` | `0.0279` | `0.0216` (`6.21`) | `0.0245` (`3.79`) | `0.60` | `0.51` | `0.67` |
| **5d** | `B_clean_flow_only` | `LGBM_Reg` | `0.0196` | `0.0153` (`5.84`) | `0.0202` (`4.79`) | `0.28` | `-0.03` | `0.45` |
| **5d** | `C_all_flow_only` | `Regime_Ensemble` | `0.0228` | `0.0184` (`6.51`) | `0.0209` (`3.96`) | `0.67` | `0.38` | `0.58` |
| **5d** | `E_full_engineered` | `Regime_Ensemble` | `0.0273` | `0.0206` (`6.86`) | `0.0226` (`3.88`) | `0.76` | `0.63` | `0.80` |
| **21d** | `A_price_only` | `Regime_Ensemble` | `0.0509` | `0.0247` (`4.76`) | `0.0377` (`3.10`) | `1.00` | `1.06` | `1.05` |
| **21d** | `C_all_flow_only` | `Regime_Ensemble` | `0.0367` | `0.0216` (`5.54`) | `0.0301` (`3.14`) | `0.90` | `0.96` | `0.85` |
| **21d** | `E_full_engineered` | `Regime_Ensemble` | `0.0508` | **`0.0261`** (`5.41`) | `0.0365` (`3.14`) | **`1.15`** | **`1.22`** | **`1.16`** |
| **63d** | `A_price_only` | `Regime_Ensemble` | `0.0880` | `0.0286` (`3.57`) | `0.0552` (`2.76`) | `1.17` | `1.27` | `1.14` |
| **63d** | `C_all_flow_only` | `Regime_Ensemble` | `0.0611` | `0.0273` (`4.95`) | `0.0491` (`3.00`) | `0.97` | `1.06` | `0.94` |
| **63d** | `E_full_engineered` | `Regime_Ensemble` | `0.0904` | **`0.0312`** (`4.20`) | `0.0546` (`2.77`) | `1.22` (`LGBM_Rank: 1.25`) | **`1.38`** | **`1.30`** |
| **126d** | `A_price_only` | `Regime_Ensemble` | `0.1124` | `0.0267` (`2.39`) | `0.0634` (`2.27`) | `1.25` (`PLS: 1.30`) | `1.35` (`LGBM: 1.39`) | `1.18` |
| **126d** | **`C_all_flow_only`** | **`GRN_ICNet`** | `0.0709` | **`0.0306`** (`4.61`) | `0.0534` (`2.66`) | `1.11` (`RegEns: 1.13`) | `1.17` | `0.97` |
| **126d** | **`E_full_engineered`** | **`GRN_ICNet`** | `0.1104` | **`0.0337`** (`4.14`) | `0.0621` (`2.48`) | `1.28` (`LGBM_Reg: 1.33`) | `1.42` (`LGBM_Reg: 1.49`) | `1.28` (`LGBM_Reg: 1.52`) |
| **252d** | `A_price_only` | `Regime_Ensemble` | `0.1460` | `0.0150` (`1.06`, n.s.) | `0.0665` (`1.85`) | `1.34` (`LGBM_Reg: 1.43`) | `1.44` (`LGBM_Reg: 1.60`) | `1.24` (`LGBM_Reg: 1.50`) |
| **252d** | **`C_all_flow_only`** | **`GRN_ICNet`** | `0.0774` | **`0.0264`** (`3.23`) | `0.0542` (`2.12`) | `1.09` (`LGBM_Rank: 1.11`) | `1.12` | `0.92` |
| **252d** | **`E_full_engineered`** | **`LGBM_Rank`** | `0.1204` | **`0.0310`** (`3.34`) | `0.0539` (`1.69`) | `1.32` (`Ridge: 1.39`) | `1.47` (`LGBM_Reg: 1.61`) | `1.21` (`LGBM_Reg: 1.55`) |

![Ablation Heatmap](figures/03_ablation_heatmap.png)

### 4.2 Why `GRN_ICNet` + Flow Dominates Once Size/Vol Bias Is Stripped
Look at the middle panel of Figure 3 (`Size/Vol-Neutral OOS Rank IC`):
- At `252d`, **`A_price_only` drops to `0.0150` (`HAC t = 1.06`, statistically indistinguishable from zero!)** once size (`f4_log_dvol_63`) and volatility (`f4_vol_63`) are neutralized. Meanwhile, **pure flow `C_all_flow_only` (`GRN_ICNet`) holds `0.0264` (`t = 3.23`)** and `E_full_engineered` (`LGBM_Rank`) reaches **`0.0310` (`t = 3.34`)**!
- At `126d`, **`C_all_flow_only` (`GRN_ICNet`) hits `0.0306` (`t = 4.61`)** — outperforming every `A_price_only` model (`0.0267` max) *without touching a single price momentum or Amihud feature!* Combining Price + Engineered Flow (`E_full_engineered` + `GRN_ICNet`) reaches **`0.0337` (`t = 4.14`)**, a **+26% relative IC gain** over `A_price_only`.
- Directly trading the **Size/Vol-Neutralized `H=126` OOS residual** (Figure 8 / Section 7):
  - `A_price_only` (`LGBM_Reg`): Net Sharpe **`0.31`** (`MaxDD -39.3%`); `A_price_only` (`GRN_ICNet`): Net Sharpe **`-0.02`** (`MaxDD -51.5%`).
  - `E_full_engineered` (`LGBM_Reg`): Net Sharpe **`0.69`** (`MaxDD -18.2%`).
  - **`C_all_flow_only` (`GRN_ICNet`)**: Net Sharpe **`1.06` (`2020–26: 1.20`, `MaxDD -10.1%`)**!

In LightGBM gain decomposition ([exp2_feature_importance.csv](results/exp2_feature_importance.csv)), engineered flow families (`F1 + F2 + F3`) contribute **`59.6%` (`21d`), `56.5%` (`63d`), `57.0%` (`126d`), and `55.1%` (`252d`)** of total tree split gain, led by `f2_amihud_126/63`, `f3_flow_beta_pc1` (`3.07%` at `126d`), `f3_peer_ntg_126` (`2.63%`), `f2_cmf_126/252`, and `f2_vol_absret_corr_126`.

![Equity Curves and Drawdowns](figures/04_equity_curves_and_drawdowns.png)
![Feature Importance and Deciles](figures/05_feature_importance_and_deciles.png)

---

## 5. Experiment 3: GICS Sector Rotation Results

Aggregating the `503` stocks into `11` GICS sectors and testing purged walk-forward rotation (`2003–2026`, `lag = 1d`, `5 bps` ETF cost, [exp3_sector_ml.csv](results/exp3_sector_ml.csv)):

| Horizon | Model | `Price_Only` IC (`t`) | `Price_Only` Top3–Bot3 Sharpe | `Flow_Only` IC (`t`) | `Flow_Only` Top3–Bot3 Sharpe | **`Price_Plus_Flow` IC (`t`)** | **`Price_Plus_Flow` Top3–Bot3 Sharpe** | **`Price_Plus_Flow` MaxDD** | **Long-Only Top-3 IR** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10d** | `PLS` | `0.0449` (`3.12`) | `0.29` | `0.0408` (`2.98`) | `0.23` | `0.0455` (`3.12`) | **`0.39`** (`+4.7%`) | `-41.9%` | `0.36` |
| **21d** | `PLS` | `0.0655` (`3.35`) | `0.42` | `0.0549` (`2.84`) | `0.37` | `0.0690` (`3.46`) | **`0.47`** (`+5.7%`) | `-44.5%` | **`0.48`** |
| **63d** | `Ridge` | `0.0790` (`2.48`) | `0.41` | `0.0739` (`2.54`) | `0.43` | `0.0835` (`2.91`) | **`0.63`** (`+6.4%`, `20–26: 1.25`) | **`-26.7%`** | `0.48` |
| **63d** | `PLS` | `0.0872` (`2.79`) | `0.41` | `0.1012` (`2.92`) | `0.49` | **`0.1220`** (`3.54`) | `0.55` (`+6.7%`) | `-37.2%` | **`0.55`** (`+18.7%`) |
| **126d** | `PLS` | `0.1173` (`2.64`) | `0.47` | `0.1383` (`2.68`) | `0.55` | **`0.1609`** (`3.19`) | **`0.64`** (`+7.8%`, `20–26: 1.10`) | **`-28.2%`** | **`0.64`** (`+19.4%`) |
| **252d** | `PLS` | `0.1575` (`3.06`) | `0.57` | `0.1545` (`2.45`) | `0.56` | **`0.1802`** (`2.83`) | **`0.65`** (`+7.9%`, `20–26: 1.07`) | **`-24.2%`** | **`0.58`** (`+18.7%`) |

Key univariate driver ([exp3_sector_univariate.csv](results/exp3_sector_univariate.csv)): **`sec_dvol_share_63` / `sec_dvol_share_126`** (fraction of total S&P 500 dollar volume flowing into a sector) achieves `IC = +0.069` (`t = 4.02`) at `21d` and **`+0.106` (`t = 3.63`, FDR `q = 0.0047`) at `63d`**. Institutional sector allocation shifts precede sustained relative sector performance.

![Sector Rotation Results](figures/06_sector_rotation_results.png)

---

## 6. Experiment 4: Market Timing, Tail Risk & `SPY`/VX-Futures Fusion

1. **Market Return Timing (`2003–2026`, Equal-Weight S&P 500 Proxy, `5 bps` cost)** ([exp4_market_timing.csv](results/exp4_market_timing.csv)):
   - Equal-Weight Buy-and-Hold achieved **`15.94%` ann, Sharpe `0.85`, MaxDD `-52.1%`**.
   - Simple causal **`12% Vol Targeting`** achieved Sharpe **`0.99`**, MaxDD **`-22.8%`** (`boot p = 0.085`).
   - **`Ridge_Flow_Only`** failed to beat Buy-and-Hold at every horizon (`0.62` at `21d`, `0.59` at `63d`, `0.67` at `126d`, `0.88` at `252d`; bootstrap `p = 0.29–1.00`), and `Ridge_Flow_Plus_Price` trailed `Ridge_Price_Vol_Only` (`0.89` vs `1.05` at `252d`). No univariate macro flow feature passed `FDR q < 0.05` for forward market returns (`min q = 0.245`).
2. **Market Volatility & Drawdown Risk Forecasting (Strong Positive Signal)**:
   - Aggregate flow breadth strongly anticipates near-term market turbulence ([exp4_macro_univariate.csv](results/exp4_macro_univariate.csv)): at `5d–10d`, `mkt_vwap_breadth_126` and `mkt_ntg_breadth_63` correlate with forward realized volatility at **`r = -0.53` to `-0.55` (`HAC t = -8.16`)** and forward max drawdown at **`r = +0.22` to `+0.23` (`HAC t = +4.44`)**.
   - A causal 3-state **`GMM_FlowVol_Defensive`** regime filter cut MaxDD nearly in half (**`-27.0%` vs `-52.1%`**, Sharpe `0.95`, `DSR = 0.998`), though still trailing pure volatility targeting (`0.99`).
3. **Zero-Survivorship `SPY` + `VIX/VX-Futures` Live Fusion (`2021-11` to `2026-12`, OOS `2023-07+`)** ([exp4_spy_vx_fusion.csv](results/exp4_spy_vx_fusion.csv)):
   - In this ~3.5-year OOS bull period (`SPY` B&H Sharpe `0.92`, MaxDD `-19.0%`), neither `VolMacro_Only` (`0.68–0.85`), `Flow_Only` (`0.69–0.76`), nor `Fusion` (`0.60–0.71`) outperformed `SPY` B&H (`boot p = 0.75–0.98`), though Nashboard's `vix_spread_pct` (`r = -0.30, t = -2.41`) and `vx_contango_pct` (`r = -0.25, t = -1.85`) exhibited mild contrarian `63d` correlation.

![Market Timing and Regimes](figures/07_market_timing_regimes.png)

---

## 7. Experiment 5: Deep Dives & Robustness Stress Tests

Stress-testing both the top raw-Sharpe model (`H=252, Ridge, E_full_engineered`, base Net Sharpe `1.39`, [exp5_stress_tests.csv](results/exp5_stress_tests.csv)) and the survivorship-controlled `H=126` models:

- **Transaction Cost Resilience (`H=252, Ridge`)**:
  - Unconstrained Net Sharpe: `1.41` (`0 bps`) → `1.39` (`10 bps`) → `1.37` (`25 bps`) → **`1.34` (`50 bps`)**!
  - Sector-Neutral Net Sharpe: `1.52` (`0 bps`) → `1.50` (`10 bps`) → `1.47` (`25 bps`) → **`1.43` (`50 bps`)**!
  - Long-horizon overlapping tranches have low annual turnover, making the edge essentially immune to realistic institutional slippage.
- **Execution Lag & Schedule Stability**:
  - `lag_0d`: `1.39`, `lag_1d`: `1.39`, `lag_2d`: `1.38`, `lag_5d`: `1.38` — **zero close-auction bounce artifact!**
  - Four shifted 20-day rebalance schedules (`offset_0..3`): `1.37` to `1.41` (`< 0.04` spread).
  - Trimming top/bottom `1%` daily return outliers raises Sharpe to `1.63`.
- **Block-Bootstrap Confidence Interval (`1,000` draws, `21d` blocks)**:
  - `H=252, Ridge` 90% CI = **`[1.06, 1.75]`**, median `1.40`, **`P(Sharpe > 0) = 100.0%`**.
- **Regime Conditioning**: Stronger in low-vol (`1.68` vs `1.20`) and low flow-absorption / dispersed markets (`1.59` vs `1.27`), consistent with idiosyncratic flow signals shining when macro correlation is low.
- **Universe Slices & Survivorship Control (The Decisive Test)**:
  - `Excl_Top50_DollarVol` (`H=252, Ridge`): `1.40` (`2020–26: 1.48`); `BottomHalf_Liquidity`: `1.59` vs `TopHalf_Liquidity`: `0.65`.
  - **`Top200_LargeCap_Only` (`H=126`, low survivorship bias)**: `C_all_flow_only` (`GRN_ICNet`) achieves **`0.75` (`2020–26: 0.98`)** vs `A_price_only` `0.67` (`LGBM_Reg`) / `0.59` (`GRN_ICNet`).
  - **`SizeVol_Neutralized_Signal` (`H=126`, zero size/vol survivorship bias)**: **`C_all_flow_only` (`GRN_ICNet`) achieves Net Sharpe `1.06` (`2020–26: 1.20`, MaxDD `-10.1%`)** vs `E_full_engineered` `0.69` (`LGBM_Reg`) vs `A_price_only` **`0.31` (`LGBM_Reg`) / `-0.02` (`GRN_ICNet`)**! At `H=252`, `SizeVolNeut_FlowOnly` achieves **`0.72` (`-17.3%` MaxDD)** while `SizeVolNeut_PriceOnly` collapses to **`-0.34` (`-98.9%` MaxDD)**!

![Robustness Stress Tests](figures/08_robustness_stress_tests.png)

---

## 8. Actionable Recommendations for Nashboard

If you ever decide to upgrade Nashboard's **Tab 3 (S&P 500 Flow)** analytics in the future (production code was untouched in this research project):
1. **Eliminate Static-Shares Lookahead on Long Windows**: For multi-month/multi-year Streamgraph views (`1M–3Y`), normalize relative volume by each stock's **rolling 252-day median volume** (`rel_vol_ratio`) and display **dimensionless Net-to-Gross Flow Efficiency** (`net_to_gross_flow = sum(signed_flow) / sum(rel_vol)`) rather than raw `signed_flow_pct` summed with today's `shares_outstanding`.
2. **Add `CMF (63d/126d)` & `Up/Down Volume Asymmetry (63d)` as Flow-Divergence Signals**: Today's `⚡` divergence flags short-term `3d` flow/price mismatches; adding `63d–126d` CMF exhaustion (contrarian at `1–6M`) and `63d` up/down volume asymmetry (accumulation predictor at `9–18M`) directly surfaces the strongest empirical signals discovered here.
3. **Highlight Sector Dollar-Volume Share (`sec_dvol_share_63`) in "By Sectors"**: Adding each sector's share of total S&P 500 dollar flow (and its `63d` change) turns the Sector Streamgraph into a genuine `63d–252d` sector-rotation indicator (`IC = +0.106`, `t = 3.63`).
4. **Surface `Flow Absorption Ratio (PC1)` on the Volatility Tab**: Tracking the rolling PCA variance share of cross-sectional signed flows alongside VIX term structure provides a structural liquidity-fragility / volatility-regime indicator (`r = -0.55` with forward volatility via flow breadth).

---

## Artifact Index

- **Source Modules**: [`src/data.py`](src/data.py), [`src/features.py`](src/features.py), [`src/validation.py`](src/validation.py), [`src/models.py`](src/models.py), [`src/exp1_univariate_audit.py`](src/exp1_univariate_audit.py), [`src/exp2_cross_sectional_ml.py`](src/exp2_cross_sectional_ml.py), [`src/exp3_sector_rotation.py`](src/exp3_sector_rotation.py), [`src/exp4_market_timing.py`](src/exp4_market_timing.py), [`src/exp5_deep_dives.py`](src/exp5_deep_dives.py), [`src/plots.py`](src/plots.py), [`src/run_all.py`](src/run_all.py)
- **Result Tables**: [`results/exp1_static_shares_leakage.csv`](results/exp1_static_shares_leakage.csv), [`results/exp1_univariate_ic.csv`](results/exp1_univariate_ic.csv), [`results/exp1_orthogonalized_ic.csv`](results/exp1_orthogonalized_ic.csv), [`results/exp1_deciles.csv`](results/exp1_deciles.csv), [`results/exp2_ml_ablation.csv`](results/exp2_ml_ablation.csv), [`results/exp2_feature_importance.csv`](results/exp2_feature_importance.csv), [`results/exp3_sector_ml.csv`](results/exp3_sector_ml.csv), [`results/exp4_market_timing.csv`](results/exp4_market_timing.csv), [`results/exp4_spy_vx_fusion.csv`](results/exp4_spy_vx_fusion.csv), [`results/exp5_horizon_decay.csv`](results/exp5_horizon_decay.csv), [`results/exp5_stress_tests.csv`](results/exp5_stress_tests.csv)
- **Figures**: [`01_static_shares_leakage_audit.png`](figures/01_static_shares_leakage_audit.png), [`02_horizon_ic_decay.png`](figures/02_horizon_ic_decay.png), [`03_ablation_heatmap.png`](figures/03_ablation_heatmap.png), [`04_equity_curves_and_drawdowns.png`](figures/04_equity_curves_and_drawdowns.png), [`05_feature_importance_and_deciles.png`](figures/05_feature_importance_and_deciles.png), [`06_sector_rotation_results.png`](figures/06_sector_rotation_results.png), [`07_market_timing_regimes.png`](figures/07_market_timing_regimes.png), [`08_robustness_stress_tests.png`](figures/08_robustness_stress_tests.png)
