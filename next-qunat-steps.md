First fix the covariance PCA and then follow the implementation on the findings:

1. Is Single-Asset Kalman-Net better than baseline EM-KF purely for rendering a future path along the Ichimoku cloud?
   Split answer — YES for the confidence cone (±1σ / ±2σ bands), MARGINAL for the historical centerline:

  • Uncertainty cone projected across the 26-bar forward Ichimoku Kumo: Clearly YES.
      • Baseline S0_EM_KF had Mean NIS = 1.410 (bands ~19% too narrow during volatility spikes) and h=21 QLIKE 0.4108 (1-step NLL = -3.269).
      • S5_Full_3seed calibrated Mean NIS = 1.114 (1-step NLL = -3.426) and cut variance QLIKE by -14.6% (0.3508, p = 0.0001; h=5d: p = 4.8e-18, h=63d: p = 0.029).
      • Visually, that means Kalman-Net's projected price envelope expands promptly on regime breaks and contracts in calm trends instead of lagging or blowing out.
  • Historical smoothed centerline (level, slope): Almost identical visually.
      • smoothness: 0.00406 (EM-KF) vs 0.00385 (S5_Full, ~5% smoother); tracking_rmse: 0.000735 vs 0.000720 (~2% tighter); slope flips per 100 bars: 2.43 vs 2.40.
      • Where Kalman-Net adds real centerline value is its z_hat forecast head (IC = +0.020, 53.1% hit rate vs EM-KF's -0.0075), which avoids the classic linear-extrapolation overshoot.
  • Practical rendering recommendation for Nashboard's TradingChart.tsx:
      • Never extrapolate level + k * slope linearly for 26 bars — damp the slope (level + slope * Σ φ^j, φ ≈ 0.85) or anchor the 21–26 bar forward median to z_hat * sqrt(h * ewma_var20), and draw the ±1σ / ±2σ fan from Kalman-Net's sqrt(s2_hat).
      • Even better: the single-asset GRU(15→32) has only ~5,000 weights (~20 KB as .npz/JSON), so you can run inference in pure NumPy (< 1 ms per chart) inside backend/ without shipping PyTorch in the Docker image.

-> Implement the even better approach and render the projection "cone" on each single asset chart which is currently rendering the candlesticks and the ichimoku cloud. make it on/off able in the UI


2. Is Single-Asset Kalman-Net better than baseline EM-KF purely for rendering a future path along the Ichimoku cloud?
  Split answer — YES for the confidence cone (±1σ / ±2σ bands), MARGINAL for the historical centerline:

  • Uncertainty cone projected across the 26-bar forward Ichimoku Kumo: Clearly YES.
      • Baseline S0_EM_KF had Mean NIS = 1.410 (bands ~19% too narrow during volatility spikes) and h=21 QLIKE 0.4108 (1-step NLL = -3.269).
      • S5_Full_3seed calibrated Mean NIS = 1.114 (1-step NLL = -3.426) and cut variance QLIKE by -14.6% (0.3508, p = 0.0001; h=5d: p = 4.8e-18, h=63d: p = 0.029).
      • Visually, that means Kalman-Net's projected price envelope expands promptly on regime breaks and contracts in calm trends instead of lagging or blowing out.
  • Historical smoothed centerline (level, slope): Almost identical visually.
      • smoothness: 0.00406 (EM-KF) vs 0.00385 (S5_Full, ~5% smoother); tracking_rmse: 0.000735 vs 0.000720 (~2% tighter); slope flips per 100 bars: 2.43 vs 2.40.
      • Where Kalman-Net adds real centerline value is its z_hat forecast head (IC = +0.020, 53.1% hit rate vs EM-KF's -0.0075), which avoids the classic linear-extrapolation overshoot.
  • Practical rendering recommendation for Nashboard's TradingChart.tsx:
      • Never extrapolate level + k * slope linearly for 26 bars — damp the slope (level + slope * Σ φ^j, φ ≈ 0.85) or anchor the 21–26 bar forward median to z_hat * sqrt(h * ewma_var20), and draw the ±1σ / ±2σ fan from Kalman-Net's sqrt(s2_hat).
      • Even better: the single-asset GRU(15→32) has only ~5,000 weights (~20 KB as .npz/JSON), so you can run inference in pure NumPy (< 1 ms per chart) inside backend/ without shipping PyTorch in the Docker image.

-> Integrate into the sector over underweight elements and keep the existing layout and visual language clean — only 4 targeted additions:

  1. Dispersion & Risk Regime Strip (single compact bar placed between the 4-card OOS Validation Strip and the Overweight/Underweight basket cards):
      • Left pill badge:
	  • Emerald: High Dispersion (82nd pct) · 1.30× Sizing
	  • Slate: Normal Dispersion (51st pct) · 1.00× Sizing
	  • Amber: Compressed Dispersion (19th pct) · 0.50× Throttle
      • Right inline mono metrics:
	  • Pred Disp: 11.4%/yr · Sector Corr: 0.46 · Ex-Ante L/S Vol: 8.8% · Net β: 0.00 (raw +0.24)
      • Tooltip explaining the regime logic in one sentence (wider dispersion = larger payoff per unit of IC; compressed = macro-driven tape, throttle gross sizing).
  2. Weight, Pred Vol & Beta Footer on Existing Top-3 Overweight / Bottom-3 Underweight Cards:
      • Keep the exact 3+3 clickable ETF card grid; add one compact bottom mono line to each card:
	  • Overweight card: +23.4% wt (emerald pill) · Vol 15.8% · β 0.84
	  • Underweight card: -14.2% wt (rose pill) · Vol 26.1% · β 1.31
      • This makes the risk-parity / beta-neutral sizing immediately transparent (why a lower-vol sector gets a bigger allocation than a volatile Energy/Tech leg).
  3. Two Compact Columns in the Full 11-Sector Ranking Table:
      • Add Pred Vol / β (compact 15.8% / 0.84, right-aligned mono) and 2A Wt (+23.4%, —, -14.2%) alongside Flow / Px and CMF 63d.
  4. OOS Validation Card #1 + Collapsible OosBacktestChart Overlay:
      • In Card #1 (OOS Top-3 vs Bot-3 Net Sharpe), show a subtle comparison line: 2A Risk-Scaled: X.XX (DD -Y.Y%) right next to vs Price · Flow.
      • Inside the existing collapsible OosBacktestChart, plot 2A Risk-Scaled L/S as a second line alongside equal-weight Top-3 vs Bot-3 L/S so the actual OOS lift (or drawdown reduction) is always auditable right in the UI.
      • Update the ChartGuideCard entry in frontend/src/components/Sp500Tab.tsx with 2 short bullets explaining Dispersion Regime Scaling and Inverse-Vol / Beta-Neutral 2A weights.


NOTE! Never ship pytorch into production, any implementation into the backand requireing pytorch should use the ONNX runtime if other simplifications are not sufficient!
