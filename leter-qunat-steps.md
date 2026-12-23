 Setup B — True Options Dispersion Trade (Short Index Vol + Long Single-Stock / Sector Vol)

  1. Regime Entry Gate: Compare implied correlation (e.g., ^VIX vs weighted single-stock/sector IV, or CBOE COR1M if you have a feed) against KalmanNet_Multi predicted dispersion (disp_hat) / correlation. Enter when implied correlation is rich and
  disp_hat is high (index vol overpriced relative to single-name divergence).
  2. Short Leg: Short SPY/SPX 30Δ strangle (or ATM straddle) — always buy a cheap 5Δ–10Δ protective put wing so a correlation-1.0 crash (2008/2020) cannot blow up the trade.
  3. Long Legs (15–25 liquid mega-caps or 5–7 liquid Sector ETFs XLK/XLF/XLE/XLV/XLI/XLY/XLP, vega-neutral to the short SPY leg):
      • Vol screen (KalmanNet_Single): Prefer names where KalmanNet_Single pred_vol > Stock_IV (cheapest realized-vs-implied vol).
      • Directional skew from sp500_flow (63d–126d ranking):
          • Top-ranked flow stocks (stealth accumulation) → skew long-vol leg toward calls / call-heavy strangles.
          • Bottom-ranked flow stocks (buying exhaustion / high CMF) → skew long-vol leg toward puts / put-heavy strangles.
	• Critical caveat: You must add an earnings-date filter before running single-stock options dispersion (our DB has OHLCV only; holding long single-stock options through earnings without an earnings-jump model loses systematically to post-
	earnings IV crush). Using the Sector ETFs avoids single-stock earnings risk and cuts bid-ask drag dramatically.
