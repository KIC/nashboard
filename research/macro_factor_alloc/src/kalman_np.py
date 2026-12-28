"""Thin wrapper delegating pure-NumPy Kalman-Net inference to `backend/app/services/`.

Single source of truth lives in:
  - backend/app/services/kalman_sector_risk.py
  - backend/app/services/kalman_cone.py

Neither module imports FastAPI or Pydantic at module load time, so this stays
zero-dependency (NumPy + Pandas only) for the isolated CI retrain runner.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = str(REPO_ROOT / "backend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.services.kalman_sector_risk import compute_kalman_features_df  # noqa: E402


def compute_kalman_features_from_weights(
    sec_ret: pd.DataFrame,
    spy_ohlc: pd.DataFrame | None = None,
    *,
    multi_eval_start: str = "2008-01-02",
    single_eval_start: str = "2021-01-04",
) -> pd.DataFrame:
    """Compute the full 19-column `kalman.pkl` feature table via backend pure-NumPy services."""
    spy_close = None
    spy_high = None
    spy_low = None
    if spy_ohlc is not None and not spy_ohlc.empty and "Close" in spy_ohlc.columns:
        sp = spy_ohlc.copy()
        sp.index = pd.to_datetime(sp.index)
        sp = sp[~sp.index.duplicated(keep="last")].sort_index()
        spy_close = sp["Close"]
        spy_high = sp.get("High", sp["Close"])
        spy_low = sp.get("Low", sp["Close"])

    df = compute_kalman_features_df(
        sec_ret,
        spy_close=spy_close,
        spy_high=spy_high,
        spy_low=spy_low,
        multi_eval_start=multi_eval_start,
        single_eval_start=single_eval_start,
    )
    if df is None:
        raise RuntimeError("Failed to compute Kalman-Net features from backend weights")
    return df
