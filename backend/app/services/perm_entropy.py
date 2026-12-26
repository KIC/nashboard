"""Exact Bandt-Pompe Permutation Entropy (PE_50, m=3, window=50) current regime service.

Matches `research/macro_factor_alloc/src/stage7b_perm_entropy_exact.py` and
`export_model_portfolio.py` identically using pure NumPy + stdlib:
  - Input: daily closing PRICES (not returns), so sustained trends repeat (0,1,2)/(2,1,0)
  - Order: m = 3 consecutive close prices (3! = 6 ordinal rank patterns)
  - Window: 50 closing prices -> n_pat = 48 consecutive ordinal patterns per PE value
  - Normalized to [0, 1] by ln(3!) = ln(6)
  - 2Y rolling percentile rank: window=504, min_periods=63, average tie-breaking
  - Regimes: ordered (< 33.3%), neutral [33.3%, 66.7%], random (> 66.7%)
  - Sizing multiplier: clip(1.30 - 0.60 * pct, 0.70, 1.30)
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Literal

import numpy as np

from app.models import Pe50RegimePayload

PE_ORDER = 3
PE_WINDOW = 50
PE_RANK_WINDOW = 504
PE_RANK_MIN_PERIODS = 63
PE_HISTORY_BARS_NEEDED = PE_WINDOW + PE_RANK_WINDOW - 1  # 553 bars for full 2Y rank

_PERMS = list(itertools.permutations(range(PE_ORDER)))
_PERM_MAP: dict[tuple[int, ...], int] = {p: i for i, p in enumerate(_PERMS)}
_N_PERMS = len(_PERMS)
_LOG_FACT = math.log(_N_PERMS)


def _compute_pattern_indices(closes: np.ndarray) -> np.ndarray:
    """Map each m=3 window ending at index t to its ordinal permutation index (0..5)."""
    n = len(closes)
    pat = np.full(n, -1, dtype=np.int64)
    for t in range(PE_ORDER - 1, n):
        seg = closes[t - PE_ORDER + 1 : t + 1]
        if np.all(np.isfinite(seg)):
            pat[t] = _PERM_MAP[tuple(np.argsort(seg).tolist())]
    return pat


def compute_pe50_regime(
    raw_bars: list[dict[str, Any]],
    *,
    window: int = PE_WINDOW,
    rank_window: int = PE_RANK_WINDOW,
    min_rank_periods: int = PE_RANK_MIN_PERIODS,
) -> Pe50RegimePayload | None:
    """Compute the latest (current) PE_50 value, 2Y percentile, regime, and multiplier.

    Returns None if insufficient finite closing-price history exists to compute
    a valid PE value and its rolling percentile rank.
    """
    if not raw_bars:
        return None

    tail_len = window + rank_window - 1
    bars = raw_bars[-tail_len:] if len(raw_bars) > tail_len else raw_bars
    n = len(bars)
    if n < window:
        return None

    closes = np.array([float(b["close"]) for b in bars], dtype=np.float64)
    pat = _compute_pattern_indices(closes)
    n_pat = window - PE_ORDER + 1
    min_valid_pat = n_pat // 2

    pe_vals: list[float] = []
    for t in range(window - 1, n):
        sub = pat[t - n_pat + 1 : t + 1]
        valid = sub[sub >= 0]
        if len(valid) < min_valid_pat:
            continue
        cnt = np.bincount(valid, minlength=_N_PERMS)
        p = cnt[cnt > 0].astype(np.float64) / float(len(valid))
        pe_vals.append(-float(np.sum(p * np.log(p))) / _LOG_FACT)

    # Confirm the latest bar itself produced a valid PE_50 observation
    latest_sub = pat[n - n_pat : n]
    latest_valid = latest_sub[latest_sub >= 0]
    if len(latest_valid) < min_valid_pat or len(pe_vals) < min_rank_periods:
        return None

    pe_arr = np.asarray(pe_vals[-rank_window:], dtype=np.float64)
    pe_latest = float(pe_arr[-1])
    m = len(pe_arr)

    # Exact match to pandas.Series.rolling(rank_window, min_periods=...).rank(pct=True)
    less = int(np.sum(pe_arr < pe_latest))
    equal = int(np.sum(pe_arr == pe_latest))
    pe_pct = ((less + 0.5 * (equal + 1.0)) / float(m)) * 100.0

    regime: Literal["ordered", "neutral", "random"]
    if pe_pct < 33.3:
        regime = "ordered"
    elif pe_pct > 66.7:
        regime = "random"
    else:
        regime = "neutral"

    multiplier = float(np.clip(1.30 - 0.60 * (pe_pct / 100.0), 0.70, 1.30))

    return Pe50RegimePayload(
        pe50_raw=round(pe_latest, 3),
        pe50_pct_2y=round(pe_pct, 1),
        pe50_regime=regime,
        pe50_multiplier=round(multiplier, 2),
        as_of_date=str(bars[-1]["time"]),
        lookback_bars=m,
    )
