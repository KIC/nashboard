"""Fetch and cache free historical macro, market, volatility, contango, earnings, and GEX data.

Saves all raw series locally under research/macro_factor_alloc/data/ so all downstream
modeling runs 100% offline and reproducibly. Never touches .env or nashboard.db.
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FRED_DIR = DATA_DIR / "fred"
CBOE_DIR = DATA_DIR / "cboe"
YF_DIR = DATA_DIR / "yf"
MISC_DIR = DATA_DIR / "misc"
VX_DIR = DATA_DIR / "vx_futures"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; NashboardResearch/1.0)",
    "Accept": "*/*",
}

FRED_SERIES: dict[str, str] = {
    # PMI / Manufacturing proxies / Leading activity
    "GACDFSA066MSFRBPHI": "philly_fed_mfg",
    "GACDISA066MSFRBNY": "empire_state_mfg",
    "INDPRO": "indpro",
    "DGORDER": "durable_goods_orders",
    "NEWORDER": "core_capex_orders",
    "MANEMP": "mfg_employment",
    "AWHMAN": "mfg_avg_hours",
    "PERMIT": "building_permits",
    "HOUST": "housing_starts",
    "UMCSENT": "umich_sentiment",
    "CFNAI": "cfnai",
    "RSXFS": "retail_sales_ex_food",
    "USSLIND": "leading_index_philly",
    "ISRATIO": "inv_sales_ratio",
    # Yield curve, Treasury rates, real yields & breakevens
    "DTB3": "tbill_3m",
    "DGS3MO": "y_3m",
    "DGS1": "y_1y",
    "DGS2": "y_2y",
    "DGS5": "y_5y",
    "DGS10": "y_10y",
    "DGS30": "y_30y",
    "T10Y2Y": "spread_10y2y",
    "T10Y3M": "spread_10y3m",
    "T10YFF": "spread_10yff",
    "DFF": "fed_funds",
    "DFII5": "real_5y",
    "DFII10": "real_10y",
    "T5YIE": "breakeven_5y",
    "T10YIE": "breakeven_10y",
    "T5YIFR": "fwd_infl_5y5y",
    "MORTGAGE30US": "mortgage_30y",
    # Overnight repo & Fed liquidity
    "RRPONTSYD": "on_rrp",
    "SOFR": "sofr",
    "EFFR": "effr",
    "BGCR": "bgcr",
    "WALCL": "fed_assets",
    "WTREGEN": "tga",
    "WRESBAL": "bank_reserves",
    "M2SL": "m2",
    # Credit & Financial conditions
    "BAMLH0A0HYM2": "hy_oas",
    "BAMLC0A0CM": "ig_oas",
    "BAMLH0A3HYC": "ccc_oas",
    "NFCI": "nfci",
    "ANFCI": "anfci",
    "STLFSI4": "stlfsi4",
    "DRTSCILM": "sloos_ci_tightening",
    # Employment / Labor
    "ICSA": "initial_claims",
    "CCSA": "continued_claims",
    "UNRATE": "unrate",
    "PAYEMS": "payrolls",
    "UEMPMEAN": "unemp_duration",
    "JTSJOL": "jolts_openings",
    "AWHAETP": "private_avg_hours",
    # Corporate profits / inflation / oil / FX
    "CP": "corp_profits",
    "CPATAX": "corp_profits_after_tax",
    "CPIAUCSL": "cpi",
    "CPILFESL": "core_cpi",
    "PCEPI": "pce",
    "DCOILWTICO": "wti_fred",
    "DCOILBRENTEU": "brent_fred",
    "DTWEXBGS": "usd_broad",
}

YF_TOTAL_RETURN_TICKERS = [
    # Core tradable universe
    "SPY", "GLD", "TLT", "SHV", "BIL", "IEF", "SHY",
    # GICS Sector ETFs
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
    # Commodity & contango-proxy ETFs
    "USO", "DBO", "BNO", "UNG", "DBC", "GSG", "SLV", "GDX", "CPER", "WOOD",
    # Cross-asset / credit / global
    "HYG", "LQD", "TIP", "EMB", "UUP", "EEM", "FXI", "EWJ", "IWM", "QQQ", "RSP",
    "SMH", "KRE", "XHB", "JNK",
    # Crypto
    "BTC-USD", "ETH-USD",
]

YF_RAW_PRICE_TICKERS = [
    # Futures & indices (no dividend adjustment needed / want raw prices)
    "CL=F", "BZ=F", "LBS=F", "LBR=F", "GC=F", "SI=F", "HG=F", "NG=F",
    "ZC=F", "DX-Y.NYB",
    "^GSPC", "^VIX", "^VIX9D", "^VIX3M", "^VIX6M", "^VVIX", "^SKEW",
    "^MOVE", "^OVX", "^GVZ", "^TNX", "^TYX", "^FVX", "^IRX",
]

CBOE_INDICES = [
    "VIX", "VIX9D", "VIX3M", "VIX6M", "VVIX", "SKEW", "OVX", "GVZ",
    "VIX1D", "COR1M", "COR3M", "VXST",
]


def _ensure_dirs() -> None:
    for d in (DATA_DIR, FRED_DIR, CBOE_DIR, YF_DIR, MISC_DIR, VX_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _fetch_text(client: httpx.Client, url: str, timeout: float = 25.0) -> str | None:
    try:
        r = client.get(url, timeout=timeout, follow_redirects=True, headers=HEADERS)
        if r.status_code == 200 and len(r.text) > 30:
            # Skip HTML error/bot pages
            head = r.text[:200].lower()
            if "<!doctype html" in head and "multpl" not in url:
                return None
            return r.text
    except Exception:
        return None
    return None


def _fetch_bytes(client: httpx.Client, url: str, timeout: float = 30.0) -> bytes | None:
    try:
        r = client.get(url, timeout=timeout, follow_redirects=True, headers=HEADERS)
        if r.status_code == 200 and len(r.content) > 500:
            return r.content
    except Exception:
        return None
    return None


def fetch_fred(client: httpx.Client, refresh: bool = False) -> dict[str, Any]:
    results: dict[str, Any] = {}
    def _one(series_id: str) -> tuple[str, str]:
        out = FRED_DIR / f"{series_id}.csv"
        if not refresh and out.exists() and out.stat().st_size > 100:
            return series_id, "cached"
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        txt = _fetch_text(client, url, timeout=25.0)
        if txt and ("," in txt.splitlines()[0]):
            out.write_text(txt)
            return series_id, "ok"
        if out.exists() and out.stat().st_size > 100:
            return series_id, "cached"
        return series_id, "fail"

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_one, sid) for sid in FRED_SERIES]
        for f in as_completed(futs):
            sid, st = f.result()
            if st in ("ok", "cached"):
                p = FRED_DIR / f"{sid}.csv"
                try:
                    df = pd.read_csv(p)
                    date_col = df.columns[0]
                    val_col = df.columns[1]
                    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
                    df = df.dropna(subset=[val_col])
                    results[sid] = {
                        "alias": FRED_SERIES[sid],
                        "status": st,
                        "rows": len(df),
                        "start": str(df[date_col].iloc[0]) if len(df) else None,
                        "end": str(df[date_col].iloc[-1]) if len(df) else None,
                    }
                except Exception as exc:
                    results[sid] = {"alias": FRED_SERIES[sid], "status": f"parse_err:{exc}"}
            else:
                results[sid] = {"alias": FRED_SERIES[sid], "status": "fail"}
    ok = sum(1 for v in results.values() if v["status"] in ("ok", "cached"))
    print(f"[FRED] {ok}/{len(FRED_SERIES)} series downloaded")
    return results


def fetch_cboe_indices(client: httpx.Client, refresh: bool = False) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for name in CBOE_INDICES:
        out = CBOE_DIR / f"{name}_History.csv"
        if not refresh and out.exists() and out.stat().st_size > 100:
            st = "cached"
        else:
            url = f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{name}_History.csv"
            txt = _fetch_text(client, url, timeout=20.0)
            if txt and "," in txt.splitlines()[0]:
                out.write_text(txt)
                st = "ok"
            elif out.exists() and out.stat().st_size > 100:
                st = "cached"
            else:
                st = "fail"
        if st in ("ok", "cached"):
            df = pd.read_csv(out)
            results[name] = {
                "status": st,
                "rows": len(df),
                "cols": list(df.columns),
                "start": str(df.iloc[0, 0]) if len(df) else None,
                "end": str(df.iloc[-1, 0]) if len(df) else None,
            }
        else:
            results[name] = {"status": "fail"}
    ok = sum(1 for v in results.values() if v["status"] in ("ok", "cached"))
    print(f"[CBOE] {ok}/{len(CBOE_INDICES)} indices downloaded")
    return results


def _vx_expiry_candidates(year: int, month: int) -> list[dt.date]:
    """3rd Friday of following month minus 30 days, with -1d Tue holiday fallback."""
    ny, nm = (year + 1, 1) if month == 12 else (year, month + 1)
    cal = calendar.monthcalendar(ny, nm)
    fridays = [week[calendar.FRIDAY] for week in cal if week[calendar.FRIDAY] != 0]
    third_fri = dt.date(ny, nm, fridays[2])
    wed = third_fri - dt.timedelta(days=30)
    return [wed, wed - dt.timedelta(days=1)]


def fetch_cboe_vx_history(client: httpx.Client) -> dict[str, Any]:
    """Download historical CBOE VX monthly CSVs for 2004-05 through 2021-05 (pre-DB coverage)."""
    months: list[tuple[int, int]] = []
    y, m = 2004, 5
    while (y, m) <= (2021, 5):
        months.append((y, m))
        if m == 12:
            y, m = y + 1, 1
        else:
            m += 1

    def _one(ym: tuple[int, int]) -> tuple[str, str]:
        yy, mm = ym
        tag = f"{yy:04d}-{mm:02d}"
        cands = _vx_expiry_candidates(yy, mm)
        for c in cands:
            p = VX_DIR / f"VX_{c.isoformat()}.csv"
            if p.exists() and p.stat().st_size > 100:
                return tag, "cached"
        for c in cands:
            url = f"https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_{c.isoformat()}.csv"
            txt = _fetch_text(client, url, timeout=15.0)
            if txt and "Trade Date" in txt.splitlines()[0]:
                (VX_DIR / f"VX_{c.isoformat()}.csv").write_text(txt)
                return tag, "ok"
        return tag, "fail"

    ok = 0
    cached = 0
    fails = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for _, st in ex.map(_one, months):
            if st == "ok":
                ok += 1
            elif st == "cached":
                cached += 1
            else:
                fails += 1
    print(f"[VX] {ok} new, {cached} cached, {fails} missing (total {len(months)} months 2004-05..2021-05)")
    return {"new": ok, "cached": cached, "missing": fails, "total": len(months)}


def fetch_yfinance(refresh: bool = False) -> dict[str, Any]:
    results: dict[str, Any] = {}
    def _dl_group(tickers: list[str], auto_adjust: bool, prefix: str) -> None:
        batch_size = 15
        for i in range(0, len(tickers), batch_size):
            batch = tickers[i : i + batch_size]
            if refresh:
                todo = list(batch)
            else:
                todo = [t for t in batch if not (YF_DIR / f"{prefix}_{t.replace('^','_').replace('=','_').replace('-','_')}.csv").exists()]
            if not todo:
                for t in batch:
                    results[f"{prefix}:{t}"] = {"status": "cached"}
                continue
            try:
                raw = yf.download(
                    todo,
                    start="1995-01-01",
                    auto_adjust=auto_adjust,
                    group_by="ticker",
                    progress=False,
                    threads=True,
                )
            except Exception as exc:
                print(f"[YF] batch err {todo}: {exc}")
                continue
            for t in todo:
                safe = t.replace("^", "_").replace("=", "_").replace("-", "_")
                out = YF_DIR / f"{prefix}_{safe}.csv"
                try:
                    if isinstance(raw.columns, pd.MultiIndex):
                        if t in raw.columns.get_level_values(0):
                            sub = raw[t].dropna(how="all")
                        else:
                            results[f"{prefix}:{t}"] = {"status": "missing"}
                            continue
                    else:
                        sub = raw.dropna(how="all")
                    if len(sub) > 10:
                        sub.to_csv(out)
                        results[f"{prefix}:{t}"] = {
                            "status": "ok",
                            "rows": len(sub),
                            "start": str(sub.index[0].date()),
                            "end": str(sub.index[-1].date()),
                        }
                    else:
                        results[f"{prefix}:{t}"] = {"status": "short", "rows": len(sub)}
                except Exception as exc:
                    results[f"{prefix}:{t}"] = {"status": f"err:{exc}"}
            time.sleep(0.3)

    _dl_group(YF_TOTAL_RETURN_TICKERS, auto_adjust=True, prefix="tr")
    _dl_group(YF_RAW_PRICE_TICKERS, auto_adjust=False, prefix="px")
    ok = sum(1 for v in results.values() if v["status"] in ("ok", "cached"))
    print(f"[YF] {ok}/{len(YF_TOTAL_RETURN_TICKERS)+len(YF_RAW_PRICE_TICKERS)} tickers ready")
    return results


def fetch_misc(client: httpx.Client, refresh: bool = False) -> dict[str, Any]:
    results: dict[str, Any] = {}

    # 1. SqueezeMetrics public DIX & GEX CSV
    dix_path = MISC_DIR / "DIX.csv"
    if not refresh and dix_path.exists() and dix_path.stat().st_size > 1000:
        results["dix_gex"] = {"status": "cached"}
    else:
        txt = _fetch_text(client, "https://squeezemetrics.com/monitor/static/DIX.csv", timeout=25.0)
        if txt and "dix" in txt.splitlines()[0].lower() and "gex" in txt.splitlines()[0].lower():
            dix_path.write_text(txt)
            st = "ok"
        elif dix_path.exists() and dix_path.stat().st_size > 1000:
            st = "cached"
        else:
            st = "fail"
        if st in ("ok", "cached"):
            df = pd.read_csv(dix_path)
            results["dix_gex"] = {
                "status": st,
                "rows": len(df),
                "cols": list(df.columns),
                "start": str(df.iloc[0, 0]),
                "end": str(df.iloc[-1, 0]),
            }
        else:
            results["dix_gex"] = {"status": "fail"}

    # 2. Shiller S&P 500 data (DataHub CSV mirror first, then Yale xls)
    shiller_csv = MISC_DIR / "shiller_sp500.csv"
    if refresh or not shiller_csv.exists():
        for url in [
            "https://datahub.io/core/s-and-p-500/_r/-/data/data.csv",
            "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv",
        ]:
            txt = _fetch_text(client, url, timeout=25.0)
            if txt and "Earnings" in txt.splitlines()[0]:
                shiller_csv.write_text(txt)
                df = pd.read_csv(shiller_csv)
                results["shiller_csv"] = {
                    "status": "ok",
                    "url": url,
                    "rows": len(df),
                    "start": str(df.iloc[0, 0]),
                    "end": str(df.iloc[-1, 0]),
                }
                break
        else:
            if shiller_csv.exists():
                df = pd.read_csv(shiller_csv)
                results["shiller_csv"] = {
                    "status": "cached",
                    "rows": len(df),
                    "start": str(df.iloc[0, 0]),
                    "end": str(df.iloc[-1, 0]),
                }
            else:
                results["shiller_csv"] = {"status": "fail"}
    else:
        df = pd.read_csv(shiller_csv)
        results["shiller_csv"] = {
            "status": "cached",
            "rows": len(df),
            "start": str(df.iloc[0, 0]),
            "end": str(df.iloc[-1, 0]),
        }

    # 3. Multpl S&P 500 monthly earnings table (recent through 2026)
    multpl_eps = MISC_DIR / "multpl_earnings.html"
    if not multpl_eps.exists():
        txt = _fetch_text(client, "https://www.multpl.com/s-p-500-earnings/table/by-month", timeout=20.0)
        if txt and "datatable" in txt:
            multpl_eps.write_text(txt)
            results["multpl_earnings"] = {"status": "ok", "bytes": len(txt)}
        else:
            results["multpl_earnings"] = {"status": "fail"}
    else:
        results["multpl_earnings"] = {"status": "cached"}

    # 4. Multpl S&P 500 PE ratio table (monthly, recent through 2026)
    multpl_pe = MISC_DIR / "multpl_pe.html"
    if not multpl_pe.exists():
        txt = _fetch_text(client, "https://www.multpl.com/s-p-500-pe-ratio/table/by-month", timeout=20.0)
        if txt and "datatable" in txt:
            multpl_pe.write_text(txt)
            results["multpl_pe"] = {"status": "ok", "bytes": len(txt)}
        else:
            results["multpl_pe"] = {"status": "fail"}
    else:
        results["multpl_pe"] = {"status": "cached"}

    # 5. Multpl Shiller PE (CAPE) monthly table
    multpl_cape = MISC_DIR / "multpl_cape.html"
    if not multpl_cape.exists():
        txt = _fetch_text(client, "https://www.multpl.com/shiller-pe/table/by-month", timeout=20.0)
        if txt and "datatable" in txt:
            multpl_cape.write_text(txt)
            results["multpl_cape"] = {"status": "ok", "bytes": len(txt)}
        else:
            results["multpl_cape"] = {"status": "fail"}
    else:
        results["multpl_cape"] = {"status": "cached"}

    # 6. Try Yale Shiller ie_data.xls directly just in case
    yale_xls = MISC_DIR / "ie_data.xls"
    if not yale_xls.exists():
        blob = _fetch_bytes(client, "https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/downloads/ie_data.xls", timeout=20.0)
        if blob is None:
            blob = _fetch_bytes(client, "http://www.econ.yale.edu/~shiller/data/ie_data.xls", timeout=15.0)
        if blob:
            yale_xls.write_bytes(blob)
            results["yale_xls"] = {"status": "ok", "bytes": len(blob)}
        else:
            results["yale_xls"] = {"status": "fail"}
    else:
        results["yale_xls"] = {"status": "cached"}

    # 7. Try public ISM PMI mirror on GitHub/DataHub (optional bonus)
    ism_path = MISC_DIR / "ism_pmi.csv"
    if not ism_path.exists():
        for url in [
            "https://raw.githubusercontent.com/datasets/ism-pmi/main/data/pmi.csv",
            "https://www.quandl.com/api/v3/datasets/ISM/MAN_PMI.csv",
        ]:
            txt = _fetch_text(client, url, timeout=15.0)
            if txt and "," in txt.splitlines()[0]:
                ism_path.write_text(txt)
                results["ism_pmi"] = {"status": "ok", "url": url}
                break
        else:
            results["ism_pmi"] = {"status": "fail_use_fred_proxies"}
    else:
        results["ism_pmi"] = {"status": "cached"}

    # 8. Try Yardeni forward earnings / S&P 500 consensus if plain CSV/XLSX available
    # (Skip gracefully if unavailable/HTML)
    results["note"] = "Regional Fed Mfg + CFNAI + INDPRO + Multpl Earnings + Shiller + FRED CP provide full PIT-lagged PMI & earnings history."
    print(f"[MISC] { {k: v['status'] if isinstance(v, dict) else v for k, v in results.items()} }")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch macro, vol, and market feeds for macro_factor_alloc.")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-download mutable feeds (FRED, CBOE indices, DIX/GEX, Shiller, Yahoo Finance) while keeping immutable 2004-2021 VX CSVs cached.",
    )
    args = parser.parse_args()

    _ensure_dirs()
    manifest: dict[str, Any] = {"fetched_at": dt.datetime.now(dt.UTC).isoformat()}
    with httpx.Client() as client:
        manifest["fred"] = fetch_fred(client, refresh=args.refresh)
        manifest["cboe_indices"] = fetch_cboe_indices(client, refresh=args.refresh)
        manifest["vx_history"] = fetch_cboe_vx_history(client)
        manifest["misc"] = fetch_misc(client, refresh=args.refresh)
    manifest["yf"] = fetch_yfinance(refresh=args.refresh)
    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[DONE] Saved manifest to {DATA_DIR / 'manifest.json'} (refresh={args.refresh})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
