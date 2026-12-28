import logging
import re
import threading
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.models import OutletInfo
from app.services.outlets import DEFAULT_OUTLETS, REGIONS

logger = logging.getLogger("nashboard.config")


class HeatmapConfig(BaseModel):
    """Heatmap configuration loaded fresh from the bind-mounted config YAML."""

    model: str = "nvidia/nemotron-3.5-super-vl:free"
    refresh_hours: int = 6
    schedule_reference_time: str = "06:00"
    schedule_timezone: str = "UTC"
    max_article_age_hours: int = 36
    history_max_topics: int = 8
    max_items_per_outlet: int = 8
    max_headlines_per_run: int = 90
    outlets: list[OutletInfo] = Field(default_factory=lambda: list(DEFAULT_OUTLETS))

    @property
    def regions(self) -> list[str]:
        return list(dict.fromkeys(o.region for o in self.outlets))


class NewsConfig(BaseModel):
    """Daily briefing configuration loaded fresh from the bind-mounted config JSON."""

    model: str = "nvidia/nemotron-3.5-super-vl:free"
    refresh_hours: int = 6
    lookback_days: int = 1
    schedule_reference_time: str = "06:00"
    schedule_timezone: str = "UTC"
    web_search_max_results: int = 10
    web_search_max_total_results: int = 100


class ConspiracyConfig(BaseModel):
    """Weekly macro-synthesis configuration loaded fresh from the bind-mounted YAML file."""

    model: str = "nvidia/nemotron-3.5-super-vl:free"
    refresh_hours: int = 168
    lookback_days: int = 3
    schedule_day_of_week: str = "sun"
    schedule_reference_time: str = "08:00"
    schedule_timezone: str = "UTC"
    max_tracked_theories: int = 5
    web_search_max_results: int = 10
    web_search_max_total_results: int = 60


def make_ratio_id(numerator: str, denominator: str) -> str:
    """Build a URL-safe deterministic identifier from a numerator/denominator pair."""
    clean_num = re.sub(r"[^a-z0-9]+", "-", numerator.strip().lower()).strip("-") or "sym"
    clean_den = re.sub(r"[^a-z0-9]+", "-", denominator.strip().lower()).strip("-") or "sym"
    return f"{clean_num}__{clean_den}"


class RatioItem(BaseModel):
    """Single configured market ratio (numerator / denominator)."""

    id: str
    name: str
    numerator: str
    denominator: str
    description: str = ""

    @property
    def expression(self) -> str:
        return f"{self.numerator}/{self.denominator}"


class RatiosConfig(BaseModel):
    """Configurable market ratios loaded fresh from the bind-mounted YAML file."""

    ratios: list[RatioItem]


DEFAULT_SECTOR_ETFS: dict[str, str] = {
    "Communication Services": "XLC",
    "Consumer Discretionary": "XLY",
    "Consumer Staples": "XLP",
    "Energy": "XLE",
    "Financials": "XLF",
    "Health Care": "XLV",
    "Industrials": "XLI",
    "Information Technology": "XLK",
    "Materials": "XLB",
    "Real Estate": "XLRE",
    "Utilities": "XLU",
}


class Sp500Config(BaseModel):
    """S&P 500 relative dollar-volume flow config loaded fresh from bind-mounted YAML."""

    refresh_hours: int = 4
    schedule_reference_time: str = "21:30"
    schedule_timezone: str = "UTC"
    stream_max_years: int = 3
    history_max_tickers: int = 12
    metadata_refresh_hours: int = 24
    color_saturation_pct: float = 3.0
    sector_etfs: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_SECTOR_ETFS))


GA_MEASUREMENT_ID_RE = re.compile(r"^(?:G|GT|GTM)-[A-Za-z0-9]{4,20}$")


def sanitize_ga_measurement_id(raw: object) -> str:
    """Validate and normalize a GA4 (G-), Google Tag (GT-), or GTM (GTM-) ID."""
    text = str(raw or "").strip()
    if not text:
        return ""
    if not GA_MEASUREMENT_ID_RE.match(text):
        logger.warning("Ignoring invalid Google Analytics / Tag ID %r", text)
        return ""
    return text


class AnalyticsConfig(BaseModel):
    """Website analytics and cookie consent config loaded fresh from bind-mounted YAML."""

    enabled: bool = True
    ga_measurement_id: str = ""


class LegalConfig(BaseModel):
    """Impressum & Privacy notice config loaded fresh from bind-mounted YAML."""

    enabled: bool = True
    operator_name: str = ""
    location: str = "Switzerland"
    contact_email: str = ""


DEFAULT_RATIOS: list[RatioItem] = [
    RatioItem(
        id=make_ratio_id("GDX", "GLD"),
        name="Gold Miners / Gold",
        numerator="GDX",
        denominator="GLD",
        description="Miners vs Gold ETF",
    ),
    RatioItem(
        id=make_ratio_id("SPY", "GLD"),
        name="S&P 500 / Gold",
        numerator="SPY",
        denominator="GLD",
        description="US Equities vs Gold",
    ),
    RatioItem(
        id=make_ratio_id("LBR=F", "GLD"),
        name="Lumber / Gold",
        numerator="LBR=F",
        denominator="GLD",
        description="Lumber Futures vs Gold",
    ),
    RatioItem(
        id=make_ratio_id("GLD", "SLV"),
        name="Gold / Silver",
        numerator="GLD",
        denominator="SLV",
        description="Gold vs Silver ETF",
    ),
]


class Settings(BaseSettings):
    """Application settings loaded from environment and .env files."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    or_api_key: str = ""
    openrouter_api_key: str = ""
    or_model: str = "nvidia/nemotron-3.5-super-vl:free"
    or_web_search_max_results: int = 10
    or_web_search_max_total_results: int = 100
    db_path: str = "../data/nashboard.db"
    news_prompt_path: str = "../prompts/news.prompt"
    news_config_path: str = "../config/news.yaml"
    conspiracy_prompt_path: str = "../prompts/conspiracy.prompt"
    conspiracy_config_path: str = "../config/conspiracy.yaml"
    heatmap_config_path: str = "../config/heatmap.yaml"
    ratios_config_path: str = "../config/ratios.yaml"
    sp500_config_path: str = "../config/sp500.yaml"
    analytics_config_path: str = "../config/analytics.yaml"
    legal_config_path: str = "../config/legal.yaml"
    static_dir: str = "../frontend/dist"
    ga_measurement_id: str = ""
    news_refresh_hours: int = 6
    news_lookback_days: int = 1
    conspiracy_refresh_hours: int = 168
    conspiracy_lookback_days: int = 3
    conspiracy_max_tracked_theories: int = 5
    heatmap_refresh_hours: int = 6
    heatmap_max_article_age_hours: int = 36
    heatmap_history_max_topics: int = 8
    heatmap_max_items_per_outlet: int = 8
    heatmap_max_headlines_per_run: int = 90
    schedule_reference_time: str = "06:00"
    schedule_timezone: str = "UTC"
    index_cache_ttl_seconds: int = 900
    admin_api_token: str = ""

    @property
    def api_key(self) -> str:
        return (self.or_api_key or self.openrouter_api_key).strip()

    @property
    def resolved_db_path(self) -> Path:
        return Path(self.db_path).expanduser().resolve()

    @staticmethod
    def _resolve_prompt_path(raw_path: str, filename: str) -> Path:
        p = Path(raw_path)
        if p.exists():
            return p.resolve()
        root = Path(__file__).resolve().parents[2]
        prompts_candidate = root / "prompts" / filename
        return prompts_candidate if prompts_candidate.exists() else root / filename

    @property
    def resolved_news_prompt_path(self) -> Path:
        return self._resolve_prompt_path(self.news_prompt_path, "news.prompt")

    @staticmethod
    def _resolve_config_path(raw_path: str, filename: str) -> Path:
        p = Path(raw_path)
        if p.exists():
            return p.resolve()
        return Path(__file__).resolve().parents[2] / "config" / filename

    @property
    def resolved_news_config_path(self) -> Path:
        return self._resolve_config_path(self.news_config_path, "news.yaml")

    @property
    def resolved_conspiracy_prompt_path(self) -> Path:
        return self._resolve_prompt_path(self.conspiracy_prompt_path, "conspiracy.prompt")

    @property
    def resolved_conspiracy_config_path(self) -> Path:
        return self._resolve_config_path(self.conspiracy_config_path, "conspiracy.yaml")

    @property
    def resolved_heatmap_config_path(self) -> Path:
        return self._resolve_config_path(self.heatmap_config_path, "heatmap.yaml")

    @property
    def resolved_ratios_config_path(self) -> Path:
        return self._resolve_config_path(self.ratios_config_path, "ratios.yaml")

    @property
    def resolved_sp500_config_path(self) -> Path:
        return self._resolve_config_path(self.sp500_config_path, "sp500.yaml")

    @property
    def resolved_analytics_config_path(self) -> Path:
        return self._resolve_config_path(self.analytics_config_path, "analytics.yaml")

    @property
    def resolved_legal_config_path(self) -> Path:
        return self._resolve_config_path(self.legal_config_path, "legal.yaml")

    @property
    def resolved_static_dir(self) -> Path:
        return Path(self.static_dir).expanduser().resolve()


_YAML_LOCK = threading.Lock()
_YAML_CACHE: dict[tuple[str, str], Any] = {}
_YAML_CACHE_MAX = 16


def _load_yaml_raw(path: Path) -> Any:
    """Parse a YAML file with a content-keyed cache so live edits apply immediately."""
    text = path.read_text(encoding="utf-8")
    key = (str(path), text)
    with _YAML_LOCK:
        if key in _YAML_CACHE:
            return _YAML_CACHE[key]
    parsed = yaml.safe_load(text)
    with _YAML_LOCK:
        if len(_YAML_CACHE) >= _YAML_CACHE_MAX:
            _YAML_CACHE.pop(next(iter(_YAML_CACHE)))
        _YAML_CACHE[key] = parsed
    return parsed


def _load_yaml_mapping(path: Path) -> dict[str, Any] | None:
    """Parse a YAML config file and return its top-level mapping, or None if empty."""
    raw = _load_yaml_raw(path)
    return raw if isinstance(raw, dict) else None


def _load_yaml_config[T](
    cfg_path: Path,
    fallback: T,
    builder: Callable[[Any], T],
    *,
    raw_loader: Callable[[Path], Any] = _load_yaml_mapping,
    allow_none: bool = False,
) -> T:
    """Load a YAML config fresh from disk, falling back on missing, empty, or invalid files."""
    if not cfg_path.is_file():
        return fallback
    try:
        raw = raw_loader(cfg_path)
        if raw is None and not allow_none:
            return fallback
        return builder(raw)
    except (OSError, yaml.YAMLError, ValueError, TypeError) as exc:
        logger.warning("Failed to parse %s (%s); using fallback config", cfg_path, exc)
        return fallback


def _dedupe_id(base_id: str, seen_ids: dict[str, int]) -> str:
    count = seen_ids.get(base_id, 0) + 1
    seen_ids[base_id] = count
    return base_id if count == 1 else f"{base_id}-{count}"


def _opt_int(
    raw_val: Any,
    fallback: int,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if raw_val is None:
        return fallback
    val = int(raw_val)
    if min_val is not None:
        val = max(min_val, val)
    if max_val is not None:
        val = min(max_val, val)
    return val


def _str_field(raw: dict[str, Any], key: str, fallback: str) -> str:
    return str(raw.get(key) or fallback).strip()


def _normalize_reference_time(raw_val: object, fallback: str) -> str:
    """Normalize YAML reference time, handling YAML 1.1 unquoted sexagesimal ints (e.g. 06:00 -> 360)."""
    if raw_val is None:
        return fallback
    if isinstance(raw_val, int) and not isinstance(raw_val, bool) and 0 <= raw_val < 1440:
        return f"{raw_val // 60:02d}:{raw_val % 60:02d}"
    text = str(raw_val).strip()
    return text or fallback


def _parse_heatmap_outlets(raw_outlets: Any, cfg_path: Path) -> list[OutletInfo]:
    if raw_outlets is None:
        return []
    if not isinstance(raw_outlets, list):
        logger.warning("'outlets' must be a list in %s; using default outlets", cfg_path)
        return list(DEFAULT_OUTLETS)

    region_case_map = {r.lower(): r for r in REGIONS}
    outlets: list[OutletInfo] = []
    seen_ids: dict[str, int] = {}

    for entry in raw_outlets:
        if not isinstance(entry, dict):
            logger.warning("Skipping non-mapping outlet entry %r in %s", entry, cfg_path)
            continue
        if entry.get("enabled") is False:
            continue

        name = str(entry.get("name") or "").strip()
        rss_url = str(entry.get("rss_url") or "").strip()
        raw_region = str(entry.get("region") or "").strip()
        if not name or not rss_url or not raw_region:
            logger.warning("Skipping malformed outlet entry %r in %s", entry, cfg_path)
            continue
        canonical_region = region_case_map.setdefault(raw_region.lower(), raw_region)

        raw_id = str(entry.get("id") or "").strip()
        base_id = raw_id or (re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "outlet")
        outlet_id = _dedupe_id(base_id, seen_ids)

        country = str(entry.get("country") or "").strip()
        homepage_url = str(entry.get("homepage_url") or "").strip()
        raw_filter = str(entry.get("url_contains") or "").strip()
        outlets.append(
            OutletInfo(
                id=outlet_id,
                name=name,
                region=canonical_region,
                country=country,
                rss_url=rss_url,
                homepage_url=homepage_url,
                url_contains=raw_filter or None,
            )
        )
    return outlets


def load_heatmap_config(settings: Settings) -> HeatmapConfig:
    """Read heatmap config from disk on demand so host edits apply immediately."""
    cfg_path = settings.resolved_heatmap_config_path
    fallback = HeatmapConfig(
        model=settings.or_model,
        refresh_hours=settings.heatmap_refresh_hours,
        schedule_reference_time=settings.schedule_reference_time,
        schedule_timezone=settings.schedule_timezone,
        max_article_age_hours=settings.heatmap_max_article_age_hours,
        history_max_topics=max(0, int(settings.heatmap_history_max_topics)),
        max_items_per_outlet=max(1, int(settings.heatmap_max_items_per_outlet)),
        max_headlines_per_run=max(0, int(settings.heatmap_max_headlines_per_run)),
        outlets=list(DEFAULT_OUTLETS),
    )

    def _build(raw: dict[str, Any]) -> HeatmapConfig:
        return HeatmapConfig(
            model=_str_field(raw, "model", fallback.model),
            refresh_hours=int(raw.get("refresh_hours", fallback.refresh_hours)),
            schedule_reference_time=_normalize_reference_time(
                raw.get("schedule_reference_time"), fallback.schedule_reference_time
            ),
            schedule_timezone=_str_field(raw, "schedule_timezone", fallback.schedule_timezone),
            max_article_age_hours=int(
                raw.get("max_article_age_hours", fallback.max_article_age_hours)
            ),
            history_max_topics=_opt_int(raw.get("history_max_topics"), fallback.history_max_topics, min_val=0),
            max_items_per_outlet=_opt_int(raw.get("max_items_per_outlet"), fallback.max_items_per_outlet, min_val=1),
            max_headlines_per_run=_opt_int(raw.get("max_headlines_per_run"), fallback.max_headlines_per_run, min_val=0),
            outlets=(
                _parse_heatmap_outlets(raw.get("outlets"), cfg_path)
                if "outlets" in raw
                else list(DEFAULT_OUTLETS)
            ),
        )

    return _load_yaml_config(cfg_path, fallback, _build)


def load_news_config(settings: Settings) -> NewsConfig:
    """Read daily news briefing config from disk on demand so host edits apply immediately."""
    fallback = NewsConfig(
        model=settings.or_model,
        refresh_hours=settings.news_refresh_hours,
        lookback_days=max(0, int(settings.news_lookback_days)),
        schedule_reference_time=settings.schedule_reference_time,
        schedule_timezone=settings.schedule_timezone,
        web_search_max_results=settings.or_web_search_max_results,
        web_search_max_total_results=settings.or_web_search_max_total_results,
    )
    return _load_yaml_config(
        settings.resolved_news_config_path,
        fallback,
        lambda raw: NewsConfig(
            model=_str_field(raw, "model", fallback.model),
            refresh_hours=int(raw.get("refresh_hours", fallback.refresh_hours)),
            lookback_days=max(0, int(raw.get("lookback_days", fallback.lookback_days))),
            schedule_reference_time=_normalize_reference_time(
                raw.get("schedule_reference_time"), fallback.schedule_reference_time
            ),
            schedule_timezone=_str_field(raw, "schedule_timezone", fallback.schedule_timezone),
            web_search_max_results=int(
                raw.get("web_search_max_results", fallback.web_search_max_results)
            ),
            web_search_max_total_results=int(
                raw.get("web_search_max_total_results", fallback.web_search_max_total_results)
            ),
        ),
    )


def load_conspiracy_config(settings: Settings) -> ConspiracyConfig:
    """Read weekly macro-synthesis config from disk on demand so host edits apply immediately."""
    fallback = ConspiracyConfig(
        model=settings.or_model,
        refresh_hours=max(0, int(settings.conspiracy_refresh_hours)),
        lookback_days=max(0, int(settings.conspiracy_lookback_days)),
        max_tracked_theories=max(1, min(10, int(settings.conspiracy_max_tracked_theories))),
        web_search_max_results=settings.or_web_search_max_results,
        web_search_max_total_results=60,
    )
    return _load_yaml_config(
        settings.resolved_conspiracy_config_path,
        fallback,
        lambda raw: ConspiracyConfig(
            model=_str_field(raw, "model", fallback.model),
            refresh_hours=max(0, int(raw.get("refresh_hours", fallback.refresh_hours))),
            lookback_days=max(0, int(raw.get("lookback_days", fallback.lookback_days))),
            schedule_day_of_week=(
                _str_field(raw, "schedule_day_of_week", fallback.schedule_day_of_week).lower()
                or fallback.schedule_day_of_week
            ),
            schedule_reference_time=_normalize_reference_time(
                raw.get("schedule_reference_time"), fallback.schedule_reference_time
            ),
            schedule_timezone=_str_field(raw, "schedule_timezone", fallback.schedule_timezone),
            max_tracked_theories=_opt_int(
                raw.get("max_tracked_theories"), fallback.max_tracked_theories, min_val=1, max_val=10
            ),
            web_search_max_results=int(
                raw.get("web_search_max_results", fallback.web_search_max_results)
            ),
            web_search_max_total_results=int(
                raw.get("web_search_max_total_results", fallback.web_search_max_total_results)
            ),
        ),
    )


def _parse_ratio_expression(expr: str) -> tuple[str, str] | None:
    parts = [part.strip() for part in expr.split("/")]
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None
    return parts[0], parts[1]


def load_ratios_config(settings: Settings) -> RatiosConfig:
    """Read ratios config from disk on demand so host edits apply immediately."""
    cfg_path = settings.resolved_ratios_config_path
    fallback = RatiosConfig(ratios=list(DEFAULT_RATIOS))

    def _build(raw: Any) -> RatiosConfig:
        if raw is None:
            return RatiosConfig(ratios=[])
        if isinstance(raw, dict):
            raw_list = raw.get("ratios")
            if raw_list is None:
                return RatiosConfig(ratios=[])
        elif isinstance(raw, list):
            raw_list = raw
        else:
            logger.warning("Unexpected top-level structure in %s; using fallback config", cfg_path)
            return fallback

        if not isinstance(raw_list, list):
            logger.warning("'ratios' must be a list in %s; using fallback config", cfg_path)
            return fallback

        items: list[RatioItem] = []
        seen_ids: dict[str, int] = {}
        for entry in raw_list:
            numerator = denominator = name = description = ""
            explicit_id: str | None = None

            if isinstance(entry, str):
                parsed = _parse_ratio_expression(entry)
                if not parsed:
                    logger.warning("Skipping malformed ratio string %r in %s", entry, cfg_path)
                    continue
                numerator, denominator = parsed
                name = f"{numerator}/{denominator}"
            elif isinstance(entry, dict):
                raw_num, raw_den = entry.get("numerator"), entry.get("denominator")
                if raw_num is not None and raw_den is not None:
                    numerator, denominator = str(raw_num).strip(), str(raw_den).strip()
                elif entry.get("expression") is not None:
                    parsed = _parse_ratio_expression(str(entry.get("expression")))
                    if parsed:
                        numerator, denominator = parsed

                if not numerator or not denominator:
                    logger.warning("Skipping malformed ratio entry %r in %s", entry, cfg_path)
                    continue

                raw_name = str(entry.get("name") or "").strip() if entry.get("name") is not None else ""
                name = raw_name or f"{numerator}/{denominator}"
                raw_desc = entry.get("description")
                description = str(raw_desc).strip() if raw_desc is not None else ""
                raw_id = str(entry.get("id") or "").strip() if entry.get("id") is not None else ""
                explicit_id = raw_id or None
            else:
                logger.warning("Skipping unsupported ratio entry %r in %s", entry, cfg_path)
                continue

            ratio_id = _dedupe_id(explicit_id or make_ratio_id(numerator, denominator), seen_ids)
            items.append(
                RatioItem(
                    id=ratio_id,
                    name=name,
                    numerator=numerator,
                    denominator=denominator,
                    description=description,
                )
            )
        return RatiosConfig(ratios=items)

    return _load_yaml_config(cfg_path, fallback, _build, raw_loader=_load_yaml_raw, allow_none=True)


def _parse_sector_etfs(raw_map: Any, cfg_path: Path) -> dict[str, str]:
    """Merge configured GICS sector-to-ETF overrides with the default Select Sector SPDR map."""
    merged = dict(DEFAULT_SECTOR_ETFS)
    if raw_map is None:
        return merged
    if not isinstance(raw_map, dict):
        logger.warning("'sector_etfs' must be a mapping in %s; using defaults", cfg_path)
        return merged
    case_map = {k.lower(): k for k in merged}
    for k, v in raw_map.items():
        sec = str(k or "").strip()
        ticker = str(v or "").strip()
        if not sec or not ticker:
            continue
        merged[case_map.get(sec.lower(), sec)] = ticker.upper()
    return merged


def load_sp500_config(settings: Settings) -> Sp500Config:
    """Read S&P 500 flow config from disk on demand so host edits apply immediately."""
    cfg_path = settings.resolved_sp500_config_path
    fallback = Sp500Config()

    def _build(raw: dict[str, Any]) -> Sp500Config:
        raw_stream_years = next(
            (v for k in ("stream_max_years", "stream.max.years", "steam.max.years") if (v := raw.get(k)) is not None),
            None,
        )
        raw_sat = raw.get("color_saturation_pct")
        return Sp500Config(
            refresh_hours=max(0, int(raw.get("refresh_hours", fallback.refresh_hours))),
            schedule_reference_time=_normalize_reference_time(
                raw.get("schedule_reference_time"), fallback.schedule_reference_time
            ),
            schedule_timezone=_str_field(raw, "schedule_timezone", fallback.schedule_timezone),
            stream_max_years=_opt_int(raw_stream_years, fallback.stream_max_years, min_val=0),
            history_max_tickers=_opt_int(raw.get("history_max_tickers"), fallback.history_max_tickers, min_val=0),
            metadata_refresh_hours=max(
                1, int(raw.get("metadata_refresh_hours", fallback.metadata_refresh_hours))
            ),
            color_saturation_pct=fallback.color_saturation_pct if raw_sat is None else max(0.1, float(raw_sat)),
            sector_etfs=_parse_sector_etfs(raw.get("sector_etfs"), cfg_path),
        )

    return _load_yaml_config(cfg_path, fallback, _build)


def load_analytics_config(settings: Settings) -> AnalyticsConfig:
    """Read analytics & cookie consent config from disk on demand so host edits apply immediately."""
    fallback = AnalyticsConfig(
        enabled=True,
        ga_measurement_id=sanitize_ga_measurement_id(settings.ga_measurement_id),
    )

    def _build(raw: dict[str, Any]) -> AnalyticsConfig:
        if raw.get("enabled") is False:
            return AnalyticsConfig(enabled=False, ga_measurement_id="")
        raw_id = str(raw.get("ga_measurement_id") or "").strip()
        return AnalyticsConfig(
            enabled=True,
            ga_measurement_id=sanitize_ga_measurement_id(raw_id) if raw_id else fallback.ga_measurement_id,
        )

    return _load_yaml_config(settings.resolved_analytics_config_path, fallback, _build)


def load_legal_config(settings: Settings) -> LegalConfig:
    """Read Impressum & Privacy config from disk on demand so host edits apply immediately."""
    fallback = LegalConfig()
    return _load_yaml_config(
        settings.resolved_legal_config_path,
        fallback,
        lambda raw: LegalConfig(
            enabled=raw.get("enabled") is not False,
            operator_name=str(raw.get("operator_name") or "").strip(),
            location=_str_field(raw, "location", fallback.location),
            contact_email=str(raw.get("contact_email") or "").strip(),
        ),
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
