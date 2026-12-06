import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger("nashboard.config")


class HeatmapConfig(BaseModel):
    """Heatmap configuration loaded fresh from the bind-mounted config JSON."""

    model: str = "nvidia/nemotron-3.5-super-vl:free"
    refresh_hours: int = 6
    schedule_reference_time: str = "06:00"
    schedule_timezone: str = "UTC"
    max_article_age_hours: int = 36
    history_max_topics: int = 8


class NewsConfig(BaseModel):
    """Daily briefing configuration loaded fresh from the bind-mounted config JSON."""

    model: str = "nvidia/nemotron-3.5-super-vl:free"
    refresh_hours: int = 6
    lookback_days: int = 1
    schedule_reference_time: str = "06:00"
    schedule_timezone: str = "UTC"
    web_search_max_results: int = 5
    web_search_max_total_results: int = 40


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
    or_web_search_max_results: int = 5
    or_web_search_max_total_results: int = 40
    db_path: str = "../data/nashboard.db"
    news_prompt_path: str = "../prompts/news.prompt"
    news_config_path: str = "../config/news.yaml"
    heatmap_config_path: str = "../config/heatmap.yaml"
    static_dir: str = "../frontend/dist"
    news_refresh_hours: int = 6
    news_lookback_days: int = 1
    heatmap_refresh_hours: int = 6
    heatmap_max_article_age_hours: int = 36
    heatmap_history_max_topics: int = 8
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

    @property
    def resolved_news_prompt_path(self) -> Path:
        p = Path(self.news_prompt_path)
        if p.exists():
            return p.resolve()
        root = Path(__file__).resolve().parents[2]
        prompts_candidate = root / "prompts" / "news.prompt"
        if prompts_candidate.exists():
            return prompts_candidate
        return root / "news.prompt"

    @property
    def resolved_news_config_path(self) -> Path:
        p = Path(self.news_config_path)
        if p.exists():
            return p.resolve()
        root = Path(__file__).resolve().parents[2]
        return root / "config" / "news.yaml"

    @property
    def resolved_heatmap_config_path(self) -> Path:
        p = Path(self.heatmap_config_path)
        if p.exists():
            return p.resolve()
        root = Path(__file__).resolve().parents[2]
        return root / "config" / "heatmap.yaml"

    @property
    def resolved_static_dir(self) -> Path:
        return Path(self.static_dir).expanduser().resolve()


def _load_yaml_mapping(path: Path) -> dict[str, Any] | None:
    """Parse a YAML config file and return its top-level mapping, or None if empty."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return raw
    return None


def _normalize_reference_time(raw_val: object, fallback: str) -> str:
    """Normalize YAML reference time, handling YAML 1.1 unquoted sexagesimal ints (e.g. 06:00 -> 360)."""
    if raw_val is None:
        return fallback
    if isinstance(raw_val, int) and not isinstance(raw_val, bool) and 0 <= raw_val < 1440:
        return f"{raw_val // 60:02d}:{raw_val % 60:02d}"
    text = str(raw_val).strip()
    return text or fallback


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
    )
    if not cfg_path.is_file():
        return fallback
    try:
        raw = _load_yaml_mapping(cfg_path)
        if raw is None:
            return fallback
        raw_max_topics = raw.get("history_max_topics")
        history_max_topics = (
            fallback.history_max_topics
            if raw_max_topics is None
            else max(0, int(raw_max_topics))
        )
        return HeatmapConfig(
            model=str(raw.get("model") or fallback.model).strip(),
            refresh_hours=int(raw.get("refresh_hours", fallback.refresh_hours)),
            schedule_reference_time=_normalize_reference_time(
                raw.get("schedule_reference_time"), fallback.schedule_reference_time
            ),
            schedule_timezone=str(
                raw.get("schedule_timezone") or fallback.schedule_timezone
            ).strip(),
            max_article_age_hours=int(
                raw.get("max_article_age_hours", fallback.max_article_age_hours)
            ),
            history_max_topics=history_max_topics,
        )
    except (OSError, yaml.YAMLError, ValueError, TypeError) as exc:
        logger.warning("Failed to parse %s (%s); using fallback config", cfg_path, exc)
        return fallback


def load_news_config(settings: Settings) -> NewsConfig:
    """Read daily news briefing config from disk on demand so host edits apply immediately."""
    cfg_path = settings.resolved_news_config_path
    fallback = NewsConfig(
        model=settings.or_model,
        refresh_hours=settings.news_refresh_hours,
        lookback_days=max(0, int(settings.news_lookback_days)),
        schedule_reference_time=settings.schedule_reference_time,
        schedule_timezone=settings.schedule_timezone,
        web_search_max_results=settings.or_web_search_max_results,
        web_search_max_total_results=settings.or_web_search_max_total_results,
    )
    if not cfg_path.is_file():
        return fallback
    try:
        raw = _load_yaml_mapping(cfg_path)
        if raw is None:
            return fallback
        return NewsConfig(
            model=str(raw.get("model") or fallback.model).strip(),
            refresh_hours=int(raw.get("refresh_hours", fallback.refresh_hours)),
            lookback_days=max(0, int(raw.get("lookback_days", fallback.lookback_days))),
            schedule_reference_time=_normalize_reference_time(
                raw.get("schedule_reference_time"), fallback.schedule_reference_time
            ),
            schedule_timezone=str(
                raw.get("schedule_timezone") or fallback.schedule_timezone
            ).strip(),
            web_search_max_results=int(
                raw.get("web_search_max_results", fallback.web_search_max_results)
            ),
            web_search_max_total_results=int(
                raw.get("web_search_max_total_results", fallback.web_search_max_total_results)
            ),
        )
    except (OSError, yaml.YAMLError, ValueError, TypeError) as exc:
        logger.warning("Failed to parse %s (%s); using fallback config", cfg_path, exc)
        return fallback


@lru_cache
def get_settings() -> Settings:
    return Settings()
