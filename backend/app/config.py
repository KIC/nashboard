import json
import logging
from functools import lru_cache
from pathlib import Path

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
    news_config_path: str = "../config/news.json"
    heatmap_config_path: str = "../config/heatmap.json"
    static_dir: str = "../frontend/dist"
    news_refresh_hours: int = 6
    news_lookback_days: int = 1
    heatmap_refresh_hours: int = 6
    heatmap_max_article_age_hours: int = 36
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
        return root / "config" / "news.json"

    @property
    def resolved_heatmap_config_path(self) -> Path:
        p = Path(self.heatmap_config_path)
        if p.exists():
            return p.resolve()
        root = Path(__file__).resolve().parents[2]
        return root / "config" / "heatmap.json"

    @property
    def resolved_static_dir(self) -> Path:
        return Path(self.static_dir).expanduser().resolve()


def load_heatmap_config(settings: Settings) -> HeatmapConfig:
    """Read heatmap config from disk on demand so host edits apply immediately."""
    cfg_path = settings.resolved_heatmap_config_path
    fallback = HeatmapConfig(
        model=settings.or_model,
        refresh_hours=settings.heatmap_refresh_hours,
        schedule_reference_time=settings.schedule_reference_time,
        schedule_timezone=settings.schedule_timezone,
        max_article_age_hours=settings.heatmap_max_article_age_hours,
    )
    if not cfg_path.is_file():
        return fallback
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        return HeatmapConfig(
            model=str(raw.get("model") or fallback.model).strip(),
            refresh_hours=int(raw.get("refresh_hours", fallback.refresh_hours)),
            schedule_reference_time=str(
                raw.get("schedule_reference_time") or fallback.schedule_reference_time
            ).strip(),
            schedule_timezone=str(
                raw.get("schedule_timezone") or fallback.schedule_timezone
            ).strip(),
            max_article_age_hours=int(
                raw.get("max_article_age_hours", fallback.max_article_age_hours)
            ),
        )
    except (OSError, ValueError, TypeError) as exc:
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
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        return NewsConfig(
            model=str(raw.get("model") or fallback.model).strip(),
            refresh_hours=int(raw.get("refresh_hours", fallback.refresh_hours)),
            lookback_days=max(0, int(raw.get("lookback_days", fallback.lookback_days))),
            schedule_reference_time=str(
                raw.get("schedule_reference_time") or fallback.schedule_reference_time
            ).strip(),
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
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("Failed to parse %s (%s); using fallback config", cfg_path, exc)
        return fallback


@lru_cache
def get_settings() -> Settings:
    return Settings()
