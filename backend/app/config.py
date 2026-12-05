from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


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
    static_dir: str = "../frontend/dist"
    heatmap_refresh_hours: int = 6
    index_cache_ttl_seconds: int = 900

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
    def resolved_static_dir(self) -> Path:
        return Path(self.static_dir).expanduser().resolve()


@lru_cache
def get_settings() -> Settings:
    return Settings()
