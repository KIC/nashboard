import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS briefings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    briefing_date TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_rendered TEXT NOT NULL,
    content_markdown TEXT NOT NULL,
    citations_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_briefings_date_created
    ON briefings(briefing_date DESC, created_at DESC, id DESC);

CREATE TABLE IF NOT EXISTS heatmap_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    collected_at TEXT NOT NULL,
    outlet_count INTEGER NOT NULL,
    failed_outlets_json TEXT NOT NULL,
    headline_count INTEGER NOT NULL,
    model TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS headlines (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_id INTEGER NOT NULL,
    region TEXT NOT NULL,
    outlet_id TEXT NOT NULL,
    outlet_name TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    published_at TEXT NOT NULL,
    published_day TEXT NOT NULL,
    UNIQUE(outlet_id, url),
    FOREIGN KEY(snapshot_id) REFERENCES heatmap_snapshots(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS topic_mentions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_id INTEGER NOT NULL,
    headline_id INTEGER NOT NULL,
    topic_slug TEXT NOT NULL,
    topic_label TEXT NOT NULL,
    region TEXT NOT NULL,
    outlet_id TEXT NOT NULL,
    outlet_name TEXT NOT NULL,
    sentiment REAL NOT NULL,
    framing_note TEXT NOT NULL,
    published_day TEXT NOT NULL,
    UNIQUE(headline_id, topic_slug),
    FOREIGN KEY(snapshot_id) REFERENCES heatmap_snapshots(id) ON DELETE CASCADE,
    FOREIGN KEY(headline_id) REFERENCES headlines(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_topic_mentions_day ON topic_mentions(published_day);
CREATE INDEX IF NOT EXISTS idx_topic_mentions_slug ON topic_mentions(topic_slug);
CREATE INDEX IF NOT EXISTS idx_topic_mentions_region ON topic_mentions(region);

CREATE TABLE IF NOT EXISTS index_cache (
    cache_key TEXT PRIMARY KEY,
    fetched_at REAL NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS market_bars (
    symbol TEXT NOT NULL,
    interval TEXT NOT NULL,
    bar_date TEXT NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (symbol, interval, bar_date)
);

CREATE INDEX IF NOT EXISTS idx_market_bars_lookup
    ON market_bars(symbol, interval, bar_date);

CREATE TABLE IF NOT EXISTS market_sync_state (
    symbol TEXT NOT NULL,
    interval TEXT NOT NULL,
    earliest_date TEXT,
    latest_date TEXT,
    covered_since TEXT,
    has_max_history INTEGER NOT NULL DEFAULT 0,
    last_synced_at REAL NOT NULL,
    PRIMARY KEY (symbol, interval)
);

CREATE TABLE IF NOT EXISTS vx_futures_bars (
    expiry_date TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    contract_label TEXT NOT NULL,
    open REAL,
    high REAL,
    low REAL,
    close REAL,
    settle REAL NOT NULL,
    volume REAL NOT NULL DEFAULT 0,
    open_interest REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (expiry_date, trade_date)
);

CREATE INDEX IF NOT EXISTS idx_vx_futures_trade_date
    ON vx_futures_bars(trade_date, expiry_date);

CREATE TABLE IF NOT EXISTS vx_contracts_sync (
    expiry_date TEXT PRIMARY KEY,
    contract_month TEXT NOT NULL,
    is_expired INTEGER NOT NULL DEFAULT 0,
    last_synced_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS sp500_constituents (
    symbol TEXT PRIMARY KEY,
    display_symbol TEXT NOT NULL,
    name TEXT NOT NULL,
    sector TEXT NOT NULL,
    sub_industry TEXT NOT NULL DEFAULT '',
    market_cap REAL,
    shares_outstanding REAL,
    is_active INTEGER NOT NULL DEFAULT 1,
    metadata_synced_at REAL NOT NULL DEFAULT 0,
    bars_covered_since TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sp500_constituents_sector
    ON sp500_constituents(is_active, sector);

CREATE TABLE IF NOT EXISTS sp500_daily_bars (
    symbol TEXT NOT NULL,
    bar_date TEXT NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (symbol, bar_date)
);

CREATE INDEX IF NOT EXISTS idx_sp500_daily_bars_date
    ON sp500_daily_bars(bar_date, symbol);

CREATE TABLE IF NOT EXISTS sp500_sync_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    constituents_synced_at REAL NOT NULL DEFAULT 0,
    bars_synced_at REAL NOT NULL DEFAULT 0,
    latest_bar_date TEXT,
    synced_symbol_count INTEGER NOT NULL DEFAULT 0,
    total_symbol_count INTEGER NOT NULL DEFAULT 0,
    last_error TEXT
);

CREATE TABLE IF NOT EXISTS conspiracy_editions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    edition_date TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_rendered TEXT NOT NULL,
    content_markdown TEXT NOT NULL,
    citations_json TEXT NOT NULL,
    cross_check_summary TEXT NOT NULL DEFAULT '',
    primary_theory_slug TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_conspiracy_editions_date_created
    ON conspiracy_editions(edition_date DESC, created_at DESC, id DESC);

CREATE TABLE IF NOT EXISTS conspiracy_theories (
    slug TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    endgame_summary TEXT NOT NULL DEFAULT '',
    early_warnings_json TEXT NOT NULL DEFAULT '[]',
    first_seen_edition_id INTEGER NOT NULL,
    first_seen_date TEXT NOT NULL,
    last_seen_edition_id INTEGER NOT NULL,
    last_seen_date TEXT NOT NULL,
    latest_likelihood REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active',
    FOREIGN KEY(first_seen_edition_id) REFERENCES conspiracy_editions(id) ON DELETE CASCADE,
    FOREIGN KEY(last_seen_edition_id) REFERENCES conspiracy_editions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS conspiracy_theory_scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    edition_id INTEGER NOT NULL,
    edition_date TEXT NOT NULL,
    theory_slug TEXT NOT NULL,
    title TEXT NOT NULL,
    likelihood_pct REAL NOT NULL,
    prev_likelihood_pct REAL,
    delta_pct REAL NOT NULL DEFAULT 0,
    verdict TEXT NOT NULL DEFAULT 'emerging',
    evidence_note TEXT NOT NULL DEFAULT '',
    endgame_summary TEXT NOT NULL DEFAULT '',
    early_warnings_json TEXT NOT NULL DEFAULT '[]',
    is_primary INTEGER NOT NULL DEFAULT 0,
    rank INTEGER NOT NULL DEFAULT 1,
    UNIQUE(edition_id, theory_slug),
    FOREIGN KEY(edition_id) REFERENCES conspiracy_editions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_conspiracy_scores_edition
    ON conspiracy_theory_scores(edition_id, rank);
CREATE INDEX IF NOT EXISTS idx_conspiracy_scores_slug
    ON conspiracy_theory_scores(theory_slug, edition_date);

CREATE TABLE IF NOT EXISTS model_portfolio_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    model_version TEXT NOT NULL,
    weights_trained_at TEXT,
    as_of_date TEXT NOT NULL,
    last_updated_at TEXT NOT NULL,
    last_error TEXT,
    overview_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_portfolio_history (
    day TEXT PRIMARY KEY,
    equity REAL NOT NULL,
    drawdown_pct REAL NOT NULL,
    row_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_portfolio_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_date TEXT NOT NULL,
    category TEXT NOT NULL,
    event_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_mp_events_date
    ON model_portfolio_events(event_date, id);

CREATE TABLE IF NOT EXISTS model_portfolio_daily_preds (
    day TEXT PRIMARY KEY,
    spy_score REAL,
    gld_score REAL,
    tlt_score REAL,
    xle_score REAL,
    spy_dsv REAL,
    gld_dsv REAL,
    tlt_dsv REAL,
    weights_version TEXT NOT NULL,
    source TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_portfolio_feeds (
    source_id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    group_name TEXT NOT NULL,
    last_date TEXT NOT NULL,
    max_age_days INTEGER NOT NULL,
    live_db_symbol TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_portfolio_raw_series (
    source_id TEXT NOT NULL,
    obs_date TEXT NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (source_id, obs_date)
);

CREATE TABLE IF NOT EXISTS model_portfolio_sync_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    trigger TEXT NOT NULL,
    status TEXT NOT NULL,
    duration_ms INTEGER NOT NULL,
    as_of_date TEXT,
    fetched_points INTEGER NOT NULL DEFAULT 0,
    new_predictions INTEGER NOT NULL DEFAULT 0,
    missing_features_count INTEGER NOT NULL DEFAULT 0,
    missing_features_json TEXT NOT NULL DEFAULT '[]',
    failed_feeds_json TEXT NOT NULL DEFAULT '[]',
    error_message TEXT,
    traceback TEXT
);

CREATE INDEX IF NOT EXISTS idx_mp_sync_logs_id
    ON model_portfolio_sync_logs(id DESC);
"""


def init_db(db_path: Path) -> None:
    """Create parent directory and initialize SQLite schema."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path, timeout=30.0) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.executescript(SCHEMA_SQL)

        briefings_sql_row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'briefings'"
        ).fetchone()
        if briefings_sql_row and re.search(
            r"UNIQUE\s*\(\s*briefing_date\s*,\s*model\s*\)",
            str(briefings_sql_row[0] or ""),
            re.IGNORECASE,
        ):
            orig_count = conn.execute("SELECT COUNT(*) FROM briefings").fetchone()[0]
            conn.execute("DROP TABLE IF EXISTS briefings_v2;")
            conn.execute(
                """
                CREATE TABLE briefings_v2 (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    briefing_date TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_rendered TEXT NOT NULL,
                    content_markdown TEXT NOT NULL,
                    citations_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT INTO briefings_v2 (
                    id, briefing_date, model, prompt_rendered,
                    content_markdown, citations_json, created_at
                )
                SELECT
                    id, briefing_date, model, prompt_rendered,
                    content_markdown, citations_json, created_at
                FROM briefings
                """
            )
            new_count = conn.execute("SELECT COUNT(*) FROM briefings_v2").fetchone()[0]
            if new_count != orig_count:
                raise RuntimeError(
                    f"Briefings table migration count mismatch: expected {orig_count}, got {new_count}"
                )
            conn.execute("DROP TABLE briefings;")
            conn.execute("ALTER TABLE briefings_v2 RENAME TO briefings;")
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_briefings_date_created
                    ON briefings(briefing_date DESC, created_at DESC, id DESC)
                """
            )

        cols = {
            row[1]
            for row in conn.execute("PRAGMA table_info(sp500_constituents)").fetchall()
        }
        if "bars_covered_since" not in cols:
            conn.execute("ALTER TABLE sp500_constituents ADD COLUMN bars_covered_since TEXT;")
        conn.commit()


@contextmanager
def get_conn(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection configured with row_factory and WAL mode."""
    conn = sqlite3.connect(db_path, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=30000;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    conn.execute("PRAGMA cache_size=-32000;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
