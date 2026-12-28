from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    openrouter_configured: bool
    default_model: str


class AnalyticsConfigResponse(BaseModel):
    enabled: bool = True
    ga_measurement_id: str | None = None


class LegalConfigResponse(BaseModel):
    enabled: bool = True
    operator_name: str = ""
    location: str = "Switzerland"
    contact_email: str = ""


# --- Daily Briefing ---

class Citation(BaseModel):
    url: str
    title: str = ""
    snippet: str = ""


class BriefingSummary(BaseModel):
    id: int
    briefing_date: str
    model: str
    created_at: str
    citation_count: int


class BriefingResponse(BaseModel):
    id: int | None = None
    briefing_date: str
    model: str
    prompt_rendered: str
    content_markdown: str
    citations: list[Citation]
    created_at: str
    cached: bool = False


class GenerateBriefingRequest(BaseModel):
    date: str | None = None
    force: bool = False


class NewsConfigResponse(BaseModel):
    model: str
    refresh_hours: int
    lookback_days: int = 1
    schedule_reference_time: str = "06:00"
    schedule_timezone: str = "UTC"
    schedule_slots: list[str] = []
    next_run_at: str | None = None
    web_search_max_results: int
    web_search_max_total_results: int
    config_path: str


# --- Heatmap ---

class OutletInfo(BaseModel):
    id: str
    name: str
    region: str
    country: str
    rss_url: str
    homepage_url: str
    url_contains: str | None = None


class SnapshotSummary(BaseModel):
    id: int
    collected_at: str
    outlet_count: int
    failed_outlets: list[str]
    headline_count: int
    model: str


class CollectHeatmapRequest(BaseModel):
    rescore: bool = False


class HeatmapConfigResponse(BaseModel):
    model: str
    refresh_hours: int
    schedule_reference_time: str = "06:00"
    schedule_timezone: str = "UTC"
    schedule_slots: list[str] = []
    next_run_at: str | None = None
    max_article_age_hours: int
    history_max_topics: int = 8
    max_items_per_outlet: int = 8
    max_headlines_per_run: int = 90
    regions: list[str] = []
    config_path: str


class ArticleMention(BaseModel):
    headline_id: int
    outlet_id: str
    outlet_name: str
    region: str
    title: str
    url: str
    sentiment: float
    framing_note: str
    published_at: str
    published_day: str


class HeatmapCell(BaseModel):
    topic_slug: str
    topic_label: str
    column_key: str
    column_label: str
    mean_sentiment: float
    min_sentiment: float
    max_sentiment: float
    spread: float
    std_dev: float
    mention_count: int
    outlet_count: int
    has_disagreement: bool
    articles: list[ArticleMention]


class HeatmapTopicRow(BaseModel):
    topic_slug: str
    topic_label: str
    total_mentions: int
    overall_sentiment: float
    overall_spread: float
    overall_std_dev: float
    cells: dict[str, HeatmapCell]


class HeatmapColumn(BaseModel):
    key: str
    label: str
    region: str


class HeatmapMatrixResponse(BaseModel):
    timeframe_days: int
    group_by: Literal["region", "outlet"]
    sort_by: Literal["coverage", "disagreement", "sentiment"]
    columns: list[HeatmapColumn]
    topics: list[HeatmapTopicRow]
    latest_snapshot: SnapshotSummary | None = None


class HistorySeriesPoint(BaseModel):
    day: str
    raw_sentiment: float | None = None
    ma_sentiment: float | None = None
    raw_volume: int = 0
    ma_volume: float | None = None
    raw_spread: float | None = None
    ma_spread: float | None = None


class HistorySeries(BaseModel):
    key: str
    label: str
    points: list[HistorySeriesPoint]


class HeatmapHistoryResponse(BaseModel):
    timeframe_days: int
    window_days: int
    region: str
    days: list[str]
    topic_series: list[HistorySeries]
    region_series: list[HistorySeries]


# --- Indices ---

class IndexQuote(BaseModel):
    symbol: str
    name: str
    region: Literal["Americas", "Europe", "Asia-Pacific"]
    country: str
    currency: str
    last_close: float | None = None
    prev_close: float | None = None
    change_pct: float | None = None
    last_date: str | None = None


class RatioQuote(BaseModel):
    id: str
    name: str
    numerator: str
    denominator: str
    expression: str
    description: str = ""
    last_close: float | None = None
    prev_close: float | None = None
    change_pct: float | None = None
    last_date: str | None = None


class CandleBar(BaseModel):
    time: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_to_close_pct: float | None = None
    open_to_close_pct: float | None = None


class TimeValuePoint(BaseModel):
    time: str
    value: float


class CloudPoint(BaseModel):
    time: str
    spanA: float
    spanB: float


class IchimokuPayload(BaseModel):
    tenkan: int
    kijun: int
    senkou_b: int
    displacement: int
    tenkan_sen: list[TimeValuePoint]
    kijun_sen: list[TimeValuePoint]
    chikou_span: list[TimeValuePoint]
    senkou_a: list[TimeValuePoint]
    senkou_b_line: list[TimeValuePoint]
    cloud: list[CloudPoint]


class KalmanConePoint(BaseModel):
    time: str
    median: float
    upper_1s: float
    lower_1s: float
    upper_2s: float
    lower_2s: float


class KalmanConePayload(BaseModel):
    model_name: str
    horizon_bars: int
    damping_phi: float
    pred_vol_5bar_ann_pct: float | None = None
    pred_vol_21bar_ann_pct: float | None = None
    trend_z: float | None = None
    turning_point_prob: float | None = None
    historical_level: list[TimeValuePoint] = []
    historical_vol_ann_pct: list[TimeValuePoint] = []
    cone: list[KalmanConePoint] = []


class FlaggedUpBar(BaseModel):
    time: str
    return_pct: float
    open: float
    high: float
    low: float
    close: float
    volume: float


class UpBarStats(BaseModel):
    percentile: float
    return_mode: Literal["close_to_close", "open_to_close"]
    threshold_pct: float | None = None
    total_up_bars: int
    flagged_count: int
    flagged_bars: list[FlaggedUpBar]


class Pe50RegimePayload(BaseModel):
    pe50_raw: float
    pe50_pct_2y: float
    pe50_regime: Literal["ordered", "neutral", "random"]
    pe50_multiplier: float
    as_of_date: str
    lookback_bars: int


class IndexHistoryResponse(BaseModel):
    symbol: str
    name: str
    region: str
    currency: str
    period: str
    interval: str
    bars: list[CandleBar]
    ichimoku: IchimokuPayload
    up_bars: UpBarStats
    kalman_cone: KalmanConePayload | None = None
    pe50: Pe50RegimePayload | None = None


# --- Volatility ---

class VolatilityDailyPoint(BaseModel):
    time: str
    spy_close: float
    spy_return_pct: float | None = None
    vix_close: float
    vix_change: float | None = None
    rolling_corr: float | None = None


class TermStructurePoint(BaseModel):
    time: str
    vix_close: float | None = None
    vix3m_close: float | None = None
    vx1_settle: float | None = None
    vx2_settle: float | None = None
    vx1_label: str | None = None
    vx2_label: str | None = None
    contango_pts: float | None = None
    contango_pct: float | None = None
    vix3m_spread_pts: float | None = None
    vix3m_spread_pct: float | None = None


class FuturesCurvePoint(BaseModel):
    label: str
    expiry_date: str | None = None
    price: float
    is_spot: bool = False


class VvixPoint(BaseModel):
    time: str
    close: float
    change: float | None = None
    change_pct: float | None = None


class VolatilitySummary(BaseModel):
    spy_close: float | None = None
    spy_return_pct: float | None = None
    vix_close: float | None = None
    vix_change: float | None = None
    current_correlation: float | None = None
    avg_correlation: float | None = None
    min_correlation: float | None = None
    max_correlation: float | None = None
    vx1_settle: float | None = None
    vx2_settle: float | None = None
    vx1_label: str | None = None
    vx2_label: str | None = None
    vx1_expiry: str | None = None
    vx2_expiry: str | None = None
    contango_pts: float | None = None
    contango_pct: float | None = None
    regime: Literal["contango", "backwardation", "flat", "unknown"] = "unknown"
    contango_days_pct: float | None = None
    backwardation_days_pct: float | None = None
    vix3m_close: float | None = None
    vix3m_spread_pts: float | None = None
    vix3m_spread_pct: float | None = None
    futures_source: Literal["cboe_vx", "vix3m_fallback"] = "cboe_vx"
    vvix_close: float | None = None
    vvix_change: float | None = None
    vvix_avg: float | None = None


class VolatilityOverviewResponse(BaseModel):
    period: str
    window: int
    display_start_date: str | None = None
    latest_date: str | None = None
    summary: VolatilitySummary
    daily_series: list[VolatilityDailyPoint]
    term_structure_history: list[TermStructurePoint]
    current_curve: list[FuturesCurvePoint]
    vvix_series: list[VvixPoint] = []


# --- S&P 500 Flow ---

class Sp500ConfigResponse(BaseModel):
    refresh_hours: int
    schedule_reference_time: str = "21:30"
    schedule_timezone: str = "UTC"
    schedule_slots: list[str] = []
    next_run_at: str | None = None
    stream_max_years: int
    history_max_tickers: int
    metadata_refresh_hours: int
    color_saturation_pct: float
    sector_etfs: dict[str, str] = {}
    config_path: str


class Sp500SyncStatus(BaseModel):
    status: Literal["ready", "syncing", "empty"]
    constituents_synced_at: str | None = None
    bars_synced_at: str | None = None
    latest_bar_date: str | None = None
    synced_symbol_count: int = 0
    total_symbol_count: int = 0
    last_error: str | None = None


class Sp500StockMetric(BaseModel):
    rank: int
    symbol: str
    display_symbol: str
    name: str
    sector: str
    sub_industry: str
    last_close: float
    market_cap: float
    period_return_pct: float
    net_flow_pct: float
    abs_flow_pct: float
    gross_turnover_pct: float
    net_dollar_volume: float
    gross_dollar_volume: float
    up_days: int
    down_days: int
    flat_days: int
    trading_days: int
    has_divergence: bool


class Sp500SectorSummary(BaseModel):
    sector: str
    etf_symbol: str | None = None
    stock_count: int
    total_abs_flow_pct: float
    avg_net_flow_pct: float
    avg_return_pct: float
    net_dollar_volume: float


class Sp500HeatmapResponse(BaseModel):
    timeframe: str
    trading_days: int
    start_date: str | None = None
    end_date: str | None = None
    color_saturation_pct: float
    sectors: list[Sp500SectorSummary]
    stocks: list[Sp500StockMetric]
    sync_status: Sp500SyncStatus


class Sp500StreamPoint(BaseModel):
    day: str
    raw_rel_vol_pct: float
    ma_rel_vol_pct: float
    raw_signed_flow_pct: float
    ma_signed_flow_pct: float
    raw_return_pct: float
    ma_return_pct: float
    dollar_volume: float


class Sp500StreamSeries(BaseModel):
    key: str
    label: str
    sector: str
    etf_symbol: str | None = None
    rank: int | None = None
    net_flow_pct: float
    abs_flow_pct: float
    period_return_pct: float
    points: list[Sp500StreamPoint]


class Sp500HistoryResponse(BaseModel):
    timeframe: str
    history_timeframe: str = "1m"
    history_trading_days: int
    window_days: int
    sector: str
    color_saturation_pct: float
    days: list[str]
    ticker_series: list[Sp500StreamSeries]
    sector_series: list[Sp500StreamSeries]
    sync_status: Sp500SyncStatus


class Sp500StockDailyBar(BaseModel):
    day: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    return_pct: float
    dollar_volume: float
    rel_vol_pct: float
    signed_flow_pct: float


class Sp500StockDetailResponse(BaseModel):
    stock: Sp500StockMetric
    timeframe: str
    bars: list[Sp500StockDailyBar]


class SectorRotationDriver(BaseModel):
    name: str
    label: str
    category: Literal["flow", "price"]
    z_score: float
    contribution: float


class SectorRotationItem(BaseModel):
    rank: int
    sector: str
    etf_symbol: str | None = None
    stock_count: int
    signal: Literal["overweight", "neutral", "underweight"]
    composite_score: float
    expected_excess_pct: float
    flow_score: float
    price_score: float
    dollar_flow_share_pct: float
    dollar_flow_share_delta_pct: float
    net_to_gross_flow_pct: float
    flow_breadth_pct: float
    cmf_63: float
    trailing_return_pct: float
    trailing_vol_pct: float
    rank_change_1m: int | None = None
    pred_vol_21d_pct: float | None = None
    implied_beta: float | None = None
    target_weight_pct: float | None = None
    cash_weight_pct: float | None = None
    pe50: Pe50RegimePayload | None = None
    top_drivers: list[SectorRotationDriver] = []


class SectorRotationDispersionPoint(BaseModel):
    day: str
    value: float


class SectorRotationKalmanRisk(BaseModel):
    model_name: str
    horizon_days: int = 21
    as_of_date: str
    pred_dispersion_ann_pct: float
    dispersion_percentile_3y: float
    dispersion_min_3y_pct: float
    dispersion_max_3y_pct: float
    dispersion_p33_3y_pct: float | None = None
    dispersion_p67_3y_pct: float | None = None
    dispersion_regime: Literal["compressed", "normal", "wide", "extreme"]
    dispersion_history: list[SectorRotationDispersionPoint] = []
    avg_pairwise_corr: float
    lo_top3_pred_vol_ann_pct: float
    ls_top3_pred_vol_ann_pct: float
    ew_market_pred_vol_ann_pct: float
    lo_top3_implied_beta: float
    ls_top3_implied_beta: float
    disp_scale_multiplier: float
    disp_cash_multiplier: float
    scaled_lo_top3_pred_vol_ann_pct: float
    scaled_ls_top3_pred_vol_ann_pct: float
    scaled_lo_top3_implied_beta: float
    scaled_ls_top3_implied_beta: float
    base_leg_weight_pct: float
    scaled_leg_weight_pct: float
    cash_leg_weight_pct: float
    sector_pred_vol_ann_pct: dict[str, float] = {}
    sector_implied_beta: dict[str, float] = {}
    sector_target_weight_pct: dict[str, float] = {}
    sector_cash_weight_pct: dict[str, float] = {}


class SectorRotationBacktestPoint(BaseModel):
    day: str
    ls_equity: float
    lo_top3_equity: float
    ew_bench_equity: float
    ls_equity_kalman: float | None = None
    lo_top3_equity_kalman: float | None = None


class SectorRotationValidationStats(BaseModel):
    oos_start_date: str | None = None
    oos_end_date: str | None = None
    oos_years: float
    mean_rank_ic: float
    ic_t_stat: float
    ls_top3_net_sharpe: float
    ls_top3_net_sortino: float | None = None
    ls_top3_ann_ret_pct: float
    ls_top3_max_dd_pct: float
    ls_sharpe_recent: float | None = None
    ls_sortino_recent: float | None = None
    lo_top3_info_ratio: float
    lo_top3_sortino: float | None = None
    lo_top3_ann_ret_pct: float
    ew_bench_ann_ret_pct: float
    price_only_ls_sharpe: float
    flow_only_ls_sharpe: float
    compare_ls_sharpe: float | None = None
    compare_ls_sortino: float | None = None
    compare_lo_sortino: float | None = None
    compare_max_dd_pct: float | None = None
    compare_ls_sharpe_recent: float | None = None
    compare_ls_sortino_recent: float | None = None


class Sp500SectorRotationResponse(BaseModel):
    horizon: str
    horizon_days: int
    model_name: str
    as_of_date: str | None = None
    excluded_partial_date: str | None = None
    train_start_date: str | None = None
    train_end_date: str | None = None
    train_samples: int = 0
    sectors: list[SectorRotationItem] = []
    validation: SectorRotationValidationStats | None = None
    backtest_curve: list[SectorRotationBacktestPoint] = []
    validation_sized: SectorRotationValidationStats | None = None
    backtest_curve_sized: list[SectorRotationBacktestPoint] = []
    kalman_risk: SectorRotationKalmanRisk | None = None
    sync_status: Sp500SyncStatus


# --- Conspiratorial ---

class ConspiracyConfigResponse(BaseModel):
    model: str
    refresh_hours: int
    lookback_days: int = 3
    schedule_day_of_week: str = "sun"
    schedule_reference_time: str = "08:00"
    schedule_timezone: str = "UTC"
    schedule_slots: list[str] = []
    next_run_at: str | None = None
    max_tracked_theories: int = 5
    web_search_max_results: int
    web_search_max_total_results: int
    config_path: str


class ConspiracyTheoryScore(BaseModel):
    theory_slug: str
    title: str
    likelihood_pct: float
    prev_likelihood_pct: float | None = None
    delta_pct: float = 0.0
    verdict: Literal["strengthened", "weakened", "unchanged", "emerging"] = "emerging"
    evidence_note: str = ""
    endgame_summary: str = ""
    early_warnings: list[str] = []
    is_primary: bool = False
    rank: int = 1


class ConspiracyEditionSummary(BaseModel):
    id: int
    edition_date: str
    model: str
    created_at: str
    citation_count: int
    primary_theory_slug: str = ""
    primary_theory_title: str = ""
    theory_count: int = 0


class ConspiracyEditionResponse(BaseModel):
    id: int | None = None
    edition_date: str
    model: str
    prompt_rendered: str
    content_markdown: str
    citations: list[Citation]
    cross_check_summary: str = ""
    primary_theory_slug: str = ""
    theories: list[ConspiracyTheoryScore] = []
    created_at: str
    cached: bool = False


class GenerateConspiracyRequest(BaseModel):
    date: str | None = None
    force: bool = False


class ConspiracyTheoryCard(BaseModel):
    theory_slug: str
    title: str
    endgame_summary: str = ""
    early_warnings: list[str] = []
    latest_likelihood_pct: float
    prev_likelihood_pct: float | None = None
    delta_pct: float = 0.0
    verdict: Literal["strengthened", "weakened", "unchanged", "emerging"] = "emerging"
    evidence_note: str = ""
    status: Literal["active", "superseded"] = "active"
    first_seen_date: str
    last_seen_date: str
    editions_tracked: int = 1
    is_primary: bool = False
    rank: int | None = None


class ConspiracyStreamPoint(BaseModel):
    edition_id: int
    day: str
    likelihood_pct: float
    delta_pct: float = 0.0
    verdict: str = "unchanged"
    evidence_note: str = ""
    is_primary: bool = False


class ConspiracyStreamSeries(BaseModel):
    key: str
    label: str
    status: Literal["active", "superseded"] = "active"
    latest_likelihood_pct: float = 0.0
    points: list[ConspiracyStreamPoint]


class ConspiracyHistoryResponse(BaseModel):
    days: list[str]
    edition_ids: list[int]
    max_tracked_theories: int = 5
    total_editions: int = 0
    active_theories: list[ConspiracyTheoryCard] = []
    superseded_theories: list[ConspiracyTheoryCard] = []
    series: list[ConspiracyStreamSeries] = []


class ModelPortfolioAssetDiagnostic(BaseModel):
    symbol: str
    target_weight_pct: float
    model_score: float
    pe50_raw: float
    pe50_pct_2y: float
    pe50_regime: Literal["ordered", "neutral", "random"]
    pe50_multiplier: float
    pred_downside_vol_pct: float


class ModelPortfolioAllocationGate(BaseModel):
    rule_name: str
    active_mode: Literal["SINGLE", "TOP2"]
    reason: str
    pair_symbols: list[str]
    pair_corr_126: float
    pair_corr_threshold: float
    pair_corr_triggered: bool
    cpi_yoy_pct: float
    cpi_yoy_threshold_pct: float
    cpi_accel_6m_pct: float
    cpi_gate_triggered: bool
    score_power: float
    single_mode_pct: float
    top2_mode_pct: float


class ModelPortfolioMetrics(BaseModel):
    sortino: float
    sharpe: float
    cagr_pct: float
    ann_vol_pct: float
    max_dd_pct: float
    calmar: float
    upside_capture: float | None = None
    downside_capture: float | None = None
    top10_up_capture: float | None = None
    ann_turnover: float
    avg_gross: float = 1.0
    pct_levered: float = 0.0


class ModelPortfolioStage8Row(BaseModel):
    variant: str
    SRt_08_26: float
    Shp: float
    CAGR: float
    MaxDD: float
    SRt_08_16: float
    SRt_17_26: float
    SRt_15_26: float
    SRt_10bps: float
    Turn: float
    Reb_yr: float
    DnCap: float


class ModelPortfolioDataSourceStatus(BaseModel):
    source_id: str
    label: str
    group: str
    last_date: str
    live_db_date: str | None = None
    age_days: int
    max_age_days: int
    is_stale: bool
    source_origin: Literal["feed_sync", "db_live"] = "feed_sync"
    status: Literal["fresh", "stale"] = "fresh"


class ModelPortfolioEvent(BaseModel):
    date: str
    trigger: str
    category: Literal["scheduled", "stop_loss", "dd_brake", "risk_adj", "event"]
    prev_asset: str
    next_asset: str
    prev_w: dict[str, float]
    next_w: dict[str, float]
    turnover_pct: float


class ModelPortfolioHistoryPoint(BaseModel):
    day: str
    equity: float
    drawdown_pct: float
    eq_rsp: float
    eq_spy: float
    eq_6040: float
    eq_ew3: float
    eq_nostop: float
    w_rsp: float
    w_gld: float
    w_tlt: float
    w_xle: float = 0.0
    w_cash: float
    pe50_rsp: float | None = None
    pe50_rsp_pct: float | None = None


class ModelPortfolioStopExit(BaseModel):
    date: str
    asset: str
    trigger: str
    exit_price: float | None = None
    prev_weight_pct: float
    equity_at_exit: float
    drawdown_pct_at_exit: float


class ModelPortfolioStopReferenceLevel(BaseModel):
    symbol: str
    current_price: float
    ref_stop_price: float
    model_score: float
    pe50_pct_2y: float
    status_note: str


class ModelPortfolioActiveTrailingStops(BaseModel):
    has_active_position: bool
    active_asset: str | None = None
    active_weight_pct: float = 0.0
    entry_date: str | None = None
    entry_price: float | None = None
    peak_price: float | None = None
    current_price: float | None = None
    stop_price: float | None = None
    drawdown_from_peak_pct: float | None = None
    distance_to_stop_pct: float | None = None
    stop_loss_pct: float = 10.0
    stop_cooldown_days: int = 10
    stop_cooldown_days_remaining: int = 0
    dd_budget_pct: float = 14.5
    dd_brake_trigger_pct: float = 12.76
    dd_brake_release_pct: float | None = 8.70
    dd_cooldown_days: int = 4
    dd_brake_active: bool = False
    current_rolling_dd_pct: float = 0.0
    last_stop_exit: ModelPortfolioStopExit | None = None
    last_dd_brake_exit: ModelPortfolioEvent | None = None
    reference_levels: list[ModelPortfolioStopReferenceLevel] = []


class ModelPortfolioDriftSignal(BaseModel):
    key: str
    label: str
    value: str
    detail: str
    healthy_band: str
    status: Literal["healthy", "warning", "critical"]


class ModelPortfolioDriftAssetMetric(BaseModel):
    symbol: str
    ic_126: float | None = None
    ic_252: float | None = None
    ic_full: float | None = None
    dsv_ratio_252: float
    dsv_status: Literal["healthy", "warning", "critical"]


class ModelPortfolioExtremeFeature(BaseModel):
    feature: str
    z_score: float


class ModelPortfolioDriftShadow(BaseModel):
    stage12_ret_pct: float
    stage10_ret_pct: float
    ew3_ret_pct: float
    stage12_dd_pct: float
    stage10_dd_pct: float
    ew3_dd_pct: float
    stops_1y: int


class ModelPortfolioDriftPoint(BaseModel):
    day: str
    ic_252_mean: float | None = None
    dsv_ratio_252: float | None = None
    sortino_504: float | None = None
    extreme_feat_pct: float | None = None


class ModelPortfolioDriftMonitor(BaseModel):
    overall_status: Literal["healthy", "warning", "critical"]
    as_of_date: str
    refit_cadence_note: str
    signals: list[ModelPortfolioDriftSignal]
    per_asset_metrics: list[ModelPortfolioDriftAssetMetric]
    extreme_features: list[ModelPortfolioExtremeFeature]
    shadow_252d: ModelPortfolioDriftShadow
    series: list[ModelPortfolioDriftPoint]


class ModelPortfolioConePoint(BaseModel):
    day: str
    median: float
    lower_1s: float
    upper_1s: float
    lower_2s: float
    upper_2s: float
    unbraked_lower_1s: float | None = None
    unbraked_upper_1s: float | None = None


class ModelPortfolioForwardCone(BaseModel):
    horizon_days: int = 21
    as_of_date: str
    basis: Literal["active_weights", "cash_dd_brake", "cash_cooldown", "cash_neutral"]
    basis_label: str
    ann_vol_pct: float
    daily_drift_ann_pct: float
    unbraked_label: str | None = None
    unbraked_ann_vol_pct: float | None = None
    unbraked_weights_pct: dict[str, float] | None = None
    dd_brake_stop_equity: float
    dd_brake_release_equity: float
    points: list[ModelPortfolioConePoint]


class ModelPortfolioResponse(BaseModel):
    model_name: str
    model_version: str
    universe: list[str]
    as_of_date: str
    valid_from_date: str
    as_of_age_days: int
    last_scheduled_rebalance: str
    next_scheduled_rebalance: str
    rebalance_rule: str
    execution_assumptions: str
    current_weights_pct: dict[str, float]
    current_gross_leverage: float
    current_borrowed_pct: float
    current_rolling_dd_pct: float
    current_regime_label: str
    last_event: ModelPortfolioEvent | None = None
    asset_diagnostics: list[ModelPortfolioAssetDiagnostic]
    allocation_gate: ModelPortfolioAllocationGate | None = None
    metrics_2008_2026: ModelPortfolioMetrics
    metrics_2015_2026: ModelPortfolioMetrics
    metrics_2008_2016: ModelPortfolioMetrics
    metrics_2017_2026: ModelPortfolioMetrics
    benchmarks_2008_2026: dict[str, ModelPortfolioMetrics]
    stage8_event_study: list[ModelPortfolioStage8Row]
    total_rebalance_events: int
    stop_loss_events_count: int
    dd_brake_events_count: int = 0
    active_trailing_stops: ModelPortfolioActiveTrailingStops | None = None
    stop_exits: list[ModelPortfolioStopExit] = []
    drift_monitor: ModelPortfolioDriftMonitor | None = None
    forward_cone: ModelPortfolioForwardCone | None = None
    has_stale_data: bool
    stale_count: int
    staleness_severity: Literal["fresh", "warning", "critical"]
    stale_warnings: list[str]
    last_sync_status: Literal["ok", "partial", "error", "unknown"] = "unknown"
    last_sync_at: str | None = None
    last_sync_error: str | None = None
    last_failed_feeds: list[str] = []
    last_missing_features_count: int = 0
    checked_at: str
    data_sources: list[ModelPortfolioDataSourceStatus]
    history: list[ModelPortfolioHistoryPoint]
    events: list[ModelPortfolioEvent]


class ModelPortfolioSyncLogEntry(BaseModel):
    id: int
    started_at: str
    finished_at: str
    trigger: str
    status: Literal["ok", "partial", "error"]
    duration_ms: int
    as_of_date: str | None = None
    fetched_points: int = 0
    new_predictions: int = 0
    missing_features_count: int = 0
    missing_features: list[str] = []
    failed_feeds: list[str] = []
    error_message: str | None = None
    traceback: str | None = None


class ModelPortfolioRefreshResponse(BaseModel):
    status: str
    as_of_date: str
    has_stale_data: bool
    stale_count: int
    checked_at: str


