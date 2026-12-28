export interface HealthResponse {
  status: string;
  openrouter_configured: boolean;
  default_model: string;
}

export interface AnalyticsConfigResponse {
  enabled: boolean;
  ga_measurement_id: string | null;
}

export interface LegalConfigResponse {
  enabled: boolean;
  operator_name: string;
  location: string;
  contact_email: string;
}

// --- Daily Briefing ---

export interface Citation {
  url: string;
  title: string;
  snippet: string;
}

export interface BriefingSummary {
  id: number;
  briefing_date: string;
  model: string;
  created_at: string;
  citation_count: number;
}

export interface BriefingResponse {
  id: number | null;
  briefing_date: string;
  model: string;
  prompt_rendered: string;
  content_markdown: string;
  citations: Citation[];
  created_at: string;
  cached: boolean;
}

export interface NewsConfigResponse {
  model: string;
  refresh_hours: number;
  lookback_days: number;
  schedule_reference_time: string;
  schedule_timezone: string;
  schedule_slots: string[];
  next_run_at: string | null;
  web_search_max_results: number;
  web_search_max_total_results: number;
  config_path: string;
}

// --- Heatmap ---

export interface OutletInfo {
  id: string;
  name: string;
  region: string;
  country: string;
  rss_url: string;
  homepage_url: string;
  url_contains?: string | null;
}

export interface SnapshotSummary {
  id: number;
  collected_at: string;
  outlet_count: number;
  failed_outlets: string[];
  headline_count: number;
  model: string;
}

export interface HeatmapConfigResponse {
  model: string;
  refresh_hours: number;
  schedule_reference_time: string;
  schedule_timezone: string;
  schedule_slots: string[];
  next_run_at: string | null;
  max_article_age_hours: number;
  history_max_topics: number;
  max_items_per_outlet: number;
  max_headlines_per_run: number;
  regions: string[];
  config_path: string;
}

export interface ArticleMention {
  headline_id: number;
  outlet_id: string;
  outlet_name: string;
  region: string;
  title: string;
  url: string;
  sentiment: number;
  framing_note: string;
  published_at: string;
  published_day: string;
}

export interface HeatmapCell {
  topic_slug: string;
  topic_label: string;
  column_key: string;
  column_label: string;
  mean_sentiment: number;
  min_sentiment: number;
  max_sentiment: number;
  spread: number;
  std_dev: number;
  mention_count: number;
  outlet_count: number;
  has_disagreement: boolean;
  articles: ArticleMention[];
}

export interface HeatmapTopicRow {
  topic_slug: string;
  topic_label: string;
  total_mentions: number;
  overall_sentiment: number;
  overall_spread: number;
  overall_std_dev: number;
  cells: Record<string, HeatmapCell>;
}

export interface HeatmapColumn {
  key: string;
  label: string;
  region: string;
}

export interface HeatmapMatrixResponse {
  timeframe_days: number;
  group_by: "region" | "outlet";
  sort_by: "coverage" | "disagreement" | "sentiment";
  columns: HeatmapColumn[];
  topics: HeatmapTopicRow[];
  latest_snapshot: SnapshotSummary | null;
}

export interface HistorySeriesPoint {
  day: string;
  raw_sentiment: number | null;
  ma_sentiment: number | null;
  raw_volume: number;
  ma_volume: number | null;
  raw_spread: number | null;
  ma_spread: number | null;
}

export interface HistorySeries {
  key: string;
  label: string;
  points: HistorySeriesPoint[];
}

export interface HeatmapHistoryResponse {
  timeframe_days: number;
  window_days: number;
  region: string;
  days: string[];
  topic_series: HistorySeries[];
  region_series: HistorySeries[];
}

// --- Indices ---

export interface IndexQuote {
  symbol: string;
  name: string;
  region: "Americas" | "Europe" | "Asia-Pacific";
  country: string;
  currency: string;
  last_close: number | null;
  prev_close: number | null;
  change_pct: number | null;
  last_date: string | null;
}

export interface RatioQuote {
  id: string;
  name: string;
  numerator: string;
  denominator: string;
  expression: string;
  description: string;
  last_close: number | null;
  prev_close: number | null;
  change_pct: number | null;
  last_date: string | null;
}

export interface CandleBar {
  time: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  close_to_close_pct: number | null;
  open_to_close_pct: number | null;
}

export interface TimeValuePoint {
  time: string;
  value: number;
}

export interface CloudPoint {
  time: string;
  spanA: number;
  spanB: number;
}

export interface IchimokuPayload {
  tenkan: number;
  kijun: number;
  senkou_b: number;
  displacement: number;
  tenkan_sen: TimeValuePoint[];
  kijun_sen: TimeValuePoint[];
  chikou_span: TimeValuePoint[];
  senkou_a: TimeValuePoint[];
  senkou_b_line: TimeValuePoint[];
  cloud: CloudPoint[];
}

export interface KalmanConePoint {
  time: string;
  median: number;
  upper_1s: number;
  lower_1s: number;
  upper_2s: number;
  lower_2s: number;
}

export interface KalmanConePayload {
  model_name: string;
  horizon_bars: number;
  damping_phi: number;
  pred_vol_5bar_ann_pct: number | null;
  pred_vol_21bar_ann_pct: number | null;
  trend_z: number | null;
  turning_point_prob: number | null;
  historical_level: TimeValuePoint[];
  historical_vol_ann_pct?: TimeValuePoint[];
  cone: KalmanConePoint[];
}

export interface FlaggedUpBar {
  time: string;
  return_pct: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface UpBarStats {
  percentile: number;
  return_mode: "close_to_close" | "open_to_close";
  threshold_pct: number | null;
  total_up_bars: number;
  flagged_count: number;
  flagged_bars: FlaggedUpBar[];
}

export interface Pe50RegimePayload {
  pe50_raw: number;
  pe50_pct_2y: number;
  pe50_regime: "ordered" | "neutral" | "random";
  pe50_multiplier: number;
  as_of_date: string;
  lookback_bars: number;
}

export interface IndexHistoryResponse {
  symbol: string;
  name: string;
  region: string;
  currency: string;
  period: string;
  interval: string;
  bars: CandleBar[];
  ichimoku: IchimokuPayload;
  up_bars: UpBarStats;
  kalman_cone?: KalmanConePayload | null;
  pe50?: Pe50RegimePayload | null;
}

// --- Volatility ---

export interface VolatilityDailyPoint {
  time: string;
  spy_close: number;
  spy_return_pct: number | null;
  vix_close: number;
  vix_change: number | null;
  rolling_corr: number | null;
}

export interface TermStructurePoint {
  time: string;
  vix_close: number | null;
  vix3m_close: number | null;
  vx1_settle: number | null;
  vx2_settle: number | null;
  vx1_label: string | null;
  vx2_label: string | null;
  contango_pts: number | null;
  contango_pct: number | null;
  vix3m_spread_pts: number | null;
  vix3m_spread_pct: number | null;
}

export interface FuturesCurvePoint {
  label: string;
  expiry_date: string | null;
  price: number;
  is_spot: boolean;
}

export interface VvixPoint {
  time: string;
  close: number;
  change: number | null;
  change_pct: number | null;
}

export interface VolatilitySummary {
  spy_close: number | null;
  spy_return_pct: number | null;
  vix_close: number | null;
  vix_change: number | null;
  current_correlation: number | null;
  avg_correlation: number | null;
  min_correlation: number | null;
  max_correlation: number | null;
  vx1_settle: number | null;
  vx2_settle: number | null;
  vx1_label: string | null;
  vx2_label: string | null;
  vx1_expiry: string | null;
  vx2_expiry: string | null;
  contango_pts: number | null;
  contango_pct: number | null;
  regime: "contango" | "backwardation" | "flat" | "unknown";
  contango_days_pct: number | null;
  backwardation_days_pct: number | null;
  vix3m_close: number | null;
  vix3m_spread_pts: number | null;
  vix3m_spread_pct: number | null;
  futures_source: "cboe_vx" | "vix3m_fallback";
  vvix_close: number | null;
  vvix_change: number | null;
  vvix_avg: number | null;
}

export interface VolatilityOverviewResponse {
  period: string;
  window: number;
  display_start_date: string | null;
  latest_date: string | null;
  summary: VolatilitySummary;
  daily_series: VolatilityDailyPoint[];
  term_structure_history: TermStructurePoint[];
  current_curve: FuturesCurvePoint[];
  vvix_series: VvixPoint[];
}

// --- S&P 500 Flow ---

export interface Sp500ConfigResponse {
  refresh_hours: number;
  schedule_reference_time: string;
  schedule_timezone: string;
  schedule_slots: string[];
  next_run_at: string | null;
  stream_max_years: number;
  history_max_tickers: number;
  metadata_refresh_hours: number;
  color_saturation_pct: number;
  sector_etfs: Record<string, string>;
  config_path: string;
}

export interface Sp500SyncStatus {
  status: "ready" | "syncing" | "empty";
  constituents_synced_at: string | null;
  bars_synced_at: string | null;
  latest_bar_date: string | null;
  synced_symbol_count: number;
  total_symbol_count: number;
  last_error: string | null;
}

export interface Sp500StockMetric {
  rank: number;
  symbol: string;
  display_symbol: string;
  name: string;
  sector: string;
  sub_industry: string;
  last_close: number;
  market_cap: number;
  period_return_pct: number;
  net_flow_pct: number;
  abs_flow_pct: number;
  gross_turnover_pct: number;
  net_dollar_volume: number;
  gross_dollar_volume: number;
  up_days: number;
  down_days: number;
  flat_days: number;
  trading_days: number;
  has_divergence: boolean;
}

export interface Sp500SectorSummary {
  sector: string;
  etf_symbol?: string | null;
  stock_count: number;
  total_abs_flow_pct: number;
  avg_net_flow_pct: number;
  avg_return_pct: number;
  net_dollar_volume: number;
}

export interface Sp500HeatmapResponse {
  timeframe: string;
  trading_days: number;
  start_date: string | null;
  end_date: string | null;
  color_saturation_pct: number;
  sectors: Sp500SectorSummary[];
  stocks: Sp500StockMetric[];
  sync_status: Sp500SyncStatus;
}

export interface Sp500StreamPoint {
  day: string;
  raw_rel_vol_pct: number;
  ma_rel_vol_pct: number;
  raw_signed_flow_pct: number;
  ma_signed_flow_pct: number;
  raw_return_pct: number;
  ma_return_pct: number;
  dollar_volume: number;
}

export interface Sp500StreamSeries {
  key: string;
  label: string;
  sector: string;
  etf_symbol?: string | null;
  rank: number | null;
  net_flow_pct: number;
  abs_flow_pct: number;
  period_return_pct: number;
  points: Sp500StreamPoint[];
}

export interface Sp500HistoryResponse {
  timeframe: string;
  history_timeframe?: string;
  history_trading_days: number;
  window_days: number;
  sector: string;
  color_saturation_pct: number;
  days: string[];
  ticker_series: Sp500StreamSeries[];
  sector_series: Sp500StreamSeries[];
  sync_status: Sp500SyncStatus;
}

export interface Sp500StockDailyBar {
  day: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  return_pct: number;
  dollar_volume: number;
  rel_vol_pct: number;
  signed_flow_pct: number;
}

export interface Sp500StockDetailResponse {
  stock: Sp500StockMetric;
  timeframe: string;
  bars: Sp500StockDailyBar[];
}

export interface SectorRotationDriver {
  name: string;
  label: string;
  category: "flow" | "price";
  z_score: number;
  contribution: number;
}

export interface SectorRotationItem {
  rank: number;
  sector: string;
  etf_symbol?: string | null;
  stock_count: number;
  signal: "overweight" | "neutral" | "underweight";
  composite_score: number;
  expected_excess_pct: number;
  flow_score: number;
  price_score: number;
  dollar_flow_share_pct: number;
  dollar_flow_share_delta_pct: number;
  net_to_gross_flow_pct: number;
  flow_breadth_pct: number;
  cmf_63: number;
  trailing_return_pct: number;
  trailing_vol_pct: number;
  rank_change_1m?: number | null;
  pred_vol_21d_pct?: number | null;
  implied_beta?: number | null;
  target_weight_pct?: number | null;
  cash_weight_pct?: number | null;
  pe50?: Pe50RegimePayload | null;
  top_drivers: SectorRotationDriver[];
}

export interface SectorRotationDispersionPoint {
  day: string;
  value: number;
}

export interface SectorRotationKalmanRisk {
  model_name: string;
  horizon_days: number;
  as_of_date: string;
  pred_dispersion_ann_pct: number;
  dispersion_percentile_3y: number;
  dispersion_min_3y_pct: number;
  dispersion_max_3y_pct: number;
  dispersion_p33_3y_pct?: number | null;
  dispersion_p67_3y_pct?: number | null;
  dispersion_regime: "compressed" | "normal" | "wide" | "extreme";
  dispersion_history?: SectorRotationDispersionPoint[];
  avg_pairwise_corr: number;
  lo_top3_pred_vol_ann_pct: number;
  ls_top3_pred_vol_ann_pct: number;
  ew_market_pred_vol_ann_pct: number;
  lo_top3_implied_beta: number;
  ls_top3_implied_beta: number;
  disp_scale_multiplier: number;
  disp_cash_multiplier: number;
  scaled_lo_top3_pred_vol_ann_pct: number;
  scaled_ls_top3_pred_vol_ann_pct: number;
  scaled_lo_top3_implied_beta: number;
  scaled_ls_top3_implied_beta: number;
  base_leg_weight_pct: number;
  scaled_leg_weight_pct: number;
  cash_leg_weight_pct: number;
  sector_pred_vol_ann_pct: Record<string, number>;
  sector_implied_beta: Record<string, number>;
  sector_target_weight_pct: Record<string, number>;
  sector_cash_weight_pct: Record<string, number>;
}

export interface SectorRotationBacktestPoint {
  day: string;
  ls_equity: number;
  lo_top3_equity: number;
  ew_bench_equity: number;
  ls_equity_kalman?: number | null;
  lo_top3_equity_kalman?: number | null;
}

export interface SectorRotationValidationStats {
  oos_start_date: string | null;
  oos_end_date: string | null;
  oos_years: number;
  mean_rank_ic: number;
  ic_t_stat: number;
  ls_top3_net_sharpe: number;
  ls_top3_net_sortino?: number | null;
  ls_top3_ann_ret_pct: number;
  ls_top3_max_dd_pct: number;
  ls_sharpe_recent?: number | null;
  ls_sortino_recent?: number | null;
  lo_top3_info_ratio: number;
  lo_top3_sortino?: number | null;
  lo_top3_ann_ret_pct: number;
  ew_bench_ann_ret_pct: number;
  price_only_ls_sharpe: number;
  flow_only_ls_sharpe: number;
  compare_ls_sharpe?: number | null;
  compare_ls_sortino?: number | null;
  compare_lo_sortino?: number | null;
  compare_max_dd_pct?: number | null;
  compare_ls_sharpe_recent?: number | null;
  compare_ls_sortino_recent?: number | null;
}

export interface Sp500SectorRotationResponse {
  horizon: string;
  horizon_days: number;
  model_name: string;
  as_of_date: string | null;
  excluded_partial_date: string | null;
  train_start_date: string | null;
  train_end_date: string | null;
  train_samples: number;
  sectors: SectorRotationItem[];
  validation: SectorRotationValidationStats | null;
  backtest_curve: SectorRotationBacktestPoint[];
  validation_sized?: SectorRotationValidationStats | null;
  backtest_curve_sized?: SectorRotationBacktestPoint[];
  kalman_risk?: SectorRotationKalmanRisk | null;
  sync_status: Sp500SyncStatus;
}

// --- Conspiratorial ---

export type ConspiracyVerdict =
  | "strengthened"
  | "weakened"
  | "unchanged"
  | "emerging";

export interface ConspiracyConfigResponse {
  model: string;
  refresh_hours: number;
  lookback_days: number;
  schedule_day_of_week: string;
  schedule_reference_time: string;
  schedule_timezone: string;
  schedule_slots: string[];
  next_run_at: string | null;
  max_tracked_theories: number;
  web_search_max_results: number;
  web_search_max_total_results: number;
  config_path: string;
}

export interface ConspiracyTheoryScore {
  theory_slug: string;
  title: string;
  likelihood_pct: number;
  prev_likelihood_pct: number | null;
  delta_pct: number;
  verdict: ConspiracyVerdict;
  evidence_note: string;
  endgame_summary: string;
  early_warnings: string[];
  is_primary: boolean;
  rank: number;
}

export interface ConspiracyEditionSummary {
  id: number;
  edition_date: string;
  model: string;
  created_at: string;
  citation_count: number;
  primary_theory_slug: string;
  primary_theory_title: string;
  theory_count: number;
}

export interface ConspiracyEditionResponse {
  id: number | null;
  edition_date: string;
  model: string;
  prompt_rendered: string;
  content_markdown: string;
  citations: Citation[];
  cross_check_summary: string;
  primary_theory_slug: string;
  theories: ConspiracyTheoryScore[];
  created_at: string;
  cached: boolean;
}

export interface ConspiracyTheoryCard {
  theory_slug: string;
  title: string;
  endgame_summary: string;
  early_warnings: string[];
  latest_likelihood_pct: number;
  prev_likelihood_pct: number | null;
  delta_pct: number;
  verdict: ConspiracyVerdict;
  evidence_note: string;
  status: "active" | "superseded";
  first_seen_date: string;
  last_seen_date: string;
  editions_tracked: number;
  is_primary: boolean;
  rank: number | null;
}

export interface ConspiracyStreamPoint {
  edition_id: number;
  day: string;
  likelihood_pct: number;
  delta_pct: number;
  verdict: string;
  evidence_note: string;
  is_primary: boolean;
}

export interface ConspiracyStreamSeries {
  key: string;
  label: string;
  status: "active" | "superseded";
  latest_likelihood_pct: number;
  points: ConspiracyStreamPoint[];
}

export interface ConspiracyHistoryResponse {
  days: string[];
  edition_ids: number[];
  max_tracked_theories: number;
  total_editions: number;
  active_theories: ConspiracyTheoryCard[];
  superseded_theories: ConspiracyTheoryCard[];
  series: ConspiracyStreamSeries[];
}

// --- Tab: Model Portfolio (RSP + PE_50) ---

export type ModelPortfolioEventCategory =
  | "scheduled"
  | "stop_loss"
  | "dd_brake"
  | "risk_adj"
  | "event";

export interface ModelPortfolioAssetDiagnostic {
  symbol: string;
  target_weight_pct: number;
  model_score: number;
  pe50_raw: number;
  pe50_pct_2y: number;
  pe50_regime: "ordered" | "neutral" | "random";
  pe50_multiplier: number;
  pred_downside_vol_pct: number;
}

export interface ModelPortfolioMetrics {
  sortino: number;
  sharpe: number;
  cagr_pct: number;
  ann_vol_pct: number;
  max_dd_pct: number;
  calmar: number;
  upside_capture: number | null;
  downside_capture: number | null;
  top10_up_capture: number | null;
  ann_turnover: number;
  avg_gross: number;
  pct_levered: number;
}

export interface ModelPortfolioStage8Row {
  variant: string;
  SRt_08_26: number;
  Shp: number;
  CAGR: number;
  MaxDD: number;
  SRt_08_16: number;
  SRt_17_26: number;
  SRt_15_26: number;
  SRt_10bps: number;
  Turn: number;
  Reb_yr: number;
  DnCap: number;
}

export interface ModelPortfolioDataSourceStatus {
  source_id: string;
  label: string;
  group: string;
  last_date: string;
  live_db_date: string | null;
  age_days: number;
  max_age_days: number;
  is_stale: boolean;
  source_origin: "feed_sync" | "db_live";
  status: "fresh" | "stale";
}

export interface ModelPortfolioEvent {
  date: string;
  trigger: string;
  category: ModelPortfolioEventCategory;
  prev_asset: string;
  next_asset: string;
  prev_w: Record<string, number>;
  next_w: Record<string, number>;
  turnover_pct: number;
}

export interface ModelPortfolioHistoryPoint {
  day: string;
  equity: number;
  drawdown_pct: number;
  eq_rsp: number;
  eq_spy: number;
  eq_6040: number;
  eq_ew3: number;
  eq_nostop: number;
  w_rsp: number;
  w_gld: number;
  w_tlt: number;
  w_xle: number;
  w_cash: number;
  pe50_rsp: number | null;
  pe50_rsp_pct: number | null;
}

export interface ModelPortfolioStopExit {
  date: string;
  asset: string;
  trigger: string;
  exit_price: number | null;
  prev_weight_pct: number;
  equity_at_exit: number;
  drawdown_pct_at_exit: number;
}

export interface ModelPortfolioStopReferenceLevel {
  symbol: string;
  current_price: number;
  ref_stop_price: number;
  model_score: number;
  pe50_pct_2y: number;
  status_note: string;
}

export interface ModelPortfolioActiveTrailingStops {
  has_active_position: boolean;
  active_asset: string | null;
  active_weight_pct: number;
  entry_date: string | null;
  entry_price: number | null;
  peak_price: number | null;
  current_price: number | null;
  stop_price: number | null;
  drawdown_from_peak_pct: number | null;
  distance_to_stop_pct: number | null;
  stop_loss_pct: number;
  stop_cooldown_days: number;
  stop_cooldown_days_remaining: number;
  dd_budget_pct: number;
  dd_brake_trigger_pct: number;
  dd_brake_release_pct: number | null;
  dd_cooldown_days: number;
  dd_brake_active: boolean;
  current_rolling_dd_pct: number;
  last_stop_exit: ModelPortfolioStopExit | null;
  last_dd_brake_exit: ModelPortfolioEvent | null;
  reference_levels: ModelPortfolioStopReferenceLevel[];
}

export interface ModelPortfolioAllocationGate {
  rule_name: string;
  active_mode: "SINGLE" | "TOP2";
  reason: string;
  pair_symbols: string[];
  pair_corr_126: number;
  pair_corr_threshold: number;
  pair_corr_triggered: boolean;
  cpi_yoy_pct: number;
  cpi_yoy_threshold_pct: number;
  cpi_accel_6m_pct: number;
  cpi_gate_triggered: boolean;
  score_power: number;
  single_mode_pct: number;
  top2_mode_pct: number;
}

export type DriftStatus = "healthy" | "warning" | "critical";

export interface ModelPortfolioDriftSignal {
  key: string;
  label: string;
  value: string;
  detail: string;
  healthy_band: string;
  status: DriftStatus;
}

export interface ModelPortfolioDriftAssetMetric {
  symbol: string;
  ic_126: number | null;
  ic_252: number | null;
  ic_full: number | null;
  dsv_ratio_252: number;
  dsv_status: DriftStatus;
}

export interface ModelPortfolioExtremeFeature {
  feature: string;
  z_score: number;
}

export interface ModelPortfolioDriftShadow {
  stage12_ret_pct: number;
  stage10_ret_pct: number;
  ew3_ret_pct: number;
  stage12_dd_pct: number;
  stage10_dd_pct: number;
  ew3_dd_pct: number;
  stops_1y: number;
}

export interface ModelPortfolioDriftPoint {
  day: string;
  ic_252_mean: number | null;
  dsv_ratio_252: number | null;
  sortino_504: number | null;
  extreme_feat_pct: number | null;
}

export interface ModelPortfolioDriftMonitor {
  overall_status: DriftStatus;
  as_of_date: string;
  refit_cadence_note: string;
  signals: ModelPortfolioDriftSignal[];
  per_asset_metrics: ModelPortfolioDriftAssetMetric[];
  extreme_features: ModelPortfolioExtremeFeature[];
  shadow_252d: ModelPortfolioDriftShadow;
  series: ModelPortfolioDriftPoint[];
}

export interface ModelPortfolioConePoint {
  day: string;
  median: number;
  lower_1s: number;
  upper_1s: number;
  lower_2s: number;
  upper_2s: number;
  unbraked_lower_1s: number | null;
  unbraked_upper_1s: number | null;
}

export interface ModelPortfolioForwardCone {
  horizon_days: number;
  as_of_date: string;
  basis: "active_weights" | "cash_dd_brake" | "cash_cooldown" | "cash_neutral";
  basis_label: string;
  ann_vol_pct: number;
  daily_drift_ann_pct: number;
  unbraked_label: string | null;
  unbraked_ann_vol_pct: number | null;
  unbraked_weights_pct: Record<string, number> | null;
  dd_brake_stop_equity: number;
  dd_brake_release_equity: number;
  points: ModelPortfolioConePoint[];
}

export interface ModelPortfolioResponse {
  model_name: string;
  model_version: string;
  universe: string[];
  as_of_date: string;
  valid_from_date: string;
  as_of_age_days: number;
  last_scheduled_rebalance: string;
  next_scheduled_rebalance: string;
  rebalance_rule: string;
  execution_assumptions: string;
  current_weights_pct: Record<string, number>;
  current_gross_leverage: number;
  current_borrowed_pct: number;
  current_rolling_dd_pct: number;
  current_regime_label: string;
  last_event: ModelPortfolioEvent | null;
  asset_diagnostics: ModelPortfolioAssetDiagnostic[];
  allocation_gate?: ModelPortfolioAllocationGate | null;
  metrics_2008_2026: ModelPortfolioMetrics;
  metrics_2015_2026: ModelPortfolioMetrics;
  metrics_2008_2016: ModelPortfolioMetrics;
  metrics_2017_2026: ModelPortfolioMetrics;
  benchmarks_2008_2026: Record<string, ModelPortfolioMetrics>;
  stage8_event_study: ModelPortfolioStage8Row[];
  total_rebalance_events: number;
  stop_loss_events_count: number;
  dd_brake_events_count: number;
  active_trailing_stops: ModelPortfolioActiveTrailingStops | null;
  stop_exits: ModelPortfolioStopExit[];
  drift_monitor?: ModelPortfolioDriftMonitor | null;
  forward_cone?: ModelPortfolioForwardCone | null;
  has_stale_data: boolean;
  stale_count: number;
  staleness_severity: "fresh" | "warning" | "critical";
  stale_warnings: string[];
  last_sync_status?: "ok" | "partial" | "error" | "unknown";
  last_sync_at?: string | null;
  last_sync_error?: string | null;
  last_failed_feeds?: string[];
  last_missing_features_count?: number;
  checked_at: string;
  data_sources: ModelPortfolioDataSourceStatus[];
  history: ModelPortfolioHistoryPoint[];
  events: ModelPortfolioEvent[];
}
