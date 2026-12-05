export interface HealthResponse {
  status: string;
  openrouter_configured: boolean;
  default_model: string;
}

// --- News as List ---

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
  web_search_max_results: number;
  web_search_max_total_results: number;
  config_path: string;
}

// --- Heatmap ---

export interface OutletInfo {
  id: string;
  name: string;
  region: "USA" | "Europe" | "Asia" | "Rest";
  country: string;
  rss_url: string;
  homepage_url: string;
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
  max_article_age_hours: number;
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
}
