import type {
  AnalyticsConfigResponse,
  BriefingResponse,
  BriefingSummary,
  ConspiracyConfigResponse,
  ConspiracyEditionResponse,
  ConspiracyEditionSummary,
  ConspiracyHistoryResponse,
  HealthResponse,
  HeatmapConfigResponse,
  HeatmapHistoryResponse,
  HeatmapMatrixResponse,
  IndexHistoryResponse,
  IndexQuote,
  LegalConfigResponse,
  ModelPortfolioResponse,
  NewsConfigResponse,
  OutletInfo,
  RatioQuote,
  SnapshotSummary,
  Sp500ConfigResponse,
  Sp500HeatmapResponse,
  Sp500HistoryResponse,
  Sp500SectorRotationResponse,
  Sp500StockDetailResponse,
  VolatilityOverviewResponse,
} from "../types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!resp.ok) {
    let message = `HTTP ${resp.status}${resp.statusText ? ` ${resp.statusText}` : ""}`;
    try {
      const rawText = await resp.text();
      if (rawText) {
        try {
          const errBody = JSON.parse(rawText);
          if (errBody?.detail) {
            message = String(errBody.detail);
          } else if (!rawText.trimStart().startsWith("<")) {
            message = rawText.slice(0, 300);
          }
        } catch {
          if (!rawText.trimStart().startsWith("<")) {
            message = rawText.slice(0, 300);
          }
        }
      }
    } catch {
      // Preserve HTTP status fallback if response stream cannot be read
    }
    throw new Error(message);
  }
  return resp.json() as Promise<T>;
}

export interface HistoryQueryParams {
  period: string;
  interval: string;
  percentile: number;
  return_mode: "close_to_close" | "open_to_close";
  tenkan: number;
  kijun: number;
  senkou_b: number;
  displacement: number;
}

function buildHistoryQuery(params: HistoryQueryParams): string {
  return new URLSearchParams({
    period: params.period,
    interval: params.interval,
    percentile: String(params.percentile),
    return_mode: params.return_mode,
    tenkan: String(params.tenkan),
    kijun: String(params.kijun),
    senkou_b: String(params.senkou_b),
    displacement: String(params.displacement),
  }).toString();
}

export const api = {
  health: () => requestJson<HealthResponse>("/api/health"),
  getAnalyticsConfig: () =>
    requestJson<AnalyticsConfigResponse>("/api/analytics/config"),
  getLegalConfig: () => requestJson<LegalConfigResponse>("/api/legal/config"),

  // Tab 1: Daily Briefing (read-only scheduled archive)
  getNewsConfig: () => requestJson<NewsConfigResponse>("/api/news/config"),
  listBriefings: () => requestJson<BriefingSummary[]>("/api/news/briefings"),
  getBriefing: (date: string, model?: string, id?: number) => {
    const qs = new URLSearchParams();
    if (model) qs.set("model", model);
    if (id !== undefined) qs.set("id", String(id));
    const query = qs.toString();
    return requestJson<BriefingResponse>(
      `/api/news/briefings/${encodeURIComponent(date)}${query ? `?${query}` : ""}`
    );
  },

  // Tab 2: Heatmap (read-only scheduled archive)
  getHeatmapConfig: () => requestJson<HeatmapConfigResponse>("/api/heatmap/config"),
  listOutlets: () => requestJson<OutletInfo[]>("/api/heatmap/outlets"),
  listSnapshots: () => requestJson<SnapshotSummary[]>("/api/heatmap/snapshots"),
  getHeatmapMatrix: (params: {
    timeframe_days: number;
    group_by: "region" | "outlet";
    sort_by: "coverage" | "disagreement" | "sentiment";
    min_outlets?: number;
    include_other?: boolean;
  }) => {
    const qs = new URLSearchParams({
      timeframe_days: String(params.timeframe_days),
      group_by: params.group_by,
      sort_by: params.sort_by,
    });
    if (params.min_outlets !== undefined) {
      qs.set("min_outlets", String(params.min_outlets));
    }
    if (params.include_other !== undefined) {
      qs.set("include_other", String(params.include_other));
    }
    return requestJson<HeatmapMatrixResponse>(`/api/heatmap/matrix?${qs.toString()}`);
  },
  getHeatmapHistory: (params: {
    timeframe_days: number;
    window_days: number;
    region: string;
    topics?: string[];
    include_other?: boolean;
  }) => {
    const qs = new URLSearchParams({
      timeframe_days: String(params.timeframe_days),
      window_days: String(params.window_days),
      region: params.region,
    });
    if (params.topics && params.topics.length > 0) {
      qs.set("topics", params.topics.join(","));
    }
    if (params.include_other !== undefined) {
      qs.set("include_other", String(params.include_other));
    }
    return requestJson<HeatmapHistoryResponse>(`/api/heatmap/history?${qs.toString()}`);
  },

  // Tab 3: Indices
  listIndices: () => requestJson<IndexQuote[]>("/api/indices/list"),
  getIndexHistory: (params: HistoryQueryParams & { symbol: string }) =>
    requestJson<IndexHistoryResponse>(
      `/api/indices/${encodeURIComponent(params.symbol)}/history?${buildHistoryQuery(params)}`
    ),
  listRatios: () => requestJson<RatioQuote[]>("/api/indices/ratios"),
  getRatioHistory: (params: HistoryQueryParams & { ratioId: string }) =>
    requestJson<IndexHistoryResponse>(
      `/api/indices/ratios/${encodeURIComponent(params.ratioId)}/history?${buildHistoryQuery(params)}`
    ),

  // Tab 4: Volatility
  getVolatilityOverview: (params: { period: string; window: number }) => {
    const qs = new URLSearchParams({
      period: params.period,
      window: String(params.window),
    });
    return requestJson<VolatilityOverviewResponse>(
      `/api/volatility/overview?${qs.toString()}`
    );
  },

  // Tab: S&P 500 Flow
  getSp500Config: () => requestJson<Sp500ConfigResponse>("/api/sp500/config"),
  getSp500Heatmap: (params: {
    timeframe: string;
    sector?: string;
    limit?: number;
  }) => {
    const qs = new URLSearchParams({ timeframe: params.timeframe });
    if (params.sector && params.sector !== "ALL") {
      qs.set("sector", params.sector);
    }
    if (params.limit && params.limit > 0) {
      qs.set("limit", String(params.limit));
    }
    return requestJson<Sp500HeatmapResponse>(`/api/sp500/heatmap?${qs.toString()}`);
  },
  getSp500History: (params: {
    timeframe: string;
    history_timeframe?: string;
    window_days: number;
    sector?: string;
    tickers?: string[];
    include_sectors?: boolean;
    include_tickers?: boolean;
  }) => {
    const qs = new URLSearchParams({
      timeframe: params.timeframe,
      window_days: String(params.window_days),
    });
    if (params.history_timeframe) {
      qs.set("history_timeframe", params.history_timeframe);
    }
    if (params.sector && params.sector !== "ALL") {
      qs.set("sector", params.sector);
    }
    if (params.tickers && params.tickers.length > 0) {
      qs.set("tickers", params.tickers.join(","));
    }
    if (params.include_sectors !== undefined) {
      qs.set("include_sectors", String(params.include_sectors));
    }
    if (params.include_tickers !== undefined) {
      qs.set("include_tickers", String(params.include_tickers));
    }
    return requestJson<Sp500HistoryResponse>(`/api/sp500/history?${qs.toString()}`);
  },
  getSp500StockDetail: (symbol: string, timeframe: string) =>
    requestJson<Sp500StockDetailResponse>(
      `/api/sp500/stock/${encodeURIComponent(symbol)}?timeframe=${encodeURIComponent(timeframe)}`
    ),
  getSp500StockHistory: (params: HistoryQueryParams & { symbol: string }) =>
    requestJson<IndexHistoryResponse>(
      `/api/sp500/stock/${encodeURIComponent(params.symbol)}/history?${buildHistoryQuery(params)}`
    ),
  getSp500SectorHistory: (params: HistoryQueryParams & { sector: string }) =>
    requestJson<IndexHistoryResponse>(
      `/api/sp500/sector/${encodeURIComponent(params.sector)}/history?${buildHistoryQuery(params)}`
    ),
  getSp500SectorRotation: (horizon: string) =>
    requestJson<Sp500SectorRotationResponse>(
      `/api/sp500/sector-rotation?horizon=${encodeURIComponent(horizon)}`
    ),

  // Tab 6: Conspiratorial (read-only weekly scheduled archive)
  getConspiracyConfig: () =>
    requestJson<ConspiracyConfigResponse>("/api/conspiracy/config"),
  listConspiracyEditions: () =>
    requestJson<ConspiracyEditionSummary[]>("/api/conspiracy/editions"),
  getConspiracyEdition: (date: string, model?: string, id?: number) => {
    const qs = new URLSearchParams();
    if (model) qs.set("model", model);
    if (id !== undefined) qs.set("id", String(id));
    const query = qs.toString();
    return requestJson<ConspiracyEditionResponse>(
      `/api/conspiracy/editions/${encodeURIComponent(date)}${query ? `?${query}` : ""}`
    );
  },
  getConspiracyHistory: () =>
    requestJson<ConspiracyHistoryResponse>("/api/conspiracy/history"),

  // Tab: Model Portfolio (read-only exported RSP + PE_50 model + live DB staleness checks)
  getModelPortfolioOverview: () =>
    requestJson<ModelPortfolioResponse>("/api/model-portfolio/overview"),
};
