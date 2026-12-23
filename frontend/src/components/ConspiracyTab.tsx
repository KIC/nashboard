import { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  ChevronDown,
  ChevronRight,
  Clock,
  ExternalLink,
  Eye,
  History,
  Minus,
  Sparkles,
  TrendingDown,
  TrendingUp,
} from "lucide-react";
import { api } from "../api/client";
import { usePrefersDark } from "../hooks/useTheme";
import type {
  ConspiracyConfigResponse,
  ConspiracyEditionResponse,
  ConspiracyEditionSummary,
  ConspiracyHistoryResponse,
  ConspiracyVerdict,
} from "../types";
import { STREAM_PALETTE_DARK, STREAM_PALETTE_LIGHT } from "../utils/sentiment";
import ChartGuideCard from "./ChartGuideCard";
import ConspiracyStreamgraph from "./ConspiracyStreamgraph";
import { LoadingOverlay, LoadingSpinner } from "./LoadingState";
import SegmentedControl from "./SegmentedControl";

function VerdictBadge({ verdict, delta }: { verdict: ConspiracyVerdict; delta: number }) {
  if (verdict === "strengthened") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-700 dark:text-emerald-300">
        <TrendingUp className="h-3 w-3" />
        Strengthened ({delta >= 0 ? "+" : ""}
        {delta.toFixed(1)}pp)
      </span>
    );
  }
  if (verdict === "weakened") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-rose-500/30 bg-rose-500/10 px-2 py-0.5 text-[11px] font-medium text-rose-700 dark:text-rose-300">
        <TrendingDown className="h-3 w-3" />
        Weakened ({delta.toFixed(1)}pp)
      </span>
    );
  }
  if (verdict === "emerging") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 text-[11px] font-medium text-sky-700 dark:text-sky-300">
        <Sparkles className="h-3 w-3" />
        Emerging
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full border border-slate-300 dark:border-slate-700 bg-slate-100 dark:bg-slate-800/70 px-2 py-0.5 text-[11px] font-medium text-slate-600 dark:text-slate-300">
      <Minus className="h-3 w-3" />
      Unchanged ({delta >= 0 ? "+" : ""}
      {delta.toFixed(1)}pp)
    </span>
  );
}

const COLOR_MODE_OPTIONS = [
  { id: "theory", label: "Theory" },
  { id: "momentum", label: "Momentum" },
] as const;

export default function ConspiracyTab() {
  const isDark = usePrefersDark();
  const palette = isDark ? STREAM_PALETTE_DARK : STREAM_PALETTE_LIGHT;

  const [config, setConfig] = useState<ConspiracyConfigResponse | null>(null);
  const [loadingConfig, setLoadingConfig] = useState(true);
  const [historyData, setHistoryData] = useState<ConspiracyHistoryResponse | null>(null);
  const [loadingHistory, setLoadingHistory] = useState(true);
  const [editions, setEditions] = useState<ConspiracyEditionSummary[]>([]);
  const [loadingList, setLoadingList] = useState(true);
  const [selectedEdition, setSelectedEdition] =
    useState<ConspiracyEditionResponse | null>(null);
  const [selectedEditionId, setSelectedEditionId] = useState<number | null>(null);
  const [loadingEdition, setLoadingEdition] = useState(true);
  const [colorMode, setColorMode] = useState<"theory" | "momentum">("theory");
  const [focusedKey, setFocusedKey] = useState<string | null>(null);
  const [showSuperseded, setShowSuperseded] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const reqIdRef = useRef(0);

  useEffect(() => {
    let cancelled = false;
    setLoadingConfig(true);
    api
      .getConspiracyConfig()
      .then((res) => {
        if (!cancelled) setConfig(res);
      })
      .catch(() => {})
      .finally(() => {
        if (!cancelled) setLoadingConfig(false);
      });

    setLoadingHistory(true);
    api
      .getConspiracyHistory()
      .then((res) => {
        if (!cancelled) setHistoryData(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load theory history");
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingHistory(false);
      });

    const loadEditions = async () => {
      setLoadingList(true);
      setLoadingEdition(true);
      try {
        const list = await api.listConspiracyEditions();
        if (cancelled) return;
        setEditions(list);
        setLoadingList(false);
        if (list.length > 0) {
          const reqId = ++reqIdRef.current;
          setSelectedEditionId(list[0].id);
          const latest = await api.getConspiracyEdition(
            list[0].edition_date,
            list[0].model,
            list[0].id
          );
          if (!cancelled && reqId === reqIdRef.current) {
            setSelectedEdition(latest);
          }
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load dossiers");
        }
      } finally {
        if (!cancelled) {
          setLoadingList(false);
          setLoadingEdition(false);
        }
      }
    };

    void loadEditions();
    return () => {
      cancelled = true;
    };
  }, []);

  const colorMap = useMemo<Record<string, string>>(() => {
    const map: Record<string, string> = {};
    (historyData?.series ?? []).forEach((s, idx) => {
      map[s.key] = palette[idx % palette.length];
    });
    return map;
  }, [historyData?.series, palette]);

  const handleSelectEdition = async (item: ConspiracyEditionSummary) => {
    const reqId = ++reqIdRef.current;
    setSelectedEditionId(item.id);
    setError(null);
    setLoadingEdition(true);
    try {
      const data = await api.getConspiracyEdition(
        item.edition_date,
        item.model,
        item.id
      );
      if (reqId === reqIdRef.current) {
        setSelectedEdition(data);
      }
    } catch (err) {
      if (reqId === reqIdRef.current) {
        setError(err instanceof Error ? err.message : "Failed to load dossier");
      }
    } finally {
      if (reqId === reqIdRef.current) {
        setLoadingEdition(false);
      }
    }
  };

  const toggleFocus = (slug: string) => {
    setFocusedKey((prev) => (prev === slug ? null : slug));
  };

  const activeTheories = historyData?.active_theories ?? [];
  const supersededTheories = historyData?.superseded_theories ?? [];
  const visibleSeries = useMemo(() => {
    const all = historyData?.series ?? [];
    if (!focusedKey) return all;
    return all.filter((s) => s.key === focusedKey);
  }, [historyData?.series, focusedKey]);

  const primaryTitleForSelected = useMemo(() => {
    if (!selectedEdition) return "";
    const match = selectedEdition.theories.find(
      (t) => t.theory_slug === selectedEdition.primary_theory_slug
    );
    return match?.title ?? "";
  }, [selectedEdition]);

  const cadenceLabel = config
    ? config.refresh_hours === 168
      ? "Weekly (168h)"
      : config.refresh_hours === 0
        ? "Disabled"
        : `Every ${config.refresh_hours}h`
    : "Weekly (168h)";

  return (
    <div className="space-y-6">
      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-700 dark:text-rose-200">
          {error}
        </div>
      )}

      {/* Top Section: Competing Theories Streamgraph + Active Top-5 Scoreboard */}
      <section className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-5 sm:p-6 space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2.5">
              <Eye className="h-5 w-5 text-violet-600 dark:text-violet-400" />
              <h2 className="text-lg font-bold text-slate-900 dark:text-slate-100">
                Competing Macro-Theories
              </h2>
              <span className="inline-flex items-center rounded-full border border-violet-500/30 bg-violet-500/10 px-2.5 py-0.5 text-[11px] font-medium text-violet-700 dark:text-violet-300">
                Speculative Sci-Fi Worldbuilding · Weekly OSINT
              </span>
            </div>
            <p className="text-xs text-slate-600 dark:text-slate-400">
              Relative likelihood share of the top{" "}
              {historyData?.max_tracked_theories ?? config?.max_tracked_theories ?? 5}{" "}
              competing endgame hypotheses cross-checked against real weekly headlines.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {focusedKey && (
              <button
                type="button"
                onClick={() => setFocusedKey(null)}
                className="rounded-lg border border-sky-500/40 bg-sky-500/10 px-2.5 py-1 text-xs font-medium text-sky-700 dark:text-sky-300 hover:bg-sky-500/20 transition"
              >
                Clear focus
              </button>
            )}
            <span className="text-xs text-slate-500 dark:text-slate-400">Color:</span>
            <SegmentedControl
              options={COLOR_MODE_OPTIONS}
              value={colorMode}
              onChange={setColorMode}
              variant="subtle"
            />
          </div>
        </div>

        {loadingHistory ? (
          <div className="py-16">
            <LoadingSpinner size="md" label="Loading competing theories..." />
          </div>
        ) : (
          <ConspiracyStreamgraph
            days={historyData?.days ?? []}
            series={visibleSeries}
            colorMode={colorMode}
            focusedKeys={focusedKey ? [focusedKey] : []}
            onToggleKey={toggleFocus}
            palette={palette}
            colorMap={colorMap}
          />
        )}

        {/* Active Top-N Competing Theories Scoreboard */}
        {activeTheories.length > 0 && (
          <div className="space-y-3 pt-2 border-t border-slate-200 dark:border-slate-800">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Active Top {historyData?.max_tracked_theories ?? 5} Theories (Sum = 100%)
              </h3>
              <span className="text-[11px] text-slate-500 dark:text-slate-400">
                Click any card or ribbon to isolate
              </span>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
              {activeTheories.map((theory) => {
                const isFocused = focusedKey === theory.theory_slug;
                const dotColor = colorMap[theory.theory_slug] ?? palette[0];
                return (
                  <button
                    key={theory.theory_slug}
                    type="button"
                    onClick={() => toggleFocus(theory.theory_slug)}
                    className={`text-left rounded-xl border p-4 space-y-2.5 transition ${
                      isFocused
                        ? "border-sky-500/70 bg-sky-500/5 ring-1 ring-sky-500/30"
                        : "border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19]/60 hover:border-slate-300 dark:hover:border-slate-700"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="flex items-center gap-2 min-w-0">
                        <span className="font-mono text-xs font-semibold text-slate-500 dark:text-slate-400 shrink-0">
                          #{theory.rank ?? "-"}
                        </span>
                        <span
                          className="h-2.5 w-2.5 rounded-full shrink-0"
                          style={{ backgroundColor: dotColor }}
                        />
                        <span className="font-semibold text-sm text-slate-900 dark:text-slate-100 leading-tight">
                          {theory.title}
                        </span>
                      </div>
                      <span className="font-mono text-base font-bold text-slate-900 dark:text-slate-100 shrink-0">
                        {theory.latest_likelihood_pct.toFixed(1)}%
                      </span>
                    </div>

                    <div className="h-1.5 w-full rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                      <div
                        className="h-full rounded-full transition-all"
                        style={{
                          width: `${Math.max(2, Math.min(100, theory.latest_likelihood_pct))}%`,
                          backgroundColor: dotColor,
                        }}
                      />
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      <VerdictBadge verdict={theory.verdict} delta={theory.delta_pct} />
                      {theory.is_primary && (
                        <span className="inline-flex items-center rounded-full border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 text-[11px] font-medium text-amber-700 dark:text-amber-300">
                          Primary Dossier Thesis
                        </span>
                      )}
                      <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400 ml-auto">
                        {theory.editions_tracked} ed.
                      </span>
                    </div>

                    {theory.endgame_summary && (
                      <p className="text-xs text-slate-700 dark:text-slate-300 leading-relaxed">
                        {theory.endgame_summary}
                      </p>
                    )}

                    {theory.evidence_note && (
                      <p className="text-[11px] text-slate-500 dark:text-slate-400 leading-relaxed border-t border-slate-200/80 dark:border-slate-800/80 pt-2">
                        <span className="font-semibold text-slate-700 dark:text-slate-300">
                          Latest cross-check:
                        </span>{" "}
                        {theory.evidence_note}
                      </p>
                    )}

                    {theory.early_warnings.length > 0 && (
                      <div className="pt-1 space-y-1">
                        <div className="text-[10.5px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                          Watch Indicators
                        </div>
                        <ul className="space-y-1 list-disc pl-4 text-[11px] text-slate-600 dark:text-slate-400">
                          {theory.early_warnings.slice(0, 3).map((w, idx) => (
                            <li key={idx}>{w}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Superseded Theories Collapsible */}
        {supersededTheories.length > 0 && (
          <div className="pt-2 border-t border-slate-200 dark:border-slate-800">
            <button
              type="button"
              onClick={() => setShowSuperseded((open) => !open)}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200 transition"
            >
              {showSuperseded ? (
                <ChevronDown className="h-3.5 w-3.5" />
              ) : (
                <ChevronRight className="h-3.5 w-3.5" />
              )}
              <span>Superseded Theories ({supersededTheories.length})</span>
            </button>
            {showSuperseded && (
              <div className="mt-3 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
                {supersededTheories.map((t) => (
                  <div
                    key={t.theory_slug}
                    className="rounded-lg border border-slate-200 dark:border-slate-800/80 bg-slate-50/70 dark:bg-[#0b0f19]/40 p-3 space-y-1.5 opacity-80"
                  >
                    <div className="flex items-center justify-between gap-2 text-xs font-semibold text-slate-700 dark:text-slate-300">
                      <span>{t.title}</span>
                      <span className="font-mono text-[10.5px] text-slate-500">
                        {t.first_seen_date} → {t.last_seen_date}
                      </span>
                    </div>
                    {t.endgame_summary && (
                      <p className="text-[11px] text-slate-500 dark:text-slate-400 leading-relaxed">
                        {t.endgame_summary}
                      </p>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </section>

      {/* Bottom 12-Column Grid: Schedule/Archive Sidebar + Dossier Reader */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <aside className="lg:col-span-4 xl:col-span-3 space-y-5">
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-4 space-y-3">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-slate-100">
              <Clock className="h-4 w-4 text-violet-600 dark:text-violet-400" />
              <span>Weekly Schedule</span>
            </div>

            {config ? (
              <div className="space-y-2 text-xs text-slate-600 dark:text-slate-400">
                <div className="flex items-center justify-between">
                  <span>Cadence</span>
                  <span className="font-medium text-emerald-700 dark:text-emerald-300">
                    {cadenceLabel}
                  </span>
                </div>
                {config.schedule_slots.length > 0 && (
                  <div className="flex items-center justify-between gap-2">
                    <span>Schedule</span>
                    <span className="text-right font-mono text-[11px] text-slate-800 dark:text-slate-200">
                      {config.schedule_slots.join(", ")} {config.schedule_timezone}
                    </span>
                  </div>
                )}
                <div className="flex items-center justify-between">
                  <span>Signal window</span>
                  <span className="text-slate-800 dark:text-slate-200 font-mono">
                    {config.lookback_days > 0
                      ? `t-${config.lookback_days} → t`
                      : "Today only"}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span>Tracked cap</span>
                  <span className="text-slate-800 dark:text-slate-200 font-mono">
                    Top {config.max_tracked_theories}
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span>Pinned model</span>
                  <code className="truncate text-[11px] text-sky-700 dark:text-sky-300 font-mono">
                    {config.model}
                  </code>
                </div>
                <div className="flex items-center justify-between">
                  <span>Search budget</span>
                  <span className="text-slate-800 dark:text-slate-200 font-mono">
                    {config.web_search_max_total_results} results
                  </span>
                </div>
              </div>
            ) : loadingConfig ? (
              <div className="py-1">
                <LoadingSpinner inline size="xs" label="Loading schedule config..." />
              </div>
            ) : (
              <div className="text-xs text-slate-500">Schedule config unavailable.</div>
            )}

            <p className="text-[11px] text-slate-500 leading-relaxed pt-1 border-t border-slate-200 dark:border-slate-800/80">
              Dossiers are generated automatically on the server schedule configured in{" "}
              <code className="text-slate-700 dark:text-slate-300">
                config/conspiracy.yaml
              </code>{" "}
              and{" "}
              <code className="text-slate-700 dark:text-slate-300">
                prompts/conspiracy.prompt
              </code>
              .
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-slate-100">
                <History className="h-4 w-4 text-slate-500 dark:text-slate-400" />
                <span>Dossier Archive</span>
              </div>
              <span className="text-xs text-slate-500">{editions.length}</span>
            </div>

            {loadingList ? (
              <LoadingSpinner size="sm" label="Loading archive..." className="py-6" />
            ) : editions.length === 0 ? (
              <div className="text-xs text-slate-500 py-4 text-center">
                No weekly dossiers saved yet. The next scheduled run will populate this
                archive automatically.
              </div>
            ) : (
              <div className="space-y-1.5 max-h-96 overflow-y-auto pr-1">
                {editions.map((item) => {
                  const isActive = (selectedEditionId ?? selectedEdition?.id) === item.id;
                  const timeLabel = new Date(item.created_at).toLocaleTimeString([], {
                    hour: "2-digit",
                    minute: "2-digit",
                  });
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => handleSelectEdition(item)}
                      className={`w-full text-left rounded-lg border px-3 py-2 transition ${
                        isActive
                          ? "border-violet-500/60 bg-violet-500/10"
                          : "border-slate-200 dark:border-slate-800/80 bg-slate-50 dark:bg-[#0b0f19]/60 hover:border-slate-300 dark:hover:border-slate-700"
                      }`}
                    >
                      <div className="flex items-center justify-between text-xs font-medium text-slate-800 dark:text-slate-200">
                        <span>
                          {item.edition_date}{" "}
                          <span className="font-mono text-[10.5px] font-normal text-slate-500 dark:text-slate-400">
                            {timeLabel}
                          </span>
                        </span>
                        <span className="text-[11px] text-slate-500 dark:text-slate-400">
                          {item.citation_count} sources
                        </span>
                      </div>
                      {item.primary_theory_title && (
                        <div className="truncate text-[11px] text-violet-700 dark:text-violet-300 mt-0.5">
                          {item.primary_theory_title}
                        </div>
                      )}
                      <div className="truncate text-[10.5px] text-slate-500 mt-0.5">
                        {item.model}
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </aside>

        <main className="lg:col-span-8 xl:col-span-9 space-y-4">
          {(loadingList || loadingEdition) && !selectedEdition ? (
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-12">
              <LoadingSpinner size="md" label="Loading dossier..." className="py-16" />
            </div>
          ) : !selectedEdition ? (
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-12 text-center space-y-3">
              <Eye className="h-10 w-10 text-slate-400 dark:text-slate-600 mx-auto" />
              <h2 className="text-lg font-semibold text-slate-800 dark:text-slate-200">
                Weekly Macro-Synthesis Dossier
              </h2>
              <p className="text-sm text-slate-600 dark:text-slate-400 max-w-md mx-auto">
                Dossiers are compiled automatically each week by cross-sector OSINT web
                search and cross-checked against prior competing theories.
              </p>
            </div>
          ) : (
            <LoadingOverlay
              loading={loadingEdition}
              label="Loading dossier..."
              align="top"
              className="rounded-xl"
            >
              <article className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-6 sm:p-8 space-y-7">
                <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 dark:border-slate-800 pb-4">
                  <div>
                    <h2 className="text-2xl font-bold text-slate-900 dark:text-slate-100">
                      Macro-Synthesis Dossier — {selectedEdition.edition_date}
                    </h2>
                    <p className="text-sm text-slate-600 dark:text-slate-400 mt-1.5">
                      Model:{" "}
                      <span className="text-slate-800 dark:text-slate-200">
                        {selectedEdition.model}
                      </span>{" "}
                      · Updated {new Date(selectedEdition.created_at).toLocaleString()}
                    </p>
                  </div>
                  {primaryTitleForSelected && (
                    <span className="inline-flex items-center rounded-full border border-violet-500/30 bg-violet-500/10 px-3 py-1 text-xs font-medium text-violet-700 dark:text-violet-300">
                      Lead: {primaryTitleForSelected}
                    </span>
                  )}
                </header>

                {/* Weekly Cross-Check Summary & Score Table */}
                {(selectedEdition.cross_check_summary ||
                  selectedEdition.theories.length > 0) && (
                  <section className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19]/60 p-4 sm:p-5 space-y-3">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-violet-700 dark:text-violet-300">
                      Cross-Check Assessment (Edition Scores)
                    </h3>
                    {selectedEdition.cross_check_summary && (
                      <p className="text-sm leading-relaxed text-slate-700 dark:text-slate-300">
                        {selectedEdition.cross_check_summary}
                      </p>
                    )}
                    {selectedEdition.theories.length > 0 && (
                      <div className="overflow-x-auto">
                        <table className="w-full text-left text-xs border-collapse">
                          <thead>
                            <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                              <th className="py-2 pr-3 font-semibold">#</th>
                              <th className="py-2 pr-3 font-semibold">Theory</th>
                              <th className="py-2 pr-3 font-semibold text-right">
                                Share
                              </th>
                              <th className="py-2 pr-3 font-semibold">Status</th>
                              <th className="py-2 font-semibold">Evidence Note</th>
                            </tr>
                          </thead>
                          <tbody>
                            {selectedEdition.theories.map((t) => (
                              <tr
                                key={t.theory_slug}
                                className="border-b border-slate-200/70 dark:border-slate-800/60 last:border-b-0"
                              >
                                <td className="py-2.5 pr-3 font-mono text-slate-500">
                                  {t.rank}
                                </td>
                                <td className="py-2.5 pr-3 font-medium text-slate-900 dark:text-slate-100 whitespace-nowrap">
                                  {t.title}
                                </td>
                                <td className="py-2.5 pr-3 font-mono font-semibold text-right text-slate-900 dark:text-slate-100">
                                  {t.likelihood_pct.toFixed(1)}%
                                </td>
                                <td className="py-2.5 pr-3 whitespace-nowrap">
                                  <VerdictBadge verdict={t.verdict} delta={t.delta_pct} />
                                </td>
                                <td className="py-2.5 text-slate-600 dark:text-slate-400">
                                  {t.evidence_note || "—"}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </section>
                )}

                <div className="max-w-4xl text-base leading-7 text-slate-800 dark:text-slate-200">
                  <ReactMarkdown
                    remarkPlugins={[remarkGfm]}
                    components={{
                      h1: ({ children }) => (
                        <h1 className="text-2xl font-bold text-slate-900 dark:text-slate-100 mt-8 mb-4 pb-2 border-b border-slate-200 dark:border-slate-800 first:mt-0">
                          {children}
                        </h1>
                      ),
                      h2: ({ children }) => (
                        <h2 className="text-xl font-semibold text-violet-700 dark:text-violet-300 mt-9 mb-4 pb-2 border-b border-slate-200 dark:border-slate-800/80 first:mt-0">
                          {children}
                        </h2>
                      ),
                      h3: ({ children }) => (
                        <h3 className="text-lg font-semibold text-violet-700 dark:text-violet-300 mt-8 mb-4 pb-2 border-b border-slate-200/80 dark:border-slate-800/60 first:mt-0">
                          {children}
                        </h3>
                      ),
                      h4: ({ children }) => (
                        <h4 className="text-base font-semibold text-slate-900 dark:text-slate-100 mt-6 mb-3">
                          {children}
                        </h4>
                      ),
                      p: ({ children }) => (
                        <p className="text-base leading-7 text-slate-800 dark:text-slate-200 my-3.5 first:mt-0 last:mb-0">
                          {children}
                        </p>
                      ),
                      strong: ({ children }) => (
                        <strong className="font-semibold text-slate-900 dark:text-slate-100">
                          {children}
                        </strong>
                      ),
                      hr: () => (
                        <hr className="my-6 border-slate-200 dark:border-slate-800" />
                      ),
                      ul: ({ children }) => (
                        <ul className="my-4 space-y-3.5 list-none pl-0 [&_ul]:mt-3 [&_ul]:mb-1 [&_ul]:pl-5 [&_ul]:list-disc [&_ul]:space-y-2 [&_ol]:mt-3 [&_ol]:mb-1 [&_ol]:pl-5 [&_ol]:list-decimal [&_ol]:space-y-2">
                          {children}
                        </ul>
                      ),
                      ol: ({ children, start, reversed, type }) => (
                        <ol
                          start={start}
                          reversed={reversed}
                          type={type}
                          className="my-4 space-y-3.5 list-decimal pl-6 marker:text-violet-600 dark:marker:text-violet-400 marker:font-semibold [&_ul]:mt-3 [&_ul]:mb-1 [&_ul]:pl-5 [&_ul]:list-disc [&_ul]:space-y-2 [&_ol]:mt-3 [&_ol]:mb-1 [&_ol]:pl-6 [&_ol]:list-decimal [&_ol]:space-y-2"
                        >
                          {children}
                        </ol>
                      ),
                      li: ({ children, value }) => (
                        <li
                          value={value}
                          className="rounded-lg border border-slate-200 dark:border-slate-800/80 bg-slate-50 dark:bg-[#0b0f19]/60 px-5 py-4 text-base leading-7 text-slate-800 dark:text-slate-200 [&_li]:border-0 [&_li]:bg-transparent [&_li]:p-0 [&_li]:rounded-none"
                        >
                          {children}
                        </li>
                      ),
                      blockquote: ({ children }) => (
                        <blockquote className="my-4 border-l-2 border-violet-500/60 pl-4 py-1 text-slate-600 dark:text-slate-300 italic">
                          {children}
                        </blockquote>
                      ),
                      code: ({ children }) => (
                        <code className="rounded bg-slate-100 dark:bg-slate-800/80 px-1.5 py-0.5 text-sm font-mono text-violet-700 dark:text-violet-200">
                          {children}
                        </code>
                      ),
                      table: ({ children }) => (
                        <div className="my-5 overflow-x-auto">
                          <table className="w-full text-left text-sm border-collapse">
                            {children}
                          </table>
                        </div>
                      ),
                      th: ({ children }) => (
                        <th className="border-b border-slate-300 dark:border-slate-700 px-3 py-2 font-semibold text-slate-800 dark:text-slate-200">
                          {children}
                        </th>
                      ),
                      td: ({ children }) => (
                        <td className="border-b border-slate-200 dark:border-slate-800/80 px-3 py-2 text-slate-700 dark:text-slate-300">
                          {children}
                        </td>
                      ),
                      a: ({ href, children }) => (
                        <a
                          href={href}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="text-sky-600 dark:text-sky-400 hover:text-sky-700 dark:hover:text-sky-300 underline decoration-sky-600/40 dark:decoration-sky-400/40 underline-offset-2 hover:decoration-sky-700 dark:hover:decoration-sky-300 break-words"
                        >
                          {children}
                        </a>
                      ),
                    }}
                  >
                    {selectedEdition.content_markdown}
                  </ReactMarkdown>
                </div>

                {selectedEdition.citations.length > 0 && (
                  <section className="border-t border-slate-200 dark:border-slate-800 pt-5 space-y-3">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                      Verified Web Search Citations ({selectedEdition.citations.length})
                    </h3>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                      {selectedEdition.citations.map((c, idx) => (
                        <a
                          key={`${c.url}-${idx}`}
                          href={c.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="group rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19]/70 p-3.5 hover:border-sky-500/50 transition"
                        >
                          <div className="flex items-start justify-between gap-2">
                            <span className="text-sm font-medium text-slate-800 dark:text-slate-200 group-hover:text-sky-700 dark:group-hover:text-sky-300 line-clamp-1">
                              {c.title || c.url}
                            </span>
                            <ExternalLink className="h-3.5 w-3.5 shrink-0 text-slate-400 dark:text-slate-500 group-hover:text-sky-600 dark:group-hover:text-sky-400" />
                          </div>
                          {c.snippet && (
                            <p className="text-xs text-slate-600 dark:text-slate-400 mt-1.5 leading-relaxed line-clamp-2">
                              {c.snippet}
                            </p>
                          )}
                          <div className="text-[11px] text-slate-500 mt-1.5 truncate">
                            {c.url}
                          </div>
                        </a>
                      ))}
                    </div>
                  </section>
                )}
              </article>
            </LoadingOverlay>
          )}
        </main>
      </div>

      <ChartGuideCard
        sections={[
          {
            title: "Ribbon Thickness (Likelihood Share)",
            body: "Each ribbon tracks one competing macro-endgame hypothesis across weekly editions. The wider a ribbon, the higher its assigned relative likelihood share (the active top theories are normalized to sum to 100%).",
          },
          {
            title: "Color Modes (Theory vs. Momentum)",
            body: "Theory mode keeps a stable color per hypothesis matching its scoreboard card. Momentum mode diverges red → slate → green based on the week-over-week likelihood change (pp) from cross-checking new headlines.",
          },
          {
            title: "Weekly Top-5 Cross-Check Methodology",
            body: "Each week, Stage 1 collects real signals across monetary policy, commodities/energy, tech/AI, and geopolitics/regulation. Stage 2 evaluates the previous top theories and their watch indicators against the new dossier, capping active theories at 5 and archiving displaced ones as superseded.",
          },
          {
            title: "Speculative Worldbuilding Notice",
            body: "This tab is an analytical entertainment & sci-fi worldbuilding exercise linking verifiable current headlines under a hypothetical strategic framework. Probabilities represent narrative plausibility inside the simulation, not factual claims.",
          },
        ]}
      />
    </div>
  );
}
