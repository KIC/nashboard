import { useEffect, useRef, useState } from "react";
import { Clock, History, Newspaper } from "lucide-react";
import { api } from "../api/client";
import type {
  BriefingResponse,
  BriefingSummary,
  NewsConfigResponse,
} from "../types";
import { LoadingOverlay, LoadingSpinner } from "./LoadingState";
import { CitationsList, MarkdownContent } from "./MarkdownArticle";

export default function NewsListTab() {
  const [newsConfig, setNewsConfig] = useState<NewsConfigResponse | null>(null);
  const [loadingConfig, setLoadingConfig] = useState<boolean>(true);
  const [history, setHistory] = useState<BriefingSummary[]>([]);
  const [briefing, setBriefing] = useState<BriefingResponse | null>(null);
  const [selectedBriefingId, setSelectedBriefingId] = useState<number | null>(null);
  const [loadingList, setLoadingList] = useState<boolean>(true);
  const [loadingBriefing, setLoadingBriefing] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const briefingReqIdRef = useRef(0);
  const briefingTopRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoadingConfig(true);
    api
      .getNewsConfig()
      .then((res) => {
        if (!cancelled) setNewsConfig(res);
      })
      .catch(() => {})
      .finally(() => {
        if (!cancelled) setLoadingConfig(false);
      });

    const loadHistory = async () => {
      setLoadingList(true);
      setLoadingBriefing(true);
      try {
        const list = await api.listBriefings();
        if (cancelled) return;
        setHistory(list);
        setLoadingList(false);
        if (list.length > 0) {
          const reqId = ++briefingReqIdRef.current;
          setSelectedBriefingId(list[0].id);
          const latest = await api.getBriefing(
            list[0].briefing_date,
            list[0].model,
            list[0].id
          );
          if (!cancelled && reqId === briefingReqIdRef.current) {
            setBriefing(latest);
          }
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load briefings");
        }
      } finally {
        if (!cancelled) {
          setLoadingList(false);
          setLoadingBriefing(false);
        }
      }
    };

    void loadHistory();
    return () => {
      cancelled = true;
    };
  }, []);

  const handleSelectCached = async (item: BriefingSummary) => {
    const reqId = ++briefingReqIdRef.current;
    setSelectedBriefingId(item.id);
    setError(null);
    setLoadingBriefing(true);
    briefingTopRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    try {
      const data = await api.getBriefing(item.briefing_date, item.model, item.id);
      if (reqId === briefingReqIdRef.current) {
        setBriefing(data);
      }
    } catch (err) {
      if (reqId === briefingReqIdRef.current) {
        setError(err instanceof Error ? err.message : "Failed to load briefing");
      }
    } finally {
      if (reqId === briefingReqIdRef.current) {
        setLoadingBriefing(false);
      }
    }
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Sidebar: Schedule Status */}
        <aside className="lg:col-span-4 xl:col-span-3 lg:sticky lg:top-6 space-y-5">
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-4 space-y-3">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-slate-100">
              <Clock className="h-4 w-4 text-sky-600 dark:text-sky-400" />
              <span>Scheduled Briefing</span>
            </div>

            {newsConfig ? (
              <div className="space-y-2 text-xs text-slate-600 dark:text-slate-400">
                <div className="flex items-center justify-between">
                  <span>Cadence</span>
                  <span className="font-medium text-emerald-700 dark:text-emerald-300">
                    Every {newsConfig.refresh_hours}h
                  </span>
                </div>
                {newsConfig.schedule_slots.length > 0 && (
                  <div className="flex items-center justify-between gap-2">
                    <span>Schedule</span>
                    <span className="text-right font-mono text-[11px] text-slate-800 dark:text-slate-200">
                      {newsConfig.schedule_slots.join(", ")} {newsConfig.schedule_timezone}
                    </span>
                  </div>
                )}
                <div className="flex items-center justify-between">
                  <span>News window</span>
                  <span className="text-slate-800 dark:text-slate-200 font-mono">
                    {newsConfig.lookback_days > 0
                      ? `t-${newsConfig.lookback_days} → t`
                      : "Today only"}
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span>Pinned model</span>
                  <code className="truncate text-[11px] text-sky-700 dark:text-sky-300 font-mono">
                    {newsConfig.model}
                  </code>
                </div>
                <div className="flex items-center justify-between">
                  <span>Search budget</span>
                  <span className="text-slate-800 dark:text-slate-200 font-mono">
                    {newsConfig.web_search_max_total_results} results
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
              Briefings are generated automatically on the server schedule configured in{" "}
              <code className="text-slate-700 dark:text-slate-300">config/news.yaml</code> and{" "}
              <code className="text-slate-700 dark:text-slate-300">prompts/news.prompt</code>.
            </p>
          </div>
        </aside>

        {/* Main Briefing Content */}
        <main ref={briefingTopRef} className="lg:col-span-8 xl:col-span-9 space-y-4 scroll-mt-6">
        {error && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-700 dark:text-rose-200">
            {error}
          </div>
        )}

        {(loadingList || loadingBriefing) && !briefing ? (
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-12">
            <LoadingSpinner size="md" label="Loading briefing..." className="py-16" />
          </div>
        ) : !briefing ? (
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-12 text-center space-y-3">
            <Newspaper className="h-10 w-10 text-slate-400 dark:text-slate-600 mx-auto" />
            <h2 className="text-lg font-semibold text-slate-800 dark:text-slate-200">
              Daily International Briefing
            </h2>
            <p className="text-sm text-slate-600 dark:text-slate-400 max-w-md mx-auto">
              Briefings are collected automatically every{" "}
              {newsConfig?.refresh_hours ?? 6} hours. Check back shortly for the latest
              edition.
            </p>
          </div>
        ) : (
          <LoadingOverlay
            loading={loadingBriefing}
            label="Loading briefing..."
            align="top"
            className="rounded-xl"
          >
            <article className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-6 sm:p-8 space-y-7">
            <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 dark:border-slate-800 pb-4">
              <div>
                <h2 className="text-2xl font-bold text-slate-900 dark:text-slate-100">
                  Daily Briefing — {briefing.briefing_date}
                </h2>
                <p className="text-sm text-slate-600 dark:text-slate-400 mt-1.5">
                  Model: <span className="text-slate-800 dark:text-slate-200">{briefing.model}</span> ·
                  Updated {new Date(briefing.created_at).toLocaleString()}
                </p>
              </div>
            </header>

            <MarkdownContent content={briefing.content_markdown} accent="sky" />

            <CitationsList citations={briefing.citations} />
          </article>
          </LoadingOverlay>
        )}
      </main>
      </div>

      {/* Saved Briefings Archive (below current briefing) */}
      <section className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] p-4 sm:p-5 space-y-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-slate-100">
            <History className="h-4 w-4 text-slate-500 dark:text-slate-400" />
            <span>Briefings Archive</span>
          </div>
          <span className="text-xs text-slate-500">{history.length}</span>
        </div>

        {loadingList ? (
          <LoadingSpinner size="sm" label="Loading archive..." className="py-6" />
        ) : history.length === 0 ? (
          <div className="text-xs text-slate-500 py-4 text-center">
            No scheduled briefings saved yet. The next scheduled run will populate this
            archive automatically.
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-2 max-h-96 overflow-y-auto pr-1">
            {history.map((item) => {
              const isActive = (selectedBriefingId ?? briefing?.id) === item.id;
              const timeLabel = new Date(item.created_at).toLocaleTimeString([], {
                hour: "2-digit",
                minute: "2-digit",
              });
              return (
                <button
                  key={item.id}
                  onClick={() => handleSelectCached(item)}
                  className={`w-full text-left rounded-lg border px-3 py-2.5 transition ${
                    isActive
                      ? "border-sky-500/60 bg-sky-500/10"
                      : "border-slate-200 dark:border-slate-800/80 bg-slate-50 dark:bg-[#0b0f19]/60 hover:border-slate-300 dark:hover:border-slate-700"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-xs font-medium text-slate-800 dark:text-slate-200">
                    <span className="whitespace-nowrap">
                      {item.briefing_date}{" "}
                      <span className="font-mono text-[10.5px] font-normal text-slate-500 dark:text-slate-400">
                        {timeLabel}
                      </span>
                    </span>
                    <span className="text-[11px] text-slate-500 dark:text-slate-400 whitespace-nowrap">
                      {item.citation_count} sources
                    </span>
                  </div>
                  <div className="truncate text-[11px] text-slate-500 mt-0.5">
                    {item.model}
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
