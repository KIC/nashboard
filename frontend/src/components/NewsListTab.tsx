import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Clock, ExternalLink, History, Newspaper } from "lucide-react";
import { api } from "../api/client";
import type {
  BriefingResponse,
  BriefingSummary,
  NewsConfigResponse,
} from "../types";
import { LoadingOverlay, LoadingSpinner } from "./LoadingState";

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
                    <h2 className="text-xl font-semibold text-sky-700 dark:text-sky-300 mt-9 mb-4 pb-2 border-b border-slate-200 dark:border-slate-800/80 first:mt-0">
                      {children}
                    </h2>
                  ),
                  h3: ({ children }) => (
                    <h3 className="text-lg font-semibold text-sky-700 dark:text-sky-300 mt-8 mb-4 pb-2 border-b border-slate-200/80 dark:border-slate-800/60 first:mt-0">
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
                  hr: () => <hr className="my-6 border-slate-200 dark:border-slate-800" />,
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
                      className="my-4 space-y-3.5 list-decimal pl-6 marker:text-sky-600 dark:marker:text-sky-400 marker:font-semibold [&_ul]:mt-3 [&_ul]:mb-1 [&_ul]:pl-5 [&_ul]:list-disc [&_ul]:space-y-2 [&_ol]:mt-3 [&_ol]:mb-1 [&_ol]:pl-6 [&_ol]:list-decimal [&_ol]:space-y-2"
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
                    <blockquote className="my-4 border-l-2 border-sky-500/60 pl-4 py-1 text-slate-600 dark:text-slate-300 italic">
                      {children}
                    </blockquote>
                  ),
                  code: ({ children }) => (
                    <code className="rounded bg-slate-100 dark:bg-slate-800/80 px-1.5 py-0.5 text-sm font-mono text-sky-700 dark:text-sky-200">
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
                {briefing.content_markdown}
              </ReactMarkdown>
            </div>

            {briefing.citations.length > 0 && (
              <section className="border-t border-slate-200 dark:border-slate-800 pt-5 space-y-3">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Verified Web Search Citations ({briefing.citations.length})
                </h3>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {briefing.citations.map((c, idx) => (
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
