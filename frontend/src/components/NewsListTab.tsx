import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Calendar,
  ExternalLink,
  History,
  Loader2,
  Newspaper,
  RefreshCw,
  Sparkles,
} from "lucide-react";
import { api } from "../api/client";
import {
  ALL_PRESET_MODEL_IDS,
  DEFAULT_MODEL,
  FREE_MODELS,
  PAID_MODELS,
} from "../constants/models";
import type { BriefingResponse, BriefingSummary } from "../types";

interface NewsListTabProps {
  defaultModel: string;
  openrouterConfigured: boolean;
}

export default function NewsListTab({
  defaultModel,
  openrouterConfigured,
}: NewsListTabProps) {
  const todayIso = new Date().toISOString().slice(0, 10);

  const [selectedDate, setSelectedDate] = useState<string>(todayIso);
  const [model, setModel] = useState<string>(defaultModel || DEFAULT_MODEL);
  const [customModel, setCustomModel] = useState<string>("");
  const [history, setHistory] = useState<BriefingSummary[]>([]);
  const [briefing, setBriefing] = useState<BriefingResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [loadingList, setLoadingList] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [showPrompt, setShowPrompt] = useState<boolean>(false);

  const activeModel = customModel.trim() || model;

  useEffect(() => {
    if (defaultModel) setModel(defaultModel);
  }, [defaultModel]);

  const loadHistory = async () => {
    setLoadingList(true);
    try {
      const list = await api.listBriefings();
      setHistory(list);
      if (list.length > 0 && !briefing) {
        const latest = await api.getBriefing(list[0].briefing_date, list[0].model);
        setBriefing(latest);
        setSelectedDate(latest.briefing_date);
      }
    } catch {
      // No saved briefings yet is fine
    } finally {
      setLoadingList(false);
    }
  };

  useEffect(() => {
    void loadHistory();
  }, []);

  const handleSelectCached = async (item: BriefingSummary) => {
    setError(null);
    setSelectedDate(item.briefing_date);
    try {
      const data = await api.getBriefing(item.briefing_date, item.model);
      setBriefing(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load briefing");
    }
  };

  const handleGenerate = async (force: boolean) => {
    setError(null);
    setLoading(true);
    try {
      const res = await api.generateBriefing({
        date: selectedDate,
        model: activeModel,
        force,
      });
      setBriefing(res);
      const list = await api.listBriefings();
      setHistory(list);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to generate briefing");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
      {/* Left Sidebar: Controls + Past Briefings */}
      <aside className="lg:col-span-4 xl:col-span-3 space-y-5">
        <div className="rounded-xl border border-slate-800 bg-[#131722] p-4 space-y-4">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Newspaper className="h-4 w-4 text-sky-400" />
            <span>Daily Briefing Controls</span>
          </div>

          <div className="space-y-1.5">
            <label className="flex items-center gap-1.5 text-xs font-medium text-slate-400">
              <Calendar className="h-3.5 w-3.5" />
              News Since ([DATE] → Today)
            </label>
            <input
              type="date"
              value={selectedDate}
              onChange={(e) => setSelectedDate(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-[#0b0f19] px-3 py-2 text-sm text-slate-100 focus:border-sky-500 focus:outline-none"
            />
          </div>

          <div className="space-y-1.5">
            <label className="text-xs font-medium text-slate-400">
              OpenRouter Model
            </label>
            <select
              value={model}
              onChange={(e) => setModel(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-[#0b0f19] px-3 py-2 text-sm text-slate-100 focus:border-sky-500 focus:outline-none"
            >
              {!ALL_PRESET_MODEL_IDS.has(model) && (
                <option value={model}>{model}</option>
              )}
              <optgroup label="Free Models (Web Search &amp; Tools)">
                {FREE_MODELS.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </optgroup>
              <optgroup label="Paid Models">
                {PAID_MODELS.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </optgroup>
            </select>
            <input
              type="text"
              placeholder="Or custom model slug..."
              value={customModel}
              onChange={(e) => setCustomModel(e.target.value)}
              className="w-full rounded-lg border border-slate-800 bg-[#0b0f19] px-3 py-1.5 text-xs text-slate-200 placeholder:text-slate-600 focus:border-sky-500 focus:outline-none"
            />
          </div>

          <div className="flex gap-2 pt-1">
            <button
              onClick={() => handleGenerate(false)}
              disabled={loading || !openrouterConfigured}
              className="flex-1 inline-flex items-center justify-center gap-2 rounded-lg bg-sky-600 hover:bg-sky-500 disabled:opacity-50 disabled:cursor-not-allowed px-3 py-2.5 text-sm font-medium text-white transition"
            >
              {loading ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Sparkles className="h-4 w-4" />
              )}
              <span>{loading ? "Searching Web..." : "Get Briefing"}</span>
            </button>
            <button
              onClick={() => handleGenerate(true)}
              disabled={loading || !openrouterConfigured}
              title="Force fresh OpenRouter web search"
              className="inline-flex items-center justify-center rounded-lg border border-slate-700 bg-slate-800/70 hover:bg-slate-700 disabled:opacity-50 px-3 py-2.5 text-slate-200 transition"
            >
              <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} />
            </button>
          </div>

          <p className="text-[11px] text-slate-500 leading-relaxed">
            Uses <code className="text-slate-300">prompts/news.prompt</code> with{" "}
            <code className="text-slate-300">[DATE]</code> substituted and
            OpenRouter&apos;s{" "}
            <code className="text-sky-400">openrouter:web_search</code> server
            tool. Free models have $0 token cost; web search queries may still
            use minimal search credits.
          </p>
        </div>

        {/* Saved Briefings History */}
        <div className="rounded-xl border border-slate-800 bg-[#131722] p-4 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <History className="h-4 w-4 text-slate-400" />
              <span>Saved Briefings</span>
            </div>
            <span className="text-xs text-slate-500">{history.length}</span>
          </div>

          {loadingList ? (
            <div className="text-xs text-slate-500 py-4 text-center">
              Loading archive...
            </div>
          ) : history.length === 0 ? (
            <div className="text-xs text-slate-500 py-4 text-center">
              No saved briefings yet. Click &ldquo;Get Briefing&rdquo; to run your first
              web-grounded briefing.
            </div>
          ) : (
            <div className="space-y-1.5 max-h-80 overflow-y-auto pr-1">
              {history.map((item) => {
                const isActive =
                  briefing?.briefing_date === item.briefing_date &&
                  briefing?.model === item.model;
                return (
                  <button
                    key={item.id}
                    onClick={() => handleSelectCached(item)}
                    className={`w-full text-left rounded-lg border px-3 py-2 transition ${
                      isActive
                        ? "border-sky-500/60 bg-sky-500/10"
                        : "border-slate-800/80 bg-[#0b0f19]/60 hover:border-slate-700"
                    }`}
                  >
                    <div className="flex items-center justify-between text-xs font-medium text-slate-200">
                      <span>{item.briefing_date}</span>
                      <span className="text-[11px] text-slate-400">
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
        </div>
      </aside>

      {/* Main Briefing Content */}
      <main className="lg:col-span-8 xl:col-span-9 space-y-4">
        {error && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            {error}
          </div>
        )}

        {!briefing ? (
          <div className="rounded-xl border border-slate-800 bg-[#131722] p-12 text-center space-y-3">
            <Newspaper className="h-10 w-10 text-slate-600 mx-auto" />
            <h2 className="text-lg font-semibold text-slate-200">
              Your Daily Briefing
            </h2>
            <p className="text-sm text-slate-400 max-w-md mx-auto">
              Select a date and click <strong>Get Briefing</strong> to collect today&apos;s
              calm, web-verified briefing using <code className="text-slate-300">prompts/news.prompt</code>.
            </p>
          </div>
        ) : (
          <article className="rounded-xl border border-slate-800 bg-[#131722] p-6 space-y-6">
            <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
              <div>
                <div className="flex items-center gap-2">
                  <h2 className="text-xl font-bold text-slate-100">
                    Daily Briefing — {briefing.briefing_date}
                  </h2>
                  {briefing.cached && (
                    <span className="rounded-full bg-slate-800 px-2.5 py-0.5 text-[11px] text-slate-300">
                      Cached
                    </span>
                  )}
                </div>
                <p className="text-xs text-slate-400 mt-1">
                  Model: <span className="text-slate-200">{briefing.model}</span> ·
                  Generated {new Date(briefing.created_at).toLocaleString()}
                </p>
              </div>

              <button
                onClick={() => setShowPrompt((v) => !v)}
                className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-800 transition"
              >
                {showPrompt ? "Hide Rendered Prompt" : "View Rendered Prompt"}
              </button>
            </header>

            {showPrompt && (
              <pre className="whitespace-pre-wrap rounded-lg border border-slate-800 bg-[#0b0f19] p-4 text-xs text-slate-300 font-mono max-h-64 overflow-y-auto">
                {briefing.prompt_rendered}
              </pre>
            )}

            <div className="prose prose-invert prose-slate max-w-none prose-headings:text-sky-300 prose-h2:text-lg prose-h3:text-base prose-a:text-sky-400 prose-a:no-underline hover:prose-a:underline prose-li:my-1 text-sm leading-relaxed">
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                components={{
                  a: ({ href, children }) => (
                    <a
                      href={href}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-sky-400 hover:underline inline-flex items-center gap-0.5"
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
              <section className="border-t border-slate-800 pt-5 space-y-3">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Verified Web Search Citations ({briefing.citations.length})
                </h3>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                  {briefing.citations.map((c, idx) => (
                    <a
                      key={`${c.url}-${idx}`}
                      href={c.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="group rounded-lg border border-slate-800 bg-[#0b0f19]/70 p-3 hover:border-sky-500/50 transition"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <span className="text-xs font-medium text-slate-200 group-hover:text-sky-300 line-clamp-1">
                          {c.title || c.url}
                        </span>
                        <ExternalLink className="h-3.5 w-3.5 shrink-0 text-slate-500 group-hover:text-sky-400" />
                      </div>
                      {c.snippet && (
                        <p className="text-[11px] text-slate-400 mt-1 line-clamp-2">
                          {c.snippet}
                        </p>
                      )}
                      <div className="text-[10px] text-slate-500 mt-1 truncate">
                        {c.url}
                      </div>
                    </a>
                  ))}
                </div>
              </section>
            )}
          </article>
        )}
      </main>
    </div>
  );
}
