import { useEffect, useState } from "react";
import { CandlestickChart, Flame, Newspaper } from "lucide-react";
import { api } from "./api/client";
import HeatmapTab from "./components/HeatmapTab";
import IndicesTab from "./components/IndicesTab";
import NewsListTab from "./components/NewsListTab";
import { DEFAULT_MODEL } from "./constants/models";
import type { HealthResponse } from "./types";

type TabId = "news" | "heatmap" | "indices";

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>("news");
  const [health, setHealth] = useState<HealthResponse | null>(null);

  useEffect(() => {
    api
      .health()
      .then(setHealth)
      .catch(() => {
        setHealth({
          status: "offline",
          openrouter_configured: false,
          default_model: DEFAULT_MODEL,
        });
      });
  }, []);

  const tabs: Array<{ id: TabId; label: string; icon: typeof Newspaper }> = [
    { id: "news", label: "News as List", icon: Newspaper },
    { id: "heatmap", label: "Heatmap", icon: Flame },
    { id: "indices", label: "Indices", icon: CandlestickChart },
  ];

  return (
    <div className="min-h-screen bg-[#0b0f19] text-slate-100 flex flex-col">
      {/* Top Bar */}
      <header className="sticky top-0 z-30 border-b border-slate-800 bg-[#0b0f19]/90 backdrop-blur">
        <div className="max-w-[1600px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-6">
            <div className="flex items-center gap-2.5">
              <div className="h-8 w-8 rounded-lg bg-gradient-to-br from-sky-500 to-emerald-500 flex items-center justify-center font-bold text-slate-950 text-sm">
                N
              </div>
              <div>
                <h1 className="text-base font-bold tracking-tight text-slate-100 leading-none">
                  The Nashboard
                </h1>
                <p className="text-[11px] text-slate-500 mt-0.5">
                  Personal News &amp; Market Aggregator
                </p>
              </div>
            </div>

            <nav className="flex items-center gap-1 rounded-xl border border-slate-800 bg-[#131722] p-1">
              {tabs.map((tab) => {
                const Icon = tab.icon;
                const active = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    onClick={() => setActiveTab(tab.id)}
                    className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-1.5 text-xs sm:text-sm font-medium transition ${
                      active
                        ? "bg-sky-600 text-white shadow-sm"
                        : "text-slate-400 hover:text-slate-100 hover:bg-slate-800/60"
                    }`}
                  >
                    <Icon className="h-4 w-4" />
                    <span>{tab.label}</span>
                  </button>
                );
              })}
            </nav>
          </div>

          <div className="hidden md:flex items-center gap-2 text-xs">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 ${
                health?.openrouter_configured
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                  : "border-amber-500/30 bg-amber-500/10 text-amber-300"
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  health?.openrouter_configured ? "bg-emerald-400" : "bg-amber-400"
                }`}
              />
              {health?.openrouter_configured
                ? "OpenRouter Ready"
                : "OR_API_KEY Missing"}
            </span>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <div className="flex-1 max-w-[1600px] w-full mx-auto px-4 sm:px-6 py-6">
        {activeTab === "news" && (
          <NewsListTab
            defaultModel={health?.default_model ?? DEFAULT_MODEL}
            openrouterConfigured={health?.openrouter_configured ?? false}
          />
        )}
        {activeTab === "heatmap" && (
          <HeatmapTab
            defaultModel={health?.default_model ?? DEFAULT_MODEL}
            openrouterConfigured={health?.openrouter_configured ?? false}
          />
        )}
        {activeTab === "indices" && <IndicesTab />}
      </div>
    </div>
  );
}
