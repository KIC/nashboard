import { useEffect, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  Briefcase,
  CandlestickChart,
  Cookie,
  Eye,
  Flame,
  Menu,
  Newspaper,
  X,
} from "lucide-react";
import { api } from "./api/client";
import ConspiracyTab from "./components/ConspiracyTab";
import CookieConsentBanner from "./components/CookieConsentBanner";
import HeatmapTab from "./components/HeatmapTab";
import IndicesTab from "./components/IndicesTab";
import LegalModal, { type LegalSection } from "./components/LegalModal";
import { LoadingSpinner } from "./components/LoadingState";
import ModelPortfolioTab from "./components/ModelPortfolioTab";
import NewsListTab from "./components/NewsListTab";
import Sp500Tab from "./components/Sp500Tab";
import VolatilityTab from "./components/VolatilityTab";
import type {
  AnalyticsConfigResponse,
  HealthResponse,
  LegalConfigResponse,
} from "./types";
import {
  type ConsentStatus,
  disableGoogleAnalytics,
  enableGoogleAnalytics,
  isGtmContainerId,
  isValidGaMeasurementId,
  readCookieConsent,
  trackPageView,
  writeCookieConsent,
} from "./utils/analytics";

type TabId =
  | "news"
  | "heatmap"
  | "sp500"
  | "indices"
  | "volatility"
  | "model-portfolio"
  | "conspiracy";

const TABS: Array<{ id: TabId; label: string; icon: typeof Newspaper }> = [
  { id: "news", label: "Daily Briefing", icon: Newspaper },
  { id: "heatmap", label: "News Heatmap", icon: Flame },
  { id: "sp500", label: "S&P 500 Flow", icon: BarChart3 },
  { id: "indices", label: "Indices", icon: CandlestickChart },
  { id: "volatility", label: "Volatility", icon: Activity },
  { id: "model-portfolio", label: "Model Portfolio", icon: Briefcase },
  { id: "conspiracy", label: "Conspiratorial", icon: Eye },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>("news");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [analyticsConfig, setAnalyticsConfig] =
    useState<AnalyticsConfigResponse | null>(null);
  const [legalConfig, setLegalConfig] = useState<LegalConfigResponse>({
    enabled: true,
    operator_name: "",
    location: "Switzerland",
    contact_email: "",
  });
  const [cookieConsent, setCookieConsent] = useState<ConsentStatus>(() =>
    readCookieConsent()
  );
  const [cookieBannerOpen, setCookieBannerOpen] = useState(false);
  const [legalModalOpen, setLegalModalOpen] = useState(false);
  const [legalModalSection, setLegalModalSection] =
    useState<LegalSection>("impressum");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const lastTrackedTabRef = useRef<string | null>(null);

  useEffect(() => {
    api
      .health()
      .then(setHealth)
      .catch(() => {
        setHealth({
          status: "offline",
          openrouter_configured: false,
          default_model: "nvidia/nemotron-3.5-super-vl:free",
        });
      });

    api
      .getAnalyticsConfig()
      .then(setAnalyticsConfig)
      .catch(() => {
        setAnalyticsConfig({
          enabled: false,
          ga_measurement_id: null,
        });
      });

    api
      .getLegalConfig()
      .then(setLegalConfig)
      .catch(() => {
        // Keep default brief Swiss hobby-project legal notice if endpoint fails
      });
  }, []);

  const analyticsEnabled = analyticsConfig?.enabled ?? false;
  const gaMeasurementId =
    analyticsEnabled && isValidGaMeasurementId(analyticsConfig?.ga_measurement_id)
      ? analyticsConfig.ga_measurement_id.trim()
      : null;
  const showCookieBanner =
    analyticsEnabled && (cookieConsent === "unset" || cookieBannerOpen);

  useEffect(() => {
    if (cookieConsent !== "accepted" || !gaMeasurementId) {
      return;
    }
    if (!enableGoogleAnalytics(gaMeasurementId)) {
      return;
    }
    if (lastTrackedTabRef.current === activeTab) {
      return;
    }
    if (isGtmContainerId(gaMeasurementId) && lastTrackedTabRef.current === null) {
      lastTrackedTabRef.current = activeTab;
      return;
    }
    const currentTab = TABS.find((tab) => tab.id === activeTab);
    const tabLabel = currentTab ? currentTab.label : activeTab;
    trackPageView(gaMeasurementId, `/${activeTab}`, `The Nashboard — ${tabLabel}`);
    lastTrackedTabRef.current = activeTab;
  }, [activeTab, cookieConsent, gaMeasurementId]);

  const handleAcceptCookies = () => {
    writeCookieConsent("accepted");
    setCookieConsent("accepted");
    setCookieBannerOpen(false);
  };

  const handleDeclineCookies = () => {
    writeCookieConsent("declined");
    setCookieConsent("declined");
    setCookieBannerOpen(false);
    lastTrackedTabRef.current = null;
    disableGoogleAnalytics(gaMeasurementId);
  };

  const openLegalModal = (section: LegalSection) => {
    setLegalModalSection(section);
    setLegalModalOpen(true);
  };

  const handleOpenCookieSettingsFromLegal = () => {
    setLegalModalOpen(false);
    setCookieBannerOpen(true);
  };

  useEffect(() => {
    if (!mobileMenuOpen) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setMobileMenuOpen(false);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [mobileMenuOpen]);

  useEffect(() => {
    const mediaQuery = window.matchMedia("(min-width: 1024px)");
    const handleChange = (event: MediaQueryListEvent) => {
      if (event.matches) {
        setMobileMenuOpen(false);
      }
    };
    mediaQuery.addEventListener("change", handleChange);
    return () => mediaQuery.removeEventListener("change", handleChange);
  }, []);

  const handleSelectTab = (tabId: TabId) => {
    setActiveTab(tabId);
    setMobileMenuOpen(false);
  };

  const statusBadge =
    health === null ? (
      <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-800/70 px-2.5 py-1 text-slate-600 dark:text-slate-300">
        <LoadingSpinner inline size="xs" label="Checking status..." />
      </span>
    ) : (
      <span
        className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 ${
          health.openrouter_configured
            ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
            : "border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300"
        }`}
      >
        <span
          className={`h-1.5 w-1.5 rounded-full ${
            health.openrouter_configured
              ? "bg-emerald-500 dark:bg-emerald-400"
              : "bg-amber-500 dark:bg-amber-400"
          }`}
        />
        {health.openrouter_configured
          ? "OpenRouter Ready"
          : "OR_API_KEY Missing"}
      </span>
    );

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-[#0b0f19] text-slate-900 dark:text-slate-100 flex flex-col">
      {/* Top Bar */}
      <header className="sticky top-0 z-40 border-b border-slate-200 dark:border-slate-800 bg-white/90 dark:bg-[#0b0f19]/90 backdrop-blur">
        <div className="max-w-[1600px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-3 sm:gap-4">
          <div className="flex items-center gap-4 lg:gap-6 min-w-0">
            <div className="flex items-center gap-2.5 min-w-0">
              <div className="shrink-0 h-8 w-8 rounded-lg bg-gradient-to-br from-sky-500 to-emerald-500 flex items-center justify-center font-bold text-white dark:text-slate-950 text-sm">
                N
              </div>
              <div className="min-w-0">
                <h1 className="truncate text-base font-bold tracking-tight text-slate-900 dark:text-slate-100 leading-none">
                  The Nashboard
                </h1>
                <p className="truncate text-[11px] text-slate-500 mt-0.5">
                  Personal News &amp; Market Aggregator
                </p>
              </div>
            </div>

            <nav
              aria-label="Primary"
              className="hidden lg:flex shrink-0 items-center gap-1 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#131722] p-1"
            >
              {TABS.map((tab) => {
                const Icon = tab.icon;
                const active = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    aria-current={active ? "page" : undefined}
                    onClick={() => handleSelectTab(tab.id)}
                    className={`inline-flex items-center gap-2 whitespace-nowrap rounded-lg px-3 py-1.5 text-xs xl:text-sm font-medium transition ${
                      active
                        ? "bg-sky-600 text-white shadow-sm"
                        : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100 hover:bg-white/70 dark:hover:bg-slate-800/60"
                    }`}
                  >
                    <Icon className="h-4 w-4" />
                    <span>{tab.label}</span>
                  </button>
                );
              })}
            </nav>
          </div>

          <div className="hidden xl:flex items-center gap-2 text-xs shrink-0">
            {statusBadge}
          </div>

          <button
            type="button"
            onClick={() => setMobileMenuOpen((open) => !open)}
            aria-expanded={mobileMenuOpen}
            aria-controls="mobile-nav-menu"
            aria-label={
              mobileMenuOpen ? "Close navigation menu" : "Open navigation menu"
            }
            className="lg:hidden inline-flex items-center justify-center h-10 w-10 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#131722] text-slate-700 dark:text-slate-200 hover:bg-slate-200/70 dark:hover:bg-slate-800 transition shrink-0"
          >
            {mobileMenuOpen ? (
              <X className="h-5 w-5" />
            ) : (
              <Menu className="h-5 w-5" />
            )}
          </button>
        </div>

        {mobileMenuOpen && (
          <div
            id="mobile-nav-menu"
            className="lg:hidden absolute inset-x-0 top-full border-b border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0b0f19] shadow-lg"
          >
            <nav aria-label="Mobile navigation" className="px-4 py-3 space-y-1">
              {TABS.map((tab) => {
                const Icon = tab.icon;
                const active = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    aria-current={active ? "page" : undefined}
                    onClick={() => handleSelectTab(tab.id)}
                    className={`w-full flex items-center gap-3 rounded-lg px-3.5 py-2.5 text-sm font-medium transition ${
                      active
                        ? "bg-sky-600 text-white shadow-sm"
                        : "text-slate-700 dark:text-slate-300 hover:text-slate-900 dark:hover:text-slate-100 hover:bg-slate-100 dark:hover:bg-slate-800/70"
                    }`}
                  >
                    <Icon className="h-4 w-4 shrink-0" />
                    <span>{tab.label}</span>
                  </button>
                );
              })}
            </nav>
            <div className="border-t border-slate-200 dark:border-slate-800 px-4 py-2.5 flex items-center justify-between text-xs">
              <span className="text-slate-500 dark:text-slate-400">Status</span>
              {statusBadge}
            </div>
          </div>
        )}
      </header>

      {mobileMenuOpen && (
        <div
          aria-hidden="true"
          onClick={() => setMobileMenuOpen(false)}
          className="fixed inset-0 z-30 bg-slate-950/30 lg:hidden"
        />
      )}

      {/* Main Content */}
      <div
        className={`flex-1 max-w-[1600px] w-full mx-auto px-4 sm:px-6 py-6 ${
          showCookieBanner ? "pb-36 sm:pb-28" : ""
        }`}
      >
        {activeTab === "news" && <NewsListTab />}
        {activeTab === "heatmap" && <HeatmapTab />}
        {activeTab === "sp500" && <Sp500Tab />}
        {activeTab === "indices" && <IndicesTab />}
        {activeTab === "volatility" && <VolatilityTab />}
        {activeTab === "model-portfolio" && <ModelPortfolioTab />}
        {activeTab === "conspiracy" && <ConspiracyTab />}
      </div>

      {/* Footer */}
      <footer
        className={`border-t border-slate-200 dark:border-slate-800/80 bg-white/60 dark:bg-[#0b0f19]/60 ${
          showCookieBanner ? "pb-32 sm:pb-24" : ""
        }`}
      >
        <div className="max-w-[1600px] mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500 dark:text-slate-400">
          <span>The Nashboard</span>
          <div className="flex flex-wrap items-center gap-3">
            {legalConfig.enabled && (
              <>
                <button
                  type="button"
                  onClick={() => openLegalModal("impressum")}
                  className="hover:text-slate-900 dark:hover:text-slate-200 transition"
                >
                  Impressum
                </button>
                <button
                  type="button"
                  onClick={() => openLegalModal("privacy")}
                  className="hover:text-slate-900 dark:hover:text-slate-200 transition"
                >
                  Privacy
                </button>
              </>
            )}
            {analyticsEnabled && (
              <button
                type="button"
                onClick={() => setCookieBannerOpen(true)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] px-2.5 py-1 text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-slate-100 hover:border-slate-300 dark:hover:border-slate-700 transition"
              >
                <Cookie className="h-3.5 w-3.5" />
                <span>Cookie settings</span>
                {cookieConsent !== "unset" && (
                  <span className="text-[11px] text-slate-400 dark:text-slate-500">
                    ({cookieConsent === "accepted" ? "Accepted" : "Declined"})
                  </span>
                )}
              </button>
            )}
          </div>
        </div>
      </footer>

      <CookieConsentBanner
        open={showCookieBanner}
        consent={cookieConsent}
        onAccept={handleAcceptCookies}
        onDecline={handleDeclineCookies}
        onClose={
          cookieConsent !== "unset" ? () => setCookieBannerOpen(false) : undefined
        }
        onOpenPrivacy={
          legalConfig.enabled ? () => openLegalModal("privacy") : undefined
        }
      />

      <LegalModal
        open={legalModalOpen}
        initialSection={legalModalSection}
        legal={legalConfig}
        analyticsEnabled={analyticsEnabled}
        onClose={() => setLegalModalOpen(false)}
        onOpenCookieSettings={
          analyticsEnabled ? handleOpenCookieSettingsFromLegal : undefined
        }
      />
    </div>
  );
}
