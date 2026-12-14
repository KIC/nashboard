import { useEffect, useState } from "react";
import { ChevronDown, ChevronUp, Cookie, ShieldCheck, X } from "lucide-react";
import type { ConsentStatus } from "../utils/analytics";

interface CookieConsentBannerProps {
  open: boolean;
  consent: ConsentStatus;
  onAccept: () => void;
  onDecline: () => void;
  onClose?: () => void;
  onOpenPrivacy?: () => void;
}

export default function CookieConsentBanner({
  open,
  consent,
  onAccept,
  onDecline,
  onClose,
  onOpenPrivacy,
}: CookieConsentBannerProps) {
  const [detailsOpen, setDetailsOpen] = useState(false);

  const canDismiss = consent !== "unset" && Boolean(onClose);

  useEffect(() => {
    if (!open || !canDismiss || !onClose) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [open, canDismiss, onClose]);

  if (!open) return null;

  return (
    <div className="fixed inset-x-0 bottom-0 z-50 p-3 sm:p-4 pointer-events-none">
      <section
        role="dialog"
        aria-label="Cookie preferences"
        aria-modal="false"
        className="pointer-events-auto max-w-4xl mx-auto rounded-2xl border border-slate-200 dark:border-slate-700/80 bg-white/95 dark:bg-[#131722]/95 backdrop-blur-md shadow-2xl p-4 sm:p-5 text-slate-800 dark:text-slate-100"
      >
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-start gap-3 min-w-0">
            <div className="shrink-0 mt-0.5 h-9 w-9 rounded-xl bg-sky-500/10 border border-sky-500/20 flex items-center justify-center text-sky-600 dark:text-sky-400">
              <Cookie className="h-4 w-4" />
            </div>
            <div className="min-w-0 space-y-1.5">
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Cookie Preferences
                </h2>
                {consent !== "unset" && (
                  <span
                    className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium border ${
                      consent === "accepted"
                        ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                        : "border-slate-300 dark:border-slate-700 bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300"
                    }`}
                  >
                    {consent === "accepted" ? "Currently accepted" : "Currently declined"}
                  </span>
                )}
              </div>
              <p className="text-xs sm:text-[13px] leading-relaxed text-slate-600 dark:text-slate-300">
                We use optional analytics cookies to understand overall site traffic and see
                which sections of the dashboard are most helpful. They stay off unless you
                accept, and you can update your choice anytime in the footer.
              </p>

              <div className="flex flex-wrap items-center gap-3">
                <button
                  type="button"
                  onClick={() => setDetailsOpen((prev) => !prev)}
                  aria-expanded={detailsOpen}
                  className="inline-flex items-center gap-1 text-xs font-medium text-sky-600 dark:text-sky-400 hover:text-sky-700 dark:hover:text-sky-300 transition"
                >
                  <span>Cookie details</span>
                  {detailsOpen ? (
                    <ChevronUp className="h-3.5 w-3.5" />
                  ) : (
                    <ChevronDown className="h-3.5 w-3.5" />
                  )}
                </button>
                {onOpenPrivacy && (
                  <button
                    type="button"
                    onClick={onOpenPrivacy}
                    className="text-xs font-medium text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200 underline underline-offset-2 transition"
                  >
                    Privacy &amp; Impressum
                  </button>
                )}
              </div>

              {detailsOpen && (
                <div className="mt-2 grid grid-cols-1 sm:grid-cols-2 gap-2.5 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/90 dark:bg-[#0b0f19]/80 p-3 text-xs">
                  <div className="space-y-1">
                    <div className="flex items-center gap-1.5 font-medium text-slate-900 dark:text-slate-100">
                      <ShieldCheck className="h-3.5 w-3.5 text-emerald-500 shrink-0" />
                      <span>Essential (always on)</span>
                    </div>
                    <p className="text-slate-600 dark:text-slate-400 leading-relaxed">
                      Remembers your cookie choice locally in your browser so we
                      don&apos;t keep asking.
                    </p>
                  </div>
                  <div className="space-y-1">
                    <div className="font-medium text-slate-900 dark:text-slate-100">
                      Analytics (optional)
                    </div>
                    <p className="text-slate-600 dark:text-slate-400 leading-relaxed">
                      Uses a third-party web analytics service to measure aggregated
                      page views and general traffic trends. Advertising and
                      personalization remain off.
                    </p>
                  </div>
                </div>
              )}
            </div>
          </div>

          {canDismiss && onClose && (
            <button
              type="button"
              onClick={onClose}
              aria-label="Close cookie preferences"
              className="shrink-0 rounded-lg p-1.5 text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-100 hover:bg-slate-100 dark:hover:bg-slate-800 transition"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>

        <div className="mt-3.5 flex flex-wrap items-center justify-end gap-2">
          <button
            type="button"
            onClick={onDecline}
            className={`rounded-lg border px-3.5 py-2 text-xs sm:text-sm font-medium transition ${
              consent === "declined"
                ? "border-slate-400 dark:border-slate-500 bg-slate-200/80 dark:bg-slate-800 text-slate-900 dark:text-slate-100"
                : "border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900/60 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800"
            }`}
          >
            Decline
          </button>
          <button
            type="button"
            onClick={onAccept}
            className={`rounded-lg border px-3.5 py-2 text-xs sm:text-sm font-medium transition ${
              consent === "accepted"
                ? "border-sky-500 bg-sky-600 text-white shadow-sm"
                : "border-sky-600 bg-sky-600 text-white hover:bg-sky-500 shadow-sm"
            }`}
          >
            Accept
          </button>
        </div>
      </section>
    </div>
  );
}
