import { useEffect, useState } from "react";
import { Scale, Shield, X } from "lucide-react";
import type { LegalConfigResponse } from "../types";

export type LegalSection = "impressum" | "privacy";

interface LegalModalProps {
  open: boolean;
  initialSection?: LegalSection;
  legal: LegalConfigResponse;
  analyticsEnabled: boolean;
  onClose: () => void;
  onOpenCookieSettings?: () => void;
}

export default function LegalModal({
  open,
  initialSection = "impressum",
  legal,
  analyticsEnabled,
  onClose,
  onOpenCookieSettings,
}: LegalModalProps) {
  const [section, setSection] = useState<LegalSection>(initialSection);

  useEffect(() => {
    if (open) {
      setSection(initialSection);
    }
  }, [open, initialSection]);

  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const location = legal.location.trim() || "Switzerland";
  const operatorName = legal.operator_name.trim();
  const contactEmail = legal.contact_email.trim();

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/60 backdrop-blur-sm"
      onClick={onClose}
    >
      <section
        role="dialog"
        aria-modal="true"
        aria-labelledby="legal-modal-title"
        onClick={(event) => event.stopPropagation()}
        className="w-full max-w-xl max-h-[85vh] flex flex-col rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#131722] text-slate-800 dark:text-slate-100 shadow-2xl overflow-hidden"
      >
        <div className="flex items-center justify-between gap-3 px-5 py-4 border-b border-slate-200 dark:border-slate-800">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="shrink-0 h-8 w-8 rounded-lg bg-sky-500/10 border border-sky-500/20 flex items-center justify-center text-sky-600 dark:text-sky-400">
              {section === "impressum" ? (
                <Scale className="h-4 w-4" />
              ) : (
                <Shield className="h-4 w-4" />
              )}
            </div>
            <h2
              id="legal-modal-title"
              className="text-base font-semibold text-slate-900 dark:text-slate-100 truncate"
            >
              Impressum &amp; Privacy Notice
            </h2>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close legal dialog"
            className="shrink-0 rounded-lg p-1.5 text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-100 hover:bg-slate-100 dark:hover:bg-slate-800 transition"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="px-5 pt-3 border-b border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-[#0b0f19]/60 flex items-center gap-2">
          <button
            type="button"
            onClick={() => setSection("impressum")}
            className={`px-3 py-2 text-xs sm:text-sm font-medium border-b-2 transition ${
              section === "impressum"
                ? "border-sky-600 text-sky-600 dark:text-sky-400"
                : "border-transparent text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200"
            }`}
          >
            Impressum
          </button>
          <button
            type="button"
            onClick={() => setSection("privacy")}
            className={`px-3 py-2 text-xs sm:text-sm font-medium border-b-2 transition ${
              section === "privacy"
                ? "border-sky-600 text-sky-600 dark:text-sky-400"
                : "border-transparent text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200"
            }`}
          >
            Privacy Policy
          </button>
        </div>

        <div className="px-5 py-4 overflow-y-auto space-y-4 text-xs sm:text-[13px] leading-relaxed text-slate-600 dark:text-slate-300">
          {section === "impressum" ? (
            <>
              <div className="space-y-1.5">
                <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Project Information
                </h3>
                <p>
                  <strong className="font-medium text-slate-900 dark:text-slate-100">
                    The Nashboard
                  </strong>{" "}
                  is a personal, non-commercial hobby project created for news
                  aggregation and market data visualization.
                </p>
              </div>

              <dl className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-[#0b0f19]/60 divide-y divide-slate-200 dark:divide-slate-800">
                {operatorName && (
                  <div className="px-3.5 py-2.5 flex flex-wrap justify-between gap-2">
                    <dt className="font-medium text-slate-700 dark:text-slate-300">
                      Operator
                    </dt>
                    <dd className="text-slate-900 dark:text-slate-100">
                      {operatorName}
                    </dd>
                  </div>
                )}
                <div className="px-3.5 py-2.5 flex flex-wrap justify-between gap-2">
                  <dt className="font-medium text-slate-700 dark:text-slate-300">
                    Location
                  </dt>
                  <dd className="text-slate-900 dark:text-slate-100">
                    {location}
                  </dd>
                </div>
                {contactEmail && (
                  <div className="px-3.5 py-2.5 flex flex-wrap justify-between gap-2">
                    <dt className="font-medium text-slate-700 dark:text-slate-300">
                      Contact
                    </dt>
                    <dd>
                      <a
                        href={`mailto:${contactEmail}`}
                        className="text-sky-600 dark:text-sky-400 hover:underline"
                      >
                        {contactEmail}
                      </a>
                    </dd>
                  </div>
                )}
              </dl>

              <div className="space-y-1.5">
                <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Disclaimer
                </h3>
                <p>
                  All news summaries, sentiment scores, charts, and market figures
                  are provided for informational purposes only and do not
                  constitute financial, investment, or legal advice. Content is
                  aggregated from public third-party sources and provided without
                  warranty as to accuracy, completeness, or timeliness.
                </p>
              </div>
            </>
          ) : (
            <>
              <div className="space-y-1.5">
                <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Overview
                </h3>
                <p>
                  This site is operated as a non-commercial hobby project from{" "}
                  {location} and is designed to collect as little personal data
                  as possible, in line with the Swiss Federal Act on Data
                  Protection (FADP) and the EU General Data Protection Regulation
                  (GDPR).
                </p>
              </div>

              <div className="space-y-1.5">
                <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Server Logs &amp; Essential Storage
                </h3>
                <p>
                  Standard technical connection data (such as IP address,
                  timestamp, and requested path) is processed temporarily by the
                  web server to deliver pages and protect against abuse. Your
                  cookie preference is saved locally in your browser via{" "}
                  <code className="text-[11px] px-1 py-0.5 rounded bg-slate-200/70 dark:bg-slate-800">
                    localStorage
                  </code>{" "}
                  (<code className="text-[11px]">nashboard_cookie_consent</code>)
                  so your choice is remembered.
                </p>
              </div>

              <div className="space-y-1.5">
                <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Optional Web Analytics
                </h3>
                {analyticsEnabled ? (
                  <>
                    <p>
                      Only if you explicitly click <strong>Accept</strong> in the
                      cookie banner, this site loads Google Tag Manager / Google
                      Analytics 4 (provided by Google Ireland Limited / Google
                      LLC) to measure aggregated traffic and see which dashboard
                      tabs are visited. Analytics cookies (
                      <code className="text-[11px] px-1 py-0.5 rounded bg-slate-200/70 dark:bg-slate-800">
                        _ga
                      </code>
                      ,{" "}
                      <code className="text-[11px] px-1 py-0.5 rounded bg-slate-200/70 dark:bg-slate-800">
                        _ga_*
                      </code>
                      ) remain off until consent is given, and advertising or
                      personalization signals stay disabled. Data may be
                      processed outside Switzerland or the EEA under applicable
                      transfer safeguards (such as the Swiss-U.S. and EU-U.S.
                      Data Privacy Framework).
                    </p>
                    {onOpenCookieSettings && (
                      <button
                        type="button"
                        onClick={onOpenCookieSettings}
                        className="inline-flex items-center rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-900/60 px-3 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 transition"
                      >
                        Open cookie settings
                      </button>
                    )}
                  </>
                ) : (
                  <p>
                    Optional third-party web analytics is currently disabled on
                    this instance.
                  </p>
                )}
              </div>

              <div className="space-y-1.5">
                <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Your Rights (Swiss FADP &amp; EU GDPR)
                </h3>
                <p>
                  You can withdraw analytics consent at any time via{" "}
                  <strong>Cookie settings</strong> in the footer. Under Swiss
                  FADP and EU GDPR, you also have the right to request access,
                  correction, or deletion of any personal data processed about
                  you
                  {contactEmail ? (
                    <>
                      {" "}
                      by contacting{" "}
                      <a
                        href={`mailto:${contactEmail}`}
                        className="text-sky-600 dark:text-sky-400 hover:underline"
                      >
                        {contactEmail}
                      </a>
                    </>
                  ) : null}
                  .
                </p>
              </div>
            </>
          )}
        </div>
      </section>
    </div>
  );
}
