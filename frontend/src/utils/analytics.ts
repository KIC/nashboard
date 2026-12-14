export const CONSENT_STORAGE_KEY = "nashboard_cookie_consent";
export const GA_MEASUREMENT_ID_RE = /^(?:G|GT|GTM)-[A-Za-z0-9]{4,20}$/;

export type ConsentStatus = "accepted" | "declined" | "unset";

interface StoredConsent {
  status: "accepted" | "declined";
  updatedAt: string;
  version: number;
}

declare global {
  interface Window {
    dataLayer?: unknown[];
    gtag?: (...args: unknown[]) => void;
    [key: `ga-disable-${string}`]: boolean | undefined;
  }
}

let consentInitialized = false;
const configuredIds = new Set<string>();

export function isValidGaMeasurementId(
  id: string | null | undefined
): id is string {
  return typeof id === "string" && GA_MEASUREMENT_ID_RE.test(id.trim());
}

export function isGtmContainerId(id: string): boolean {
  return id.trim().startsWith("GTM-");
}

export function readCookieConsent(): ConsentStatus {
  try {
    const raw = window.localStorage.getItem(CONSENT_STORAGE_KEY);
    if (!raw) return "unset";
    const parsed = JSON.parse(raw) as Partial<StoredConsent>;
    if (parsed.status === "accepted" || parsed.status === "declined") {
      return parsed.status;
    }
    return "unset";
  } catch {
    return "unset";
  }
}

export function writeCookieConsent(status: "accepted" | "declined"): void {
  try {
    const payload: StoredConsent = {
      status,
      updatedAt: new Date().toISOString(),
      version: 1,
    };
    window.localStorage.setItem(CONSENT_STORAGE_KEY, JSON.stringify(payload));
  } catch {
    // Ignore storage write errors in restricted/private browser contexts
  }
}

function ensureGtag(): void {
  window.dataLayer = window.dataLayer || [];
  if (typeof window.gtag !== "function") {
    const gtagFn: (...args: unknown[]) => void = function () {
      // gtag.js requires the native Arguments object in dataLayer, not a plain Array.
      window.dataLayer!.push(arguments);
    };
    window.gtag = gtagFn;
  }
}

export function enableGoogleAnalytics(measurementId: string): boolean {
  const cleanId = measurementId.trim();
  if (!isValidGaMeasurementId(cleanId)) {
    return false;
  }

  window[`ga-disable-${cleanId}`] = false;
  ensureGtag();

  const consentPayload = {
    analytics_storage: "granted",
    ad_storage: "denied",
    ad_user_data: "denied",
    ad_personalization: "denied",
  };

  if (!consentInitialized) {
    window.gtag!("consent", "default", consentPayload);
    consentInitialized = true;
  } else {
    window.gtag!("consent", "update", consentPayload);
  }

  const isGtm = isGtmContainerId(cleanId);

  if (!configuredIds.has(cleanId)) {
    window.gtag!("js", new Date());
    if (isGtm) {
      window.dataLayer!.push({
        "gtm.start": Date.now(),
        event: "gtm.js",
      });
    } else {
      const cookieFlags =
        window.location.protocol === "https:"
          ? "SameSite=Lax;Secure"
          : "SameSite=Lax";
      window.gtag!("config", cleanId, {
        send_page_view: false,
        anonymize_ip: true,
        cookie_flags: cookieFlags,
      });
    }
    configuredIds.add(cleanId);
  }

  const selector = `script[data-nashboard-ga="${cleanId}"]`;
  if (!document.head.querySelector(selector)) {
    const script = document.createElement("script");
    script.async = true;
    script.src = isGtm
      ? `https://www.googletagmanager.com/gtm.js?id=${encodeURIComponent(cleanId)}`
      : `https://www.googletagmanager.com/gtag/js?id=${encodeURIComponent(cleanId)}`;
    script.dataset.nashboardGa = cleanId;
    document.head.appendChild(script);
  }

  return true;
}

export function trackPageView(
  measurementId: string,
  pagePath: string,
  pageTitle: string
): void {
  const cleanId = measurementId.trim();
  if (
    !isValidGaMeasurementId(cleanId) ||
    typeof window.gtag !== "function" ||
    window[`ga-disable-${cleanId}`]
  ) {
    return;
  }

  window.gtag("event", "page_view", {
    page_title: pageTitle,
    page_path: pagePath,
    page_location: `${window.location.origin}${pagePath}`,
  });
}

function getCandidateCookieDomains(hostname: string): string[] {
  const parts = hostname.split(".").filter(Boolean);
  const domains: string[] = [];
  for (let i = 0; i < parts.length; i++) {
    const domain = parts.slice(i).join(".");
    domains.push(domain, `.${domain}`);
  }
  return domains;
}

export function clearGoogleAnalyticsCookies(): void {
  const rawCookies = document.cookie ? document.cookie.split(";") : [];
  const candidateDomains = getCandidateCookieDomains(window.location.hostname);

  for (const entry of rawCookies) {
    const eqIndex = entry.indexOf("=");
    const name = (eqIndex >= 0 ? entry.slice(0, eqIndex) : entry).trim();
    if (
      name === "_ga" ||
      name === "_gid" ||
      name.startsWith("_ga_") ||
      name.startsWith("_gat")
    ) {
      document.cookie = `${name}=; Max-Age=0; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/`;
      for (const domain of candidateDomains) {
        document.cookie = `${name}=; Max-Age=0; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/; domain=${domain}`;
      }
    }
  }
}

export function disableGoogleAnalytics(measurementId?: string | null): void {
  const cleanId = measurementId?.trim();
  if (isValidGaMeasurementId(cleanId)) {
    window[`ga-disable-${cleanId}`] = true;
  }

  if (typeof window.gtag === "function") {
    window.gtag("consent", "update", {
      analytics_storage: "denied",
      ad_storage: "denied",
      ad_user_data: "denied",
      ad_personalization: "denied",
    });
  }

  document
    .querySelectorAll("script[data-nashboard-ga]")
    .forEach((node) => node.remove());

  clearGoogleAnalyticsCookies();
}
