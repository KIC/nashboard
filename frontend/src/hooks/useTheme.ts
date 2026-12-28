import { useEffect, useState } from "react";

const DARK_MEDIA_QUERY = "(prefers-color-scheme: dark)";

function readMediaQuery(query: string, fallback: boolean): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return fallback;
  }
  return window.matchMedia(query).matches;
}

/** Subscribe to a CSS media query match state. */
export function useMediaQuery(query: string, fallback = false): boolean {
  const [matches, setMatches] = useState<boolean>(() => readMediaQuery(query, fallback));

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
      return;
    }
    const mq = window.matchMedia(query);
    setMatches(mq.matches);
    const onChange = (event: MediaQueryListEvent) => setMatches(event.matches);
    if (typeof mq.addEventListener === "function") {
      mq.addEventListener("change", onChange);
      return () => mq.removeEventListener("change", onChange);
    }
    mq.addListener(onChange);
    return () => mq.removeListener(onChange);
  }, [query]);

  return matches;
}

/** Subscribe to the OS/browser `prefers-color-scheme: dark` setting. */
export function usePrefersDark(): boolean {
  return useMediaQuery(DARK_MEDIA_QUERY, true);
}

/** Invoke callback when Escape is pressed while active is true. */
export function useEscapeKey(active: boolean, onEscape: (() => void) | undefined): void {
  useEffect(() => {
    if (!active || !onEscape) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onEscape();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [active, onEscape]);
}
