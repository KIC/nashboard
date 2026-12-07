import { useEffect, useState } from "react";

const DARK_MEDIA_QUERY = "(prefers-color-scheme: dark)";

function getInitialPrefersDark(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return true;
  }
  return window.matchMedia(DARK_MEDIA_QUERY).matches;
}

/** Subscribe to the OS/browser `prefers-color-scheme: dark` setting. */
export function usePrefersDark(): boolean {
  const [isDark, setIsDark] = useState<boolean>(getInitialPrefersDark);

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
      return;
    }

    const mediaQuery = window.matchMedia(DARK_MEDIA_QUERY);
    setIsDark(mediaQuery.matches);

    const handleChange = (event: MediaQueryListEvent) => {
      setIsDark(event.matches);
    };

    if (typeof mediaQuery.addEventListener === "function") {
      mediaQuery.addEventListener("change", handleChange);
      return () => mediaQuery.removeEventListener("change", handleChange);
    }

    mediaQuery.addListener(handleChange);
    return () => mediaQuery.removeListener(handleChange);
  }, []);

  return isDark;
}
