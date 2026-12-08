import type { ReactNode } from "react";
import { Loader2 } from "lucide-react";

type SpinnerSize = "xs" | "sm" | "md" | "lg";

const SIZE_CLASSES: Record<SpinnerSize, string> = {
  xs: "h-3 w-3",
  sm: "h-4 w-4",
  md: "h-6 w-6",
  lg: "h-8 w-8",
};

interface LoadingSpinnerProps {
  label?: string;
  size?: SpinnerSize;
  inline?: boolean;
  className?: string;
}

/** Consistent spinner indicator for inline badges and centered placeholder states. */
export function LoadingSpinner({
  label,
  size = "md",
  inline = false,
  className = "",
}: LoadingSpinnerProps) {
  const icon = (
    <Loader2
      className={`${SIZE_CLASSES[size]} animate-spin text-sky-600 dark:text-sky-400 shrink-0`}
      aria-hidden="true"
    />
  );

  if (inline) {
    return (
      <span
        role="status"
        aria-live="polite"
        className={`inline-flex items-center gap-1.5 text-xs text-slate-600 dark:text-slate-400 ${className}`}
      >
        {icon}
        {label ? <span>{label}</span> : null}
      </span>
    );
  }

  return (
    <div
      role="status"
      aria-live="polite"
      className={`flex flex-col items-center justify-center gap-2.5 text-center text-sm text-slate-600 dark:text-slate-400 ${className}`}
    >
      {icon}
      {label ? <span>{label}</span> : null}
    </div>
  );
}

interface LoadingOverlayProps {
  loading: boolean;
  label?: string;
  align?: "center" | "top";
  className?: string;
  children: ReactNode;
}

/** Translucent frosted loading overlay that preserves underlying chart/table layout. */
export function LoadingOverlay({
  loading,
  label = "Loading...",
  align = "center",
  className = "",
  children,
}: LoadingOverlayProps) {
  return (
    <div className={`relative isolate ${className}`} aria-busy={loading}>
      {children}
      {loading && (
        <div
          role="status"
          aria-live="polite"
          className={`absolute inset-0 z-30 flex justify-center rounded-[inherit] bg-white/75 dark:bg-[#131722]/75 backdrop-blur-[2px] ${
            align === "top" ? "items-start pt-20" : "items-center"
          }`}
        >
          <div className="inline-flex items-center gap-2.5 rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white/95 dark:bg-[#0f1420]/95 px-4 py-2.5 text-xs font-medium text-slate-700 dark:text-slate-200 shadow-lg">
            <Loader2
              className="h-4 w-4 animate-spin text-sky-600 dark:text-sky-400 shrink-0"
              aria-hidden="true"
            />
            <span>{label}</span>
          </div>
        </div>
      )}
    </div>
  );
}
