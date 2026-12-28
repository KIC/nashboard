import type { ReactNode } from "react";

export interface SegmentedOption<T extends string> {
  id: T;
  label: string;
  icon?: ReactNode;
  disabled?: boolean;
}

interface SegmentedControlProps<T extends string> {
  options: ReadonlyArray<SegmentedOption<T>>;
  value: T;
  onChange: (value: T) => void;
  variant?: "primary" | "subtle";
  className?: string;
  buttonClassName?: string;
}

export default function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  variant = "primary",
  className = "",
  buttonClassName = "",
}: SegmentedControlProps<T>) {
  return (
    <div
      className={`inline-flex max-w-full overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#0b0f19] p-0.5 ${className}`}
    >
      {options.map((opt) => {
        const active = value === opt.id;
        const activeClass =
          variant === "primary"
            ? "bg-sky-600 text-white"
            : "bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white dark:shadow-none";
        return (
          <button
            key={opt.id}
            type="button"
            disabled={opt.disabled}
            onClick={() => onChange(opt.id)}
            className={`inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap px-2 sm:px-2.5 py-1 text-xs font-medium rounded-md transition ${
              active
                ? activeClass
                : opt.disabled
                  ? "text-slate-400 dark:text-slate-600 cursor-not-allowed"
                  : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200"
            } ${buttonClassName}`}
          >
            {opt.icon}
            <span>{opt.label}</span>
          </button>
        );
      })}
    </div>
  );
}

/** Shared moving-average window slider pill for Streamgraph toolbars. */
export function MaWindowSlider({
  value,
  onChange,
  title = "Moving average window in days",
}: {
  value: number;
  onChange: (value: number) => void;
  title?: string;
}) {
  return (
    <div
      title={title}
      className="inline-flex items-center gap-2 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-[#0b0f19] px-2.5 py-1 text-xs"
    >
      <span className="text-[11px] font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400 whitespace-nowrap">
        MA Window
      </span>
      <input
        type="range"
        min={1}
        max={30}
        step={1}
        aria-label="Moving average window in days"
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-24 sm:w-28 accent-sky-600 dark:accent-sky-500 cursor-pointer"
      />
      <span className="font-mono text-sky-600 dark:text-sky-400 font-semibold w-7 text-right">
        {value}d
      </span>
    </div>
  );
}
