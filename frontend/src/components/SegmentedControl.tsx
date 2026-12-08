import type { ReactNode } from "react";

export interface SegmentedOption<T extends string> {
  id: T;
  label: string;
  icon?: ReactNode;
}

interface SegmentedControlProps<T extends string> {
  options: ReadonlyArray<SegmentedOption<T>>;
  value: T;
  onChange: (value: T) => void;
  variant?: "primary" | "subtle";
  className?: string;
}

export default function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  variant = "primary",
  className = "",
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
            onClick={() => onChange(opt.id)}
            className={`inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap px-2 sm:px-2.5 py-1 text-xs font-medium rounded-md transition ${
              active
                ? activeClass
                : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200"
            }`}
          >
            {opt.icon}
            <span>{opt.label}</span>
          </button>
        );
      })}
    </div>
  );
}
