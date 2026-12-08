import { Info } from "lucide-react";
import type { ReactNode } from "react";

interface GuideSection {
  title: string;
  body: ReactNode;
}

interface ChartGuideCardProps {
  sections: GuideSection[];
}

export default function ChartGuideCard({ sections }: ChartGuideCardProps) {
  return (
    <section className="rounded-xl border border-slate-200/90 dark:border-slate-800/90 bg-slate-100/70 dark:bg-[#0f1420] p-4 space-y-2.5 text-xs text-slate-600 dark:text-slate-400">
      <div className="flex items-center gap-2 text-slate-800 dark:text-slate-200 font-semibold">
        <Info className="h-4 w-4 text-sky-600 dark:text-sky-400 shrink-0" />
        <span>How to Read These Charts</span>
      </div>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {sections.map((sec) => (
          <div key={sec.title} className="space-y-1">
            <div className="font-semibold text-slate-800 dark:text-slate-200">{sec.title}</div>
            <p className="leading-relaxed">{sec.body}</p>
          </div>
        ))}
      </div>
    </section>
  );
}
