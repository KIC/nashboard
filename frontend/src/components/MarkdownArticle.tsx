import { ExternalLink } from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Citation } from "../types";

const ACCENT_STYLES = {
  sky: {
    heading: "text-sky-700 dark:text-sky-300",
    marker: "marker:text-sky-600 dark:marker:text-sky-400",
    quoteBorder: "border-sky-500/60",
    codeText: "text-sky-700 dark:text-sky-200",
  },
  violet: {
    heading: "text-violet-700 dark:text-violet-300",
    marker: "marker:text-violet-600 dark:marker:text-violet-400",
    quoteBorder: "border-violet-500/60",
    codeText: "text-violet-700 dark:text-violet-200",
  },
} as const;

export function MarkdownContent({
  content,
  accent,
}: {
  content: string;
  accent: keyof typeof ACCENT_STYLES;
}) {
  const s = ACCENT_STYLES[accent];
  return (
    <div className="max-w-4xl text-base leading-7 text-slate-800 dark:text-slate-200">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          h1: ({ children }) => (
            <h1 className="text-2xl font-bold text-slate-900 dark:text-slate-100 mt-8 mb-4 pb-2 border-b border-slate-200 dark:border-slate-800 first:mt-0">
              {children}
            </h1>
          ),
          h2: ({ children }) => (
            <h2 className={`text-xl font-semibold ${s.heading} mt-9 mb-4 pb-2 border-b border-slate-200 dark:border-slate-800/80 first:mt-0`}>
              {children}
            </h2>
          ),
          h3: ({ children }) => (
            <h3 className={`text-lg font-semibold ${s.heading} mt-8 mb-4 pb-2 border-b border-slate-200/80 dark:border-slate-800/60 first:mt-0`}>
              {children}
            </h3>
          ),
          h4: ({ children }) => (
            <h4 className="text-base font-semibold text-slate-900 dark:text-slate-100 mt-6 mb-3">
              {children}
            </h4>
          ),
          p: ({ children }) => (
            <p className="text-base leading-7 text-slate-800 dark:text-slate-200 my-3.5 first:mt-0 last:mb-0">
              {children}
            </p>
          ),
          strong: ({ children }) => (
            <strong className="font-semibold text-slate-900 dark:text-slate-100">
              {children}
            </strong>
          ),
          hr: () => <hr className="my-6 border-slate-200 dark:border-slate-800" />,
          ul: ({ children }) => (
            <ul className="my-4 space-y-3.5 list-none pl-0 [&_ul]:mt-3 [&_ul]:mb-1 [&_ul]:pl-5 [&_ul]:list-disc [&_ul]:space-y-2 [&_ol]:mt-3 [&_ol]:mb-1 [&_ol]:pl-5 [&_ol]:list-decimal [&_ol]:space-y-2">
              {children}
            </ul>
          ),
          ol: ({ children, start, reversed, type }) => (
            <ol
              start={start}
              reversed={reversed}
              type={type}
              className={`my-4 space-y-3.5 list-decimal pl-6 ${s.marker} marker:font-semibold [&_ul]:mt-3 [&_ul]:mb-1 [&_ul]:pl-5 [&_ul]:list-disc [&_ul]:space-y-2 [&_ol]:mt-3 [&_ol]:mb-1 [&_ol]:pl-6 [&_ol]:list-decimal [&_ol]:space-y-2`}
            >
              {children}
            </ol>
          ),
          li: ({ children, value }) => (
            <li
              value={value}
              className="rounded-lg border border-slate-200 dark:border-slate-800/80 bg-slate-50 dark:bg-[#0b0f19]/60 px-5 py-4 text-base leading-7 text-slate-800 dark:text-slate-200 [&_li]:border-0 [&_li]:bg-transparent [&_li]:p-0 [&_li]:rounded-none"
            >
              {children}
            </li>
          ),
          blockquote: ({ children }) => (
            <blockquote className={`my-4 border-l-2 ${s.quoteBorder} pl-4 py-1 text-slate-600 dark:text-slate-300 italic`}>
              {children}
            </blockquote>
          ),
          code: ({ children }) => (
            <code className={`rounded bg-slate-100 dark:bg-slate-800/80 px-1.5 py-0.5 text-sm font-mono ${s.codeText}`}>
              {children}
            </code>
          ),
          table: ({ children }) => (
            <div className="my-5 overflow-x-auto">
              <table className="w-full text-left text-sm border-collapse">{children}</table>
            </div>
          ),
          th: ({ children }) => (
            <th className="border-b border-slate-300 dark:border-slate-700 px-3 py-2 font-semibold text-slate-800 dark:text-slate-200">
              {children}
            </th>
          ),
          td: ({ children }) => (
            <td className="border-b border-slate-200 dark:border-slate-800/80 px-3 py-2 text-slate-700 dark:text-slate-300">
              {children}
            </td>
          ),
          a: ({ href, children }) => (
            <a
              href={href}
              target="_blank"
              rel="noopener noreferrer"
              className="text-sky-600 dark:text-sky-400 hover:text-sky-700 dark:hover:text-sky-300 underline decoration-sky-600/40 dark:decoration-sky-400/40 underline-offset-2 hover:decoration-sky-700 dark:hover:decoration-sky-300 break-words"
            >
              {children}
            </a>
          ),
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}

export function CitationsList({ citations }: { citations: Citation[] }) {
  if (citations.length === 0) return null;
  return (
    <section className="border-t border-slate-200 dark:border-slate-800 pt-5 space-y-3">
      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
        Verified Web Search Citations ({citations.length})
      </h3>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        {citations.map((c, idx) => (
          <a
            key={`${c.url}-${idx}`}
            href={c.url}
            target="_blank"
            rel="noopener noreferrer"
            className="group rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0b0f19]/70 p-3.5 hover:border-sky-500/50 transition"
          >
            <div className="flex items-start justify-between gap-2">
              <span className="text-sm font-medium text-slate-800 dark:text-slate-200 group-hover:text-sky-700 dark:group-hover:text-sky-300 line-clamp-1">
                {c.title || c.url}
              </span>
              <ExternalLink className="h-3.5 w-3.5 shrink-0 text-slate-400 dark:text-slate-500 group-hover:text-sky-600 dark:group-hover:text-sky-400" />
            </div>
            {c.snippet && (
              <p className="text-xs text-slate-600 dark:text-slate-400 mt-1.5 leading-relaxed line-clamp-2">
                {c.snippet}
              </p>
            )}
            <div className="text-[11px] text-slate-500 mt-1.5 truncate">{c.url}</div>
          </a>
        ))}
      </div>
    </section>
  );
}
