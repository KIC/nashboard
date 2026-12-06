# Frontend Guide (`frontend/`)

## Stack & Structure
- **Framework**: React 19 + TypeScript + Vite 6 + Tailwind CSS v4 (`@tailwindcss/vite`).
- **Package Manager**: `pnpm@12.24.0`. Always use `pnpm` (never `npm` or `yarn`).
- **Charts & UI**: TradingView `lightweight-charts` v5, `lucide-react`, `react-markdown` + `remark-gfm`, plus custom SVG components (`NewsTreemap.tsx`, `TopicStreamgraph.tsx`).

## Critical Frontend Conventions & Pitfalls
1. **pnpm 12 native builds (`pnpm-workspace.yaml`)**:
   - `allowBuilds` explicitly enables `esbuild` and `@tailwindcss/oxide`. Do not replace this with legacy `package.json` `pnpm.onlyBuiltDependencies`.
2. **No `@tailwindcss/typography`**:
   - Tailwind Typography (`prose` classes) is NOT installed. Style Markdown explicitly via `<ReactMarkdown components={{ ... }}>` (see `src/components/NewsListTab.tsx`).
3. **No `recharts`**:
   - `recharts` was intentionally removed to cut bundle size (~1.07 MB → ~680 kB). Use `lightweight-charts` v5 for financial/time-series plots and lightweight custom SVG for bespoke charts (`NewsTreemap.tsx`, `TopicStreamgraph.tsx`).
4. **Strict pnpm typing with `lightweight-charts` (`ichimokuSeries.ts`)**:
   - Do not import directly from transitive `fancy-canvas`; derive canvas context types via `Parameters<ICustomSeriesPaneRenderer["draw"]>[0]`.
5. **Read-only public dashboard UX**:
   - Do not add manual collection/briefing trigger buttons or model dropdowns to `NewsListTab.tsx` or `HeatmapTab.tsx`; both tabs reflect the server-scheduled YAML config read-only.
6. **Verification**:
   - Run `cd frontend && pnpm exec tsc --noEmit && pnpm build` after any TypeScript/React edit.
