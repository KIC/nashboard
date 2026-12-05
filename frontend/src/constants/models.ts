export interface ModelPreset {
  id: string;
  label: string;
}

export const DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free";

export const FREE_MODELS: ModelPreset[] = [
  {
    id: "nvidia/nemotron-3.5-super-vl:free",
    label: "Nemotron 3.5 Super 120B (Free · Tools + JSON · 1M)",
  },
  {
    id: "google/gemma-4-31b-it:free",
    label: "Gemma 4 31B (Free · Tools + JSON · 262K)",
  },
  {
    id: "nvidia/nemotron-3-ultra-550b-a55b:free",
    label: "Nemotron 3 Ultra 550B (Free · Reasoning · 1M)",
  },
  {
    id: "openrouter/free",
    label: "OpenRouter Free Router (Free · Auto-Fallback)",
  },
];

export const PAID_MODELS: ModelPreset[] = [
  { id: "openai/gpt-4o-mini", label: "GPT-4o mini" },
  { id: "openai/gpt-4.1-mini", label: "GPT-4.1 mini" },
  { id: "anthropic/claude-sonnet-4", label: "Claude Sonnet 4" },
  { id: "google/gemini-2.5-flash", label: "Gemini 2.5 Flash" },
  { id: "perplexity/sonar", label: "Perplexity Sonar" },
];

export const ALL_PRESET_MODEL_IDS = new Set<string>([
  ...FREE_MODELS.map((m) => m.id),
  ...PAID_MODELS.map((m) => m.id),
]);
