import asyncio
import json
import logging
import re
from typing import Any

import httpx

from app.models import Citation
from app.services.april_fools import APRIL_FOOLS_RULE_PROMPT

logger = logging.getLogger("nashboard.openrouter")

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

FREE_FALLBACK_MODELS: tuple[str, ...] = (
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3.5-lightning:free",
    "google/gemma-4-31b-it:free",
    "openrouter/free",
)

_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]{2,160})\]\((https?://[^)\s]+)\)")


class OpenRouterError(RuntimeError):
    """Raised when an OpenRouter API request fails or returns invalid data."""


def _extract_content_text(message: dict[str, Any]) -> str:
    content = message.get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    return str(content).strip()


def extract_citations(message: dict[str, Any], markdown_text: str = "") -> list[Citation]:
    """Extract url_citation annotations from OpenRouter response, with markdown link fallback."""
    citations: list[Citation] = []
    seen_urls: set[str] = set()

    annotations = message.get("annotations") or []
    for ann in annotations:
        if not isinstance(ann, dict):
            continue
        ann_type = ann.get("type")
        if ann_type != "url_citation":
            continue
        payload = ann.get("url_citation") if isinstance(ann.get("url_citation"), dict) else ann
        url = str(payload.get("url", "")).strip()
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        citations.append(
            Citation(
                url=url,
                title=str(payload.get("title", "")).strip() or url,
                snippet=str(payload.get("content", "") or payload.get("snippet", "")).strip()[:300],
            )
        )

    # Supplement with inline markdown links if annotations were sparse or empty
    if markdown_text:
        for title, url in _MARKDOWN_LINK_RE.findall(markdown_text):
            cleaned_url = url.rstrip(".,;")
            if cleaned_url not in seen_urls:
                seen_urls.add(cleaned_url)
                citations.append(Citation(url=cleaned_url, title=title.strip(), snippet=""))

    return citations


BRIEFING_SYSTEM_PROMPT = (
    "You are running inside an automated, non-interactive scheduled news pipeline. "
    "No human can reply to follow-up questions. "
    "Before writing, run 8–10 distinct, targeted orthogonal web searches across different "
    "beats, primary sources, and world regions rather than relying on 1–2 generic headline-roundup "
    "queries. Synthesize a strictly neutral, zero-redundancy Markdown briefing using `## ` section "
    "headings, flat `- ` bullets, and inline source links in a single response. "
    f"{APRIL_FOOLS_RULE_PROMPT} "
    "Never ask for permission, confirmation, or clarification."
)

CONSPIRACY_SYSTEM_PROMPT = (
    "You are running inside an automated, non-interactive weekly intelligence-style sci-fi "
    "worldbuilding pipeline. No human can reply to follow-up questions. "
    "Before writing, execute distinct, targeted web searches across all four required sectors "
    "(monetary policy & finance, commodities/energy/infrastructure, technology & AI, and "
    "geopolitics & regulation) to collect 4–5 real, recent events with exact dates and primary "
    "source links. Deliver the complete 5-section confidential strategy memo in crisp Markdown "
    "using `## ` headings and inline source links in a single response. Keep the tone sober, "
    "analytical, and institutional—never esoteric or sensationalist. "
    f"{APRIL_FOOLS_RULE_PROMPT} "
    "Never ask for permission, confirmation, or clarification."
)

_BRIEFING_RETRY_CORRECTION = (
    "Do NOT ask for permission or confirmation and do NOT explain what you plan to do. "
    "Run web search immediately right now and output the complete formatted Markdown briefing "
    "with source links."
)

_BRIEFING_DEFERRAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bdo you want me to\b", re.IGNORECASE),
    re.compile(r"\bwould you like me to\b", re.IGNORECASE),
    re.compile(r"\bshall i\b", re.IGNORECASE),
    re.compile(r"\bshould i (?:go ahead|fetch|search|pull|proceed|start)\b", re.IGNORECASE),
    re.compile(r"\blet me know if you(?:'d| would)? (?:like|want|prefer)\b", re.IGNORECASE),
    re.compile(r"\bplease (?:confirm|specify|clarify|provide)\b", re.IGNORECASE),
    re.compile(r"\b(?:need|require) more (?:details|information|context)\b", re.IGNORECASE),
    re.compile(
        r"\bi (?:cannot|can't|do not|don't) (?:have access to |browse |fetch |search |access )"
        r"(?:live|current|real-?time|the web|the internet)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:cannot|can't|unable to) (?:fetch|pull|access|browse|retrieve) "
        r"(?:live|current|real-?time|today's)?\s*(?:news|stories|articles|web)\b",
        re.IGNORECASE,
    ),
)


def validate_briefing_output(content: str, citations: list[Citation]) -> str | None:
    """Return an error reason if model output is empty or asked confirmation instead of generating a briefing."""
    text = (content or "").strip()
    if not text:
        return "empty briefing content"

    has_heading = bool(re.search(r"(?m)^#{1,4}\s+\S", text))
    has_list = bool(re.search(r"(?m)^\s*(?:[-*]|\d+\.)\s+\S", text))

    if any(pat.search(text) for pat in _BRIEFING_DEFERRAL_PATTERNS) and (
        len(citations) == 0 or (not has_heading and not has_list and len(text) < 1200)
    ):
        return "model asked for confirmation or declined to fetch news"

    if len(citations) == 0 and "?" in text and not has_heading and not has_list and len(text) < 800:
        return "model replied with a question instead of a briefing"

    return None


def build_web_search_payload(
    prompt: str,
    model: str,
    max_results: int = 10,
    max_total_results: int = 100,
    system_prompt: str = BRIEFING_SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Build Chat Completions payload using OpenRouter's openrouter:web_search server tool."""
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "tools": [
            {
                "type": "openrouter:web_search",
                "parameters": {
                    "max_results": max_results,
                    "max_total_results": max_total_results,
                },
            }
        ],
    }


def _candidate_models(model: str) -> list[str]:
    cleaned = model.strip()
    if cleaned.endswith(":free") or cleaned == "openrouter/free":
        return [cleaned, *[m for m in FREE_FALLBACK_MODELS if m != cleaned]]
    return [cleaned]


def _is_retryable_openrouter_error(exc: Exception) -> bool:
    msg = str(exc)
    return any(code in msg for code in ("HTTP 429", "HTTP 502", "HTTP 503", "HTTP 504"))


def _parse_assignments_json(raw_text: str) -> list[dict[str, Any]]:
    """Parse OpenRouter JSON response, salvaging complete items if output was truncated."""
    cleaned_text = _extract_json_object(raw_text)
    try:
        parsed = json.loads(cleaned_text)
        if isinstance(parsed, dict) and isinstance(parsed.get("assignments"), list):
            return [x for x in parsed["assignments"] if isinstance(x, dict)]
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
    except json.JSONDecodeError:
        pass

    # Salvage complete item dicts from truncated JSON array
    decoder = json.JSONDecoder()
    salvaged: list[dict[str, Any]] = []
    idx = 0
    n = len(raw_text)
    while idx < n:
        brace = raw_text.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(raw_text, brace)
        except json.JSONDecodeError:
            idx = brace + 1
            continue
        if isinstance(obj, dict) and {"id", "topic_slug", "topic_label", "sentiment"} <= obj.keys():
            salvaged.append(obj)
            idx = end_idx
        else:
            idx = brace + 1
    return salvaged


def _extract_json_object(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text


async def call_openrouter(
    api_key: str,
    payload: dict[str, Any],
    timeout_seconds: float = 120.0,
) -> dict[str, Any]:
    if not api_key:
        raise OpenRouterError("OR_API_KEY is not configured in .env or environment variables.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8000",
        "X-Title": "The Nashboard",
    }

    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        resp = await client.post(OPENROUTER_CHAT_URL, headers=headers, json=payload)

    if resp.status_code >= 400:
        detail = resp.text[:400]
        raise OpenRouterError(f"OpenRouter HTTP {resp.status_code}: {detail}")

    data = resp.json()
    if "error" in data:
        raise OpenRouterError(f"OpenRouter error: {data['error']}")
    return data


async def generate_web_search_briefing(
    api_key: str,
    prompt: str,
    model: str,
    max_results: int = 10,
    max_total_results: int = 100,
    system_prompt: str = BRIEFING_SYSTEM_PROMPT,
) -> tuple[str, list[Citation]]:
    """Run a news/synthesis prompt through OpenRouter with openrouter:web_search enabled."""
    last_exc: OpenRouterError | None = None
    for candidate in _candidate_models(model):
        base_payload = build_web_search_payload(
            prompt=prompt,
            model=candidate,
            max_results=max_results,
            max_total_results=max_total_results,
            system_prompt=system_prompt,
        )
        prior_bad_reply: str | None = None

        for attempt in range(3):
            payload = dict(base_payload)
            if prior_bad_reply is not None:
                payload["messages"] = [
                    *base_payload["messages"],
                    {"role": "assistant", "content": prior_bad_reply},
                    {"role": "user", "content": _BRIEFING_RETRY_CORRECTION},
                ]

            try:
                data = await call_openrouter(api_key=api_key, payload=payload, timeout_seconds=240.0)
            except OpenRouterError as exc:
                last_exc = exc
                if _is_retryable_openrouter_error(exc):
                    logger.warning(
                        "Web search model %s failed (%s); trying fallback", candidate, exc
                    )
                    break
                raise

            choices = data.get("choices") or []
            if not choices:
                last_exc = OpenRouterError("OpenRouter returned no choices for briefing.")
                continue

            message = choices[0].get("message") or {}
            content = _extract_content_text(message)
            citations = extract_citations(message, content)
            invalid_reason = validate_briefing_output(content, citations)
            if invalid_reason is not None:
                logger.warning(
                    "Briefing from %s rejected on attempt %d (%s); retrying",
                    candidate,
                    attempt + 1,
                    invalid_reason,
                )
                last_exc = OpenRouterError(f"Briefing output rejected ({invalid_reason})")
                prior_bad_reply = content or None
                continue

            return content, citations

    raise last_exc or OpenRouterError("OpenRouter failed to generate briefing.")


_FORBIDDEN_TOPIC_SLUGS = frozenset({"other", "misc", "miscellaneous", "general", "world-news", "news"})


def _parse_topics_json(raw_text: str) -> list[dict[str, str]]:
    """Parse Pass-1 canonical story topics, with truncated JSON salvage."""
    cleaned_text = _extract_json_object(raw_text)
    raw_items: list[dict[str, Any]] = []
    try:
        parsed = json.loads(cleaned_text)
        if isinstance(parsed, dict) and isinstance(parsed.get("topics"), list):
            raw_items = [x for x in parsed["topics"] if isinstance(x, dict)]
        elif isinstance(parsed, list):
            raw_items = [x for x in parsed if isinstance(x, dict)]
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        idx = 0
        n = len(raw_text)
        while idx < n:
            brace = raw_text.find("{", idx)
            if brace == -1:
                break
            try:
                obj, end_idx = decoder.raw_decode(raw_text, brace)
            except json.JSONDecodeError:
                idx = brace + 1
                continue
            if isinstance(obj, dict) and {"topic_slug", "topic_label"} <= obj.keys():
                raw_items.append(obj)
                idx = end_idx
            else:
                idx = brace + 1

    seen_slugs: set[str] = set()
    topics: list[dict[str, str]] = []
    for item in raw_items:
        slug = re.sub(r"[^a-z0-9-]+", "-", str(item.get("topic_slug", "")).lower()).strip("-")
        label = str(item.get("topic_label", "")).strip()[:60]
        desc = str(item.get("description", "")).strip()[:120]
        if not slug or not label or slug in _FORBIDDEN_TOPIC_SLUGS or slug in seen_slugs:
            continue
        seen_slugs.add(slug)
        topics.append({"topic_slug": slug, "topic_label": label, "description": desc})
    return topics


async def _run_json_with_fallbacks(
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    parser,
    max_tokens: int = 8192,
    empty_error_msg: str = "OpenRouter returned no parseable JSON output.",
    allow_fallback: bool = True,
):
    """Execute a structured-JSON OpenRouter call with optional :free model fallback or same-model retries."""
    candidates = _candidate_models(model) if allow_fallback else [model.strip(), model.strip(), model.strip()]
    last_exc: OpenRouterError | None = None
    for attempt_idx, candidate in enumerate(candidates):
        payload: dict[str, Any] = {
            "model": candidate,
            "temperature": 0.1,
            "max_tokens": max_tokens,
            "reasoning": {"enabled": False},
            "response_format": {"type": "json_object"},
            "messages": messages,
        }

        try:
            data = await call_openrouter(api_key=api_key, payload=payload, timeout_seconds=120.0)
        except OpenRouterError as exc:
            if "HTTP 400" in str(exc) or "HTTP 422" in str(exc):
                try:
                    fallback_payload = {
                        k: v
                        for k, v in payload.items()
                        if k not in ("response_format", "reasoning")
                    }
                    data = await call_openrouter(
                        api_key=api_key, payload=fallback_payload, timeout_seconds=120.0
                    )
                except OpenRouterError as retry_exc:
                    last_exc = retry_exc
                    if _is_retryable_openrouter_error(retry_exc):
                        logger.warning(
                            "Model %s failed (%s); %s",
                            candidate,
                            retry_exc,
                            "retrying same model" if not allow_fallback else "trying fallback",
                        )
                        if not allow_fallback and attempt_idx < len(candidates) - 1:
                            await asyncio.sleep(2 * (attempt_idx + 1))
                        continue
                    raise
            elif _is_retryable_openrouter_error(exc):
                last_exc = exc
                logger.warning(
                    "Model %s rate-limited (%s); %s",
                    candidate,
                    exc,
                    "retrying same model" if not allow_fallback else "trying fallback",
                )
                if not allow_fallback and attempt_idx < len(candidates) - 1:
                    await asyncio.sleep(2 * (attempt_idx + 1))
                continue
            else:
                raise

        choices = data.get("choices") or []
        if not choices:
            last_exc = OpenRouterError("OpenRouter returned no choices.")
            continue

        raw_text = _extract_content_text(choices[0].get("message") or {})
        parsed = parser(raw_text)
        if parsed:
            return parsed
        last_exc = OpenRouterError(f"{empty_error_msg} (model={candidate})")
        if not allow_fallback and attempt_idx < len(candidates) - 1:
            await asyncio.sleep(2 * (attempt_idx + 1))

    raise last_exc or OpenRouterError(empty_error_msg)


async def discover_story_topics(
    api_key: str,
    headlines: list[dict[str, Any]],
    model: str,
    existing_topics: list[tuple[str, str]] | None = None,
    allow_fallback: bool = True,
) -> list[dict[str, str]]:
    """Pass 1: Scan all headlines together to identify specific multi-outlet stories."""
    if not headlines:
        return []

    lines = [
        f"- [{h['region']} | {h['outlet_name']}] {h['title']}"
        for h in headlines
    ]

    existing_hint = ""
    if existing_topics:
        pairs = ", ".join(f"{slug} ({label})" for slug, label in existing_topics[:20])
        existing_hint = (
            f"\nExisting active stories from earlier snapshots (reuse exact slugs ONLY if present in these headlines): {pairs}."
        )

    system_msg = (
        "You are a senior international news editor analyzing front-page headlines across global outlets.\n"
        "Identify ALL genuine, specific news stories or tight recurring themes covered by AT LEAST 2 headlines in this list. "
        "Do NOT force a fixed number of topics — emit as few or as many specific stories as actually appear in the headlines "
        "(e.g., 5 on a quiet day or 25 on a busy day).\n"
        "Examples of GOOD specific topics: 'us-iran-conflict', 'china-tunnel-fire', 'pakistan-mine-attack', "
        "'ai-encryption-warning', 'ukraine-russia-war', 'china-space-program', 'us-economy-fed'.\n"
        "FORBIDDEN vague catch-alls: NEVER invent broad region+genre buckets like 'asia-crime', 'world-news', "
        "'europe-news', 'africa-politics', 'general', or 'misc'.\n"
        "IGNORE isolated one-off local human-interest items, single rescues, minor local crimes, or standalone sports/celebrity stories.\n"
        "Return ONLY valid JSON: "
        '{"topics": [{"topic_slug": str, "topic_label": str, "description": str (<= 100 chars)}]}'
        f"{existing_hint}"
    )

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": "\n".join(lines)},
    ]
    return await _run_json_with_fallbacks(
        api_key=api_key,
        model=model,
        messages=messages,
        parser=_parse_topics_json,
        max_tokens=2048,
        empty_error_msg="OpenRouter returned no canonical story topics.",
        allow_fallback=allow_fallback,
    )


async def cluster_and_score_headlines(
    api_key: str,
    headlines: list[dict[str, Any]],
    model: str,
    existing_topics: list[tuple[str, str]] | None = None,
    canonical_topics: list[dict[str, str]] | None = None,
    allow_fallback: bool = True,
) -> list[dict[str, Any]]:
    """Pass 2: Assign each headline strictly to a canonical story (or 'other') and score sentiment."""
    if not headlines:
        return []

    items_for_prompt = [
        {
            "id": h["id"],
            "region": h["region"],
            "outlet": h["outlet_name"],
            "title": h["title"],
        }
        for h in headlines
    ]

    allowed_map: dict[str, str] = {}
    if canonical_topics:
        taxonomy_lines = []
        for idx, t in enumerate(canonical_topics, 1):
            slug = t["topic_slug"]
            label = t["topic_label"]
            desc = t.get("description", "")
            allowed_map[slug] = label
            taxonomy_lines.append(f"{idx}. {slug} | {label}" + (f" — {desc}" if desc else ""))
        taxonomy_block = "\n".join(taxonomy_lines)
        system_msg = (
            "You are an objective media analyst scoring front-page headlines.\n"
            "Allowed canonical stories:\n"
            f"{taxonomy_block}\n\n"
            "Rules:\n"
            "- Assign a headline to one of the exact topic_slug values above ONLY IF it genuinely matches that story's description.\n"
            "- If a headline is an isolated local story, rescue, minor crime, or does NOT clearly fit any story above, "
            'you MUST assign topic_slug: "other" and topic_label: "Unclassified".\n'
            "- NEVER force-fit an unrelated headline into a topic just because it shares a country or continent.\n"
            "- sentiment: float from -1.0 (strongly negative/alarmist/critical) to +1.0 (strongly positive/optimistic/praising), 0.0 is neutral.\n"
            "- framing_note: concise <= 80 char note explaining the outlet's angle.\n"
            'Respond ONLY with valid JSON: {"assignments": [{"id": int, "topic_slug": str, "topic_label": str, "sentiment": float, "framing_note": str}]}'
        )
    else:
        topic_hint = ""
        if existing_topics:
            pairs = ", ".join(f"{slug} ({label})" for slug, label in existing_topics[:25])
            topic_hint = f"\nReuse these existing topic_slug/topic_label pairs whenever an article fits them: {pairs}."
        system_msg = (
            "You are an objective media analyst comparing how global news outlets cover front-page stories. "
            "Group the provided headlines into as many specific canonical news topics as genuinely appear in the headlines (no fixed count) "
            "so that headlines about the same underlying story or theme across different regions share the EXACT same topic_slug and topic_label. "
            'If a headline is an isolated local one-off, assign topic_slug "other" and topic_label "Unclassified". '
            "For EACH headline id, assign:\n"
            "- topic_slug: lowercase kebab-case slug (2-4 words)\n"
            "- topic_label: crisp human-readable title (2-4 words)\n"
            "- sentiment: float from -1.0 (strongly negative/alarmist/critical) to +1.0 (strongly positive/optimistic/praising), 0.0 is strictly neutral\n"
            "- framing_note: concise <= 80 char note explaining the outlet's angle or tone.\n"
            'Respond ONLY with valid JSON matching: {"assignments": [{"id": int, "topic_slug": str, "topic_label": str, "sentiment": float, "framing_note": str}]}'
            f"{topic_hint}"
        )

    user_msg = json.dumps({"headlines": items_for_prompt}, ensure_ascii=False)
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]

    def _parse_and_clean(raw_text: str) -> list[dict[str, Any]]:
        assignments = _parse_assignments_json(raw_text)
        cleaned: list[dict[str, Any]] = []
        for item in assignments:
            try:
                hid = int(item["id"])
                slug = re.sub(r"[^a-z0-9-]+", "-", str(item["topic_slug"]).lower()).strip("-")
                label = str(item["topic_label"]).strip()[:60]
                sentiment = max(-1.0, min(1.0, float(item["sentiment"])))
                note = str(item.get("framing_note", "")).strip()[:140]
                if allowed_map:
                    if slug in allowed_map:
                        label = allowed_map[slug]
                    else:
                        slug = "other"
                        label = "Unclassified"
                if slug and label:
                    cleaned.append(
                        {
                            "id": hid,
                            "topic_slug": slug,
                            "topic_label": label,
                            "sentiment": round(sentiment, 3),
                            "framing_note": note,
                        }
                    )
            except (KeyError, TypeError, ValueError):
                continue
        return cleaned

    return await _run_json_with_fallbacks(
        api_key=api_key,
        model=model,
        messages=messages,
        parser=_parse_and_clean,
        max_tokens=8192,
        empty_error_msg="OpenRouter returned no parseable topic assignments.",
        allow_fallback=allow_fallback,
    )


_VALID_CONSPIRACY_VERDICTS = frozenset({"strengthened", "weakened", "unchanged", "emerging"})


def _sanitize_conspiracy_theory_item(item: dict[str, Any]) -> dict[str, Any] | None:
    try:
        raw_slug = str(item.get("theory_slug") or item.get("slug") or "")
        slug = re.sub(r"[^a-z0-9-]+", "-", raw_slug.lower()).strip("-")[:80]
        title = str(item.get("title") or "").strip()[:80]
        likelihood = float(item.get("likelihood_pct", 0.0))
    except (TypeError, ValueError):
        return None
    if not slug or not title:
        return None
    likelihood = max(0.0, min(100.0, likelihood))
    raw_verdict = str(item.get("verdict") or "emerging").strip().lower()
    verdict = raw_verdict if raw_verdict in _VALID_CONSPIRACY_VERDICTS else "unchanged"
    evidence_note = str(item.get("evidence_note") or "").strip()[:400]
    endgame_summary = str(item.get("endgame_summary") or "").strip()[:400]
    raw_warnings = item.get("early_warnings")
    warnings: list[str] = []
    if isinstance(raw_warnings, list):
        for w in raw_warnings:
            text = str(w or "").strip()[:240]
            if text:
                warnings.append(text)
            if len(warnings) >= 5:
                break
    return {
        "theory_slug": slug,
        "title": title,
        "likelihood_pct": likelihood,
        "verdict": verdict,
        "evidence_note": evidence_note,
        "endgame_summary": endgame_summary,
        "early_warnings": warnings,
        "is_primary": bool(item.get("is_primary", False)),
    }


def _parse_conspiracy_crosscheck_json(raw_text: str) -> dict[str, Any] | None:
    """Parse Stage-2 competing theory cross-check JSON, salvaging complete dicts on truncation."""
    cleaned_text = _extract_json_object(raw_text)
    cross_check_summary = ""
    primary_slug = ""
    raw_items: list[dict[str, Any]] = []

    try:
        parsed = json.loads(cleaned_text)
        if isinstance(parsed, dict):
            cross_check_summary = str(parsed.get("cross_check_summary") or "").strip()[:1000]
            raw_primary = str(parsed.get("primary_theory_slug") or "")
            primary_slug = re.sub(r"[^a-z0-9-]+", "-", raw_primary.lower()).strip("-")[:80]
            if isinstance(parsed.get("theories"), list):
                raw_items = [x for x in parsed["theories"] if isinstance(x, dict)]
        elif isinstance(parsed, list):
            raw_items = [x for x in parsed if isinstance(x, dict)]
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        idx = 0
        n = len(raw_text)
        while idx < n:
            brace = raw_text.find("{", idx)
            if brace == -1:
                break
            try:
                obj, end_idx = decoder.raw_decode(raw_text, brace)
            except json.JSONDecodeError:
                idx = brace + 1
                continue
            if (
                isinstance(obj, dict)
                and ("theory_slug" in obj or "slug" in obj)
                and "title" in obj
                and "likelihood_pct" in obj
            ):
                raw_items.append(obj)
                idx = end_idx
            else:
                idx = brace + 1

    theories: list[dict[str, Any]] = []
    for item in raw_items:
        cleaned = _sanitize_conspiracy_theory_item(item)
        if cleaned is not None:
            theories.append(cleaned)

    if not theories:
        return None

    if not primary_slug:
        flagged = next((t["theory_slug"] for t in theories if t["is_primary"]), "")
        primary_slug = flagged or theories[0]["theory_slug"]

    return {
        "cross_check_summary": cross_check_summary,
        "primary_theory_slug": primary_slug,
        "theories": theories,
    }


async def evaluate_conspiracy_theories(
    api_key: str,
    model: str,
    edition_date: str,
    dossier_markdown: str,
    existing_theories: list[dict[str, Any]],
    max_tracked_theories: int = 5,
    allow_fallback: bool = True,
) -> dict[str, Any]:
    """Stage 2: Extract & cross-check competing macro-theories and assign relative likelihoods summing to 100."""
    cap = max(1, min(10, int(max_tracked_theories)))

    if not existing_theories:
        instructions = (
            f"This is the inaugural edition ({edition_date}). There are no prior tracked theories yet.\n"
            f"Extract the dossier's PRIMARY endgame hypothesis (`is_primary: true`) plus 2–3 distinct, "
            f"plausible RIVAL macro-endgame hypotheses consistent with subsets of the same signals "
            f"(3–4 total, never more than {cap}).\n"
            "Assign each theory a relative `likelihood_pct` summing to 100 (representing competing "
            "narrative plausibility within this fictional analytical simulation), set `verdict` to "
            '"emerging", and include concrete `early_warnings` indicators for future weekly cross-checks.'
        )
        prior_block = "None (first edition)."
    else:
        prior_block = json.dumps(existing_theories[:cap], ensure_ascii=False, indent=2)
        instructions = (
            f"Cross-check ALL previously tracked competing theories and their early-warning indicators "
            f"against the new {edition_date} dossier signals.\n"
            "Rules:\n"
            "- Reuse the EXACT `theory_slug` for any continuing theory.\n"
            "- Update each theory's `likelihood_pct` based on whether the new week's real headlines "
            "confirm, weaken, or leave unchanged its causal chain and early-warning indicators.\n"
            "- Introduce a genuinely new theory ONLY if this week's dossier establishes a distinct "
            "macro-endgame hypothesis not covered by existing slugs.\n"
            f"- Return AT MOST {cap} active competing theories whose `likelihood_pct` values sum to 100. "
            "If you add a new theory when already at the cap, drop the weakest theory.\n"
            "- Set `verdict` to one of: 'strengthened', 'weakened', 'unchanged', or 'emerging' (new only).\n"
            "- Write a concise `evidence_note` explaining specifically how this week's signals affected each theory.\n"
            "- Set `is_primary: true` on the single theory best matching this week's dossier."
        )

    system_msg = (
        "You are an analytical systems theorist scoring competing macro-endgame hypotheses for a "
        "fictional sci-fi worldbuilding OSINT tracker. Stay sober, concise, and institutional.\n"
        f"{instructions}\n\n"
        "Respond ONLY with valid JSON matching this exact schema:\n"
        "{\n"
        '  "cross_check_summary": "2-3 sentence synthesis of how this week shifted the competing theories",\n'
        '  "primary_theory_slug": "kebab-case-slug",\n'
        '  "theories": [\n'
        "    {\n"
        '      "theory_slug": "kebab-case-slug",\n'
        '      "title": "Concise Title (<= 60 chars)",\n'
        '      "likelihood_pct": 35.0,\n'
        '      "verdict": "strengthened" | "weakened" | "unchanged" | "emerging",\n'
        '      "evidence_note": "How this week\'s signals confirm or weaken this theory (<= 300 chars)",\n'
        '      "endgame_summary": "1-2 sentence 2-10y strategic endgame thesis (<= 300 chars)",\n'
        '      "early_warnings": ["Concrete near-term indicator 1", "Indicator 2"],\n'
        '      "is_primary": true\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    user_msg = (
        f"PREVIOUSLY TRACKED THEORIES:\n{prior_block}\n\n"
        f"NEW WEEKLY DOSSIER ({edition_date}):\n{dossier_markdown[:18000]}"
    )

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]

    return await _run_json_with_fallbacks(
        api_key=api_key,
        model=model,
        messages=messages,
        parser=_parse_conspiracy_crosscheck_json,
        max_tokens=8192,
        empty_error_msg="OpenRouter returned no parseable competing theory cross-check.",
        allow_fallback=allow_fallback,
    )
