import json
import re
from typing import Any

import httpx

from app.models import Citation

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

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


def build_web_search_payload(prompt: str, model: str) -> dict[str, Any]:
    """Build Chat Completions payload using OpenRouter's openrouter:web_search server tool."""
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "tools": [
            {
                "type": "openrouter:web_search",
                "parameters": {
                    "max_results": 5,
                    "max_total_results": 20,
                },
            }
        ],
    }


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
) -> tuple[str, list[Citation]]:
    """Run the daily news prompt through OpenRouter with openrouter:web_search enabled."""
    payload = build_web_search_payload(prompt=prompt, model=model)
    data = await call_openrouter(api_key=api_key, payload=payload, timeout_seconds=150.0)

    choices = data.get("choices") or []
    if not choices:
        raise OpenRouterError("OpenRouter returned no choices for briefing.")

    message = choices[0].get("message") or {}
    content = _extract_content_text(message)
    if not content:
        raise OpenRouterError("OpenRouter returned empty briefing content.")

    citations = extract_citations(message, content)
    return content, citations


async def cluster_and_score_headlines(
    api_key: str,
    headlines: list[dict[str, Any]],
    model: str,
) -> list[dict[str, Any]]:
    """Cluster front-page headlines into shared global topics and score per-outlet sentiment."""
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

    system_msg = (
        "You are an objective media analyst comparing how global news outlets cover front-page stories. "
        "Group the provided headlines into 8 to 14 canonical news topics (e.g. 'us-economy-fed', 'ukraine-war', "
        "'middle-east-conflict', 'ai-tech-regulation', 'china-trade-tariffs', 'european-politics', 'climate-energy', etc.) "
        "so that headlines about the same underlying story or theme across different regions share the EXACT same topic_slug and topic_label. "
        "For EACH headline id, assign:\n"
        "- topic_slug: lowercase kebab-case slug (2-4 words)\n"
        "- topic_label: crisp human-readable title (2-4 words)\n"
        "- sentiment: float from -1.0 (strongly negative/alarmist/critical) to +1.0 (strongly positive/optimistic/praising), 0.0 is strictly neutral\n"
        "- framing_note: concise <= 120 char note explaining the outlet's angle or tone.\n"
        "Respond ONLY with valid JSON matching: {\"assignments\": [{\"id\": int, \"topic_slug\": str, \"topic_label\": str, \"sentiment\": float, \"framing_note\": str}]}"
    )

    user_msg = json.dumps({"headlines": items_for_prompt}, ensure_ascii=False)

    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
    }

    try:
        data = await call_openrouter(api_key=api_key, payload=payload, timeout_seconds=120.0)
    except OpenRouterError as exc:
        # Some free/reasoning models (e.g. nemotron-3-ultra) do not accept response_format
        if "HTTP 400" in str(exc) or "HTTP 422" in str(exc):
            fallback_payload = {k: v for k, v in payload.items() if k != "response_format"}
            data = await call_openrouter(
                api_key=api_key, payload=fallback_payload, timeout_seconds=120.0
            )
        else:
            raise

    choices = data.get("choices") or []
    if not choices:
        raise OpenRouterError("OpenRouter returned no choices for headline clustering.")

    raw_text = _extract_content_text(choices[0].get("message") or {})
    parsed = json.loads(_extract_json_object(raw_text))
    assignments = parsed.get("assignments") or []

    cleaned: list[dict[str, Any]] = []
    for item in assignments:
        try:
            hid = int(item["id"])
            slug = re.sub(r"[^a-z0-9-]+", "-", str(item["topic_slug"]).lower()).strip("-")
            label = str(item["topic_label"]).strip()[:60]
            sentiment = max(-1.0, min(1.0, float(item["sentiment"])))
            note = str(item.get("framing_note", "")).strip()[:140]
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
