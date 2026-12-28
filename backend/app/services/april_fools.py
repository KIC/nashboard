import re
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any

from app.models import Citation

APRIL_FOOLS_MONTH = 4
APRIL_FOOLS_DAY = 1

APRIL_FOOLS_SQL_DATE_CLAUSE = "NOT LIKE '%-04-01'"

APRIL_FOOLS_RULE_PROMPT = (
    "Never include any news, article, announcement, rumor, or event published on April 1 "
    "(any year), and never include April Fools' jokes, hoaxes, pranks, or satire. "
    "If April 1 falls inside the requested date window, strictly exclude all items published "
    "on April 1 and cite only items published on other dates."
)

_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")
_BULLET_RE = re.compile(r"^\s*(?:[-*]|\d+\.)\s+")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+")

_APRIL_FIRST_URL_PATTERNS: tuple[re.Pattern[str], ...] = (
    # /2027/04/01/ or /2027/4/1/
    re.compile(r"/(?:19|20)\d{2}/0?4/0?1(?:$|[/\-_?#&.,])"),
    # 2027-04-01 or 2027-4-1 (with delimiter boundaries)
    re.compile(r"(?:^|[/\-_?=])(?:19|20)\d{2}-0?4-0?1(?:$|[/\-_?#&.,]|T\d{2})"),
    # 20270401 (with delimiter boundaries)
    re.compile(r"(?:^|[/\-_?=])(?:19|20)\d{2}0401(?:$|[/\-_?#&.,]|T\d{2})"),
    # /2027/apr/01/ or /2027/april/1/
    re.compile(r"/(?:19|20)\d{2}/apr(?:il)?/0?1(?:$|[/\-_?#&.,])", re.IGNORECASE),
    # 01-apr-2027 or 1_april_2027
    re.compile(r"(?:^|[/\-_?=])0?1[-_]apr(?:il)?[-_](?:19|20)\d{2}(?:$|[/\-_?#&.,])", re.IGNORECASE),
    # apr-01-2027 or april_1_2027
    re.compile(r"(?:^|[/\-_?=])apr(?:il)?[-_]0?1[-_](?:19|20)\d{2}(?:$|[/\-_?#&.,])", re.IGNORECASE),
)


def is_april_fools_date(value: date | datetime | str | None) -> bool:
    """Return True if value represents April 1st (any year)."""
    if value is None:
        return False
    if isinstance(value, datetime):
        if value.month == APRIL_FOOLS_MONTH and value.day == APRIL_FOOLS_DAY:
            return True
        if value.tzinfo is not None:
            utc_dt = value.astimezone(UTC)
            return utc_dt.month == APRIL_FOOLS_MONTH and utc_dt.day == APRIL_FOOLS_DAY
        return False
    if isinstance(value, date):
        return value.month == APRIL_FOOLS_MONTH and value.day == APRIL_FOOLS_DAY

    raw = str(value).strip()
    if not raw:
        return False
    if len(raw) >= 10 and re.match(r"^\d{4}-\d{2}-\d{2}", raw) and raw[5:10] == "04-01":
        return True
    try:
        dt = datetime.fromisoformat(raw)
        return is_april_fools_date(dt)
    except ValueError:
        pass
    try:
        d = date.fromisoformat(raw[:10])
        return is_april_fools_date(d)
    except ValueError:
        return False


def is_april_fools_entry(entry: Any, parsed_utc_dt: datetime) -> bool:
    """Return True if an RSS entry was published on April 1st in UTC or source-local time."""
    if is_april_fools_date(parsed_utc_dt):
        return True
    for key in ("published", "updated"):
        raw = entry.get(key) if isinstance(entry, dict) or hasattr(entry, "get") else None
        if not raw:
            continue
        try:
            dt = parsedate_to_datetime(str(raw))
            if dt.month == APRIL_FOOLS_MONTH and dt.day == APRIL_FOOLS_DAY:
                return True
        except (TypeError, ValueError):
            pass
    for key in ("published_parsed", "updated_parsed"):
        st = entry.get(key) if isinstance(entry, dict) or hasattr(entry, "get") else None
        if st and len(st) >= 3:
            try:
                if int(st[1]) == APRIL_FOOLS_MONTH and int(st[2]) == APRIL_FOOLS_DAY:
                    return True
            except (TypeError, ValueError):
                pass
    return False


def is_date_window_touching_april_first(start_iso: str, end_iso: str) -> bool:
    """Return True if any calendar date between start_iso and end_iso (inclusive) is April 1st."""
    try:
        start_d = date.fromisoformat(start_iso)
        end_d = date.fromisoformat(end_iso)
    except ValueError:
        return False
    if end_d < start_d:
        start_d, end_d = end_d, start_d
    # Guard against arbitrarily huge ranges
    if (end_d - start_d).days > 400:
        return True
    cur = start_d
    while cur <= end_d:
        if cur.month == APRIL_FOOLS_MONTH and cur.day == APRIL_FOOLS_DAY:
            return True
        cur += timedelta(days=1)
    return False


def is_april_fools_url(url: str) -> bool:
    """Return True if a URL encodes an April 1st publication date."""
    text = (url or "").strip()
    if not text:
        return False
    return any(pat.search(text) for pat in _APRIL_FIRST_URL_PATTERNS)


def _line_has_april_fools_url(line: str) -> bool:
    for match in _URL_RE.findall(line):
        cleaned = match.rstrip(".,;:!?")
        if is_april_fools_url(cleaned):
            return True
    return False


def strip_april_fools_content(
    content_markdown: str,
    citations: list[Citation],
) -> tuple[str, list[Citation], list[str]]:
    """Strip citations and Markdown items referencing April 1st URLs.

    Returns (filtered_markdown, filtered_citations, removed_urls).
    """
    removed_urls: list[str] = []
    seen_removed: set[str] = set()

    def _record_removed(url: str) -> None:
        if url not in seen_removed:
            seen_removed.add(url)
            removed_urls.append(url)

    filtered_citations: list[Citation] = []
    for c in citations:
        if is_april_fools_url(c.url):
            _record_removed(c.url)
            continue
        filtered_citations.append(c)

    if not content_markdown:
        return content_markdown, filtered_citations, removed_urls

    lines = content_markdown.splitlines()
    kept_lines: list[str] = []
    skipping_indented_continuation = False

    for line in lines:
        if skipping_indented_continuation:
            if not line.strip():
                skipping_indented_continuation = False
                kept_lines.append(line)
                continue
            if line[0].isspace() and not _BULLET_RE.match(line) and not _HEADING_RE.match(line):
                continue
            skipping_indented_continuation = False

        if not _HEADING_RE.match(line) and _line_has_april_fools_url(line):
            for match in _URL_RE.findall(line):
                cleaned = match.rstrip(".,;:!?")
                if is_april_fools_url(cleaned):
                    _record_removed(cleaned)
            if _BULLET_RE.match(line):
                skipping_indented_continuation = True
            continue

        kept_lines.append(line)

    cleaned_md = "\n".join(kept_lines)
    cleaned_md = re.sub(r"\n{3,}", "\n\n", cleaned_md).strip()
    return cleaned_md, filtered_citations, removed_urls
