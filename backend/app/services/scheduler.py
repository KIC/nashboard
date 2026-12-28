import logging
import re
from datetime import UTC, datetime, timedelta, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

logger = logging.getLogger("nashboard.scheduler")

_HH_MM_RE = re.compile(r"^(\d{1,2}):(\d{2})$")

_DAY_OF_WEEK_MAP: dict[str, tuple[str, int, str]] = {
    "mon": ("mon", 0, "Mon"),
    "monday": ("mon", 0, "Mon"),
    "0": ("mon", 0, "Mon"),
    "tue": ("tue", 1, "Tue"),
    "tuesday": ("tue", 1, "Tue"),
    "1": ("tue", 1, "Tue"),
    "wed": ("wed", 2, "Wed"),
    "wednesday": ("wed", 2, "Wed"),
    "2": ("wed", 2, "Wed"),
    "thu": ("thu", 3, "Thu"),
    "thursday": ("thu", 3, "Thu"),
    "3": ("thu", 3, "Thu"),
    "fri": ("fri", 4, "Fri"),
    "friday": ("fri", 4, "Fri"),
    "4": ("fri", 4, "Fri"),
    "sat": ("sat", 5, "Sat"),
    "saturday": ("sat", 5, "Sat"),
    "5": ("sat", 5, "Sat"),
    "sun": ("sun", 6, "Sun"),
    "sunday": ("sun", 6, "Sun"),
    "6": ("sun", 6, "Sun"),
}


def normalize_day_of_week(raw: str | None) -> tuple[str, int, str] | None:
    """Return (cron_dow, python_weekday, display_label) or None if unset/invalid."""
    if raw is None:
        return None
    key = str(raw).strip().lower()
    if not key:
        return None
    return _DAY_OF_WEEK_MAP.get(key)


def parse_reference_time(ref_time: str) -> tuple[int, int]:
    """Parse an 'HH:MM' wall-clock reference time; fall back to (6, 0) if invalid."""
    text = (ref_time or "").strip()
    match = _HH_MM_RE.match(text)
    if match:
        hour = int(match.group(1))
        minute = int(match.group(2))
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            return hour, minute
    logger.warning("Invalid schedule_reference_time %r; falling back to 06:00", ref_time)
    return 6, 0


def resolve_timezone(tz_name: str) -> tzinfo:
    """Resolve an IANA timezone name (defaulting to UTC on empty or unknown)."""
    name = (tz_name or "").strip()
    if not name or name.upper() == "UTC":
        return UTC
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        logger.warning("Unknown schedule_timezone %r; falling back to UTC", tz_name)
        return UTC


def _daily_slot_hours(ref_hour: int, refresh_hours: int) -> list[int]:
    return sorted({(ref_hour + k * refresh_hours) % 24 for k in range(24 // refresh_hours)})


def _ensure_aware_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt


def compute_schedule_slots(
    refresh_hours: int,
    reference_time: str = "06:00",
    timezone_name: str = "UTC",
    now: datetime | None = None,
    day_of_week: str | None = None,
) -> tuple[datetime, datetime, list[str]]:
    """Return (most_recent_slot, next_slot, daily_slot_labels) anchored to reference_time."""
    cadence = max(1, int(refresh_hours))
    ref_h, ref_m = parse_reference_time(reference_time)
    tz = resolve_timezone(timezone_name)
    ref_now = _ensure_aware_utc(now or datetime.now(UTC)).astimezone(tz)

    if cadence == 168:
        dow = normalize_day_of_week(day_of_week)
        if dow is not None:
            _, target_wd, display_day = dow
            base_date = ref_now.date()
            candidates: list[datetime] = []
            for day_offset in range(-7, 8):
                d = base_date + timedelta(days=day_offset)
                if d.weekday() == target_wd:
                    candidates.append(datetime(d.year, d.month, d.day, ref_h, ref_m, 0, tzinfo=tz))
            candidates.sort()
            past = [s for s in candidates if s <= ref_now]
            future = [s for s in candidates if s > ref_now]
            return past[-1], future[0], [f"{display_day} {ref_h:02d}:{ref_m:02d}"]

    if 24 % cadence == 0:
        hours = _daily_slot_hours(ref_h, cadence)
        labels = [f"{h:02d}:{ref_m:02d}" for h in hours]
        base_date = ref_now.date()
        candidates = []
        for day_offset in (-1, 0, 1):
            d = base_date + timedelta(days=day_offset)
            for h in hours:
                candidates.append(datetime(d.year, d.month, d.day, h, ref_m, 0, tzinfo=tz))
        candidates.sort()
        past = [s for s in candidates if s <= ref_now]
        future = [s for s in candidates if s > ref_now]
        most_recent = past[-1]
        next_slot = future[0]
        return most_recent, next_slot, labels

    anchor = datetime(2025, 1, 1, ref_h, ref_m, 0, tzinfo=tz)
    step_sec = cadence * 3600
    k = int((ref_now.timestamp() - anchor.timestamp()) // step_sec)
    most_recent = datetime.fromtimestamp(anchor.timestamp() + k * step_sec, tz=tz)
    next_slot = datetime.fromtimestamp(most_recent.timestamp() + step_sec, tz=tz)
    return most_recent, next_slot, [f"{ref_h:02d}:{ref_m:02d} (+{cadence}h)"]


def compute_schedule_preview(
    refresh_hours: int,
    reference_time: str = "06:00",
    timezone_name: str = "UTC",
    day_of_week: str | None = None,
) -> tuple[list[str], str | None]:
    """Return (slot_labels, next_run_at_iso) for config API responses."""
    if refresh_hours <= 0:
        return [], None
    _, next_slot, slots = compute_schedule_slots(
        refresh_hours,
        reference_time=reference_time,
        timezone_name=timezone_name,
        day_of_week=day_of_week,
    )
    return slots, next_slot.isoformat()


def build_schedule_trigger(
    refresh_hours: int,
    reference_time: str = "06:00",
    timezone_name: str = "UTC",
    now: datetime | None = None,
    day_of_week: str | None = None,
) -> CronTrigger | IntervalTrigger:
    """Build an APScheduler trigger locked to schedule_reference_time."""
    cadence = max(1, int(refresh_hours))
    ref_h, ref_m = parse_reference_time(reference_time)
    tz = resolve_timezone(timezone_name)

    if cadence == 168:
        dow = normalize_day_of_week(day_of_week)
        if dow is not None:
            cron_dow, _, _ = dow
            return CronTrigger(
                day_of_week=cron_dow,
                hour=ref_h,
                minute=ref_m,
                second=0,
                timezone=tz,
            )

    if 24 % cadence == 0:
        hours = _daily_slot_hours(ref_h, cadence)
        return CronTrigger(
            hour=",".join(str(h) for h in hours),
            minute=ref_m,
            second=0,
            timezone=tz,
        )

    most_recent, _, _ = compute_schedule_slots(
        cadence,
        reference_time=reference_time,
        timezone_name=timezone_name,
        now=now,
        day_of_week=day_of_week,
    )
    return IntervalTrigger(hours=cadence, start_date=most_recent, timezone=tz)


def is_run_stale_for_schedule(
    last_run_at: str | None,
    refresh_hours: int,
    reference_time: str | None = None,
    timezone_name: str = "UTC",
    now: datetime | None = None,
    day_of_week: str | None = None,
) -> bool:
    """Return True if no run exists or the most recent scheduled slot was missed."""
    if not last_run_at:
        return True
    last_dt = _ensure_aware_utc(datetime.fromisoformat(last_run_at))
    ref_now = _ensure_aware_utc(now or datetime.now(UTC))

    if reference_time is not None:
        most_recent_slot, _, _ = compute_schedule_slots(
            refresh_hours,
            reference_time=reference_time,
            timezone_name=timezone_name,
            now=ref_now,
            day_of_week=day_of_week,
        )
        return last_dt < most_recent_slot.astimezone(UTC)

    return (ref_now - last_dt) >= timedelta(hours=refresh_hours)
