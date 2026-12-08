import gzip
import threading
from dataclasses import dataclass
from typing import Any

from fastapi import Response
from pydantic import BaseModel


@dataclass(frozen=True, slots=True)
class CachedJsonPayload:
    """Pre-serialized JSON bytes with optional pre-compressed gzip bytes."""

    raw_bytes: bytes
    gzip_bytes: bytes | None


def encode_json_payload(model: BaseModel, *, gzip_min_bytes: int = 1000) -> CachedJsonPayload:
    """Serialize a Pydantic model once and pre-compress with gzip if large enough."""
    raw = model.model_dump_json().encode("utf-8")
    gz = gzip.compress(raw, compresslevel=5) if len(raw) >= gzip_min_bytes else None
    return CachedJsonPayload(raw_bytes=raw, gzip_bytes=gz)


def build_cached_json_response(
    payload: CachedJsonPayload,
    accept_encoding: str | None,
) -> Response:
    """Return a FastAPI Response serving pre-compressed gzip bytes when accepted."""
    if payload.gzip_bytes is not None and "gzip" in (accept_encoding or "").lower():
        return Response(
            content=payload.gzip_bytes,
            media_type="application/json",
            headers={
                "Content-Encoding": "gzip",
                "Vary": "Accept-Encoding",
            },
        )
    return Response(
        content=payload.raw_bytes,
        media_type="application/json",
        headers={"Vary": "Accept-Encoding"},
    )


class BoundedPayloadCache:
    """Thread-safe bounded FIFO cache for pre-serialized HTTP payloads."""

    def __init__(self, max_size: int = 64) -> None:
        self._max_size = max(1, max_size)
        self._lock = threading.Lock()
        self._items: dict[tuple[Any, ...], CachedJsonPayload] = {}

    def get(self, key: tuple[Any, ...]) -> CachedJsonPayload | None:
        with self._lock:
            return self._items.get(key)

    def set(self, key: tuple[Any, ...], payload: CachedJsonPayload) -> None:
        with self._lock:
            if key not in self._items and len(self._items) >= self._max_size:
                self._items.pop(next(iter(self._items)))
            self._items[key] = payload

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
