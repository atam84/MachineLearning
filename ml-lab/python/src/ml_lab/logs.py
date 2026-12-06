"""Journaux JSONL : un événement JSON par ligne (ts, level, step, event, champs libres)."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from typing import Any, TextIO


def utc_now() -> str:
    """Horodatage UTC à la seconde, ex. ``2026-12-06T16:10:05Z``."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_event(
    stream: TextIO | None,
    level: str,
    step: str,
    event: str,
    **fields: Any,
) -> dict[str, Any]:
    """Écrit un événement sur ``stream`` (stderr par défaut) et le retourne.

    Les champs à ``None`` sont conservés (ex. ``id: null`` pour une ligne sans identifiant).
    """
    record: dict[str, Any] = {"ts": utc_now(), "level": level, "step": step, "event": event}
    record.update(fields)
    out = stream if stream is not None else sys.stderr
    out.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"), default=str) + "\n")
    out.flush()
    return record
