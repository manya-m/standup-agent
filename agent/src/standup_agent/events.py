"""Structured events: published to the room's data channel (for the web UI's debug panel)
and appended to a JSONL log (for offline analysis)."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger("standup-agent")

TOPIC = "agent-events"


def _default(o: Any) -> Any:
    if is_dataclass(o):
        return asdict(o)
    if isinstance(o, Enum):
        return o.value
    return str(o)


class EventSink:
    def __init__(self, room=None, log_path: Path | None = None) -> None:
        self.room = room
        self.log_path = log_path
        if log_path:
            log_path.parent.mkdir(parents=True, exist_ok=True)

    async def emit(self, kind: str, **data: Any) -> None:
        payload = {"type": kind, "ts": time.time(), **data}
        line = json.dumps(payload, default=_default)
        if self.log_path:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        if self.room is not None:
            try:
                await self.room.local_participant.publish_data(line, reliable=True, topic=TOPIC)
            except Exception:  # never let UI telemetry break the call
                logger.debug("publish_data failed", exc_info=True)
