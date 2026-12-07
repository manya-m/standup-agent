"""Rolling, speaker-attributed transcript of the call."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

AGENT_SPEAKER = "__agent__"


@dataclass(frozen=True)
class Utterance:
    speaker: str  # participant display name, or AGENT_SPEAKER
    text: str
    start: float  # seconds (monotonic or relative to call start)
    end: float

    @property
    def is_agent(self) -> bool:
        return self.speaker == AGENT_SPEAKER


class Transcript:
    """Keeps the last N utterances, ordered by end time."""

    def __init__(self, max_utterances: int = 200) -> None:
        self._items: deque[Utterance] = deque(maxlen=max_utterances)

    def add(self, utt: Utterance) -> None:
        self._items.append(utt)

    def __len__(self) -> int:
        return len(self._items)

    def all(self) -> list[Utterance]:
        return list(self._items)

    def last(self) -> Utterance | None:
        return self._items[-1] if self._items else None

    def last_human(self) -> Utterance | None:
        for u in reversed(self._items):
            if not u.is_agent:
                return u
        return None

    def last_agent_end(self) -> float | None:
        for u in reversed(self._items):
            if u.is_agent:
                return u.end
        return None

    def window(self, n: int = 12) -> list[Utterance]:
        return list(self._items)[-n:]

    def format(self, agent_name: str, n: int = 12) -> str:
        lines = []
        for u in self.window(n):
            who = agent_name if u.is_agent else u.speaker
            lines.append(f"[{who}]: {u.text}")
        return "\n".join(lines)
