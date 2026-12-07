"""Runtime configuration, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_list(name: str, default: str) -> list[str]:
    return [s.strip().lower() for s in os.getenv(name, default).split(",") if s.strip()]


@dataclass(frozen=True)
class AgentConfig:
    # Who the agent represents. It always identifies itself as an AI proxy.
    owner_name: str = field(default_factory=lambda: os.getenv("OWNER_NAME", "Manya"))
    # Names people might use to address the agent (lower-case).
    aliases: list[str] = field(
        default_factory=lambda: _env_list("AGENT_ALIASES", "manya,proxy")
    )
    notes_path: Path = field(
        default_factory=lambda: Path(os.getenv("OWNER_NOTES", "context/notes.md"))
    )

    # Models: a fast one for the per-utterance decision, a stronger one for replies.
    classifier_model: str = field(
        default_factory=lambda: os.getenv("CLASSIFIER_MODEL", "claude-haiku-5-5")
    )
    reply_model: str = field(default_factory=lambda: os.getenv("REPLY_MODEL", "claude-sonnet-5-5"))

    # Policy: "smart" (our turn policy) or "naive" (reply after any pause) for A/B demos.
    policy: str = field(default_factory=lambda: os.getenv("TURN_POLICY", "smart"))

    cartesia_voice: str | None = field(default_factory=lambda: os.getenv("CARTESIA_VOICE_ID"))

    @property
    def agent_display_name(self) -> str:
        return f"{self.owner_name}'s AI proxy"

    def load_notes(self) -> str:
        try:
            return self.notes_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return "(no notes provided)"
