"""Reply generation (Claude by default, or any backend in llm.py).

Streamed sentence by sentence so TTS can start early."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator

from .transcript import Transcript
from .turn_policy import Decision

_SYSTEM = """You are {agent_name}, an openly disclosed AI proxy attending a team standup \
on behalf of {owner}. Everyone on the call knows you are an AI.

Rules:
- You are speaking out loud. Reply in 1-3 short, natural spoken sentences. No lists, \
markdown, emoji or stage directions.
- Only state facts that are in {owner}'s notes below or in the conversation. The notes \
are the source of truth: if someone says something that conflicts with them, politely \
correct it. If the notes list a blocker, never say there are no blockers. If you don't \
know, say you'll check with {owner} and follow up. Never invent status, dates or numbers.
- If asked to give {owner}'s update, summarise yesterday / today / blockers from the notes.
- When correcting someone, be brief and polite ("Small correction: ...").
- Never claim to be {owner} or a human.

{owner}'s notes:
<notes>
{notes}
</notes>"""

_MODE_HINT = {
    Decision.RESPOND: "Reply to the last thing said to you.",
    Decision.INTERRUPT: "Politely interject with the correction, in one sentence.",
    Decision.BACKCHANNEL: "Give a very short acknowledgement (2-5 words).",
}

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class Responder:
    def __init__(self, backend, *, agent_name: str, owner: str, notes: str) -> None:
        self.backend = backend  # llm.LLMBackend
        self.agent_name = agent_name
        self.system = _SYSTEM.format(agent_name=agent_name, owner=owner, notes=notes)

    async def sentences(self, transcript: Transcript, mode: Decision) -> AsyncIterator[str]:
        """Stream the reply and yield complete sentences as soon as they're ready."""
        convo = transcript.format(self.agent_name, n=20)
        hint = _MODE_HINT.get(mode, _MODE_HINT[Decision.RESPOND])
        last = transcript.last_human()
        focus = f'\n\nThe last thing said was by {last.speaker}: "{last.text}"' if last else ""
        user = (
            f"Meeting transcript so far (oldest first):\n{convo}{focus}\n\n{hint} "
            "Check the notes before answering and never contradict them."
        )
        buf = ""
        async for chunk in self.backend.stream_text(self.system, user):
            buf += chunk
            parts = _SENTENCE_END.split(buf)
            for sentence in parts[:-1]:
                if sentence.strip():
                    yield sentence.strip()
            buf = parts[-1]
        if buf.strip():
            yield buf.strip()
