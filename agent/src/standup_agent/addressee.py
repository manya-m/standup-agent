"""Addressee detection: who is the latest utterance meant for?

Three implementations share one interface:

* RuleAddressee   - instant keyword/heuristic rules (no API call).
* LLMAddressee    - Claude Haiku with a strict JSON schema.
* HybridAddressee - rules first; only calls the LLM when the rules are unsure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Protocol

from .transcript import Transcript, Utterance

Target = Literal["agent", "other", "group"]


@dataclass(frozen=True)
class AddresseeResult:
    target: Target
    confidence: float  # 0..1
    needs_response: bool  # does the utterance expect a spoken reply from its target?
    correction_needed: bool = False  # someone stated something about the owner's work that
    # contradicts the owner's notes, so the agent may want to interject
    reason: str = ""
    source: str = "rules"  # "rules" | "llm"


class AddresseeDetector(Protocol):
    async def classify(self, transcript: Transcript, latest: Utterance) -> AddresseeResult: ...


# --------------------------------------------------------------------------- rules

_QUESTION_RE = re.compile(
    r"\?\s*$|^(what|how|when|why|who|where|which|can|could|would|will|did|do|does|is|are|any)\b",
    re.I,
)
_HANDOFF_RE = re.compile(
    r"\b(you'?re up|your turn|go ahead|over to you|what about you|how about you|you next)\b", re.I
)
# "Rahul, ..." / "Hey, Rahul." / "Okay. Raul, did you..." -> a name used to address someone.
# STT capitalises names, so a capitalised word in vocative position is a strong cue even
# when that person isn't (yet) in the participant list.
_VOCATIVE_RE = re.compile(
    r"(?:^|[.!?]\s+)(?:(?:hey|hi|hello|okay|ok|so|and|um|alright)[,.!]?\s+)*"
    r"([A-Z][a-z]+)(?=\s*[,?.!]|\s*$)"
)
_NOT_NAMES = {
    "yes", "no", "okay", "ok", "right", "thanks", "thank", "sure", "well", "hey", "hi",
    "hello", "so", "and", "great", "cool", "nice", "perfect", "alright", "yeah", "nope",
    "sorry", "wait", "good", "morning", "everyone", "team", "guys", "folks", "anyone",
}
_SECOND_PERSON_RE = re.compile(r"\b(you|your|you're|you've|you'll)\b", re.I)

_GROUP_RE = re.compile(
    r"\b(everyone|anyone|anybody|all of you|you all|y'?all|guys|team|folks)\b", re.I
)


class RuleAddressee:
    """Fast heuristics. High precision when they fire, low recall otherwise."""

    def __init__(self, aliases: list[str], participant_names: set[str] | None = None) -> None:
        self.aliases = [a.lower() for a in aliases]
        self.participant_names = {n.lower() for n in (participant_names or set())}
        self._alias_re = (
            re.compile(r"\b(" + "|".join(map(re.escape, self.aliases)) + r")\b", re.I)
            if self.aliases
            else None
        )

    def set_participants(self, names: set[str]) -> None:
        self.participant_names = {n.lower() for n in names}

    def _mentions_other(self, text: str, speaker: str) -> bool:
        low = text.lower()
        for name in self.participant_names:
            if name == speaker.lower() or name in self.aliases:
                continue
            first = name.split()[0]
            if re.search(rf"\b{re.escape(first)}\b", low):
                return True
        return False

    async def classify(self, transcript: Transcript, latest: Utterance) -> AddresseeResult:
        return self.classify_sync(transcript, latest)

    def _vocatives(self, text: str) -> list[str]:
        return [
            m.group(1).lower()
            for m in _VOCATIVE_RE.finditer(text)
            if m.group(1).lower() not in _NOT_NAMES
        ]

    def classify_sync(self, transcript: Transcript, latest: Utterance) -> AddresseeResult:
        text = latest.text.strip()
        is_question = bool(_QUESTION_RE.search(text))
        handoff = bool(_HANDOFF_RE.search(text))
        named_agent = bool(self._alias_re and self._alias_re.search(text))
        named_other = self._mentions_other(text, latest.speaker)
        vocatives = self._vocatives(text)
        addressed_agent = any(v in self.aliases for v in vocatives)
        addressed_other = any(
            v not in self.aliases and v != latest.speaker.lower().split()[0] for v in vocatives
        )

        # "Manya, you're up." / "Proxy, what's the blocker?"
        if addressed_agent and not addressed_other:
            return AddresseeResult(
                "agent", 0.9, is_question or handoff, reason="agent addressed by name",
                source="rules",
            )
        # "Raul, did you build it?" / "Hey, Rahul."
        if addressed_other and not addressed_agent:
            return AddresseeResult(
                "other", 0.85, is_question or handoff, reason="someone else addressed by name",
                source="rules",
            )

        # Name mentioned, not in address position: "Manya hasn't started the webhook work".
        # Could be *about* the agent's owner rather than *to* the agent: let the LLM decide.
        if named_agent and not named_other:
            to_agent = handoff or (is_question and bool(_SECOND_PERSON_RE.search(text)))
            return AddresseeResult(
                "agent", 0.9 if to_agent else 0.6, is_question or handoff,
                reason="agent named" if to_agent else "agent mentioned", source="rules",
            )

        # Follow-up: the agent spoke right before this human utterance and it's a question
        # with no other name in it ("wait, which PR was that?").
        items = transcript.all()
        if items and items[-1] == latest:
            items = items[:-1]
        prev = items[-1] if items else None
        if prev is not None and prev.is_agent and is_question and not named_other:
            return AddresseeResult(
                "agent", 0.75, True, reason="question right after agent spoke", source="rules"
            )

        if named_other and not named_agent:
            return AddresseeResult(
                "other", 0.85, is_question or handoff, reason="another participant named",
                source="rules",
            )

        if _GROUP_RE.search(text):
            return AddresseeResult(
                "group", 0.6, is_question, reason="group address", source="rules"
            )

        # Unsure: default to "other" with low confidence (stay quiet unless told otherwise).
        return AddresseeResult("other", 0.3, is_question, reason="no cue", source="rules")


# --------------------------------------------------------------------------- LLM

_SCHEMA = {
    "type": "object",
    "properties": {
        "target": {"type": "string", "enum": ["agent", "other", "group"]},
        "confidence": {"type": "number"},
        "needs_response": {"type": "boolean"},
        "correction_needed": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["target", "confidence", "needs_response", "correction_needed", "reason"],
    "additionalProperties": False,
}

_SYSTEM = """You analyse a live multi-party meeting transcript for an AI participant.
The AI participant is "{agent_name}", an openly disclosed AI proxy for {owner}. People may \
address it as {owner}, by an alias ({aliases}), or implicitly (e.g. a follow-up question right \
after it spoke, or "you're up" when it is next in the standup order).

For the LAST utterance only, decide:
- target: "agent" if it is directed at {agent_name}/{owner}; "other" if directed at another \
specific participant; "group" if directed at everyone.
- confidence: 0 to 1.
- needs_response: true if the utterance expects a spoken reply from its target now.
- correction_needed: true only if the utterance states something about {owner}'s work that \
clearly contradicts the notes below (e.g. says a task is blocked when the notes say it shipped).
- reason: under 15 words.

{owner}'s notes:
<notes>
{notes}
</notes>"""


class LLMAddressee:
    """LLM classifier (Claude Haiku by default; any backend from llm.py) with JSON output."""

    def __init__(
        self,
        backend,  # llm.LLMBackend
        *,
        agent_name: str,
        owner: str,
        aliases: list[str],
        notes: str,
    ) -> None:
        self.backend = backend
        self.system = _SYSTEM.format(
            agent_name=agent_name,
            owner=owner,
            aliases=", ".join(aliases) or "none",
            notes=notes,
        )
        self.agent_name = agent_name

    async def classify(self, transcript: Transcript, latest: Utterance) -> AddresseeResult:
        convo = transcript.format(self.agent_name, n=12)
        user = (
            f"Transcript (oldest first):\n{convo}\n\n"
            f'Classify the last utterance, by [{latest.speaker}]: "{latest.text}"'
        )
        data = await self.backend.complete_json(self.system, user, _SCHEMA)
        target = str(data.get("target", "other")).lower()
        if target not in ("agent", "other", "group"):
            target = "other"
        try:
            confidence = float(data.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        return AddresseeResult(
            target=target,  # type: ignore[arg-type]
            confidence=max(0.0, min(1.0, confidence)),
            needs_response=bool(data.get("needs_response", False)),
            correction_needed=bool(data.get("correction_needed", False)),
            reason=str(data.get("reason", ""))[:120],
            source="llm",
        )


def _short(e: Exception) -> str:
    """The API's own error message, trimmed for the UI."""
    msg = getattr(e, "message", None) or str(e)
    return msg[:300]


class HybridAddressee:
    """Rules when they confidently say "agent", otherwise ask the LLM.

    Rule hits on "other" still go to the LLM, because only the LLM checks whether the
    utterance contradicts the owner's notes (correction_needed).
    """

    def __init__(self, rules: RuleAddressee, llm: LLMAddressee, trust_rules_above: float = 0.8):
        self.rules = rules
        self.llm = llm
        self.trust_rules_above = trust_rules_above

    async def classify(self, transcript: Transcript, latest: Utterance) -> AddresseeResult:
        quick = self.rules.classify_sync(transcript, latest)
        if quick.target == "agent" and quick.confidence >= self.trust_rules_above:
            return quick
        try:
            result = await self.llm.classify(transcript, latest)
        except Exception as e:  # network/API failure: fall back to the rule result
            return AddresseeResult(
                quick.target, quick.confidence, quick.needs_response,
                reason=f"llm failed ({type(e).__name__}: {_short(e)}); {quick.reason}",
                source="rules",
            )
        # A clear "Rahul, ..." beats an LLM guess that it was for us, unless the LLM found
        # something to correct. Small local models get this wrong surprisingly often.
        if (
            quick.target == "other"
            and quick.confidence >= 0.8
            and result.target == "agent"
            and not result.correction_needed
        ):
            return AddresseeResult(
                "other", quick.confidence, quick.needs_response,
                reason=f"{quick.reason} (overrode llm: {result.reason})"[:160], source="rules",
            )
        return result
