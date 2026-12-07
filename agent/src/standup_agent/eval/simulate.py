"""Offline replay of labelled conversations through a turn policy.

Each conversation is a JSON file:

{
  "id": "standup-01",
  "participants": ["Priya", "Rahul", "Alex"],
  "notes": "optional override of the owner's notes",
  "utterances": [
    {"speaker": "Priya", "text": "...", "start": 0.0, "end": 3.1,
     "label": "silent" | "respond" | "interrupt" | "backchannel",
     "addressee": "agent" | "other" | "group"},          # optional, for addressee accuracy
    {"speaker": "__agent__", "text": "...", "start": 3.6, "end": 7.0}   # gold agent turns
  ]
}

`label` is what a good participant in the agent's seat should do right after (or, for
"interrupt", during) that utterance. Agent utterances are context only and are not scored.

The simulator uses teacher forcing: the transcript the policy sees is always the gold one.
After each human utterance it sweeps the silence gap before the next utterance in 50 ms
steps, asking the policy what to do. If the policy chooses to speak before the gap closes,
the agent "took the turn". If the next human starts first, we ask once more with
someone_speaking=True, which is the only way to produce an interruption.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..addressee import AddresseeDetector, AddresseeResult
from ..transcript import AGENT_SPEAKER, Transcript, Utterance
from ..turn_policy import Decision, TurnPolicy, TurnState

STEP_MS = 50.0
MAX_GAP_MS = 6000.0  # last utterance / long silences: stop sweeping after this
SPEAK = {Decision.RESPOND, Decision.INTERRUPT, Decision.BACKCHANNEL}


@dataclass
class Conversation:
    id: str
    participants: list[str]
    utterances: list[dict]
    notes: str | None = None

    @classmethod
    def load(cls, path: Path) -> Conversation:
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(d["id"], d.get("participants", []), d["utterances"], d.get("notes"))


@dataclass
class TurnRecord:
    conversation: str
    index: int
    speaker: str
    text: str
    label: str
    gold_addressee: str | None
    pred_addressee: str
    predicted: str  # "silent" or the speaking Decision value
    response_gap_ms: float | None  # silence before the agent started, if it spoke


@dataclass
class SimResult:
    policy: str
    records: list[TurnRecord] = field(default_factory=list)


async def simulate(
    conv: Conversation, policy: TurnPolicy, detector: AddresseeDetector
) -> list[TurnRecord]:
    transcript = Transcript()
    records: list[TurnRecord] = []
    last_agent_end: float | None = None
    utts = conv.utterances

    for i, u in enumerate(utts):
        utt = Utterance(u["speaker"], u["text"], float(u["start"]), float(u["end"]))
        transcript.add(utt)
        if utt.speaker == AGENT_SPEAKER:
            last_agent_end = utt.end
            continue

        if policy.name == "naive":
            addr = AddresseeResult("agent", 1.0, True, reason="naive", source="none")
        else:
            addr = await detector.classify(transcript, utt)

        nxt = utts[i + 1] if i + 1 < len(utts) else None
        # If the gold next turn is the agent's, the floor stays open for it: the recorded gap
        # only reflects when the gold agent happened to start, so don't cut the sweep short.
        if nxt is None or nxt["speaker"] == AGENT_SPEAKER:
            gap_ms = MAX_GAP_MS
        else:
            gap_ms = max(0.0, (float(nxt["start"]) - utt.end) * 1000)
        gap_ms = min(gap_ms, MAX_GAP_MS)

        def state(
            silence_ms: float,
            speaking: bool,
            _end: float = utt.end,
            _addr: AddresseeResult = addr,
            _last: float | None = last_agent_end,
        ) -> TurnState:
            t = _end + silence_ms / 1000
            since = 1e9 if _last is None else t - _last
            return TurnState(_addr, silence_ms, speaking, False, since)

        predicted, response_gap = "silent", None
        t = 0.0
        while t < gap_ms:
            d = policy.decide(state(t, False))
            if d in SPEAK:
                predicted, response_gap = d.value, t
                break
            if d == Decision.SILENT:
                break
            t += STEP_MS
        else:
            # Gap closed (next speaker started) while the policy was still waiting.
            if nxt is not None and nxt["speaker"] != AGENT_SPEAKER:
                d = policy.decide(state(0.0, True))
                if d == Decision.INTERRUPT:
                    predicted, response_gap = d.value, gap_ms

        if predicted != "silent":
            last_agent_end = utt.end + (response_gap or 0) / 1000 + 3.0  # assume ~3 s reply

        records.append(
            TurnRecord(
                conversation=conv.id,
                index=i,
                speaker=utt.speaker,
                text=utt.text,
                label=u.get("label", "silent"),
                gold_addressee=u.get("addressee"),
                pred_addressee="n/a" if policy.name == "naive" else addr.target,
                predicted=predicted,
                response_gap_ms=response_gap,
            )
        )
    return records


def score(records: list[TurnRecord]) -> dict[str, float]:
    """Speak-vs-silent metrics plus the two numbers people actually feel on a call."""
    tp = sum(1 for r in records if r.label != "silent" and r.predicted != "silent")
    fp = sum(1 for r in records if r.label == "silent" and r.predicted != "silent")
    fn = sum(1 for r in records if r.label != "silent" and r.predicted == "silent")
    tn = sum(1 for r in records if r.label == "silent" and r.predicted == "silent")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    gaps = [r.response_gap_ms for r in records if r.response_gap_ms is not None and
            r.label != "silent"]
    with_addr = [r for r in records if r.gold_addressee and r.pred_addressee != "n/a"]
    addr_acc = (
        sum(r.pred_addressee == r.gold_addressee for r in with_addr) / len(with_addr)
        if with_addr else float("nan")
    )
    n_conv = len({r.conversation for r in records}) or 1
    return {
        "turns": len(records),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / len(records) if records else 0.0,
        "false_turns_per_call": fp / n_conv,  # spoke when it shouldn't have
        "missed_turns_per_call": fn / n_conv,  # stayed silent when it should have spoken
        "median_response_gap_ms": sorted(gaps)[len(gaps) // 2] if gaps else float("nan"),
        "addressee_accuracy": addr_acc,
    }
