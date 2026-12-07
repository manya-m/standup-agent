"""Turn-taking policies: given what was said and the timing, should the agent speak now?

Policies are pure functions of a TurnState, so they can be unit-tested and replayed
offline by the eval harness exactly as they run live.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from .addressee import AddresseeResult


class Decision(StrEnum):
    WAIT = "wait"  # not yet: keep watching the silence
    SILENT = "silent"  # this turn is not ours; stop evaluating
    RESPOND = "respond"  # take the turn now
    INTERRUPT = "interrupt"  # speak even though someone is talking
    BACKCHANNEL = "backchannel"  # short acknowledgement ("got it")


@dataclass(frozen=True)
class TurnState:
    addressee: AddresseeResult
    silence_ms: float  # how long nobody has been speaking (0 while someone talks)
    someone_speaking: bool
    agent_speaking: bool
    seconds_since_agent_spoke: float  # large number if it never spoke


class TurnPolicy(Protocol):
    name: str

    def decide(self, s: TurnState) -> Decision: ...


@dataclass
class NaivePolicy:
    """Baseline: what a 1:1 voice bot does. Reply after any pause of `gap_ms`."""

    gap_ms: float = 700
    name: str = "naive"

    def decide(self, s: TurnState) -> Decision:
        if s.agent_speaking or s.someone_speaking:
            return Decision.WAIT
        return Decision.RESPOND if s.silence_ms >= self.gap_ms else Decision.WAIT


@dataclass
class SmartPolicy:
    """Addressee- and timing-aware multi-party turn policy.

    * Addressed directly          -> answer after a short gap (fast, it's clearly our turn).
    * Group question nobody takes  -> answer after a longer gap, and not too often.
    * Someone contradicts the notes -> interject once there's a gap; interrupt only if
                                       very confident and we haven't spoken recently.
    * Otherwise                    -> stay silent.
    """

    addressed_gap_ms: float = 350
    group_gap_ms: float = 1800
    correction_gap_ms: float = 600
    min_confidence: float = 0.6
    interrupt_confidence: float = 0.9
    cooldown_s: float = 20.0  # minimum time between unprompted contributions
    name: str = "smart"

    def decide(self, s: TurnState) -> Decision:
        a = s.addressee
        if s.agent_speaking:
            return Decision.SILENT

        confident = a.confidence >= self.min_confidence
        cooled_down = s.seconds_since_agent_spoke >= self.cooldown_s

        if a.correction_needed and confident and cooled_down:
            if s.someone_speaking:
                return (
                    Decision.INTERRUPT
                    if a.confidence >= self.interrupt_confidence
                    else Decision.WAIT
                )
            return Decision.RESPOND if s.silence_ms >= self.correction_gap_ms else Decision.WAIT

        if a.target == "agent" and confident:
            if s.someone_speaking:
                return Decision.WAIT
            if s.silence_ms < self.addressed_gap_ms:
                return Decision.WAIT
            return Decision.RESPOND if a.needs_response else Decision.BACKCHANNEL

        if a.target == "group" and a.needs_response and confident and cooled_down:
            if s.someone_speaking:
                return Decision.SILENT  # someone else took it
            return Decision.RESPOND if s.silence_ms >= self.group_gap_ms else Decision.WAIT

        return Decision.SILENT


def make_policy(name: str) -> TurnPolicy:
    if name == "naive":
        return NaivePolicy()
    if name == "smart":
        return SmartPolicy()
    raise ValueError(f"unknown policy {name!r} (expected 'smart' or 'naive')")
