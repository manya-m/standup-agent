"""LiveKit worker: joins a room as a disclosed AI participant and runs the multi-party loop.

Pipeline per call:

    each human's audio track ──► Deepgram stream (one per speaker)
                                     │ final utterance
                                     ▼
                          addressee detector (rules + Claude Haiku)
                                     │
                                     ▼
                     turn policy (re-evaluated every 50 ms of silence)
                                     │ respond / interrupt / backchannel
                                     ▼
                  Claude Sonnet (streamed) ──► Cartesia TTS ──► agent audio track
                                     ▲
              barge-in: any human starts talking ─┘ cancels playback immediately
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import AgentServer, AutoSubscribe, JobContext, cli, stt
from livekit.plugins import cartesia, deepgram

from .addressee import AddresseeResult, HybridAddressee, LLMAddressee, RuleAddressee
from .config import AgentConfig
from .events import EventSink
from .llm import make_backend
from .responder import Responder
from .transcript import AGENT_SPEAKER, Transcript, Utterance
from .turn_policy import Decision, TurnState, make_policy

load_dotenv()
logger = logging.getLogger("standup-agent")

TTS_SAMPLE_RATE = 24000
DECISION_TIMEOUT_S = 6.0  # give up on a turn if no gap appears within this time
SPEAKING_STALE_S = 1.5  # treat a speaker as silent if no STT activity for this long
BARGE_IN_MIN_WORDS = 2
BACKCHANNELS = ["Got it.", "Makes sense.", "Okay, noted.", "Mm-hm."]


@dataclass
class SpeakerState:
    name: str
    speaking: bool = False
    last_activity: float = 0.0
    pending: str = ""  # final transcript segments not yet committed as an utterance
    pending_start: float | None = None


class StandupAgent:
    def __init__(self, ctx: JobContext, cfg: AgentConfig) -> None:
        self.ctx = ctx
        self.cfg = cfg
        self.t0 = time.monotonic()
        self.transcript = Transcript()
        self.speakers: dict[str, SpeakerState] = {}
        self.last_human_end = 0.0
        self.policy = make_policy(cfg.policy)
        notes = cfg.load_notes()

        self.rules = RuleAddressee(cfg.aliases)
        self.detector: RuleAddressee | HybridAddressee = self.rules
        self.responder: Responder | None = None
        self.llm = make_backend()
        if self.llm is not None:
            llm = LLMAddressee(
                self.llm,
                agent_name=cfg.agent_display_name,
                owner=cfg.owner_name,
                aliases=cfg.aliases,
                notes=notes,
            )
            self.detector = HybridAddressee(self.rules, llm)
            self.responder = Responder(
                self.llm, agent_name=cfg.agent_display_name, owner=cfg.owner_name, notes=notes
            )
            logger.info(
                "LLM provider %s (classifier %s, replies %s)",
                self.llm.name, self.llm.classifier_model, self.llm.reply_model,
            )
        else:
            logger.warning("No LLM credentials: rule-based addressee only, no generated replies")

        # endpointing/utterance_end tuned for group conversation (people pause mid-thought).
        self.stt = deepgram.STT(
            model="nova-3", interim_results=True, endpointing_ms=300, utterance_end_ms=1000
        )
        tts_kwargs = {"sample_rate": TTS_SAMPLE_RATE}
        if cfg.cartesia_voice:
            tts_kwargs["voice"] = cfg.cartesia_voice
        self.tts = cartesia.TTS(**tts_kwargs)

        self.source = rtc.AudioSource(TTS_SAMPLE_RATE, 1)
        self.agent_speaking = False
        self._decision_task: asyncio.Task | None = None
        self._speak_task: asyncio.Task | None = None
        self._greeted = False
        self._tasks: set[asyncio.Task] = set()
        self.events = EventSink(
            ctx.room, Path(os.getenv("EVENT_LOG_DIR", "logs")) / f"{ctx.room.name}.jsonl"
        )

    # ------------------------------------------------------------------ helpers

    def now(self) -> float:
        return time.monotonic() - self.t0

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def someone_speaking(self) -> bool:
        t = self.now()
        return any(
            s.speaking and t - s.last_activity < SPEAKING_STALE_S for s in self.speakers.values()
        )

    def silence_ms(self) -> float:
        if self.someone_speaking():
            return 0.0
        return max(0.0, (self.now() - self.last_human_end) * 1000)

    def seconds_since_agent_spoke(self) -> float:
        end = self.transcript.last_agent_end()
        return 1e9 if end is None else self.now() - end

    def _refresh_participants(self) -> None:
        names = {p.name or p.identity for p in self.ctx.room.remote_participants.values()}
        self.rules.set_participants(names)

    # ------------------------------------------------------------------ lifecycle

    async def start(self) -> None:
        room = self.ctx.room
        await room.local_participant.set_name(self.cfg.agent_display_name)
        await room.local_participant.set_attributes(
            {"role": "ai-proxy", "policy": self.policy.name}
        )
        track = rtc.LocalAudioTrack.create_audio_track("agent-voice", self.source)
        await room.local_participant.publish_track(
            track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
        )

        room.on("track_subscribed", self._on_track_subscribed)
        room.on("participant_connected", lambda p: self._on_participant_change())
        room.on("participant_disconnected", lambda p: self._refresh_participants())

        for p in room.remote_participants.values():
            for pub in p.track_publications.values():
                if pub.track and pub.kind == rtc.TrackKind.KIND_AUDIO:
                    self._on_track_subscribed(pub.track, pub, p)
        self._on_participant_change()
        await self.events.emit(
            "agent_started",
            policy=self.policy.name,
            llm=self.llm.name if self.llm else "none (rules only)",
        )
        warmup = getattr(self.llm, "warmup", None)
        if warmup is not None:
            self._spawn(self._warmup(warmup))

    async def _warmup(self, fn) -> None:
        try:
            await fn()
        except Exception as e:
            msg = getattr(e, "message", None) or str(e)
            logger.warning("LLM warmup failed: %s", msg)
            await self.events.emit("error", where="llm warmup", error=msg[:400])

    def _on_participant_change(self) -> None:
        self._refresh_participants()
        if not self._greeted and self.ctx.room.remote_participants:
            self._greeted = True
            self._speak_task = self._spawn(self._say_fixed(
                f"Hi everyone, I'm {self.cfg.agent_display_name}. I'm an AI standing in for "
                f"{self.cfg.owner_name} today, and I'll pass anything important back to them."
            ))

    def _on_track_subscribed(self, track, publication, participant) -> None:
        if track.kind != rtc.TrackKind.KIND_AUDIO:
            return
        name = participant.name or participant.identity
        self.speakers[participant.identity] = SpeakerState(name=name)
        self._spawn(self._listen(track, participant.identity))

    # ------------------------------------------------------------------ listening

    async def _listen(self, track: rtc.Track, identity: str) -> None:
        stream = self.stt.stream()
        audio = rtc.AudioStream.from_track(track=track, sample_rate=16000, num_channels=1)

        async def push() -> None:
            async for ev in audio:
                stream.push_frame(ev.frame)
            stream.end_input()

        pusher = asyncio.create_task(push())
        try:
            async for ev in stream:
                self._on_stt_event(identity, ev)
        finally:
            pusher.cancel()
            await audio.aclose()
            await stream.aclose()

    def _on_stt_event(self, identity: str, ev: stt.SpeechEvent) -> None:
        s = self.speakers.get(identity)
        if s is None:
            return
        t = self.now()
        text = ev.alternatives[0].text.strip() if ev.alternatives else ""

        if ev.type == stt.SpeechEventType.START_OF_SPEECH:
            s.speaking, s.last_activity = True, t
        elif ev.type == stt.SpeechEventType.INTERIM_TRANSCRIPT and text:
            s.speaking, s.last_activity = True, t
            if s.pending_start is None:
                s.pending_start = t
            if self.agent_speaking and len(text.split()) >= BARGE_IN_MIN_WORDS:
                self._barge_in(s.name, text)
        elif ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT and text:
            s.speaking, s.last_activity = True, t
            if s.pending_start is None:
                s.pending_start = t
            s.pending = f"{s.pending} {text}".strip()
        elif ev.type == stt.SpeechEventType.END_OF_SPEECH:
            s.speaking = False
            self.last_human_end = t
            if s.pending:
                utt = Utterance(s.name, s.pending, s.pending_start or t, t)
                s.pending, s.pending_start = "", None
                self._on_utterance(utt)

    def _on_utterance(self, utt: Utterance) -> None:
        self.transcript.add(utt)
        self._spawn(self.events.emit("utterance", speaker=utt.speaker, text=utt.text))
        # A new utterance supersedes any pending decision about the previous one.
        if self._decision_task and not self._decision_task.done():
            self._decision_task.cancel()
        self._decision_task = self._spawn(self._decide(utt))

    # ------------------------------------------------------------------ deciding

    async def _decide(self, utt: Utterance) -> None:
        t_start = self.now()
        if self.policy.name == "naive":
            addressee = AddresseeResult("agent", 1.0, True, reason="naive: ignores addressee")
        else:
            addressee = await self.detector.classify(self.transcript, utt)
        classify_ms = (self.now() - t_start) * 1000
        await self.events.emit(
            "addressee", speaker=utt.speaker, text=utt.text, result=addressee,
            classify_ms=round(classify_ms),
        )

        while self.now() - t_start < DECISION_TIMEOUT_S:
            state = TurnState(
                addressee=addressee,
                silence_ms=self.silence_ms(),
                someone_speaking=self.someone_speaking(),
                agent_speaking=self.agent_speaking,
                seconds_since_agent_spoke=self.seconds_since_agent_spoke(),
            )
            decision = self.policy.decide(state)
            if decision == Decision.WAIT:
                await asyncio.sleep(0.05)
                continue
            await self.events.emit(
                "decision", decision=decision, state=state,
                decide_ms=round((self.now() - utt.end) * 1000),
            )
            if decision != Decision.SILENT:
                self._start_speaking(decision)
            return
        await self.events.emit("decision", decision="silent", reason="timeout")

    # ------------------------------------------------------------------ speaking

    def _start_speaking(self, mode: Decision) -> None:
        if self._speak_task and not self._speak_task.done():
            return
        if mode == Decision.BACKCHANNEL:
            self._speak_task = self._spawn(self._say_fixed(random.choice(BACKCHANNELS)))
        else:
            self._speak_task = self._spawn(self._say_generated(mode))

    async def _play(self, sentence: str, t_decided: float, first: list[bool]) -> None:
        async for audio in self.tts.synthesize(sentence):
            if first[0]:
                first[0] = False
                await self.events.emit(
                    "latency", first_audio_ms=round((self.now() - t_decided) * 1000)
                )
            await self.source.capture_frame(audio.frame)

    async def _say_fixed(self, text: str) -> None:
        await self._speak_sentences(self._aiter([text]))

    async def _say_generated(self, mode: Decision) -> None:
        if self.responder is None:
            await self._say_fixed(
                f"I'll check with {self.cfg.owner_name} and follow up on that."
            )
            return
        await self._speak_sentences(self.responder.sentences(self.transcript, mode))

    @staticmethod
    async def _aiter(items):
        for i in items:
            yield i

    async def _speak_sentences(self, sentences) -> None:
        self.agent_speaking = True
        await self.events.emit("agent_state", speaking=True)
        t_decided = self.now()
        start = t_decided
        spoken: list[str] = []
        first = [True]
        interrupted = False
        try:
            async for sentence in sentences:
                await self._play(sentence, t_decided, first)
                spoken.append(sentence)
            await self.source.wait_for_playout()
        except asyncio.CancelledError:
            interrupted = True
            raise
        except Exception as e:
            logger.exception("speaking failed")
            msg = getattr(e, "message", None) or str(e)
            err = f"{type(e).__name__}: {msg}"[:400]
            self._spawn(self.events.emit("error", where="reply", error=err))
            if not spoken:  # say something rather than going silent mid-turn
                fallback = f"Sorry, I'll check with {self.cfg.owner_name} and follow up."
                try:
                    await self._play(fallback, t_decided, first)
                    spoken.append(fallback)
                    await self.source.wait_for_playout()
                except Exception:
                    logger.exception("fallback speech failed")
        finally:
            self.agent_speaking = False
            text = " ".join(spoken) + (" [interrupted]" if interrupted else "")
            if text.strip():
                self.transcript.add(Utterance(AGENT_SPEAKER, text.strip(), start, self.now()))
            self._spawn(self.events.emit(
                "agent_state", speaking=False, said=text, interrupted=interrupted
            ))

    def _barge_in(self, who: str, text: str) -> None:
        if self._speak_task and not self._speak_task.done():
            self._speak_task.cancel()
            self.source.clear_queue()
            self._spawn(self.events.emit("barge_in", by=who, text=text))


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)
    agent = StandupAgent(ctx, AgentConfig())
    await agent.start()


def run() -> None:
    cli.run_app(server)


if __name__ == "__main__":
    run()
