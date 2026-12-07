# Standup Agent: a voice AI that knows when to speak in a group call

Most voice agents are built for **one human and one bot**: the human stops talking, so the bot
replies. In a group call that breaks. Pauses are everywhere, questions are aimed at other
people, and someone talking *about* you isn't talking *to* you.

This project is an openly disclosed AI participant ("Manya's AI proxy") that joins a team
standup over WebRTC and decides, for every utterance, **whether, when and how to speak**:

| Decision | When |
|---|---|
| **respond** | It is addressed ("Manya, you're up") and there is a short gap |
| **stay silent** | People are talking to each other, or it isn't sure |
| **group answer** | Nobody picks up a question asked to the whole room (after a longer gap, with a cooldown) |
| **interject / interrupt** | Someone says something about the owner's work that contradicts the owner's notes |
| **backchannel** | It is addressed, but no answer is expected ("thanks for the review") |
| **yield (barge-in)** | Any human starts talking over it: playback stops immediately |

## Results on the sample conversations

`uv run standup-eval` replays labelled conversations through each policy (teacher-forced, so
both policies see the same transcript and timing):

| metric | naive (reply after any 700 ms pause) | smart (this project) |
|---|---|---|
| precision (spoke when it should) | 0.35 | **0.71** |
| recall (answered when it should) | 1.00 | 0.83 |
| F1 | 0.52 | **0.77** |
| wrong turns per call | 4.0 | **0.67** |
| missed turns per call | 0.0 | 0.33 |
| median response gap | 700 ms | **350 ms** |

> ⚠️ These numbers come from **3 small synthetic conversations** in `agent/eval/data/`, scored
> with the rules-only detector (no API key). They show the harness works; they are not a
> finding. The next step is recording 15–20 real mock standups (see *Roadmap*), and running
> `--detector hybrid` so Claude handles the cases the rules miss (for example the correction in
> `standup-02`).

## Architecture

```
 Browser (Next.js + LiveKit React)  ──WebRTC──►  LiveKit SFU  ◄──WebRTC──  Agent worker (Python)
   • join form / token API                         one audio track          │
   • participant list                              per participant          ▼
   • live "what the agent is thinking" panel ◄── data channel ──  per-speaker Deepgram streams
                                                                            │ final utterance
                                                                            ▼
                                                     addressee detector: rules → Claude Haiku
                                                                            │
                                                                            ▼
                                                     turn policy (re-checked every 50 ms)
                                                                            │ respond / interrupt
                                                                            ▼
                                                     Claude Sonnet (streamed by sentence)
                                                                            ▼
                                                     Cartesia TTS ──► agent audio track
```

Why these choices:

- **LiveKit SFU** forwards each person's audio separately, so the agent knows *who* said what
  without having to separate speakers from mixed audio.
- **Chained STT → LLM → TTS** (not speech-to-speech) because the turn decision needs readable,
  speaker-attributed text in the middle. The voice layer could be swapped for a full-duplex
  model later; the policy stays the same.
- **Hybrid addressee detection**: instant rules handle obvious cases ("Manya, you're up");
  the LLM (Claude Haiku, or a free local/hosted model) handles the rest and also checks for statements that contradict the owner's notes.
- **Policies are pure functions** of a `TurnState`, so the same code runs live and in the
  offline benchmark.

## Repository layout

```
agent/
  src/standup_agent/
    main.py          LiveKit worker: listening, deciding, speaking, barge-in
    turn_policy.py   ⭐ SmartPolicy vs NaivePolicy
    addressee.py     rules, LLM classifier, hybrid
    responder.py     LLM replies, streamed sentence by sentence
    llm.py           providers: Claude, Ollama (local), Groq, any OpenAI-compatible server
    transcript.py    speaker-attributed rolling transcript
    events.py        decisions → data channel (UI) + JSONL logs
    eval/            offline benchmark (simulate.py, run.py)
  eval/data/         labelled conversations (JSON)
  context/notes.md   what the proxy is allowed to say
  tests/
web/                 Next.js call UI + token API
```

## Running it

### 1. Accounts and keys

| Service | Used for | Env vars |
|---|---|---|
| [LiveKit Cloud](https://cloud.livekit.io) | rooms / WebRTC | `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` |
| [Deepgram](https://deepgram.com) | streaming speech-to-text | `DEEPGRAM_API_KEY` |
| [Cartesia](https://cartesia.ai) | text-to-speech | `CARTESIA_API_KEY` |
| An LLM (pick one, see below) | addressee classifier + replies | `LLM_PROVIDER` (+ key) |

**Choosing the LLM** (`LLM_PROVIDER` in `agent/.env`):

| Provider | Cost | Setup |
|---|---|---|
| `ollama` | free, runs on your machine | install [Ollama](https://ollama.com/download), run `ollama pull qwen2.5:3b` |
| `groq` | free tier | key from [console.groq.com](https://console.groq.com/keys) → `GROQ_API_KEY` |
| `anthropic` | paid | key from [platform.claude.com](https://platform.claude.com) → `ANTHROPIC_API_KEY` |

The same benchmark runs on every provider, so you can compare them:
`LLM_PROVIDER=ollama uv run standup-eval --detector hybrid`.

### 2. Agent

```bash
cd agent
cp .env.example .env        # fill in the keys
uv sync --extra dev
uv run python -m standup_agent.main dev
```

Edit `agent/context/notes.md` with your own update. The agent only states facts from these
notes or from the conversation.

### 3. Web app

```bash
cd web
cp .env.example .env.local  # same LiveKit keys
npm install
npm run dev
```

Open http://localhost:3000 in two or three browser tabs (or send the link to friends), join the
same room, and the agent joins automatically. The right-hand panel shows each addressee
classification, turn decision and latency as they happen.

Set `TURN_POLICY=naive` in `agent/.env` to demo the baseline bot side by side.

### 4. Tests and benchmark

```bash
cd agent
uv run pytest
uv run standup-eval                         # rules only, free
uv run standup-eval --detector hybrid       # rules + your LLM_PROVIDER (results cached)
uv run standup-eval --csv results.csv       # per-turn predictions for error analysis
```

## Adding evaluation data

Each file in `agent/eval/data/` is one conversation. Label every human utterance with what a
good participant in the agent's seat should do right after it:

```json
{"speaker": "Priya", "text": "Manya, you're up.", "start": 18.8, "end": 20.3,
 "label": "respond", "addressee": "agent"}
```

`label` is one of `silent | respond | interrupt | backchannel`. Agent turns use
`"speaker": "__agent__"` and are context only. The agent writes every live call to
`agent/logs/<room>.jsonl`, which is a good starting point for labelling real calls.

## Roadmap

- [ ] Record 15–20 real mock standups and label them
- [ ] Benchmark `rules` vs `llm` vs `hybrid` addressee detection
- [ ] Prosody features (falling pitch, "...so yeah") for end-of-turn prediction
- [ ] Full-duplex voice option (e.g. GPT-Live) behind the same turn policy, compared on latency
- [ ] Meeting-platform bridge (Zoom / Google Meet) via a bot service
- [ ] After-call summary sent to the owner

## Disclosure

The agent introduces itself as an AI when it joins, is labelled as one in the participant list,
and never claims to be the person it represents. Get consent from everyone on the call before
recording or transcribing them.
