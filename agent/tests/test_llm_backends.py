"""Backends and the code that consumes them, without real API calls."""

import json

from aiohttp import web

from standup_agent.addressee import LLMAddressee
from standup_agent.llm import OpenAICompatBackend
from standup_agent.responder import Responder
from standup_agent.transcript import Transcript, Utterance
from standup_agent.turn_policy import Decision


class FakeBackend:
    name = "fake"
    classifier_model = reply_model = "fake"

    def __init__(self, data=None, chunks=()):
        self.data, self.chunks = data or {}, chunks

    async def complete_json(self, system, user, schema):
        return self.data

    async def stream_text(self, system, user, max_tokens=300):
        for c in self.chunks:
            yield c


def _transcript():
    t = Transcript()
    u = Utterance("Priya", "Manya, you're up.", 0, 1)
    t.add(u)
    return t, u


async def test_classifier_tolerates_sloppy_json():
    t, u = _transcript()
    llm = LLMAddressee(
        FakeBackend({"target": "AGENT", "confidence": "0.8", "needs_response": True}),
        agent_name="Manya's AI proxy", owner="Manya", aliases=["manya"], notes="",
    )
    r = await llm.classify(t, u)
    assert (r.target, r.confidence, r.needs_response, r.correction_needed) == (
        "agent", 0.8, True, False
    )


async def test_classifier_unknown_target_becomes_other():
    t, u = _transcript()
    llm = LLMAddressee(FakeBackend({"target": "bob"}), agent_name="a", owner="o", aliases=[],
                       notes="")
    assert (await llm.classify(t, u)).target == "other"


async def test_responder_splits_sentences_across_chunks():
    t, _ = _transcript()
    r = Responder(FakeBackend(chunks=["Yesterday I mer", "ged it. Today I'm on ", "PLAT-311."]),
                  agent_name="a", owner="o", notes="")
    out = [s async for s in r.sentences(t, Decision.RESPOND)]
    assert out == ["Yesterday I merged it.", "Today I'm on PLAT-311."]


async def _stub_server(aiohttp_unused=None):
    """Minimal OpenAI-compatible server (what Ollama/Groq expose)."""

    async def chat(request):
        body = await request.json()
        if body.get("stream"):
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            for piece in ["Hello ", "there."]:
                chunk = {"id": "1", "object": "chat.completion.chunk", "created": 0,
                         "model": body["model"],
                         "choices": [{"index": 0, "delta": {"content": piece},
                                      "finish_reason": None}]}
                await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
            await resp.write(b"data: [DONE]\n\n")
            return resp
        content = 'Sure! {"target": "group", "confidence": 0.7}'
        return web.json_response({
            "id": "1", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
        })

    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}/v1"


async def test_openai_compatible_backend_round_trip():
    runner, base = await _stub_server()
    try:
        b = OpenAICompatBackend("ollama", base, "ollama", "m", "m")
        assert await b.complete_json("s", "u", {"properties": {"target": {}}}) == {
            "target": "group", "confidence": 0.7
        }
        assert "".join([c async for c in b.stream_text("s", "u")]) == "Hello there."
    finally:
        await runner.cleanup()


def test_leftover_claude_model_names_are_ignored_for_ollama(monkeypatch):
    from standup_agent.llm import make_backend

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("CLASSIFIER_MODEL", "claude-haiku-5-5")
    monkeypatch.setenv("REPLY_MODEL", "claude-sonnet-5-5")
    b = make_backend()
    assert (b.classifier_model, b.reply_model) == ("qwen2.5:3b", "qwen2.5:3b")
