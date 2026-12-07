import pytest

from standup_agent.addressee import RuleAddressee
from standup_agent.transcript import AGENT_SPEAKER, Transcript, Utterance


def classify(text, speaker="Priya", history=()):
    t = Transcript()
    for spk, txt in history:
        t.add(Utterance(spk, txt, 0, 1))
    u = Utterance(speaker, text, 1, 2)
    t.add(u)
    rules = RuleAddressee(["manya", "proxy"], {"Priya", "Rahul", "Alex"})
    return rules.classify_sync(t, u)


@pytest.mark.parametrize("text", ["Manya, you're up.", "Proxy, what's the status?"])
def test_named_agent(text):
    r = classify(text)
    assert r.target == "agent" and r.needs_response


def test_named_other():
    assert classify("Rahul, did the job finish?").target == "other"


def test_followup_after_agent():
    r = classify("Wait, which ticket was that?", history=[(AGENT_SPEAKER, "PLAT-311.")])
    assert r.target == "agent"


def test_group():
    assert classify("Does anyone have blockers?").target == "group"


def test_no_cue_is_low_confidence():
    r = classify("The build was slow today.")
    assert r.confidence < 0.5


@pytest.mark.parametrize(
    "text", ["Raul, did you build the pass?", "Okay. Hey, Rahul.", "Sam, what's your update?"]
)
def test_vocative_to_someone_else_even_if_not_in_room(text):
    assert classify(text).target == "other"


def test_talking_about_owner_is_not_confidently_to_agent():
    r = classify("Manya hasn't started the webhook work yet.")
    assert r.target == "agent" and r.confidence < 0.8  # goes to the LLM to decide


def test_vocative_to_agent():
    r = classify("Okay. Manya, what's the blocker?")
    assert r.target == "agent" and r.confidence >= 0.8


async def test_hybrid_keeps_clear_vocative_over_llm_guess():
    from standup_agent.addressee import AddresseeResult, HybridAddressee

    class WrongLLM:
        async def classify(self, t, u):
            return AddresseeResult("agent", 1.0, True, reason="guess", source="llm")

    t = Transcript()
    u = Utterance("Priya", "Raul, did you build the pass?", 0, 1)
    t.add(u)
    h = HybridAddressee(RuleAddressee(["manya", "proxy"], {"Priya"}), WrongLLM())
    assert (await h.classify(t, u)).target == "other"
