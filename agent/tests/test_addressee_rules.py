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
