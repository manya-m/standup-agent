from standup_agent.addressee import AddresseeResult
from standup_agent.turn_policy import Decision, NaivePolicy, SmartPolicy, TurnState


def st(target="other", conf=0.9, needs=True, correction=False, silence=0.0, speaking=False,
       agent_speaking=False, since=1e9):
    return TurnState(
        AddresseeResult(target, conf, needs, correction), silence, speaking, agent_speaking, since
    )


def test_naive_replies_after_any_pause():
    p = NaivePolicy()
    assert p.decide(st(target="other", silence=800)) == Decision.RESPOND
    assert p.decide(st(silence=300)) == Decision.WAIT


def test_smart_answers_when_addressed_after_short_gap():
    p = SmartPolicy()
    assert p.decide(st(target="agent", silence=100)) == Decision.WAIT
    assert p.decide(st(target="agent", silence=400)) == Decision.RESPOND


def test_smart_backchannels_when_addressed_without_question():
    d = SmartPolicy().decide(st(target="agent", needs=False, silence=400))
    assert d == Decision.BACKCHANNEL


def test_smart_stays_silent_for_other_people():
    assert SmartPolicy().decide(st(target="other", silence=3000)) == Decision.SILENT


def test_smart_low_confidence_is_silent():
    assert SmartPolicy().decide(st(target="agent", conf=0.3, silence=3000)) == Decision.SILENT


def test_group_question_waits_for_humans_first():
    p = SmartPolicy()
    assert p.decide(st(target="group", silence=500)) == Decision.WAIT
    assert p.decide(st(target="group", silence=2000)) == Decision.RESPOND
    assert p.decide(st(target="group", silence=0, speaking=True)) == Decision.SILENT


def test_group_question_respects_cooldown():
    assert SmartPolicy().decide(st(target="group", silence=2000, since=5)) == Decision.SILENT


def test_correction_interrupts_only_when_very_confident():
    p = SmartPolicy()
    assert p.decide(st(correction=True, conf=0.95, speaking=True)) == Decision.INTERRUPT
    assert p.decide(st(correction=True, conf=0.7, speaking=True)) == Decision.WAIT
    assert p.decide(st(correction=True, conf=0.7, silence=700)) == Decision.RESPOND


def test_never_talks_over_itself():
    assert SmartPolicy().decide(st(target="agent", silence=900, agent_speaking=True)) == (
        Decision.SILENT
    )
