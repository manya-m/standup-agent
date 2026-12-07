from pathlib import Path

from standup_agent.addressee import RuleAddressee
from standup_agent.eval.simulate import Conversation, score, simulate
from standup_agent.turn_policy import NaivePolicy, SmartPolicy

DATA = Path(__file__).resolve().parents[1] / "eval" / "data"


async def _run(policy):
    recs = []
    for f in sorted(DATA.glob("*.json")):
        conv = Conversation.load(f)
        rules = RuleAddressee(["manya", "proxy"], set(conv.participants))
        recs += await simulate(conv, policy, rules)
    return score(recs)


async def test_sample_data_loads_and_scores():
    m = await _run(SmartPolicy())
    assert m["turns"] > 20
    assert 0 <= m["f1"] <= 1


async def test_smart_makes_fewer_false_turns_than_naive():
    smart, naive = await _run(SmartPolicy()), await _run(NaivePolicy())
    assert smart["false_turns_per_call"] < naive["false_turns_per_call"]
