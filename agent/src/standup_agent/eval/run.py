"""Benchmark turn-taking policies on labelled conversations.

    uv run standup-eval                       # rules-only detector, no API key needed
    uv run standup-eval --detector hybrid     # rules + LLM_PROVIDER's model (cached to eval/.cache)
    uv run standup-eval --csv results.csv     # also dump per-turn predictions
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

from ..addressee import AddresseeResult, HybridAddressee, LLMAddressee, RuleAddressee
from ..config import AgentConfig
from ..llm import make_backend
from ..transcript import Transcript, Utterance
from ..turn_policy import make_policy
from .simulate import Conversation, TurnRecord, score, simulate

DEFAULT_DATA = Path(__file__).resolve().parents[3] / "eval" / "data"


class CachedDetector:
    """Caches LLM addressee results on disk so re-running the eval is free and deterministic."""

    def __init__(self, inner, cache_path: Path, key_prefix: str) -> None:
        self.inner = inner
        self.path = cache_path
        self.prefix = key_prefix
        self.cache: dict[str, dict] = (
            json.loads(cache_path.read_text()) if cache_path.exists() else {}
        )

    def _key(self, transcript: Transcript, latest: Utterance) -> str:
        raw = self.prefix + transcript.format("AGENT", n=12) + "||" + latest.text
        return hashlib.sha256(raw.encode()).hexdigest()

    async def classify(self, transcript: Transcript, latest: Utterance) -> AddresseeResult:
        k = self._key(transcript, latest)
        if k not in self.cache:
            self.cache[k] = asdict(await self.inner.classify(transcript, latest))
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.cache, indent=1))
        return AddresseeResult(**self.cache[k])


def build_detector(kind: str, cfg: AgentConfig, participants: set[str], notes: str):
    rules = RuleAddressee(cfg.aliases, participants)
    if kind == "rules":
        return rules
    backend = make_backend()
    if backend is None:
        raise SystemExit("no LLM credentials: set LLM_PROVIDER (+ its key) or use --detector rules")
    llm = LLMAddressee(
        backend,
        agent_name=cfg.agent_display_name,
        owner=cfg.owner_name,
        aliases=cfg.aliases,
        notes=notes,
    )
    inner = llm if kind == "llm" else HybridAddressee(rules, llm)
    model = f"{backend.name}-{backend.classifier_model}".replace("/", "_").replace(":", "_")
    cache = DEFAULT_DATA.parent / ".cache" / f"{kind}-{model}.json"
    return CachedDetector(inner, cache, key_prefix=f"{kind}|{model}|{notes}|")


def _fmt(v: float) -> str:
    if isinstance(v, int):
        return str(v)
    if math.isnan(v):
        return "n/a"
    return f"{v:.0f}" if v > 1.5 else f"{v:.2f}"


async def main_async(args: argparse.Namespace) -> None:
    cfg = AgentConfig()
    files = sorted(Path(args.data).glob("*.json"))
    if not files:
        raise SystemExit(f"no conversations found in {args.data}")
    convs = [Conversation.load(f) for f in files]
    default_notes = cfg.load_notes()

    results: dict[str, list[TurnRecord]] = {}
    for pname in args.policies.split(","):
        policy = make_policy(pname.strip())
        recs: list[TurnRecord] = []
        for conv in convs:
            notes = conv.notes or default_notes
            detector = build_detector(args.detector, cfg, set(conv.participants), notes)
            recs.extend(await simulate(conv, policy, detector))
        results[policy.name] = recs

    metrics = {name: score(recs) for name, recs in results.items()}
    cols = list(next(iter(metrics.values())).keys())
    print(f"\n{len(convs)} conversations, detector={args.detector}\n")
    print("| metric | " + " | ".join(metrics) + " |")
    print("|---|" + "---|" * len(metrics))
    for c in cols:
        print(f"| {c} | " + " | ".join(_fmt(m[c]) for m in metrics.values()) + " |")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["policy", *TurnRecord.__dataclass_fields__])
            for name, recs in results.items():
                for r in recs:
                    w.writerow([name, *asdict(r).values()])
        print(f"\nper-turn predictions written to {args.csv}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--detector", choices=["rules", "llm", "hybrid"], default="rules")
    p.add_argument("--policies", default="naive,smart")
    p.add_argument("--csv", default=None)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
