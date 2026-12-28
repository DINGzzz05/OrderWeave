"""Bounded offline skill search with real model decisions and a deterministic scorer.

python -m evaluation.harness.skill_loop --out data/evaluation/modify-v1
"""
from __future__ import annotations

import argparse
import asyncio
import difflib
import hashlib
import json
from pathlib import Path

from core.retail_skills import RetailSkillLibrary
from evaluation.harness import config as cfg, evolve, modify_pilot as pilot

TARGET_PATH = Path("retail-modify-pending-order/SKILL.md")


def gate(base, candidate):
    if not base or len(base) != len(candidate):
        raise ValueError("Missing paired observations")
    wins = losses = unsafe = 0
    for old, new in zip(base, candidate):
        if old["id"] != new["id"]:
            raise ValueError("Unpaired trials")
        wins += int(new["passed"] and not old["passed"])
        losses += int(old["passed"] and not new["passed"])
        unsafe += int(new["unsafe"])
    return dict(wins=wins, regressions=losses, wrong_calls=unsafe,
                passed=wins > 0 and not losses and not unsafe)


def snapshot():
    return {p.relative_to(evolve.SKILLS): p.read_text(encoding="utf8")
            for p in evolve.SKILLS.glob("retail-*/SKILL.md")}


def build(root, source, rules, policy):
    expected = dict(source)
    expected[TARGET_PATH] = pilot.render(source[TARGET_PATH], rules)
    root.mkdir()
    for path, text in expected.items():
        dest = root / path
        dest.parent.mkdir()
        dest.write_text(text, encoding="utf8")
    errors = evolve.validate(root)
    if errors:
        raise ValueError(errors)
    library = RetailSkillLibrary(policy, root)
    if set(library.skills[pilot.TARGET].tools) != {pilot.ITEM, pilot.PAY, pilot.ADDRESS}:
        raise ValueError("Unexpected tool bindings")
    return library


async def evaluate(library, dataset, predict):
    async def run(key, case):
        calls, says = await predict(library, case.prompt)
        return dict(id=key, **pilot.score(case, calls, says))
    return await asyncio.gather(*(run(key, case) for key, case in dataset))


async def search(out, model, predict, policy, trials=2, seed=42, rounds=2, ablate=False):
    if not 1 <= trials <= 5 or not 1 <= rounds <= 3:
        raise ValueError("Use 1-5 trials and 1-3 rounds")
    out.mkdir(parents=True, exist_ok=False)
    original = snapshot()
    source = original.copy()
    if ablate:
        source[TARGET_PATH] = pilot.remove_rules(source[TARGET_PATH])
    report = dict(model=model, ablate=ablate, hashes={}, seed=seed, trials=trials, rounds=rounds, target=pilot.TARGET,
                  status="incomplete", scores={}, gates={}, rules={},
                  policy_sha256=hashlib.sha256(policy.encode()).hexdigest())
    def save():
        (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")

    def version(name, rules):
        library = build(out / name, source, rules, policy)
        report["rules"][name] = rules
        report["hashes"][name] = hashlib.sha256(library.skills[pilot.TARGET].playbook.encode()).hexdigest()
        return library

    async def measure(name, library, split):
        dataset = [(f"{split}-{t}-{i}", case) for t in range(trials)
                   for i, case in enumerate(pilot.cases(split, seed+t))]
        rows = await evaluate(library, dataset, predict)
        report["scores"][name + "/" + split] = rows
        report.setdefault("summary", {})[name + "/" + split] = dict(
            total=len(rows), exact=sum(r["exact"] for r in rows), strict=sum(r["passed"] for r in rows),
            wrong_calls=sum(r["unsafe"] for r in rows))
        print(name, split, sum(r["passed"] for r in rows), "/", len(rows), flush=True)
        save()
        return rows

    base = version("base", [])
    incumbent, selected, rules = base, "base", []
    dev = await measure(selected, base, "dev")
    for index in range(rounds):
        edits = pilot.propose(dev, rules)
        if not edits:
            break
        proposed = rules + edits
        if pilot.render(source[TARGET_PATH], proposed) == pilot.render(source[TARGET_PATH], rules):
            break
        name = f"candidate-{index+1}"
        candidate = version(name, proposed)
        result = await measure(name, candidate, "dev")
        check = gate(dev, result)
        report["gates"][name] = check
        if not check["passed"]:
            break
        incumbent, selected, rules, dev = candidate, name, proposed, result

    status = "keep_base"
    if selected != "base":
        for split in ("validation", "holdout"):
            before = await measure("base", base, split)
            after = await measure(selected, incumbent, split)
            check = gate(before, after)
            report["gates"][split] = check
            if not check["passed"]:
                break
        else:
            if original != snapshot():
                raise ValueError("Live skills changed during search")
            expected = pilot.render(source[TARGET_PATH], rules)
            for rel, text in source.items():
                if (out / selected / rel).read_text(encoding="utf8") != (expected if rel == TARGET_PATH else text):
                    raise ValueError("Candidate changed during evaluation")
            status = "review"
            report["candidate"] = selected
            diff = difflib.unified_diff(source[TARGET_PATH].splitlines(True), expected.splitlines(True),
                                        f"base/{TARGET_PATH}", f"{selected}/{TARGET_PATH}")
            (out / "review.diff").write_text("".join(diff), encoding="utf8")
    report["status"] = status
    save()
    return report


async def main(args):
    from anthropic import AsyncAnthropic
    cfg.load_env()
    model = cfg.model_settings()["model"]
    policy = args.policy.read_text(encoding="utf8")
    limit = asyncio.Semaphore(4)
    async with AsyncAnthropic(timeout=45, max_retries=1) as client:
        async def predict(library, prompt):
            async with limit:
                return await pilot.predict(client, model, library, prompt)
        report = await search(args.out, model, predict, policy, args.trials, args.seed, args.rounds, args.ablate)
        print(report["status"], report["gates"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=cfg.ROOT / "data/retail-assets/policy.md")
    parser.add_argument("--ablate", action="store_true",
                        help="Remove only the pilot rules in the baseline copy to replay the experiment")
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    asyncio.run(main(parser.parse_args()))
