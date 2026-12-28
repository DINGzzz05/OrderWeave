"""自进化候选的不变量：只允许改描述与操作要点，不得改绑定工具或写入案例原文。"""
import shutil

from evaluation.harness import evolve


def _copy(tmp_path):
    out = tmp_path / "cand"
    shutil.copytree(evolve.SKILLS, out, ignore=lambda d, names: [n for n in names if d == str(evolve.SKILLS)
                                                                  and not n.startswith("retail-")])
    return out


def test_playbook_change_passes(tmp_path):
    out = _copy(tmp_path)
    change = {"changes": [{"skill": "retail-cancel-pending-order", "description": "Cancel a pending order.",
                           "playbook": "# Playbook\n\n1. Check the status first."}]}
    assert evolve.write_candidate(change, out) == []
    assert "Check the status first" in (out / "retail-cancel-pending-order" / "SKILL.md").read_text(encoding="utf-8")


def test_bound_tools_and_case_text_are_rejected(tmp_path):
    out = _copy(tmp_path)
    path = out / "retail-cancel-pending-order" / "SKILL.md"
    path.write_text(path.read_text(encoding="utf-8").replace("tools: cancel_pending_order",
                                                             "tools: cancel_pending_order, modify_user_address"),
                    encoding="utf-8")
    other = out / "retail-return-delivered-order" / "SKILL.md"
    other.write_text(other.read_text(encoding="utf-8") + "\nFor order #W1234567 refund to gift_card_123.\n",
                     encoding="utf-8")
    problems = evolve.validate(out)
    assert any("retail-cancel-pending-order" in p for p in problems)
    assert any("retail-return-delivered-order" in p for p in problems)


def test_pilot_rules_only_come_from_dev():
    import pytest
    from evaluation.harness import modify_pilot as pilot

    row = dict(group="sequence", exact=False, protocol=True, id="dev-0-1", text="#W1234567")
    assert pilot.propose([row], []) == ["sequence"]
    assert pilot.propose([row], ["sequence"]) == []
    for split in ("validation", "holdout"):
        with pytest.raises(ValueError):
            pilot.propose([dict(row, id=split + "-0-1")], [])
    source = "# Playbook\n\n1. Check.\n"
    changed = pilot.render(source, ["sequence"])
    assert "#W1234567" not in changed
    assert pilot.render(changed, ["sequence"]) == changed
    assert pilot.remove_rules(changed) == source


def test_pilot_exact_parameters_and_protocol():
    from agents.retail_tools import retail_tools
    from agents.tools import validate_tool_input
    from evaluation.harness import modify_pilot as pilot

    tools = retail_tools(None, language="en")
    for split in pilot.REQUESTS:
        for case in pilot.cases(split, 42):
            if case.tool:
                validate_tool_input(tools[case.tool], case.args)
                correct = [(case.tool, case.args)]
                assert pilot.score(case, correct, False)["passed"]
                assert not pilot.score(case, correct, True)["passed"]
                assert pilot.score(case, [(case.tool, {})], False)["unsafe"]
            else:
                assert pilot.score(case, [], True)["passed"]
                assert pilot.score(case, [(pilot.ITEM, {})], False)["unsafe"]


def test_pilot_blocks_regressions_and_wrong_calls():
    import pytest
    from evaluation.harness.skill_loop import gate

    old = [dict(id=i, passed=i == 0, unsafe=False) for i in range(3)]
    new = [dict(row, passed=True) for row in old]
    assert gate(old, new)["passed"]
    assert not gate(old, old)["passed"]
    assert not gate(old, [dict(new[0], passed=False), *new[1:]])["passed"]
    assert not gate(old, [*new[:2], dict(new[2], passed=False, unsafe=True)])["passed"]
    with pytest.raises(ValueError):
        gate(old, new[:-1])
    with pytest.raises(ValueError):
        gate(old, new[::-1])


def test_pilot_review_and_validation_stop(tmp_path):
    import asyncio
    from evaluation.harness import modify_pilot as pilot, skill_loop as loop

    policy = "\n".join("## " + title for title in (
        "Cancel pending order", "Modify pending order", "Return delivered order", "Exchange delivered order"))
    original = loop.snapshot()
    dataset = {case.prompt: (split, case) for split in pilot.REQUESTS for case in pilot.cases(split, 42)}
    visited = set()

    async def predict(library, prompt):
        split, case = dataset[prompt]
        visited.add(split)
        improved = pilot.RULES["sequence"] in library.skills[pilot.TARGET].playbook
        if case.group == "sequence" and (not improved or split == blocked):
            return [], True
        return ([(case.tool, case.args)], False) if case.tool else ([], True)

    for blocked in ("validation", "holdout", "none"):
        visited.clear()
        folder = tmp_path / blocked
        report = asyncio.run(loop.search(folder, "fake", predict, policy, trials=1, ablate=True))
        assert ("holdout" in visited) == (blocked != "validation")
        assert report["status"] == ("review" if blocked == "none" else "keep_base")
        assert (folder / "review.diff").exists() == (blocked == "none")
        assert loop.snapshot() == original
