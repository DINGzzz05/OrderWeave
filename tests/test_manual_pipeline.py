import asyncio
from types import SimpleNamespace as NS

import pytest

from agents.agent_loop import run_tool_loop
from agents.manual_guard import check_manual
from mcp_tools.manual_pipeline import make_manual_spec, resolve, expand, parent_store


def row(key, heading="Wash", doc="dyson_v12.pdf"):
    return dict(doc_id=doc, evidence_id=key, page=9, heading_path=[heading, "Step"],
                content="Wash filter with water.", rerank_score=.99)


class Search:
    def search(self, query, k, doc, *, keywords):
        return [row("a")] if query == "wash" else [dict(row("a"), rerank_score=.01)]


def tool(root):
    return make_manual_spec(root / "chunks.jsonl", [row("a"), row("b")], Search())


def test_parent_boundaries(tmp_path):
    db = parent_store(tmp_path, [row("a"), row("b"), row("c", "Other"), row("d", doc="other")])
    assert [r["evidence_id"] for r in expand(db, [row("a")])] == ["a", "b"]
    assert [r["evidence_id"] for r in expand(db, [row("a"), row("b")])] == ["a", "b"]


def test_resolution(tmp_path):
    docs = ["a", "b"]
    mapping = {"a": {"product_ids": ["123"], "aliases": ["x"]}, "b": {"aliases": ["x"]}}
    assert resolve(docs, {"product": "x"}, mapping)[0] is None
    assert resolve(docs, {"product_id": "123"}, mapping)[0] == "a"
    assert resolve(docs, {"product_id": "123", "doc_id": "b"}, mapping)[0] is None


def test_actions(tmp_path):
    spec = tool(tmp_path)
    def ask(**args):
        return asyncio.run(spec.handler(None, dict(query="unknown", **args)))
    assert ask()["action"] == "clarify"
    data = ask(product="戴森 V12", rewrite="wash")
    assert data["action"] == "answer" and data["coverage"][0]["retries"] == 1
    assert ask(product="戴森 V12", rewrite="wash", subqueries=[{"query": "bad"}])["action"] == "abstain"
    with pytest.raises(ValueError):
        ask(product="Dyson V12", subqueries=["bad"])


@pytest.mark.parametrize("decision", ["YES", "NO"])
def test_loop_revises_invalid_id_then_verifies(tmp_path, decision):
    spec = tool(tmp_path)
    steps = iter([[dict(type="tool_use", id="t", name=spec.name, input=dict(query="wash", product="Dyson V12"))],
                  [dict(type="text", text="Wash [fake]")], [dict(type="text", text="Wash [a] [b]")], [decision]])
    async def create(**kw):
        return NS(content=next(steps))
    agent = NS(language="en", agent_type=NS(value="technical"), _model="test", profile=NS(max_tokens=256, temperature=0),
               _client=NS(messages=NS(create=create)), _knowledge_hit_count=lambda *args: 0)
    out = asyncio.run(run_tool_loop(agent, NS(message="wash"), [], {spec.name: spec}, [],
                                    system="", stop_check=lambda *args: False))
    assert ("dyson_v12.pdf PDF p. 9" in out.content) == (decision == "YES")
    assert out.content.count("PDF p.") <= 1
    assert "fake" not in out.content and "[a]" not in out.content


def test_reject_unsupported_number(tmp_path):
    result = asyncio.run(tool(tmp_path).handler(None, dict(query="wash", product="Dyson V12")))
    text, feedback = asyncio.run(check_manual(None, None, result, "Wash 100 hours [a]", []))
    assert feedback and "100" not in text


def test_flat_manual_keeps_page_steps_together(tmp_path):
    rows = [dict(row(str(n)), heading_path=[f"Step {n}"]) for n in range(7)]
    db = parent_store(tmp_path, rows + [dict(row("next"), page=10)])
    assert len(expand(db, [rows[3]])) == 7


def test_order_sku_must_match_current_tool_results(tmp_path):
    spec = tool(tmp_path)
    steps = iter([[dict(type="tool_use", id="t", name=spec.name, input=dict(query="wash", product_id="fake"))],
                  [dict(type="text", text="Wash [a]")]])
    async def create(**kw):
        return NS(content=next(steps))
    agent = NS(language="en", agent_type=NS(value="general"), _model="test", profile=NS(max_tokens=256, temperature=0),
               _client=NS(messages=NS(create=create)), _knowledge_hit_count=lambda *args: 0)
    out = asyncio.run(run_tool_loop(agent, NS(message="wash"), [], {spec.name: spec}, [],
                                    system="", stop_check=lambda *args: False))
    assert not out.tool_traces[0]["success"]
    assert "verify" in out.content
