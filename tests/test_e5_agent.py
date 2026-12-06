"""E5b (RQ3b): the agent's tools and loop with a scripted fake model (no API calls)."""
import json
import sys
from pathlib import Path

import pytest

from sgraph import llm
from sgraph.agent import ARM_TOOLS, MAX_CALLS, Tools, run_agent, tables_in_sql
from sgraph.construct import PRIMARY, load_variant
from sgraph.data import DB_DIR, load_questions, load_schema
from sgraph.embed import EMB_DIR
from sgraph.sql_eval import extract_sql, gold_sql

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import e5_agent as e5b  # noqa: E402

needs_data = pytest.mark.skipif(not (DB_DIR.exists() and EMB_DIR.exists()), reason="needs data/")


def no_embed(texts):
    raise AssertionError("tests must not embed (use the question text, which is cached)")


def q_by_id(qid):
    return next(q for q in load_questions() if q.id == qid)


def setup(qid="local004"):
    q = q_by_id(qid)
    schema = load_schema(q.db_id)
    return q, schema, load_variant(schema, PRIMARY)


def turn(*calls, content=None):
    """A fake assistant turn making the given (name, args) tool calls."""
    tc = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
          for i, (n, a) in enumerate(calls)]
    msg = {"role": "assistant", "content": content, **({"tool_calls": tc} if tc else {})}
    return llm.ChatTurn(msg, 100, 10, 0.001, 0.0, "tool_calls" if tc else "stop", "fake")


def scripted(*turns):
    """A fake chat that plays the given turns in order and records what it was sent."""
    seen = []

    def chat(messages, model, tools=None, tool_choice=None):
        seen.append({"n_messages": len(messages), "tools": [t["function"]["name"] for t in tools or []],
                     "tool_choice": tool_choice, "last": messages[-1]})
        return turns[len(seen) - 1]
    return chat, seen


def test_tables_in_sql():
    names = ["orders", "order_items", "customers", "Order"]
    sql = 'SELECT * FROM orders o JOIN "order_items" i ON o.id = i.order_id WHERE customers_x = 1'
    assert tables_in_sql(sql, names) == ["orders", "order_items"]


# ---- tools ---------------------------------------------------------------------------------------
@needs_data
def test_tools():
    q, schema, g = setup()
    t = Tools(q.db_id, schema, g, embed_fn=no_embed)
    found = t.search_tables(q.question, k=3).splitlines()
    assert len(found) == 3 and all(" (" in line for line in found)
    gold = q.gold_tables[0]
    assert t.describe_table(gold.upper()).startswith(f'CREATE TABLE "{gold}"')  # case-insensitive
    assert t.describe_table("nope").startswith("Error: no table")
    assert t.run_sql(f'SELECT COUNT(*) FROM "{gold}"').endswith("(1 rows)")
    assert t.run_sql("SELECT * FROM nope").startswith("Error:")
    assert t.run_sql("DELETE FROM orders").startswith("Error:")  # read-only
    big = max(schema.tables, key=lambda n: 0 if n not in g else len(g[n]))
    assert all(":" in line for line in t.neighbours(big).splitlines())
    path = t.join_path(q.gold_tables)
    assert path.startswith("connecting tables:") and "join conditions" in path
    assert t.call("describe_table", {"wrong": 1}).startswith("Error: bad arguments")


# ---- loop ----------------------------------------------------------------------------------------
@needs_data
def test_agent_submits_and_scores():
    q, schema, g = setup("local004")
    sql = extract_sql(gold_sql(q.id))
    chat, seen = scripted(turn(("search_tables", {"query": q.question})),
                          turn(("describe_table", {"table": q.gold_tables[0]}), ("neighbours", {"table": q.gold_tables[0]})),
                          turn(("submit_sql", {"query": sql + ";"})))
    run = run_agent(q, schema, g, "graph", "m", chat=chat, embed_fn=no_embed)
    assert run.submitted and run.sql == sql and run.turns == 3
    assert [c["name"] for c in run.tool_calls] == ["search_tables", "describe_table", "neighbours", "submit_sql"]
    assert seen[0]["tools"] == ARM_TOOLS["graph"] and seen[0]["tool_choice"] is None
    assert seen[2]["n_messages"] == 2 + 2 + 3  # system, user, (assistant, tool), (assistant, tool, tool)
    row = e5b.make_row("m", "graph", q, schema, run)
    assert row["correct"] and row["tool_calls"] == 3 and row["used_graph_tools"]
    assert set(row["first_search"]) and row["sql_all_gold"]
    assert row["calls_by_tool"] == {"search_tables": 1, "describe_table": 1, "neighbours": 1}


@needs_data
def test_base_arm_has_no_graph_tools():
    q, schema, g = setup()
    chat, seen = scripted(turn(("neighbours", {"table": q.gold_tables[0]})), turn(("submit_sql", {"query": "SELECT 1"})))
    run = run_agent(q, schema, g, "base", "m", chat=chat, embed_fn=no_embed)
    assert seen[0]["tools"] == ARM_TOOLS["base"]
    assert seen[1]["last"]["content"].startswith("Error: neighbours is not available")
    assert run.submitted and not e5b.make_row("m", "base", q, schema, run)["correct"]


@needs_data
def test_limit_forces_submit():
    q, schema, g = setup()
    loop = [turn(("run_sql", {"query": "SELECT 1"}))] * MAX_CALLS + [turn(("submit_sql", {"query": "SELECT 2"}))]
    chat, seen = scripted(*loop)
    run = run_agent(q, schema, g, "base", "m", chat=chat, embed_fn=no_embed)
    assert run.sql == "SELECT 2" and len(run.tool_calls) == MAX_CALLS + 1
    assert all(s["tool_choice"] is None for s in seen[:MAX_CALLS])
    assert seen[MAX_CALLS]["tool_choice"]["function"]["name"] == "submit_sql"


@needs_data
def test_text_answer_and_nudge():
    q, schema, g = setup()
    chat, seen = scripted(turn(content="Let me think."), turn(content="```sql\nSELECT 3;\n```"))
    run = run_agent(q, schema, g, "base", "m", chat=chat, embed_fn=no_embed)
    assert run.sql == "SELECT 3" and not run.submitted
    assert seen[1]["last"]["content"].startswith("Call a tool")


# ---- runner --------------------------------------------------------------------------------------
@needs_data
def test_run_resumes(tmp_path):
    qs = list(load_questions())[:2]
    calls = []

    def chat(messages, model, tools=None, tool_choice=None):
        calls.append(model)
        if len(messages) == 2:
            return turn(("search_tables", {"query": messages[1]["content"].split("\n")[1]}))
        return turn(("submit_sql", {"query": "SELECT 1"}))
    out, tr = tmp_path / "a.jsonl", tmp_path / "t.jsonl"
    assert e5b.run(["m"], ["base", "graph"], qs, 10, out, tr, chat=chat, embed_fn=no_embed, log=lambda *_: None) == "done"
    assert len(calls) == 2 * 2 * 2
    rows = e5b.load_rows(out)
    assert len(rows) == 4 and len(tr.read_text().splitlines()) == 4
    e5b.run(["m"], ["base", "graph"], qs, 10, out, tr, chat=chat, embed_fn=no_embed, log=lambda *_: None)
    assert len(calls) == 8  # nothing redone
    s = e5b.summarize(rows)
    assert [r["arm"] for r in s] == ["base", "graph"] and all(r["tool_calls_mean"] == 1 for r in s)
    assert e5b.tests(rows)[0]["graph_only"] == 0


@needs_data
def test_estimate():
    est = e5b.estimate(list(e5b.PRICES), ["base", "graph"], list(load_questions())[:5], calls=(5, 10))
    by = {(r["tool_calls"], r["model"], r["arm"]): r for r in est}
    m = "deepseek/deepseek-v4-pro"
    assert by[5, m, "graph"]["base_tokens"] > by[5, m, "base"]["base_tokens"]  # two more tool specs
    assert by[10, m, "base"]["usd"] > 2 * by[5, m, "base"]["usd"]                # grows faster than linearly
