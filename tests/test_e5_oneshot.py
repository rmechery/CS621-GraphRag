"""E5a (RQ3a): the SQL scorer, the contexts, and the runner with a fake LLM (no API calls)."""
import sys
from pathlib import Path

import pytest

from sgraph import llm
from sgraph.data import DB_DIR, load_questions, load_schema
from sgraph.construct import PRIMARY, load_variant
from sgraph.embed import EMB_DIR
from sgraph.sql_eval import ExecResult, extract_sql, gold_files, gold_sql, is_correct, score, table_matches

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import e5_oneshot as e5  # noqa: E402

needs_data = pytest.mark.skipif(not (DB_DIR.exists() and EMB_DIR.exists()), reason="needs data/")

# Gold SQL whose output matches the gold CSVs. The other 8 of the 24 with gold SQL don't, because of the data:
# ties resolved differently (local219, local309) or a different metric/column set than the CSV (local003,
# local023, local029, local066, local131, local210).
GOLD_SQL_MATCHES = {"local004", "local008", "local017", "local019", "local022", "local038", "local039",
                    "local058", "local065", "local075", "local078", "local099", "local163", "local197",
                    "local199", "local301"}


# ---- matching ------------------------------------------------------------------------------------
def test_table_matches():
    gold = [["a", "1.0"], ["b", "2.004"]]
    assert table_matches([("b", 2), ("a", 1)], gold)                      # order ignored, tolerance 1e-2
    assert not table_matches([("b", 2), ("a", 1)], gold, ignore_order=False)
    assert table_matches([(1, "a", "x"), (2, "b", "y")], gold)            # extra predicted columns are fine
    assert not table_matches([("a", 1)], gold)                            # missing row
    assert not table_matches([("a", 1), ("b", 2.5)], gold)                # outside tolerance
    assert table_matches([("a", 9), ("b", 9)], gold, condition_cols=[0])  # only column 0 must match
    assert table_matches([], []) and not table_matches([("a",)], [])


def test_extract_sql():
    assert extract_sql("Here:\n```sql\nSELECT 1;\n```\nthanks") == "SELECT 1"
    assert extract_sql("<think>hmm</think>```SELECT 2```") == "SELECT 2"
    assert extract_sql("SELECT 3;") == "SELECT 3"
    assert extract_sql("") == ""
    assert extract_sql("```sql\nSELECT 4 FROM t WHERE") == "SELECT 4 FROM t WHERE"  # cut off, no closing fence


@needs_data
def test_truncated_status():
    assert e5.score_reply("E_commerce", "local002", "```sql\nSELECT", "length")["status"] == "truncated"
    assert e5.score_reply("E_commerce", "local002", "```sql\nSELECT 1```", "stop")["status"] == "wrong_result"


def test_mcnemar():
    assert e5.mcnemar_exact(0, 0) == 1.0
    assert e5.mcnemar_exact(5, 5) == 1.0
    assert e5.mcnemar_exact(10, 0) == pytest.approx(2 / 2 ** 10)
    assert e5.mcnemar_exact(0, 10) == e5.mcnemar_exact(10, 0)


@needs_data
def test_gold_sql_scores():
    qs = load_questions()
    with_sql = {q.id for q in qs if gold_sql(q.id)}
    assert len(with_sql) == 24 and all(gold_files(q.id) for q in qs)
    ok = {q.id for q in qs if q.id in with_sql and score(q.db_id, q.id, extract_sql(gold_sql(q.id)))["correct"]}
    assert ok == GOLD_SQL_MATCHES


@needs_data
def test_score_statuses():
    q = next(q for q in load_questions() if q.id == "local004")
    assert score(q.db_id, q.id, "")["status"] == "no_sql"
    assert score(q.db_id, q.id, "SELECT * FROM no_such_table")["status"] == "sql_error"
    assert score(q.db_id, q.id, "SELECT 1")["status"] == "wrong_result"
    assert not is_correct(ExecResult(error="x"), q.id)


# ---- contexts ------------------------------------------------------------------------------------
@needs_data
def test_contexts():
    for q in load_questions()[:20]:
        schema = load_schema(q.db_id)
        ctx = e5.build_contexts(q, schema, load_variant(schema, PRIMARY))
        assert list(ctx) == e5.CONTEXTS
        assert ctx["full"]["all_gold"] and ctx["oracle"]["all_gold"]
        assert ctx["rag"]["tables"] == ctx["rag+graph"]["tables"][:len(ctx["rag"]["tables"])] and len(ctx["rag"]["tables"]) == min(5, len(schema.tables))
        assert q.question in ctx["full"]["prompt"]


# ---- runner with a fake LLM ----------------------------------------------------------------------
def fake(cost=0.001):
    calls = []

    def generate(prompt, model):
        calls.append(model)
        return llm.Generation("```sql\nSELECT 1\n```", len(prompt) // 4, 10, cost, 0.0, "stop", "fake")
    return generate, calls


@needs_data
def test_run_resumes(tmp_path):
    out = tmp_path / "e5.jsonl"
    qs = list(load_questions())[:2]
    gen, calls = fake()
    assert e5.run(["m1", "m2"], qs, budget=10, out=out, generate=gen, log=lambda *_: None) == "done"
    assert len(calls) == 2 * 2 * len(e5.CONTEXTS)
    rows = e5.load_rows(out)
    assert {(r["model"], r["context"], r["id"]) for r in rows} == {(m, c, q.id) for m in ("m1", "m2")
                                                                   for c in e5.CONTEXTS for q in qs}
    assert all(r["sql"] == "SELECT 1" and r["status"] in ("wrong_result", "correct") for r in rows)
    e5.run(["m1", "m2"], qs, budget=10, out=out, generate=gen, log=lambda *_: None)
    assert len(calls) == 2 * 2 * len(e5.CONTEXTS)  # nothing redone
    s = e5.summarize(rows)
    assert len(s) == 2 * len(e5.CONTEXTS) and all(r["questions"] == 2 for r in s)
    assert all(r["a_only"] == r["b_only"] == 0 for r in e5.tests(rows))  # same answer everywhere


@needs_data
def test_run_budget(tmp_path):
    out = tmp_path / "e5.jsonl"
    gen, calls = fake(cost=1.0)
    # each question costs 4; observed cost per call is used once rows exist: 4 + 4 <= 9, the third would pass
    status = e5.run(["m"], list(load_questions())[:5], budget=9, out=out, generate=gen, log=lambda *_: None)
    assert status == "over_budget" and len(calls) == 8


@needs_data
def test_run_skips_failed_calls(tmp_path):
    out = tmp_path / "e5.jsonl"

    def flaky(prompt, model):
        raise RuntimeError("HTTP 500")
    assert e5.run(["m"], list(load_questions())[:1], budget=10, out=out, generate=flaky, log=lambda *_: None) == "done"
    assert e5.load_rows(out) == []  # failures are not saved, so a rerun retries them
