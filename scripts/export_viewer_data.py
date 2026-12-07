"""Export data for the viewer site (viewer/): the graphs of every database and the results of the last experiment.

  viewer/src/data/graphs.json         per database: tables, the LLM graph and the old (declared + name rules) graph,
                                      and its questions with their gold tables and the connecting tables
  viewer/public/results/index.json    E5 results: one row per question x method (status, tokens, cost)
  viewer/public/results/q/<id>.json   E5 details for one question: gold result, each method's SQL, its result
                                      preview and error, the one-shot reply, the agent's trace

The SQL of every result is run again (read-only, locally) to show the first rows it returns. Rerun after new
results or a changed construction, then rebuild the viewer.

    .venv/bin/python scripts/export_viewer_data.py            # both
    .venv/bin/python scripts/export_viewer_data.py --graphs   # graphs only (fast)
"""
import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sgraph.annotations import load_llm_graph  # noqa: E402
from sgraph.connect import steiner_connect  # noqa: E402
from sgraph.construct import build_graph  # noqa: E402
from sgraph.data import db_ids, load_questions, load_schema  # noqa: E402
from sgraph.sql_eval import gold_files, read_gold_csv, run_question_sql  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GRAPHS_OUT = ROOT / "viewer" / "src" / "data" / "graphs.json"
RESULTS_OUT = ROOT / "viewer" / "public" / "results"
ONESHOT = ROOT / "results" / "e5_oneshot.jsonl"
AGENT = ROOT / "results" / "e5_agent.jsonl"
TRACES = ROOT / "results" / "e5_agent_traces.jsonl"

CONTEXTS = ["full", "rag", "rag+graph", "oracle"]
ARMS = ["base", "graph"]
PREVIEW_ROWS = 10
TOOL_RESULT_CHARS = 1500


# ---- graphs --------------------------------------------------------------------------------------
def export_db(db_id: str, questions: list) -> dict:
    schema = load_schema(db_id)
    old = build_graph(schema, {"declared", "name"})
    llm = load_llm_graph(db_id)
    nodes = [{"id": name, "kind": llm.nodes[name]["kind"],
              "columns": [{"name": c.name, "type": c.type, "pk": c.name in t.primary_keys} for c in t.columns]}
             for name, t in schema.tables.items()]
    edges = {}
    for which, g in (("old", old), ("llm", llm)):
        for a, b, d in g.edges(data=True):
            a, b = sorted((a, b))
            e = edges.setdefault((a, b), {"source": a, "target": b, "old": None, "llm": None})
            e[which] = {"on": d["on"], "sources": sorted(d["sources"])}
    for e in edges.values():
        e["status"] = "both" if e["old"] and e["llm"] else ("old" if e["old"] else "llm")
    count = {s: sum(e["status"] == s for e in edges.values()) for s in ("both", "old", "llm")}
    qs = [{"id": q.id, "question": q.question, "gold": q.gold_tables,
           "connectors": steiner_connect(llm, q.gold_tables)} for q in questions]
    return {
        "id": db_id, "n_questions": len(qs), "declared_fks": bool(schema.foreign_keys),
        "stats": {"tables": len(nodes), "old_edges": old.number_of_edges(), "llm_edges": llm.number_of_edges(),
                  "shared": count["both"], "old_only": count["old"], "llm_only": count["llm"]},
        "nodes": nodes,
        "edges": sorted(edges.values(), key=lambda e: (e["source"], e["target"])),
        "questions": qs,
    }


def export_graphs():
    by_db = defaultdict(list)
    for q in load_questions():
        by_db[q.db_id].append(q)
    data = [export_db(db, by_db.get(db, [])) for db in db_ids()]
    GRAPHS_OUT.parent.mkdir(parents=True, exist_ok=True)
    GRAPHS_OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {GRAPHS_OUT.relative_to(ROOT)}: {len(data)} databases, {GRAPHS_OUT.stat().st_size / 1024:.0f} KB")


# ---- results -------------------------------------------------------------------------------------
def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


def complete_models(oneshot: list[dict], agent: list[dict], n_questions: int) -> list[str]:
    """Models with every question answered under every one-shot context (smoke runs are left out)."""
    done = defaultdict(set)
    for r in oneshot:
        done[r["model"]].add((r["id"], r["context"]))
    return sorted(m for m, s in done.items() if len(s) == n_questions * len(CONTEXTS))


def preview(db_id: str, sql: str) -> dict | None:
    if not sql:
        return None
    res = run_question_sql(db_id, sql, timeout=10, max_rows=PREVIEW_ROWS + 1)
    if res.error:
        return None
    return {"columns": list(res.columns), "rows": [[_cell(v) for v in row] for row in res.rows[:PREVIEW_ROWS]],
            "more": len(res.rows) > PREVIEW_ROWS}


def _cell(v):
    return v if isinstance(v, (int, float)) or v is None else str(v)[:120]


def gold_preview(qid: str) -> list[dict]:
    out = []
    for p in gold_files(qid):
        with p.open() as f:
            header = next(iter(f), "").rstrip("\n").split(",")
        rows = read_gold_csv(p)
        out.append({"file": p.name, "columns": header, "rows": [list(r) for r in rows[:PREVIEW_ROWS]],
                    "total": len(rows)})
    return out


def trace_steps(messages: list[dict]) -> list[dict]:
    """The agent's run as steps: what it said, each tool call and its (shortened) result."""
    results = {m["tool_call_id"]: m["content"] for m in messages if m.get("role") == "tool"}
    steps = []
    for m in messages:
        if m.get("role") == "user" and steps:  # a nudge
            steps.append({"kind": "nudge", "text": m["content"]})
        if m.get("role") != "assistant":
            continue
        if (m.get("content") or "").strip():
            steps.append({"kind": "say", "text": m["content"].strip()})
        for c in m.get("tool_calls") or []:
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = c["function"].get("arguments")
            out = results.get(c["id"], "")
            steps.append({"kind": "call", "tool": c["function"]["name"], "args": args,
                          "result": out[:TOOL_RESULT_CHARS] + ("\n... (shortened)" if len(out) > TOOL_RESULT_CHARS else "")})
    return steps


def export_results():
    questions = {q.id: q for q in load_questions()}
    oneshot, agent = load_jsonl(ONESHOT), load_jsonl(AGENT)
    traces = {(t["model"], t["arm"], t["id"]): t["messages"] for t in load_jsonl(TRACES)}
    models = complete_models(oneshot, agent, len(questions))
    if not models:
        print("no complete E5 runs to export")
        return

    index, details = [], defaultdict(lambda: {"runs": []})
    for r in oneshot:
        if r["model"] not in models:
            continue
        index.append({"id": r["id"], "model": r["model"], "method": r["context"], "kind": "one-shot",
                      "status": r["status"], "prompt_tokens": r["prompt_tokens"], "cost_usd": r["cost_usd"],
                      "all_gold": r["all_gold"]})
        details[r["id"]]["runs"].append({
            "model": r["model"], "method": r["context"], "kind": "one-shot", "status": r["status"],
            "sql": r["sql"], "error": r["error"], "pred_rows": r["pred_rows"], "reply": r["reply"],
            "tables": r["tables"], "all_gold": r["all_gold"], "prompt_tokens": r["prompt_tokens"],
            "output_tokens": r["output_tokens"], "cost_usd": r["cost_usd"], "seconds": r["seconds"],
            "finish_reason": r["finish_reason"], "preview": preview(r["db"], r["sql"])})
    for r in agent:
        if r["model"] not in models:
            continue
        method = f"agent:{r['arm']}"
        index.append({"id": r["id"], "model": r["model"], "method": method, "kind": "agent", "status": r["status"],
                      "prompt_tokens": r["prompt_tokens"], "cost_usd": r["cost_usd"],
                      "all_gold": r["sql_all_gold"], "tool_calls": r["tool_calls"],
                      "used_graph_tools": r["used_graph_tools"]})
        details[r["id"]]["runs"].append({
            "model": r["model"], "method": method, "kind": "agent", "status": r["status"], "sql": r["sql"],
            "error": r["error"], "pred_rows": r["pred_rows"], "submitted": r["submitted"],
            "tool_calls": r["tool_calls"], "calls_by_tool": r["calls_by_tool"], "hit_limit": r["hit_limit"],
            "used_graph_tools": r["used_graph_tools"], "tables": r["sql_tables"], "all_gold": r["sql_all_gold"],
            "prompt_tokens": r["prompt_tokens"], "output_tokens": r["output_tokens"], "cost_usd": r["cost_usd"],
            "seconds": r["seconds"], "preview": preview(r["db"], r["sql"]),
            "steps": trace_steps(traces.get((r["model"], r["arm"], r["id"]), []))})

    order = {m: i for i, m in enumerate(CONTEXTS + [f"agent:{a}" for a in ARMS])}
    if RESULTS_OUT.exists():
        shutil.rmtree(RESULTS_OUT)
    (RESULTS_OUT / "q").mkdir(parents=True)
    qlist = []
    for qid in sorted(details):
        q = questions[qid]
        d = details[qid]
        d["runs"].sort(key=lambda x: (x["model"], order.get(x["method"], 99)))
        d.update({"id": qid, "db": q.db_id, "question": q.question, "gold_tables": q.gold_tables,
                  "gold": gold_preview(qid)})
        (RESULTS_OUT / "q" / f"{qid}.json").write_text(json.dumps(d, separators=(",", ":")))
        qlist.append({"id": qid, "db": q.db_id, "question": q.question, "n_gold": len(q.gold_tables)})
    index.sort(key=lambda x: (x["id"], x["model"], order.get(x["method"], 99)))
    methods = [m for m in order if any(r["method"] == m for r in index)]
    (RESULTS_OUT / "index.json").write_text(json.dumps(
        {"models": models, "methods": methods, "questions": qlist, "rows": index}, separators=(",", ":")))
    size = sum(p.stat().st_size for p in RESULTS_OUT.rglob("*.json")) / 1024
    print(f"wrote {RESULTS_OUT.relative_to(ROOT)}/: {len(qlist)} questions, {len(index)} results, "
          f"models {models}, {size:.0f} KB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", action="store_true", help="graphs only")
    ap.add_argument("--results", action="store_true", help="results only")
    a = ap.parse_args()
    if not a.results:
        export_graphs()
    if not a.graphs:
        export_results()


if __name__ == "__main__":
    main()
