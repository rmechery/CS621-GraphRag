"""E5b / RQ3b: the SQL agent with and without graph tools (sgraph/agent.py).

One agent run per model x arm x question, all 135 questions. Arms differ only in the tools: `base` has
search_tables, describe_table, run_sql; `graph` adds neighbours and join_path over our LLM-inferred join graph.

Each finished run is saved as one row in results/e5_agent.jsonl (scored like E5a) and its whole conversation as
one line in results/e5_agent_traces.jsonl, so runs can be re-scored or re-analysed without new calls. A rerun
skips finished runs. Paid calls stop before --budget (USD) would be passed (checked before each run, using the
mean cost of finished runs).

    .venv/bin/python scripts/e5_agent.py --dry-run                 # cost estimate; no calls
    .venv/bin/python scripts/e5_agent.py --limit 2 --budget 0.5    # smoke test
    .venv/bin/python scripts/e5_agent.py                           # full run
    .venv/bin/python scripts/e5_agent.py --summarize
Outputs: results/e5_agent.jsonl, results/e5_agent_traces.jsonl, results/e5_agent_summary.csv,
results/e5_agent_tests.csv (McNemar, graph vs base).
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e5_oneshot import load_rows, mcnemar_exact, write_csv  # noqa: E402
from sgraph import llm  # noqa: E402
from sgraph.agent import ARM_TOOLS, ARMS, MAX_CALLS, SYSTEM, TOOLS, run_agent, tables_in_sql, user_message  # noqa: E402
from sgraph.construct import PRIMARY, load_variant  # noqa: E402
from sgraph.data import load_questions, load_schema  # noqa: E402
from sgraph.render import count_tokens  # noqa: E402
from sgraph.sql_eval import score  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
OUT = RESULTS / "e5_agent.jsonl"
TRACES = RESULTS / "e5_agent_traces.jsonl"
GRAPH_TOOLS = {"neighbours", "join_path"}
PRICES = {"deepseek/deepseek-v4-pro": (0.89e-6, 1.51e-6), "qwen/qwen3-coder-next": (0.12e-6, 0.80e-6)}
# Cost-estimate assumptions, per tool call: tokens the assistant writes, tokens the tool result adds. Replace
# with the smoke test's real numbers.
EST_ASSISTANT, EST_RESULT, EST_FINAL = 80, 250, 250


def make_row(model: str, arm: str, q, schema, run) -> dict:
    names = list(schema.tables)
    gold = set(q.gold_tables)
    used = tables_in_sql(run.sql, names) if run.sql else []
    first = run.searches[0] if run.searches else []
    counts = Counter(c["name"] for c in run.tool_calls if c["name"] != "submit_sql")
    return {"model": model, "arm": arm, "id": q.id, "db": q.db_id, "n_gold": len(gold),
            "sql": run.sql, **score(q.db_id, q.id, run.sql), "submitted": run.submitted,
            "tool_calls": sum(counts.values()), "calls_by_tool": dict(counts),
            "used_graph_tools": any(n in GRAPH_TOOLS for n in counts), "hit_limit": sum(counts.values()) >= MAX_CALLS,
            "turns": run.turns, "prompt_tokens": run.prompt_tokens, "output_tokens": run.output_tokens,
            "cost_usd": run.cost_usd, "seconds": round(run.seconds, 2),
            "first_search": first, "first_search_recall": len(gold & set(first)) / len(gold) if gold else None,
            "sql_tables": used, "sql_all_gold": gold <= set(used),
            # a gold table the final SQL uses that the first search did not return: recovered by exploring
            "recovered": sorted((gold & set(used)) - set(first)) if first else [],
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def run(models: list[str], arms: list[str], questions, budget: float, out: Path = OUT, traces: Path = TRACES,
        chat=llm.chat, embed_fn=None, workers: int = 6, log=print) -> str:
    rows = load_rows(out)
    done = {(r["model"], r["arm"], r["id"]) for r in rows}
    spent = sum(r["cost_usd"] for r in rows)
    seen = defaultdict(list)
    for r in rows:
        seen[r["model"], r["arm"]].append(r["cost_usd"])
    log(f"{out.name}: {len(rows)} runs already done, ${spent:.4f} spent of ${budget:.2f}")
    todo = [(m, a, q) for q in questions for m in models for a in arms if (m, a, q.id) not in done]
    graphs = {}

    def one(m, a, q):
        schema = load_schema(q.db_id)
        return m, a, q, schema, run_agent(q, schema, graphs[q.db_id], a, m, chat=chat, embed_fn=embed_fn)

    for q in questions:
        if q.db_id not in graphs:
            graphs[q.db_id] = load_variant(load_schema(q.db_id), PRIMARY)
    out.parent.mkdir(parents=True, exist_ok=True)
    status = "done"
    with out.open("a") as f, traces.open("a") as tf, ThreadPoolExecutor(max_workers=workers) as pool:
        pending, i = {}, 0
        while i < len(todo) or pending:
            while i < len(todo) and len(pending) < workers and status == "done":
                m, a, q = todo[i]
                est = (mean(seen[m, a]) if seen[m, a] else 0.05) * (len(pending) + 1)
                if spent + est > budget:
                    log(f"stopping: the next runs (~${est:.4f}) would pass the ${budget:.2f} budget "
                        f"(spent ${spent:.4f}). Raise --budget and rerun to continue.")
                    status = "over_budget"
                    break
                pending[pool.submit(one, m, a, q)] = (m, a, q)
                i += 1
            if not pending:
                break
            fut = next(as_completed(pending))
            m, a, q = pending.pop(fut)
            try:
                _, _, _, schema, r = fut.result()
            except llm.BudgetExhausted as e:
                log(f"out of credit at {m}/{a}/{q.id}: {e}")
                status = "out_of_credit"
                continue
            except Exception as e:  # not saved, so a rerun retries it
                log(f"skip {m}/{a}/{q.id}: {type(e).__name__}: {e}")
                continue
            row = make_row(m, a, q, schema, r)
            f.write(json.dumps(row) + "\n")
            f.flush()
            tf.write(json.dumps({"model": m, "arm": a, "id": q.id, "messages": r.messages}) + "\n")
            tf.flush()
            spent += row["cost_usd"]
            seen[m, a].append(row["cost_usd"])
            log(f"{q.id} {m.split('/')[-1]} {a}: {row['status']}, {row['tool_calls']} calls, "
                f"${row['cost_usd']:.4f} (total ${spent:.4f})")
    return status


# ---- summary -------------------------------------------------------------------------------------
def paired(rows: list[dict], arms=ARMS) -> list[dict]:
    """Latest row per (model, arm, id), only for questions every arm finished for that model."""
    last = {(r["model"], r["arm"], r["id"]): r for r in rows}
    arms_by = defaultdict(set)
    for m, a, q in last:
        arms_by[m, q].add(a)
    return [r for (m, a, q), r in last.items() if arms_by[m, q] >= set(arms)]


def summarize(rows: list[dict], arms=ARMS) -> list[dict]:
    rows = paired(rows, arms)
    groups = defaultdict(list)
    for r in rows:
        groups[r["model"], r["arm"]].append(r)
    out = []
    for (m, a), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], arms.index(kv[0][1]))):
        tools = Counter()
        for r in rs:
            tools.update(r["calls_by_tool"])
        out.append({"model": m, "arm": a, "questions": len(rs), "accuracy": mean(r["correct"] for r in rs),
                    "correct": sum(r["correct"] for r in rs), "sql_error": mean(r["status"] == "sql_error" for r in rs),
                    "submitted": mean(r["submitted"] for r in rs), "hit_limit": mean(r["hit_limit"] for r in rs),
                    "tool_calls_mean": mean(r["tool_calls"] for r in rs),
                    "tool_calls_median": median(r["tool_calls"] for r in rs),
                    **{f"calls_{t}": tools[t] / len(rs) for t in TOOLS if t != "submit_sql"},
                    "used_graph_tools": mean(r["used_graph_tools"] for r in rs),
                    "first_search_recall": mean(r["first_search_recall"] or 0 for r in rs),
                    "sql_all_gold": mean(r["sql_all_gold"] for r in rs),
                    "recovered_any": mean(bool(r["recovered"]) for r in rs),
                    "tokens_mean": mean(r["prompt_tokens"] + r["output_tokens"] for r in rs),
                    "cost_per_question": mean(r["cost_usd"] for r in rs), "cost_usd": sum(r["cost_usd"] for r in rs)})
    return out


def tests(rows: list[dict], arms=ARMS) -> list[dict]:
    rows = paired(rows, arms)
    right = {(r["model"], r["arm"], r["id"]): bool(r["correct"]) for r in rows}
    out = []
    for m in sorted({r["model"] for r in rows}):
        ids = sorted({q for mm, _, q in right if mm == m})
        g_only = sum(right[m, "graph", q] and not right[m, "base", q] for q in ids)
        b_only = sum(right[m, "base", q] and not right[m, "graph", q] for q in ids)
        out.append({"model": m, "questions": len(ids), "acc_graph": mean(right[m, "graph", q] for q in ids),
                    "acc_base": mean(right[m, "base", q] for q in ids), "graph_only": g_only, "base_only": b_only,
                    "p_mcnemar": mcnemar_exact(g_only, b_only)})
    return out


def write_summary(out: Path = OUT):
    rows = load_rows(out)
    s, t = summarize(rows), tests(rows)
    if not s:
        print("no question finished by every arm yet")
        return
    write_csv(RESULTS / "e5_agent_summary.csv", s)
    write_csv(RESULTS / "e5_agent_tests.csv", t)
    print("\n| model | arm | acc | tool calls | graph tools used | SQL has all gold | tokens | $/question |\n"
          "|---|---|---:|---:|---:|---:|---:|---:|")
    for r in s:
        print(f"| {r['model']} | {r['arm']} | {r['accuracy']:.1%} ({r['correct']}/{r['questions']}) | "
              f"{r['tool_calls_mean']:.1f} | {r['used_graph_tools']:.0%} | {r['sql_all_gold']:.0%} | "
              f"{r['tokens_mean']:.0f} | {r['cost_per_question']:.4f} |")
    for r in t:
        print(f"{r['model']}: graph {r['acc_graph']:.1%} vs base {r['acc_base']:.1%}; graph only "
              f"{r['graph_only']}, base only {r['base_only']}, McNemar p = {r['p_mcnemar']:.3f}")


# ---- cost estimate -------------------------------------------------------------------------------
def estimate(models: list[str], arms: list[str], questions, calls=(6, 10, MAX_CALLS)) -> list[dict]:
    """Per scenario of n tool calls per run: every turn re-sends the conversation so far, so input tokens grow
    quadratically: sum over turns t = 0..n of (base + t * (EST_ASSISTANT + EST_RESULT))."""
    base = defaultdict(list)
    for q in questions:
        for a in arms:
            sys_text = SYSTEM.format(db=q.db_id, max_calls=MAX_CALLS)
            tools_text = json.dumps([TOOLS[n] for n in ARM_TOOLS[a]])
            base[a].append(count_tokens(sys_text) + count_tokens(tools_text) + count_tokens(user_message(q)) + 20)
    out = []
    for n in calls:
        for m in models:
            p, c = PRICES[m]
            for a in arms:
                inp = sum(sum(b + t * (EST_ASSISTANT + EST_RESULT) for t in range(n + 1)) for b in base[a])
                outp = len(base[a]) * (n * EST_ASSISTANT + EST_FINAL)
                out.append({"tool_calls": n, "model": m, "arm": a, "base_tokens": mean(base[a]),
                            "input_tokens_per_q": inp / len(base[a]), "usd": inp * p + outp * c})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(llm.MODELS), help=f"comma list of {list(llm.MODELS)}")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--budget", type=float, default=15.0, help="USD cap over the whole jsonl")
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--ids", help="comma list of question ids (e.g. local039)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    models = [llm.MODELS[m] for m in a.models.split(",")]
    arms = a.arms.split(",")
    questions = list(load_questions())[:a.limit]
    if a.ids:
        questions = [q for q in questions if q.id in set(a.ids.split(","))]
    if a.dry_run:
        est = estimate(models, arms, questions)
        print(f"{len(questions)} questions x {len(arms)} arms x {len(models)} models; assumes {EST_ASSISTANT} "
              f"assistant + {EST_RESULT} tool-result tokens per call\n")
        print("| tool calls / run | model | arm | base prompt | input tok / question | USD |\n|---:|---|---|---:|---:|---:|")
        for r in est:
            print(f"| {r['tool_calls']} | {r['model']} | {r['arm']} | {r['base_tokens']:.0f} | "
                  f"{r['input_tokens_per_q']:.0f} | {r['usd']:.2f} |")
        for n in sorted({r["tool_calls"] for r in est}):
            print(f"total at {n} calls/run: ${sum(r['usd'] for r in est if r['tool_calls'] == n):.2f}")
        return
    if not a.summarize:
        print(f"run status: {run(models, arms, questions, a.budget, workers=a.workers)}")
    write_summary()


if __name__ == "__main__":
    main()
