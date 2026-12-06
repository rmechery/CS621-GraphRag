"""E5a / RQ3a: one-shot text-to-SQL with different schema contexts.

One LLM call per model x context x question, all 135 questions, k = 5 (the blueprint's fixed top-k):
  full                every table
  rag                 top-5 tables by embedding similarity (as in E4)
  rag+graph           top-5 + the graph step (Steiner connectors + 1 neighbour, as in E4)
  oracle              the gold tables only
Every context is CREATE TABLE statements plus the join conditions among the chosen tables from our LLM-inferred
join graph (the E4 rendering), so rag+graph vs rag measures the tables the graph step adds.

Scoring (sgraph/sql_eval.py) follows Spider 2.0: execute on the question's DB, compare to any acceptable gold
CSV. Calls are saved one per line in results/e5_oneshot.jsonl as they finish; a rerun skips rows already there,
so an interrupted run resumes. Paid calls stop before --budget (USD) would be passed.

    .venv/bin/python scripts/e5_oneshot.py --dry-run          # contexts, tokens, cost estimate; no calls
    .venv/bin/python scripts/e5_oneshot.py --limit 2          # smoke test: 2 questions
    .venv/bin/python scripts/e5_oneshot.py                    # full run (both models)
    .venv/bin/python scripts/e5_oneshot.py --summarize        # only rebuild the summary from the jsonl
Outputs: results/e5_oneshot.jsonl, results/e5_oneshot_summary.csv, results/e5_oneshot_tests.csv (McNemar).
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from math import comb
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e4_retrieval import N_NEIGHBOURS, graph_expand  # noqa: E402
from sgraph import llm  # noqa: E402
from sgraph.construct import PRIMARY, load_variant  # noqa: E402
from sgraph.data import load_questions, load_schema, read_document  # noqa: E402
from sgraph.embed import rank_tables  # noqa: E402
from sgraph.render import count_tokens, render_context  # noqa: E402
from sgraph.sql_eval import extract_sql, score  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
OUT = RESULTS / "e5_oneshot.jsonl"
K = 5
CONTEXTS = ["full", "rag", "rag+graph", "oracle"]
# (a, b): is a better than b?  oracle vs full: how much finding the right tables can matter at all.
COMPARISONS = [("rag+graph", "rag"), ("rag+graph", "full"), ("rag", "full"), ("oracle", "full")]
EST_OUTPUT_TOKENS = 900  # for the cost estimate before a model has saved rows (old deepseek runs: ~900)
PRICES = {"deepseek/deepseek-v4-pro": (0.89e-6, 1.51e-6), "qwen/qwen3-coder-next": (0.12e-6, 0.80e-6)}


# ---- contexts ------------------------------------------------------------------------------------
def context_tables(q, schema, g, k: int = K) -> dict[str, list[str]]:
    ranked = rank_tables(q.db_id, q.question)
    seeds = [t for t, _ in ranked[:k]]
    expanded = graph_expand(g, seeds, dict(ranked), N_NEIGHBOURS)
    return {"full": list(schema.tables), "rag": seeds, "rag+graph": expanded, "oracle": list(q.gold_tables)}


def build_contexts(q, schema, g) -> dict[str, dict]:
    """context name -> {tables, text, context_tokens, all_gold, prompt}."""
    knowledge = read_document(q.external_knowledge) if q.external_knowledge else None
    out = {}
    for name, tabs in context_tables(q, schema, g).items():
        text = render_context(schema, tabs, g)
        out[name] = {"tables": tabs, "text": text, "context_tokens": count_tokens(text),
                     "all_gold": set(q.gold_tables) <= set(tabs),
                     "prompt": llm.build_prompt(text, q.question, knowledge)}
    return out


# ---- running -------------------------------------------------------------------------------------
def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def score_reply(db_id: str, qid: str, reply: str, finish_reason: str | None) -> dict:
    """sql + score; a reply cut off at the token limit is status "truncated" unless it happens to be correct."""
    sql = extract_sql(reply)
    s = score(db_id, qid, sql)
    if finish_reason == "length" and not s["correct"]:
        s["status"] = "truncated"
    return {"sql": sql, **s}


def make_row(model: str, ctx_name: str, q, ctx: dict, gen: llm.Generation) -> dict:
    return {"model": model, "context": ctx_name, "id": q.id, "db": q.db_id, "n_gold": len(q.gold_tables),
            "tables": ctx["tables"], "n_tables": len(ctx["tables"]), "all_gold": ctx["all_gold"],
            "context_tokens": ctx["context_tokens"], "prompt_tokens": gen.prompt_tokens,
            "output_tokens": gen.output_tokens, "cost_usd": gen.cost_usd, "seconds": round(gen.seconds, 2),
            "finish_reason": gen.finish_reason, "host": gen.host,
            **score_reply(q.db_id, q.id, gen.text, gen.finish_reason), "reply": gen.text,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def estimate_call(model: str, prompt: str) -> float:
    p, c = PRICES.get(model, (1e-6, 2e-6))
    return count_tokens(prompt) * 1.1 * p + EST_OUTPUT_TOKENS * c  # 1.1: chat template, tokenizer differences


def run(models: list[str], questions, budget: float, out: Path = OUT, contexts=CONTEXTS,
        generate=llm.generate, workers: int = 8, log=print) -> str:
    """Resumable; returns "done", "over_budget" or "out_of_credit". Only this thread writes the file."""
    rows = load_rows(out)
    done = {(r["model"], r["context"], r["id"]) for r in rows}
    spent = sum(r["cost_usd"] for r in rows)
    seen_cost = defaultdict(list)
    for r in rows:
        seen_cost[r["model"]].append(r["cost_usd"])
    log(f"{out.name}: {len(rows)} rows already done, ${spent:.4f} spent of ${budget:.2f}")
    graphs = {}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        for q in questions:
            todo = [(m, c) for m in models for c in contexts if (m, c, q.id) not in done]
            if not todo:
                continue
            schema = load_schema(q.db_id)
            if q.db_id not in graphs:
                graphs[q.db_id] = load_variant(schema, PRIMARY)
            ctxs = build_contexts(q, schema, graphs[q.db_id])
            est = sum(mean(seen_cost[m]) if seen_cost[m] else estimate_call(m, ctxs[c]["prompt"]) for m, c in todo)
            if spent + est > budget:
                log(f"stopping before {q.id}: its calls (~${est:.4f}) would pass the ${budget:.2f} budget "
                    f"(spent ${spent:.4f}). Raise --budget and rerun to continue.")
                return "over_budget"
            futures = {pool.submit(generate, ctxs[c]["prompt"], m): (m, c) for m, c in todo}
            stop = None
            for fut, (m, c) in futures.items():
                try:
                    gen = fut.result()
                except llm.BudgetExhausted as e:
                    stop = "out_of_credit"
                    log(f"out of credit at {m}/{c}/{q.id}: {e}")
                    continue
                except Exception as e:  # not saved, so a rerun retries it
                    log(f"skip {m}/{c}/{q.id}: {type(e).__name__}: {e}")
                    continue
                row = make_row(m, c, q, ctxs[c], gen)
                f.write(json.dumps(row) + "\n")
                f.flush()
                spent += row["cost_usd"]
                seen_cost[m].append(row["cost_usd"])
            log(f"{q.id}: {len(todo)} calls, ${spent:.4f} spent")
            if stop:
                return stop
    return "done"


# ---- summary -------------------------------------------------------------------------------------
def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b (a right, b wrong) and c (the reverse)."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def complete(rows: list[dict], contexts=CONTEXTS) -> list[dict]:
    """Latest row per (model, context, id), only for questions that every context answered for that model."""
    last = {(r["model"], r["context"], r["id"]): r for r in rows}
    by_mq = defaultdict(set)
    for m, c, q in last:
        by_mq[m, q].add(c)
    return [r for (m, c, q), r in last.items() if by_mq[m, q] >= set(contexts)]


def summarize(rows: list[dict], contexts=CONTEXTS) -> list[dict]:
    rows = complete(rows, contexts)
    groups = defaultdict(list)
    for r in rows:
        groups[r["model"], r["context"]].append(r)
    out = []
    for (m, c), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], contexts.index(kv[0][1]))):
        hit = [r for r in rs if r["all_gold"]]
        miss = [r for r in rs if not r["all_gold"]]
        out.append({"model": m, "context": c, "questions": len(rs), "accuracy": mean(r["correct"] for r in rs),
                    "correct": sum(r["correct"] for r in rs),
                    "sql_error": mean(r["status"] == "sql_error" for r in rs),
                    "no_sql": mean(r["status"] == "no_sql" for r in rs),
                    "truncated": mean(r["status"] == "truncated" for r in rs),
                    "all_gold": mean(r["all_gold"] for r in rs),
                    "acc_all_gold": mean(r["correct"] for r in hit) if hit else None,
                    "acc_missing_gold": mean(r["correct"] for r in miss) if miss else None,
                    "tables": mean(r["n_tables"] for r in rs),
                    "context_tokens": mean(r["context_tokens"] for r in rs),
                    "prompt_tokens_mean": mean(r["prompt_tokens"] for r in rs),
                    "prompt_tokens_median": median(r["prompt_tokens"] for r in rs),
                    "output_tokens": mean(r["output_tokens"] for r in rs),
                    "cost_usd": sum(r["cost_usd"] for r in rs)})
    return out


def tests(rows: list[dict], comparisons=COMPARISONS, contexts=CONTEXTS) -> list[dict]:
    rows = complete(rows, contexts)
    right = {(r["model"], r["context"], r["id"]): bool(r["correct"]) for r in rows}
    out = []
    for m in sorted({r["model"] for r in rows}):
        ids = sorted({q for mm, _, q in right if mm == m})
        for a, b in comparisons:
            ab = sum(right[m, a, q] and not right[m, b, q] for q in ids)
            ba = sum(right[m, b, q] and not right[m, a, q] for q in ids)
            out.append({"model": m, "a": a, "b": b, "questions": len(ids),
                        "acc_a": mean(right[m, a, q] for q in ids), "acc_b": mean(right[m, b, q] for q in ids),
                        "a_only": ab, "b_only": ba, "p_mcnemar": mcnemar_exact(ab, ba)})
    return out


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if v is None else round(v, 4) if isinstance(v, float) else v for k, v in r.items()})


def rescore(out: Path = OUT):
    """Re-extract and re-score every saved reply (no calls), e.g. after a scorer fix."""
    rows = load_rows(out)
    for r in rows:
        r.update(score_reply(r["db"], r["id"], r["reply"], r["finish_reason"]))
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"rescored {len(rows)} rows")


def write_summary(out: Path = OUT):
    rows = load_rows(out)
    s, t = summarize(rows), tests(rows)
    if not s:
        print("no complete questions yet")
        return
    write_csv(RESULTS / "e5_oneshot_summary.csv", s)
    write_csv(RESULTS / "e5_oneshot_tests.csv", t)
    print("\n| model | context | acc | sql err | cut off | all gold in ctx | prompt tok |\n"
          "|---|---|---:|---:|---:|---:|---:|")
    for r in s:
        print(f"| {r['model']} | {r['context']} | {r['accuracy']:.1%} ({r['correct']}/{r['questions']}) | "
              f"{r['sql_error']:.0%} | {r['truncated']:.0%} | {r['all_gold']:.0%} | {r['prompt_tokens_mean']:.0f} |")
    print("\n| model | a vs b | acc a | acc b | a only | b only | p |\n|---|---|---:|---:|---:|---:|---:|")
    for r in t:
        print(f"| {r['model']} | {r['a']} vs {r['b']} | {r['acc_a']:.1%} | {r['acc_b']:.1%} | {r['a_only']} | "
              f"{r['b_only']} | {r['p_mcnemar']:.3f} |")


def dry_run(models: list[str], questions):
    """Contexts and a cost estimate, without calls."""
    tot, toks = defaultdict(float), defaultdict(list)
    for q in questions:
        schema = load_schema(q.db_id)
        ctxs = build_contexts(q, schema, load_variant(schema, PRIMARY))
        for c, ctx in ctxs.items():
            toks[c].append(ctx["context_tokens"])
            for m in models:
                tot[m] += estimate_call(m, ctx["prompt"])
    print(f"{len(questions)} questions x {len(CONTEXTS)} contexts x {len(models)} models = "
          f"{len(questions) * len(CONTEXTS) * len(models)} calls")
    for c in CONTEXTS:
        print(f"  {c:18s} mean context tokens {mean(toks[c]):7.0f}")
    for m in models:
        print(f"  {m}: estimated ${tot[m]:.2f} (at {EST_OUTPUT_TOKENS} output tokens per call)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(llm.MODELS), help=f"comma list of {list(llm.MODELS)}")
    ap.add_argument("--budget", type=float, default=3.0, help="USD cap over the whole jsonl")
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--ids", help="comma list of question ids (e.g. local039)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--rescore", action="store_true", help="re-score saved replies (no calls), then summarize")
    a = ap.parse_args()
    models = [llm.MODELS[m] for m in a.models.split(",")]
    questions = list(load_questions())[:a.limit]
    if a.ids:
        questions = [q for q in questions if q.id in set(a.ids.split(","))]
    if a.dry_run:
        return dry_run(models, questions)
    if a.rescore:
        rescore()
    elif not a.summarize:
        status = run(models, questions, a.budget, workers=a.workers)
        print(f"run status: {status}")
    write_summary()


if __name__ == "__main__":
    main()
