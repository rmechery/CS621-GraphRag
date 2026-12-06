"""E4 / RQ2: retrieval, and what the graph adds to it. No network (cached embeddings), no LLM, no tuning.

Retrieval (rag): the question's own DB, tables ranked by cosine similarity to the question (qwen3-embedding-8b,
sgraph/embed.py); keep the top k. k is swept (KS) instead of tuned, so every question is evaluated (all 135,
no dev/test split) and the result is a curve of coverage against context size.

Graph step, added to the same top-k tables: the Steiner connectors between them, plus the N_NEIGHBOURS best
1-hop neighbours of the retrieved tables by the same question score. N is fixed in advance at 1 (E2/E3: the
tables a question needs are usually joined directly); 0 and 2 are reported as a robustness check.
  join_graph   our LLM-inferred join graph
  declared     the foreign keys declared in the SQLite files
  random       the top-k tables plus as many random tables as join_graph added (exact expected values)
  full         every table (one reference point)

Tokens: the context as CREATE TABLE statements plus the join conditions among the chosen tables from our graph,
rendered the same way for every method (sgraph/render.py), counted with the Qwen3 tokenizer. For random, the
expected tokens use each candidate table's own CREATE TABLE size.

Outputs:
  results/e4_retrieval.csv   one row per question x method x k (x N for the graph methods)
  results/e4_summary.csv     means per method x N x k
  results/e4_missed.csv      every gold table rag misses at k = MISSED_K: hops from the retrieved tables in each
                             graph, and whether the graph step recovers it
and a markdown summary on stdout.

    .venv/bin/python scripts/e4_retrieval.py
"""
import csv
import sys
from collections import defaultdict
from math import comb
from pathlib import Path
from statistics import mean

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sgraph.connect import steiner_connect  # noqa: E402
from sgraph.construct import PRIMARY, load_variant  # noqa: E402
from sgraph.data import load_questions, load_schema  # noqa: E402
from sgraph.embed import rank_tables  # noqa: E402
from sgraph.render import count_tokens, render_context, render_table  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
KS = [1, 2, 3, 4, 5, 6, 8, 10]
N_NEIGHBOURS = 1          # the graph step's setting, fixed in advance
N_ROBUSTNESS = [0, 1, 2]  # also computed, for the appendix
MISSED_K = 5              # the blueprint's fixed top-k, for the missed-table breakdown
GRAPHS = {"join_graph": PRIMARY, "declared": "declared"}
METHODS = ["rag", *GRAPHS, "random", "full"]


# ---- selection -----------------------------------------------------------------------------------
def graph_expand(g: nx.Graph, seeds: list[str], score: dict[str, float], n: int) -> list[str]:
    """Seeds, then their Steiner connectors, then the top n 1-hop neighbours of the seeds by question score."""
    out = list(seeds)
    out += [c for c in steiner_connect(g, seeds) if c not in out]
    nbrs = {x for s in seeds if s in g for x in g[s]} - set(out)
    return out + sorted(nbrs, key=lambda t: (-score[t], t))[:n]


def random_expected(seeds: list[str], k: int, all_tables: list[str], gold: list[str],
                    table_tokens: dict[str, int]) -> dict:
    """Seeds plus k tables drawn uniformly from the rest: expected recall, P(all gold), expected extra tokens."""
    rest = [t for t in all_tables if t not in set(seeds)]
    k = min(k, len(rest))
    miss = len(set(gold) - set(seeds))
    have = len(gold) - miss
    if not rest or k == 0:
        return {"recall": have / len(gold), "all_gold": float(miss == 0), "n_tables": len(seeds), "extra_tokens": 0.0}
    m = len(rest)
    p_all = comb(m - miss, k - miss) / comb(m, k) if k >= miss else 0.0
    return {"recall": (have + k * miss / m) / len(gold), "all_gold": p_all, "n_tables": len(seeds) + k,
            "extra_tokens": k * mean(table_tokens[t] for t in rest)}


# ---- evaluation ----------------------------------------------------------------------------------
def question_rows(q, schema, graphs: dict[str, nx.Graph], ks=KS, ns=N_ROBUSTNESS) -> list[dict]:
    ranked = rank_tables(q.db_id, q.question)
    score = dict(ranked)
    ours = graphs["join_graph"]
    all_tables = list(schema.tables)
    table_tokens = {t: count_tokens(render_table(schema.tables[t])) for t in all_tables}
    gold = set(q.gold_tables)
    base = {"id": q.id, "db": q.db_id, "n_gold": len(gold), "db_tables": len(all_tables)}

    def row(method, k, n, tabs, seeds):
        added = [t for t in tabs if t not in set(seeds)]
        hit = len(set(tabs) & gold)
        return {**base, "method": method, "k": k, "n_neighbours": n, "n_tables": len(tabs),
                "added": len(added), "added_gold": len(set(added) & gold),
                "recall": hit / len(gold), "all_gold": float(gold <= set(tabs)),
                "tokens": count_tokens(render_context(schema, tabs, ours))}

    rows = []
    for k in ks:
        seeds = [t for t, _ in ranked[:k]]
        rows.append(row("rag", k, None, seeds, seeds))
        for n in ns:
            for m, g in graphs.items():
                rows.append(row(m, k, n, graph_expand(g, seeds, score, n), seeds))
            added = rows[-len(graphs)]["added"]  # join_graph's additions, for the size-matched random baseline
            rnd = random_expected(seeds, added, all_tables, list(gold), table_tokens)
            rows.append({**base, "method": "random", "k": k, "n_neighbours": n, "n_tables": rnd["n_tables"],
                         "added": rnd["n_tables"] - len(seeds), "added_gold": None, "recall": rnd["recall"],
                         "all_gold": rnd["all_gold"],
                         "tokens": count_tokens(render_context(schema, seeds, ours)) + rnd["extra_tokens"]})
    rows.append(row("full", None, None, all_tables, all_tables))
    return rows


def missed_rows(q, graphs: dict[str, nx.Graph], k: int = MISSED_K, n: int = N_NEIGHBOURS) -> list[dict]:
    """Gold tables rag misses at top-k: hops from the nearest retrieved table in each graph, and whether the
    graph step on those retrieved tables recovers it."""
    ranked = rank_tables(q.db_id, q.question)
    seeds = [t for t, _ in ranked[:k]]
    out = []
    for t in q.gold_tables:
        if t in seeds:
            continue
        r = {"id": q.id, "db": q.db_id, "table": t}
        for m, g in graphs.items():
            hops = [nx.shortest_path_length(g, s, t) for s in seeds if nx.has_path(g, s, t)]
            r[f"{m}_hops"] = min(hops) if hops else None
            r[f"{m}_recovered"] = t in graph_expand(g, seeds, dict(ranked), n)
        out.append(r)
    return out


def summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[r["method"], r["n_neighbours"], r["k"]].append(r)
    out = []
    for (m, n, k), rs in groups.items():
        out.append({"method": m, "n_neighbours": n, "k": k, "questions": len(rs),
                    **{c: mean(r[c] for r in rs) for c in ("recall", "all_gold", "n_tables", "added", "tokens")},
                    "added_gold": mean(r["added_gold"] for r in rs) if rs[0]["added_gold"] is not None else None})
    order = {m: i for i, m in enumerate(METHODS)}
    return sorted(out, key=lambda r: (order[r["method"]], r["n_neighbours"] or 0, r["k"] or 0))


def run(questions) -> dict:
    graphs_by_db = {}
    rows, missed = [], []
    for q in questions:
        if q.db_id not in graphs_by_db:
            schema = load_schema(q.db_id)
            graphs_by_db[q.db_id] = {m: load_variant(schema, v) for m, v in GRAPHS.items()}
        graphs = graphs_by_db[q.db_id]
        rows += question_rows(q, load_schema(q.db_id), graphs)
        missed += missed_rows(q, graphs)
    return {"rows": rows, "missed": missed}


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if v is None else round(v, 4) if isinstance(v, float) else v for k, v in r.items()})


def main():
    out = run(load_questions())
    RESULTS.mkdir(exist_ok=True)
    summary = summarize(out["rows"])
    write_csv(RESULTS / "e4_retrieval.csv", out["rows"])
    write_csv(RESULTS / "e4_summary.csv", summary)
    write_csv(RESULTS / "e4_missed.csv", out["missed"])
    for stale in ("e4_tuning.csv", "e4_settings.json"):  # from the earlier tuned version
        (RESULTS / stale).unlink(missing_ok=True)

    cell = {(r["method"], r["n_neighbours"], r["k"]): r for r in summary}
    n = N_NEIGHBOURS
    print(f"\n### E4: questions with all gold tables in context (tokens), all {cell['rag', None, 1]['questions']} "
          f"questions, graph step N = {n}\n")
    print("| k | rag | join_graph | declared | random |")
    print("|---:|---:|---:|---:|---:|")
    for k in KS:
        cells = [cell["rag", None, k]] + [cell[m, n, k] for m in ("join_graph", "declared", "random")]
        print(f"| {k} | " + " | ".join(f"{c['all_gold']:.1%} ({c['tokens']:.0f})" for c in cells) + " |")
    full = cell["full", None, None]
    print(f"\nFull schema: {full['tokens']:.0f} tokens, {full['n_tables']:.1f} tables")
    miss = out["missed"]
    print(f"Gold tables rag misses at k = {MISSED_K}: {len(miss)}; within 1 hop in our graph: "
          f"{sum(m['join_graph_hops'] == 1 for m in miss)}; recovered by our graph step: "
          f"{sum(m['join_graph_recovered'] for m in miss)}; by declared FKs: {sum(m['declared_recovered'] for m in miss)}")


if __name__ == "__main__":
    main()
