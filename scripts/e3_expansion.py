"""E3 / RQ1c: expansion from oracle seeds. No retrieval, no LLM.

Seed = one gold table; every gold table of a multi-table question takes a turn, and results are averaged over
seeds within a question first, so every question counts equally. Each method adds up to N tables (N in BUDGETS):

  llm             our LLM-inferred join graph, plain breadth-first search: all 1-hop neighbours of the seed, then
                  2-hop, in random order within a hop (the expected value, so no sampling). With fewer than N
                  neighbours within 2 hops it adds fewer tables (no fallback).
  declared        the same search over the foreign keys declared in the SQLite files (none in 20 of 30 DBs).
  random          the expected value of adding N random tables from the DB: recall = min(N, M) / M for M
                  candidates, precision = |others| / M.

Metrics per question x method x N: recall of the other gold tables, precision (share of added tables that are
gold; over seeds that added any), mean tables added, and the share of seeds whose candidates ran out (< N).

Two-seed variant: for questions with 3+ gold tables, seed the two gold tables farthest apart in each graph
(connected pairs only) and ask whether steiner_connect adds the gold tables between them.

Outputs:
  results/e3_expansion.csv          one row per question x method x N
  results/e3_expansion_summary.csv  mean recall / precision with a 95% bootstrap CI, by group (all, DB type)
  results/e3_steiner.csv            one row per question x graph for the two-seed variant
and a markdown summary on stdout.

    .venv/bin/python scripts/e3_expansion.py
"""
import csv
import random
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sgraph.connect import steiner_connect  # noqa: E402
from sgraph.construct import PRIMARY, load_variant  # noqa: E402
from sgraph.data import load_questions, load_schema  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
BUDGETS = list(range(1, 9))
GRAPHS = [PRIMARY, "declared"]  # our construction, and the graph the database declares
METHODS = [*GRAPHS, "random"]
HOPS = 2
N_BOOT, BOOT_SEED = 1000, 0
DB_TYPES = {True: "declared_fks", False: "no_fks"}


# ---- expansion -----------------------------------------------------------------------------------
def hop_levels(g: nx.Graph, seed: str, hops: int = HOPS) -> list[list[str]]:
    """The seed's neighbours grouped by hop distance: [1-hop tables, 2-hop tables, ...]."""
    dist = nx.single_source_shortest_path_length(g, seed, cutoff=hops)
    return [sorted(t for t, d in dist.items() if d == h) for h in range(1, hops + 1)]


def bfs_expected(levels: list[list[str]], n: int, others: set[str]) -> dict:
    """Expected recall/precision of a breadth-first search that adds up to n tables, whole hop levels first and
    a random subset of the level it stops in. Adds fewer than n when the levels run out."""
    left, hits, added = n, 0.0, 0
    for level in levels:
        if left == 0:
            break
        k = min(left, len(level))
        if k:
            hits += k * len(set(level) & others) / len(level)
            added += k
            left -= k
    return {"recall": hits / len(others), "precision": hits / added if added else None, "n_added": added}


def random_expected(n: int, n_candidates: int, n_others: int) -> dict:
    """Expected recall/precision of adding min(n, M) tables uniformly at random from M candidates."""
    k = min(n, n_candidates)
    return {"recall": k / n_candidates, "precision": n_others / n_candidates, "n_added": k}


def question_rows(q, schema, graphs: dict[str, nx.Graph]) -> list[dict]:
    """One row per method x N for one question: metrics averaged over its gold seeds."""
    gold, tables = list(q.gold_tables), list(schema.tables)
    per = defaultdict(list)  # (method, n) -> per-seed metric dicts
    for seed in gold:
        others = set(gold) - {seed}
        levels = {m: hop_levels(g, seed) for m, g in graphs.items()}
        for n in BUDGETS:
            for m, lv in levels.items():
                r = bfs_expected(lv, n, others)
                r["exhausted"] = r["n_added"] < n
                per[m, n].append(r)
            r = random_expected(n, len(tables) - 1, len(others))
            r["exhausted"] = len(tables) - 1 < n
            per["random", n].append(r)
    rows = []
    for (m, n), rs in per.items():
        precs = [r["precision"] for r in rs if r["precision"] is not None]
        rows.append({"id": q.id, "db": q.db_id, "split": q.split,
                     "db_type": DB_TYPES[bool(schema.foreign_keys)], "n_gold": len(gold), "method": m, "n": n,
                     "recall": mean(r["recall"] for r in rs),
                     "precision": mean(precs) if precs else None,
                     "n_added": mean(r["n_added"] for r in rs),
                     "exhausted": mean(r["exhausted"] for r in rs)})
    return rows


# ---- two-seed Steiner variant --------------------------------------------------------------------
def farthest_pair(g: nx.Graph, gold: list[str]) -> tuple[str, str, int] | None:
    """The connected pair of gold tables with the longest shortest path (ties: by name); None if none."""
    best = None
    for a, b in combinations(sorted(gold), 2):
        try:
            d = nx.shortest_path_length(g, a, b)
        except nx.NetworkXNoPath:
            continue
        if best is None or d > best[2]:
            best = (a, b, d)
    return best


def steiner_row(q, g: nx.Graph, method: str) -> dict:
    pair = farthest_pair(g, q.gold_tables)
    row = {"id": q.id, "db": q.db_id, "method": method, "n_gold": len(q.gold_tables),
           "seed_a": None, "seed_b": None, "distance": None, "connectors": None, "gold_connectors": None,
           "recall_between": None}
    if pair is None:
        return row
    a, b, d = pair
    added = steiner_connect(g, [a, b])
    others = set(q.gold_tables) - {a, b}
    hits = len(set(added) & others)
    row.update(seed_a=a, seed_b=b, distance=d, connectors=len(added), gold_connectors=hits,
               recall_between=hits / len(others))
    return row


# ---- summary -------------------------------------------------------------------------------------
def bootstrap_ci(values: list[float], n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> tuple[float, float]:
    """95% percentile bootstrap CI of the mean, resampling questions."""
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(rng.choices(values, k=k)) / k for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[r["method"], r["n"], "all"].append(r)
        groups[r["method"], r["n"], r["db_type"]].append(r)
    out = []
    for (m, n, group), rs in sorted(groups.items(), key=lambda kv: (METHODS.index(kv[0][0]), kv[0][1], kv[0][2])):
        rec = [r["recall"] for r in rs]
        lo, hi = bootstrap_ci(rec)
        precs = [r["precision"] for r in rs if r["precision"] is not None]
        out.append({"method": m, "n": n, "group": group, "questions": len(rs), "recall": mean(rec),
                    "recall_lo": lo, "recall_hi": hi, "precision": mean(precs) if precs else None,
                    "n_added": mean(r["n_added"] for r in rs), "exhausted": mean(r["exhausted"] for r in rs)})
    return out


def run(questions, graph_names=GRAPHS) -> tuple[list[dict], list[dict]]:
    rows, srows = [], []
    by_db = defaultdict(list)
    for q in questions:
        if len(q.gold_tables) >= 2:
            by_db[q.db_id].append(q)
    for db in sorted(by_db):
        schema = load_schema(db)
        graphs = {m: load_variant(schema, m) for m in graph_names}
        for q in by_db[db]:
            rows += question_rows(q, schema, graphs)
            if len(q.gold_tables) >= 3:
                srows += [steiner_row(q, graphs[m], m) for m in graph_names]
    return rows, srows


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if v is None else round(v, 4) if isinstance(v, float) else v for k, v in r.items()})


def print_markdown(summary: list[dict], srows: list[dict]):
    cell = {(r["method"], r["n"], r["group"]): r for r in summary}
    for group in ("all", "declared_fks", "no_fks"):
        nq = cell[PRIMARY, BUDGETS[0], group]["questions"]
        print(f"\n### E3: recall of the other gold tables, seeds = each gold table ({group}, {nq} questions)\n")
        print("| method | " + " | ".join(f"N={n}" for n in BUDGETS) + " |")
        print("|---|" + "---:|" * len(BUDGETS))
        for m in METHODS:
            print(f"| {m} | " + " | ".join(f"{cell[m, n, group]['recall']:.3f}" for n in BUDGETS) + " |")
    print("\n### Two gold seeds (farthest apart): does steiner_connect add the gold tables between them?\n")
    print("| graph | questions | seeds connected | needed connectors | connectors | gold connectors |")
    print("|---|---:|---:|---:|---:|---:|")
    for m in GRAPHS:
        rs = [r for r in srows if r["method"] == m]
        conn = [r for r in rs if r["distance"] is not None]
        need = [r for r in conn if r["connectors"]]
        print(f"| {m} | {len(rs)} | {len(conn)} | {len(need)} | {sum(r['connectors'] for r in conn)} | "
              f"{sum(r['gold_connectors'] for r in conn)} |")


def main():
    rows, srows = run(load_questions())
    RESULTS.mkdir(exist_ok=True)
    write_csv(RESULTS / "e3_expansion.csv", rows)
    summary = summarize(rows)
    write_csv(RESULTS / "e3_expansion_summary.csv", summary)
    write_csv(RESULTS / "e3_steiner.csv", srows)
    print_markdown(summary, srows)


if __name__ == "__main__":
    main()
