"""E2 / RQ1b: coverage of the gold tables in each graph construction. No retrieval, no LLM.

For each multi-table question (2+ gold tables, 99 questions) and each construction:
  connected      all gold tables in one component
  n_components   components the gold tables fall into
  steiner_extra  connector tables needed to join them (0 = already directly joined); blank if not connected
  mean_path_len  mean pairwise shortest-path length among the gold tables (connected pairs only)
The construction is the LLM graph (llm_construction/graphs/); "declared" (the FKs in the SQLite files) is the
baseline. The rule-based variants (name, declared+name, declared+value) can still be added with --variants.

Outputs:
  results/e2_coverage.csv          one row per question x construction
  results/e2_coverage_summary.csv  % connected and median steiner_extra (over connected questions) per
                                   construction, by number of gold tables (2, 3, 4+) and by DB type
and a markdown summary on stdout.

    .venv/bin/python scripts/e2_coverage.py [--variants llm,declared]
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sgraph.construct import PRIMARY, VARIANTS, load_variant  # noqa: E402
from sgraph.data import load_questions, load_schema  # noqa: E402
from sgraph.metrics import coverage, gold_bucket  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
BUCKETS = ["2", "3", "4+"]
DB_TYPES = {True: "declared_fks", False: "no_fks"}


def coverage_rows(questions, variants: list[str]) -> list[dict]:
    rows, graphs = [], {}
    for q in questions:
        if len(q.gold_tables) < 2:
            continue
        schema = load_schema(q.db_id)
        for v in variants:
            if (q.db_id, v) not in graphs:
                graphs[q.db_id, v] = load_variant(schema, v)
            c = coverage(graphs[q.db_id, v], q.gold_tables)
            rows.append({"id": q.id, "db": q.db_id, "split": q.split, "variant": v,
                         "db_type": DB_TYPES[bool(schema.foreign_keys)], "bucket": gold_bucket(c["n_gold"]),
                         **c, "gold_tables": ";".join(q.gold_tables)})
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    """One row per variant x (split by "all" / "bucket" / "db_type") x group."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["variant"], "all", "all"].append(r)
        groups[r["variant"], "bucket", r["bucket"]].append(r)
        groups[r["variant"], "db_type", r["db_type"]].append(r)
    out = []
    for (v, by, group), rs in groups.items():
        extra = [r["steiner_extra"] for r in rs if r["connected"]]
        paths = [r["mean_path_len"] for r in rs if r["mean_path_len"] is not None]
        out.append({"variant": v, "by": by, "group": group, "n": len(rs),
                    "pct_connected": sum(r["connected"] for r in rs) / len(rs),
                    "median_steiner_extra": float(median(extra)) if extra else None,
                    "mean_steiner_extra": sum(extra) / len(extra) if extra else None,
                    "mean_n_components": sum(r["n_components"] for r in rs) / len(rs),
                    "median_path_len": float(median(paths)) if paths else None})
    return out


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if v is None else round(v, 4) if isinstance(v, float) else v for k, v in r.items()})


def print_markdown(summary: list[dict], variants: list[str]):
    cell = {(r["variant"], r["group"]): r for r in summary}
    cols = ["all", *BUCKETS, *DB_TYPES.values()]
    print("\n### E2: % of questions with all gold tables connected (median connectors when connected)\n")
    print("| construction | " + " | ".join(f"{c} (n={cell[variants[0], c]['n']})" for c in cols
                                         if (variants[0], c) in cell) + " |")
    print("|---|" + "---:|" * sum((variants[0], c) in cell for c in cols))
    for v in variants:
        parts = []
        for c in cols:
            r = cell.get((v, c))
            if r:
                med = "–" if r["median_steiner_extra"] is None else f"{r['median_steiner_extra']:g}"
                parts.append(f"{r['pct_connected']:.1%} ({med})")
        print(f"| {v} | " + " | ".join(parts) + " |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default=f"{PRIMARY},declared",
                    help=f"constructions to compare, from {PRIMARY} and {', '.join(VARIANTS)}")
    args = ap.parse_args()
    variants = args.variants.split(",")

    rows = coverage_rows(load_questions(), variants)
    RESULTS.mkdir(exist_ok=True)
    write_csv(RESULTS / "e2_coverage.csv", rows)
    summary = summarize(rows)
    write_csv(RESULTS / "e2_coverage_summary.csv", summary)
    print_markdown(summary, variants)


if __name__ == "__main__":
    main()
