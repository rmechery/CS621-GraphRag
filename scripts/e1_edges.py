"""E1 / RQ1a: edge quality of the graph constructions. No retrieval, no LLM.

Each construction's FK edges are scored against two references:
  declared    the FKs declared in the SQLite files (only the 10 DBs that declare any). Here the inference runs
              with the declared FKs hidden, so constructions that contain them are not scored.
  llm         the LLM construction in llm_construction/annotations/ (all 30 DBs). It is also scored against
              the declared FKs, as a check of the LLM construction.
Levels: table pairs (the graph's edges) and column pairs (the join conditions), both undirected. Self-references
are left out because the table graph has no self-loops. near_p is a lenient table-level precision: a predicted
pair counts if its tables are within 2 hops in the reference graph.

Outputs:
  results/e1_edges.csv          one row per db x reference x construction
  results/e1_edges_summary.csv  micro-averaged over DB groups
  results/e1_edge_errors.csv    every false positive / false negative column pair for name and value@tau,
                                with its cause (error_cause)
  results/e1_error_causes.csv   name vs llm: error counts per cause, with examples
and a markdown summary on stdout.

    .venv/bin/python scripts/e1_edges.py [--taus 0.5,0.8,0.95] [--drop-unchecked]
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sgraph.annotations import load_annotation  # noqa: E402
from sgraph.construct import DEFAULT_TAU, ValueReader, infer_name_edges, key_columns  # noqa: E402
from sgraph.data import db_ids, load_schema  # noqa: E402
from sgraph.metrics import column_pairs, near_precision, prf, table_pairs  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
CONTAINS_DECLARED = {"declared", "declared+name", "declared+value"}


def constructions(schema, reader: ValueReader, taus: list[float], keep_unchecked: bool):
    """construction name -> FK list, plus the containment of every name edge (None = timed out)."""
    declared = schema.foreign_keys
    named = infer_name_edges(schema, skip_declared=False)  # declared FKs hidden
    cont = {fk: reader.containment(fk) for fk in named}

    def passes(fk, tau):
        return keep_unchecked if cont[fk] is None else cont[fk] >= tau

    decl_pairs = {fk.pair for fk in declared}
    named_rest = [fk for fk in named if fk.pair not in decl_pairs]  # = infer_name_edges(skip_declared=True)
    out = {"declared": declared, "name": named}
    for tau in taus:
        out[f"value@{tau:g}"] = [fk for fk in named if passes(fk, tau)]
    out["declared+name"] = declared + named_rest
    out["declared+value"] = declared + [fk for fk in named_rest if passes(fk, DEFAULT_TAU)]
    return out, cont


def graph_stats(tables: list[str], pairs: set[frozenset[str]]) -> dict:
    g = nx.Graph()
    g.add_nodes_from(t.lower() for t in tables)
    g.add_edges_from(tuple(p) for p in pairs)
    return {"isolated": sum(d == 0 for _, d in g.degree()) / len(tables),
            "components": nx.number_connected_components(g),
            "max_degree": max((d for _, d in g.degree()), default=0)}


def score(db, has_declared, ref_name, ref_fks, con_name, con_fks, tables) -> dict:
    gt, pt = table_pairs(ref_fks), table_pairs(con_fks)
    gc, pc = column_pairs(ref_fks), column_pairs(con_fks)
    return {
        "db": db, "has_declared": has_declared, "reference": ref_name, "construction": con_name,
        "n_tables": len(tables), "gold_pairs": len(gt), "pred_pairs": len(pt),
        "t_tp": len(pt & gt), "t_fp": len(pt - gt), "t_fn": len(gt - pt),
        "c_tp": len(pc & gc), "c_fp": len(pc - gc), "c_fn": len(gc - pc),
        "near_ok": round(near_precision(pt, gt) * len(pt)),
        **graph_stats(tables, pt),
    }


FP_CAUSES = {
    "right_tables": "Right tables, wrong join columns",
    "sibling": "Both reference a third table",
    "unowned": "Shared column that no table owns",
    "other": "Other",
}
FN_CAUSES = {
    "names_differ": "Column names differ",
    "key_unrecognised": "Key column not recognised",
    "composite": "Target has a composite key",
    "one_to_one": "Same key on both sides (1:1)",
    "other": "Other",
}


def error_cause(schema, ref_fks, fk, kind) -> str:
    """Why the name rules got this column pair wrong (see FP_CAUSES / FN_CAUSES)."""
    if kind == "fn":
        dst = schema.tables[fk.dst_table]
        if fk.src_col.lower() != fk.dst_col.lower():
            return FN_CAUSES["names_differ"]
        if len(dst.primary_keys) > 1:
            return FN_CAUSES["composite"]
        if fk.dst_col.lower() not in key_columns(dst):
            return FN_CAUSES["key_unrecognised"]
        if fk.src_col.lower() in key_columns(schema.tables[fk.src_table]):
            return FN_CAUSES["one_to_one"]
        return FN_CAUSES["other"]
    if fk.pair in {f.pair for f in ref_fks}:
        return FP_CAUSES["right_tables"]
    refs = defaultdict(set)  # (table, col) -> tables it references (or is referenced from) in the reference
    for f in ref_fks:
        refs[(f.src_table, f.src_col.lower())].add(f.dst_table)
        refs[(f.dst_table, f.dst_col.lower())].add(f.dst_table)
    a, b = refs[(fk.src_table, fk.src_col.lower())], refs[(fk.dst_table, fk.dst_col.lower())]
    if a & b:
        return FP_CAUSES["sibling"]
    if not a and not b:
        return FP_CAUSES["unowned"]
    return FP_CAUSES["other"]


def errors(db, ref_name, ref_fks, con_name, con_fks, cont, reader, schema):
    """False positives and false negatives at column level, with value containment and cause."""
    gc = column_pairs(ref_fks)
    pred = {next(iter(column_pairs([fk])), None): fk for fk in con_fks}
    pred.pop(None, None)
    gold = {next(iter(column_pairs([fk])), None): fk for fk in ref_fks}
    gold.pop(None, None)
    rows = []
    for key, fk in sorted(pred.items(), key=lambda kv: kv[1].on()):
        if key not in gc:
            rows.append((db, ref_name, con_name, "fp", fk.on(), cont.get(fk), error_cause(schema, ref_fks, fk, "fp")))
    for key, fk in sorted(gold.items(), key=lambda kv: kv[1].on()):
        if key not in pred:
            rows.append((db, ref_name, con_name, "fn", fk.on(), reader.containment(fk),
                         error_cause(schema, ref_fks, fk, "fn")))
    return rows


def cause_summary(err_rows, ref="llm", con="name", examples=3) -> list[dict]:
    """Error counts per cause for one reference x construction, with examples from different DBs (highest
    value containment first, i.e. the errors a value check cannot fix)."""
    rs = [r for r in err_rows if r[1] == ref and r[2] == con]
    out = []
    for kind, causes in (("fp", FP_CAUSES), ("fn", FN_CAUSES)):
        total = sum(r[3] == kind for r in rs)
        for cause in causes.values():
            hits = sorted((r for r in rs if r[3] == kind and r[6] == cause),
                          key=lambda r: (-(r[5] or 0), r[0], r[4]))
            if not hits:
                continue
            ex, dbs = [], set()
            for r in hits:
                if r[0] not in dbs:
                    ex.append(f"{r[0]}: {r[4]}")
                    dbs.add(r[0])
                if len(ex) == examples:
                    break
            out.append({"error": "wrong edge" if kind == "fp" else "missed edge", "cause": cause,
                        "count": len(hits), "share": len(hits) / total, "dbs": len({r[0] for r in hits}),
                        "examples": "; ".join(ex)})
    return out


def summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["reference"], "all", r["construction"])].append(r)
        if r["reference"] == "llm":
            sub = "declared_dbs" if r["has_declared"] else "no_fk_dbs"
            groups[(r["reference"], sub, r["construction"])].append(r)
    out = []
    for (ref, group, con), rs in groups.items():
        s = {k: sum(r[k] for r in rs) for k in ("t_tp", "t_fp", "t_fn", "c_tp", "c_fp", "c_fn",
                                               "near_ok", "pred_pairs", "gold_pairs", "n_tables")}
        tp_, tr, tf = prf_counts(s["t_tp"], s["t_fp"], s["t_fn"])
        cp, cr, cf = prf_counts(s["c_tp"], s["c_fp"], s["c_fn"])
        macro = [prf_counts(r["t_tp"], r["t_fp"], r["t_fn"])[2] for r in rs if r["gold_pairs"]]
        out.append({
            "reference": ref, "group": group, "construction": con, "n_dbs": len(rs),
            "t_p": tp_, "t_r": tr, "t_f1": tf, "t_f1_macro": sum(macro) / len(macro) if macro else 0.0,
            "near_p": s["near_ok"] / s["pred_pairs"] if s["pred_pairs"] else 0.0,
            "c_p": cp, "c_r": cr, "c_f1": cf,
            "gold_pairs": s["gold_pairs"], "pred_pairs": s["pred_pairs"],
            "edges_per_table": s["pred_pairs"] / s["n_tables"],
            "isolated": sum(r["isolated"] * r["n_tables"] for r in rs) / s["n_tables"],
        })
    return out


def prf_counts(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})


def print_markdown(summary: list[dict], order: list[str]):
    titles = {("declared", "all"): "Reference: declared FKs (10 DBs; inference with declared FKs hidden)",
              ("llm", "all"): "Reference: LLM construction, all 30 DBs",
              ("llm", "declared_dbs"): "Reference: LLM construction, the 10 DBs with declared FKs",
              ("llm", "no_fk_dbs"): "Reference: LLM construction, the 20 DBs without declared FKs"}
    for (ref, group), title in titles.items():
        rs = sorted((r for r in summary if r["reference"] == ref and r["group"] == group),
                    key=lambda r: order.index(r["construction"]))
        if not rs:
            continue
        print(f"\n### {title} ({rs[0]['gold_pairs']} gold table pairs)\n")
        print("| construction | table P | table R | table F1 | macro F1 | near P | col P | col R | col F1 "
              "| edges | edges/table | isolated |")
        print("|---|" + "---:|" * 11)
        for r in rs:
            print(f"| {r['construction']} | {r['t_p']:.3f} | {r['t_r']:.3f} | {r['t_f1']:.3f} | "
                  f"{r['t_f1_macro']:.3f} | {r['near_p']:.3f} | {r['c_p']:.3f} | {r['c_r']:.3f} | "
                  f"{r['c_f1']:.3f} | {r['pred_pairs']} | {r['edges_per_table']:.2f} | {r['isolated']:.1%} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--taus", default="0.5,0.8,0.95", help="value-overlap thresholds to compare")
    ap.add_argument("--drop-unchecked", action="store_true",
                    help="drop name edges whose value check timed out (default: keep them)")
    args = ap.parse_args()
    taus = [float(t) for t in args.taus.split(",")]

    rows, err_rows, unchecked = [], [], 0
    missing_ann = []
    for db in db_ids():
        schema = load_schema(db)
        tables = list(schema.tables)
        reader = ValueReader(schema)
        cons, cont = constructions(schema, reader, taus, not args.drop_unchecked)
        unchecked += sum(c is None for c in cont.values())
        ann = load_annotation(schema)
        if ann is None:
            missing_ann.append(db)
        has_declared = bool(schema.foreign_keys)
        refs = {}
        if has_declared:
            refs["declared"] = schema.foreign_keys
            if ann is not None:
                cons["llm"] = ann
        if ann is not None:
            refs["llm"] = ann
        for ref_name, ref_fks in refs.items():
            for con_name, con_fks in cons.items():
                if con_name == ref_name or (ref_name == "declared" and con_name in CONTAINS_DECLARED):
                    continue
                rows.append(score(db, has_declared, ref_name, ref_fks, con_name, con_fks, tables))
                if con_name in ("name", f"value@{DEFAULT_TAU:g}"):
                    err_rows += errors(db, ref_name, ref_fks, con_name, con_fks, cont, reader, schema)
        reader.close()

    RESULTS.mkdir(exist_ok=True)
    write_csv(RESULTS / "e1_edges.csv", rows)
    summary = summarize(rows)
    write_csv(RESULTS / "e1_edges_summary.csv", summary)
    with (RESULTS / "e1_edge_errors.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["db", "reference", "construction", "error", "edge", "containment", "cause"])
        w.writerows((*r[:5], "" if r[5] is None else round(r[5], 4), r[6]) for r in err_rows)
    write_csv(RESULTS / "e1_error_causes.csv", cause_summary(err_rows))

    order = ["declared", "name", *[f"value@{t:g}" for t in taus], "declared+name", "declared+value", "llm"]
    print_markdown(summary, order)
    print(f"\nName edges whose value check timed out: {unchecked} "
          f"({'dropped' if args.drop_unchecked else 'kept'} in value@tau).")
    if missing_ann:
        print(f"No LLM construction for: {', '.join(missing_ann)}")


if __name__ == "__main__":
    main()
