"""Export the old (declared + name rules) and LLM graph constructions of every database for the graph viewer.

Writes viewer/src/data/graphs.json. Rerun after changing the constructions, then rebuild the viewer.

    .venv/bin/python scripts/export_viewer_data.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sgraph.annotations import load_llm_graph  # noqa: E402
from sgraph.construct import build_graph  # noqa: E402
from sgraph.data import db_ids, load_questions, load_schema  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "viewer" / "src" / "data" / "graphs.json"


def export(db_id: str, n_questions: int) -> dict:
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
    return {
        "id": db_id, "questions": n_questions, "declared_fks": bool(schema.foreign_keys),
        "stats": {"tables": len(nodes), "old_edges": old.number_of_edges(), "llm_edges": llm.number_of_edges(),
                  "shared": count["both"], "old_only": count["old"], "llm_only": count["llm"]},
        "nodes": nodes,
        "edges": sorted(edges.values(), key=lambda e: (e["source"], e["target"])),
    }


def main():
    per_db = {}
    for q in load_questions():
        per_db[q.db_id] = per_db.get(q.db_id, 0) + 1
    data = [export(db, per_db.get(db, 0)) for db in db_ids()]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {OUT.relative_to(OUT.parents[3])}: {len(data)} databases, {OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
