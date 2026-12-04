"""The LLM construction: FK annotations (llm_construction/annotations/<db>.json) and the graphs built from
them (llm_construction/graphs/<db>.json). The reference for E1."""
import json
from pathlib import Path

from .schema import ForeignKey, Schema

LLM_DIR = Path(__file__).resolve().parent.parent / "llm_construction"
ANNOTATION_DIR = LLM_DIR / "annotations"
GRAPH_DIR = LLM_DIR / "graphs"
KINDS = {"fk", "shared_key"}
CONFIDENCE = {"high", "medium", "low", "human"}


def annotation_path(db_id: str) -> Path:
    return ANNOTATION_DIR / f"{db_id}.json"


def validate(data: dict, schema: Schema) -> list[str]:
    """Problems with one annotation file: unknown tables/columns (case-insensitive), bad fields, duplicates."""
    errs = []
    if data.get("db") != schema.db_id:
        errs.append(f"db is {data.get('db')!r}, expected {schema.db_id!r}")
    if data.get("status") not in {"unreviewed", "reviewed"}:
        errs.append(f"status {data.get('status')!r} should be 'unreviewed' or 'reviewed'")
    lower = {n.lower(): t for n, t in schema.tables.items()}
    seen = set()
    for i, e in enumerate(data.get("foreign_keys", [])):
        where = f"entry {i} ({e.get('src_table')}.{e.get('src_col')} -> {e.get('dst_table')}.{e.get('dst_col')})"
        for side in ("src", "dst"):
            t = lower.get(str(e.get(f"{side}_table", "")).lower())
            if t is None:
                errs.append(f"{where}: unknown {side}_table")
            elif t.column(str(e.get(f"{side}_col", ""))) is None:
                errs.append(f"{where}: {t.name} has no column {e.get(f'{side}_col')!r}")
        if e.get("kind") not in KINDS:
            errs.append(f"{where}: kind {e.get('kind')!r} not in {sorted(KINDS)}")
        if e.get("confidence") not in CONFIDENCE:
            errs.append(f"{where}: confidence {e.get('confidence')!r} not in {sorted(CONFIDENCE)}")
        key = tuple(str(e.get(k, "")).lower() for k in ("src_table", "src_col", "dst_table", "dst_col", "group"))
        if key in seen:
            errs.append(f"{where}: duplicate")
        seen.add(key)
    return errs


def load_annotation(schema: Schema, reviewed_only: bool = True) -> list[ForeignKey] | None:
    """The annotated FKs mapped to schema names, or None if the file is missing (or not reviewed yet)."""
    path = annotation_path(schema.db_id)
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if reviewed_only and data.get("status") != "reviewed":
        return None
    errs = validate(data, schema)
    if errs:
        raise ValueError(f"{path}: " + "; ".join(errs))
    lower = {n.lower(): t for n, t in schema.tables.items()}
    out = []
    for e in data["foreign_keys"]:
        src, dst = lower[e["src_table"].lower()], lower[e["dst_table"].lower()]
        out.append(ForeignKey(src.name, src.column(e["src_col"]).name, dst.name,
                              dst.column(e["dst_col"]).name, "declared"))
    return out


def load_llm_graph(db_id: str):
    """The LLM construction as a networkx graph, with the same edge attributes as construct.build_graph
    (`on`, `sources` = {"llm"}, weight `w` = 1.0). None if llm_construction/graphs/<db>.json is missing."""
    import networkx as nx

    path = GRAPH_DIR / f"{db_id}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    g = nx.Graph(db_id=db_id, edge_sources=["llm"])
    for n in data["nodes"]:
        g.add_node(n["id"], kind=n["kind"], columns=n["columns"], primary_key=n["primary_key"])
    for e in data["edges"]:
        g.add_edge(e["source"], e["target"], on=list(e["on"]), kinds=set(e["kinds"]),
                   confidence=e["confidence"], sources={"llm"}, w=1.0)
    return g
