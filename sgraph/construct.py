"""Schema graph construction (blueprint §6): the contribution.

Nodes are tables. Edges are undirected and come from three sources:
  declared  PRAGMA foreign_key_list
  name      column-name heuristic (infer_name_edges)
  value     name edges whose values overlap in the data (containment >= tau)
Each edge stores its join conditions (`on`), the set of sources, and a path-finding weight `w`.
"""
import sqlite3
import time
from collections.abc import Iterable

import networkx as nx

from .schema import ForeignKey, Schema, Table

WEIGHTS = {"declared": 1.0, "value": 1.5, "name": 2.0}
DEFAULT_TAU = 0.8
VALUE_SAMPLE = 10_000

# The primary construction from E2 on: the LLM-built graph in llm_construction/ (E1 showed the name rules are
# not accurate enough). The rule-based VARIANTS below are kept as baselines.
PRIMARY = "llm"

# The rule-based construction variants (baselines).
VARIANTS: dict[str, set[str]] = {
    "declared": {"declared"},
    "name": {"name"},
    "declared+name": {"declared", "name"},
    "declared+value": {"declared", "value"},
    # "declared+name+value_discover": TODO (see discover_value_edges)
}


# ---- name heuristic ----------------------------------------------------------------------------
def singular(word: str) -> str:
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith("ses") or word.endswith("xes"):
        return word[:-2]
    return word[:-1] if word.endswith("s") and not word.endswith("ss") else word


def _id_names(table_name: str) -> set[str]:
    n, s = table_name.lower(), singular(table_name.lower())
    return {f"{n}_id", f"{s}_id", f"{n}id", f"{s}id"}


def key_columns(table: Table) -> set[str]:
    """Lower-cased key columns: the single-column PK if any (none for a composite PK); otherwise whichever of
    id, <table>_id, <singular>_id, <table>id, <singular>id exist."""
    if table.primary_keys:
        return {table.primary_keys[0].lower()} if len(table.primary_keys) == 1 else set()
    return {c.name.lower() for c in table.columns} & ({"id"} | _id_names(table.name))


def infer_name_edges(schema: Schema, skip_declared: bool = True) -> list[ForeignKey]:
    """Name-based FK inference. For column A.c and table B != A:
      1. c is a key of B, not a key of A, and c != "id"            -> A.c = B.c
      2. c is <b>_id / <b-singular>_id / <b>id / ... and B has key id -> A.c = B.id
      3. neither table has keys, c ends in _id, B has column c        -> A.c = B.c (once per pair)
    With skip_declared, pairs that already have a declared FK are skipped. Pass False to evaluate the
    heuristic against declared FKs (E1, declared FKs hidden).
    """
    declared = {fk.pair for fk in schema.foreign_keys} if skip_declared else set()
    keys = {name: key_columns(t) for name, t in schema.tables.items()}
    out = []
    for a, ta in schema.tables.items():
        for col in ta.columns:
            c = col.name.lower()
            for b, tb in schema.tables.items():
                if a == b or frozenset((a, b)) in declared:
                    continue
                if c in keys[b] and c not in keys[a] and c != "id":
                    dst_col = c
                elif c in _id_names(b) and "id" in keys[b]:
                    dst_col = "id"
                elif c.endswith("_id") and a < b and not keys[a] and not keys[b] and tb.column(c):
                    dst_col = c
                else:
                    continue
                out.append(ForeignKey(a, col.name, b, tb.column(dst_col).name, "name"))
    return out


# ---- value-overlap check -----------------------------------------------------------------------
def _norm(v):
    # SQLite columns are loosely typed: make 1, 1.0 and '1' compare equal
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).strip()


class ValueReader:
    """Distinct non-null values per column, cached, with a time limit per query.

    Some views are slow to evaluate (complex_oracle's `profits` takes minutes), so a query that runs longer
    than `timeout` seconds is interrupted and the column's values count as unknown (None).
    """

    def __init__(self, schema: Schema, limit: int = VALUE_SAMPLE, timeout: float = 5.0):
        self.conn = schema.connect()
        self.limit, self.timeout = limit, timeout
        self.cache: dict[tuple[str, str], set[str] | None] = {}

    def values(self, table: str, col: str) -> set[str] | None:
        key = (table, col)
        if key not in self.cache:
            deadline = time.monotonic() + self.timeout
            self.conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
            try:
                rows = self.conn.execute(f'SELECT DISTINCT "{col}" FROM "{table}" '
                                         f'WHERE "{col}" IS NOT NULL LIMIT {int(self.limit)}').fetchall()
                self.cache[key] = {_norm(r[0]) for r in rows}
            except sqlite3.OperationalError:  # interrupted
                self.cache[key] = None
            finally:
                self.conn.set_progress_handler(None, 0)
        return self.cache[key]

    def containment(self, fk: ForeignKey) -> float | None:
        """|distinct(A.x) ∩ distinct(B.y)| / |distinct(A.x)| on up to `limit` values per column. 0.0 when A.x
        is empty (no evidence for the edge); None when either side timed out."""
        src = self.values(fk.src_table, fk.src_col)
        if src is None:
            return None
        if not src:
            return 0.0
        dst = self.values(fk.dst_table, fk.dst_col)
        return None if dst is None else len(src & dst) / len(src)

    def close(self):
        self.conn.close()


def filter_by_value(schema: Schema, fks: Iterable[ForeignKey], tau: float = DEFAULT_TAU,
                    keep_unchecked: bool = True) -> list[ForeignKey]:
    """Edges with containment >= tau, relabelled with source "value". Edges whose check timed out are kept as
    "name" edges when keep_unchecked (we could not test them, so we do not remove them), else dropped."""
    reader = ValueReader(schema)
    out = []
    try:
        for fk in fks:
            c = reader.containment(fk)
            if c is None:
                if keep_unchecked:
                    out.append(fk)
            elif c >= tau:
                out.append(ForeignKey(fk.src_table, fk.src_col, fk.dst_table, fk.dst_col, "value"))
    finally:
        reader.close()
    return out


def discover_value_edges(schema: Schema, tau: float = DEFAULT_TAU, per_table: int = 3) -> list[ForeignKey]:
    """TODO (value_discover variant): propose edges between same-type columns with containment >= tau where
    the target side is unique, capped at `per_table` per table, to find FKs that names miss."""
    raise NotImplementedError


# ---- graph -------------------------------------------------------------------------------------
def build_graph(schema: Schema, edges: Iterable[str] = ("declared", "name"),
                tau: float = DEFAULT_TAU) -> nx.Graph:
    """Build the table graph from the given edge sources (see VARIANTS).

    "value" adds the name-inferred edges that pass the value check; with both "name" and "value", every name
    edge is kept and the checked ones are upgraded to source "value". Edge weight is the cheapest source.
    "name" here skips pairs that already have a declared FK only when "declared" is also used.
    """
    edges = set(edges)
    unknown = edges - set(WEIGHTS)
    if unknown:
        raise ValueError(f"unknown edge sources: {unknown}")

    fks: list[ForeignKey] = []
    if "declared" in edges:
        fks += schema.foreign_keys
    if edges & {"name", "value"}:
        named = infer_name_edges(schema, skip_declared="declared" in edges)
        checked = filter_by_value(schema, named, tau) if "value" in edges else []
        fks += checked
        if "name" in edges:
            passed = {(f.src_table, f.src_col, f.dst_table, f.dst_col) for f in checked}
            fks += [f for f in named if (f.src_table, f.src_col, f.dst_table, f.dst_col) not in passed]

    g = nx.Graph(db_id=schema.db_id, edge_sources=sorted(edges))
    for name, table in schema.tables.items():
        g.add_node(name, table=table)
    for fk in fks:
        if fk.src_table == fk.dst_table:
            continue
        a, b = fk.src_table, fk.dst_table
        if g.has_edge(a, b):
            e = g.edges[a, b]
            if fk.on() not in e["on"]:
                e["on"].append(fk.on())
            e["sources"].add(fk.source)
            e["w"] = min(e["w"], WEIGHTS[fk.source])
        else:
            g.add_edge(a, b, on=[fk.on()], sources={fk.source}, w=WEIGHTS[fk.source])
    return g


def build_variant(schema: Schema, variant: str, tau: float = DEFAULT_TAU) -> nx.Graph:
    return build_graph(schema, VARIANTS[variant], tau)


def load_variant(schema: Schema, variant: str = PRIMARY, tau: float = DEFAULT_TAU) -> nx.Graph:
    """The graph of one construction: "llm" (the LLM construction) or one of the rule-based VARIANTS."""
    if variant == "llm":
        from .annotations import load_llm_graph
        g = load_llm_graph(schema.db_id)
        if g is None:
            raise FileNotFoundError(f"no LLM construction for {schema.db_id}")
        return g
    return build_variant(schema, variant, tau)


def graph_edges(g: nx.Graph) -> set[frozenset[str]]:
    """Undirected table pairs, for table-level edge metrics."""
    return {frozenset(e) for e in g.edges}
