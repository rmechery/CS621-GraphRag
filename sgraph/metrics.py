"""Table-retrieval and graph-coverage metrics (blueprint §8, E1–E2)."""
from collections.abc import Iterable
from itertools import combinations
from statistics import mean

import networkx as nx

from .connect import steiner_connect


def recall(pred: Iterable[str], gold: Iterable[str]) -> float:
    gold = set(gold)
    return len(set(pred) & gold) / len(gold) if gold else 1.0


def precision(pred: Iterable[str], gold: Iterable[str]) -> float:
    pred = set(pred)
    return len(pred & set(gold)) / len(pred) if pred else 0.0


def prf(pred: set, gold: set) -> tuple[float, float, float]:
    """Precision, recall, F1 over two sets (e.g. table pairs for edge quality)."""
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def n_components(g: nx.Graph, tables: Iterable[str]) -> int:
    """Number of graph components the given tables fall into."""
    return len({frozenset(nx.node_connected_component(g, t)) for t in tables})


def gold_connected(g: nx.Graph, gold: Iterable[str]) -> bool:
    return n_components(g, gold) <= 1


def steiner_extra(g: nx.Graph, gold: Iterable[str]) -> int:
    """Connector tables needed to join the gold tables (0 = already directly joined, or disconnected)."""
    return len(steiner_connect(g, gold))


def mean_path_len(g: nx.Graph, tables: Iterable[str]) -> float | None:
    """Mean pairwise shortest-path length among connected pairs; None if no pair is connected."""
    lens = []
    for a, b in combinations(list(tables), 2):
        try:
            lens.append(nx.shortest_path_length(g, a, b))
        except nx.NetworkXNoPath:
            pass
    return mean(lens) if lens else None


# ---- edge quality (E1) -------------------------------------------------------------------------
def table_pairs(fks) -> set[frozenset[str]]:
    """Undirected table pairs, lower-cased. Self-references are dropped: the table graph has no self-loops."""
    return {frozenset((f.src_table.lower(), f.dst_table.lower())) for f in fks
            if f.src_table.lower() != f.dst_table.lower()}


def column_pairs(fks) -> set[frozenset[tuple[str, str]]]:
    """Undirected column pairs {(table, col), (table, col)}, lower-cased, self-references dropped."""
    return {frozenset(((f.src_table.lower(), f.src_col.lower()), (f.dst_table.lower(), f.dst_col.lower())))
            for f in fks if f.src_table.lower() != f.dst_table.lower()}


def near_precision(pred: set[frozenset[str]], gold: set[frozenset[str]], hops: int = 2) -> float:
    """Lenient table-level precision: a predicted pair counts if its tables are within `hops` edges in the
    gold graph (e.g. two fact tables that both reference the same dimension)."""
    if not pred:
        return 0.0
    g = nx.Graph()
    g.add_edges_from(tuple(p) for p in gold)
    ok = 0
    for a, b in (tuple(p) for p in pred):
        if a in g and b in g:
            try:
                ok += nx.shortest_path_length(g, a, b) <= hops
            except nx.NetworkXNoPath:
                pass
    return ok / len(pred)
