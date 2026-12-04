"""Connection and expansion over a schema graph (blueprint §7)."""
from collections.abc import Callable, Iterable

import networkx as nx
from networkx.algorithms.approximation import steiner_tree


def steiner_connect(g: nx.Graph, seeds: Iterable[str], weight: str = "w") -> list[str]:
    """Connector tables: for each connected component holding 2+ seeds, the non-seed nodes of an approximate
    minimum Steiner tree over those seeds. Seeds in separate components are left as they are; seeds are never
    removed. Returned in a deterministic (sorted) order."""
    seeds = [s for s in dict.fromkeys(seeds) if s in g]
    seed_set = set(seeds)
    added: set[str] = set()
    for comp in {frozenset(nx.node_connected_component(g, s)) for s in seeds}:
        terminals = [s for s in seeds if s in comp]
        if len(terminals) < 2:
            continue
        tree = steiner_tree(g.subgraph(comp), terminals, weight=weight)
        added |= set(tree.nodes) - seed_set
    return sorted(added)


def khop(g: nx.Graph, seeds: Iterable[str], k: int) -> set[str]:
    """All nodes within k hops of any seed (seeds included)."""
    out: set[str] = set()
    for s in seeds:
        if s in g:
            out |= set(nx.single_source_shortest_path_length(g, s, cutoff=k))
    return out


def ranked_khop(g: nx.Graph, seeds: Iterable[str], k: int,
                score: Callable[[str], float] | None = None) -> list[str]:
    """Non-seed nodes within k hops, ordered by hop distance, then by `score` (higher first), then name.
    Truncate the result to N for size-matched comparisons."""
    seeds = [s for s in seeds if s in g]
    dist: dict[str, int] = {}
    for s in seeds:
        for n, d in nx.single_source_shortest_path_length(g, s, cutoff=k).items():
            dist[n] = min(d, dist.get(n, d))
    for s in seeds:
        dist.pop(s, None)
    score = score or (lambda n: 0.0)
    return sorted(dist, key=lambda n: (dist[n], -score(n), n))
