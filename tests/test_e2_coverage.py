"""E2 (RQ1b) coverage: hand-made graphs with known answers, then invariants on the real LLM graphs."""
import sys
from pathlib import Path

import networkx as nx
import pytest

from sgraph.construct import PRIMARY, load_variant
from sgraph.data import DB_DIR, load_questions, load_schema
from sgraph.metrics import coverage, gold_bucket

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from e2_coverage import coverage_rows, summarize  # noqa: E402

needs_data = pytest.mark.skipif(not DB_DIR.exists(), reason="run scripts/download_data.sh first")


@pytest.fixture
def g():
    """Chain a-b-c-d, star h-{x,y,z}, triangle p-q-r, and an isolated table e. All weights 1 (like the LLM graph)."""
    g = nx.Graph(db_id="toy")
    g.add_edges_from([("a", "b"), ("b", "c"), ("c", "d"),
                      ("h", "x"), ("h", "y"), ("h", "z"),
                      ("p", "q"), ("q", "r"), ("r", "p")], w=1.0)
    g.add_node("e")
    return g


# ---- metric on hand-made graphs ------------------------------------------------------------------
@pytest.mark.parametrize("gold, connected, ncomp, extra, path", [
    (["a", "b"], True, 1, 0, 1),           # directly joined
    (["a", "c"], True, 1, 1, 2),           # one connector (b)
    (["a", "d"], True, 1, 2, 3),           # two connectors
    (["x", "y", "z"], True, 1, 1, 2),      # star: hub is the one connector
    (["p", "q", "r"], True, 1, 0, 1),      # 3 tables, all directly joined
    (["a", "e"], False, 2, None, None),    # isolated gold table: no connected pair
    (["a", "c", "e"], False, 2, None, 2),  # partly connected: path over the connected pair only
    (["a", "x", "e"], False, 3, None, None),
])
def test_coverage_known_answers(g, gold, connected, ncomp, extra, path):
    c = coverage(g, gold)
    assert (c["connected"], c["n_components"], c["steiner_extra"], c["mean_path_len"]) == \
        (connected, ncomp, extra, path)
    assert c["n_gold"] == len(gold)


def test_coverage_dedupes_gold_and_rejects_missing_table(g):
    assert coverage(g, ["a", "b", "a"])["n_gold"] == 2
    with pytest.raises(KeyError):
        coverage(g, ["a", "not_a_table"])  # must not silently drop a gold table


def test_gold_bucket():
    assert [gold_bucket(n) for n in (2, 3, 4, 9)] == ["2", "3", "4+", "4+"]


def test_summary_aggregation():
    def row(v, bucket, db_type, connected, extra):
        return {"variant": v, "bucket": bucket, "db_type": db_type, "connected": connected,
                "n_components": 1 if connected else 2, "steiner_extra": extra, "mean_path_len": 1.0}
    rows = [row("llm", "2", "no_fks", True, 0), row("llm", "2", "no_fks", True, 2),
            row("llm", "3", "declared_fks", True, 1), row("llm", "4+", "declared_fks", False, None)]
    s = {(r["by"], r["group"]): r for r in summarize(rows)}
    assert s["all", "all"]["n"] == 4
    assert s["all", "all"]["pct_connected"] == 0.75
    assert s["all", "all"]["median_steiner_extra"] == 1          # over connected questions: 0, 1, 2
    assert s["bucket", "2"]["median_steiner_extra"] == 1
    assert s["bucket", "4+"]["pct_connected"] == 0.0
    assert s["bucket", "4+"]["median_steiner_extra"] is None     # nothing connected: no median
    assert s["db_type", "declared_fks"]["pct_connected"] == 0.5


# ---- real data -----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def llm_rows():
    return coverage_rows(load_questions(), [PRIMARY])


@needs_data
def test_llm_graphs_cover_every_gold_table():
    for q in load_questions():
        g = load_variant(load_schema(q.db_id), PRIMARY)
        assert set(g) == set(load_schema(q.db_id).tables), q.db_id
        assert all(t in g for t in q.gold_tables), q.id


@needs_data
def test_e2_population(llm_rows):
    assert len(llm_rows) == 99                      # multi-table questions only
    assert {r["bucket"] for r in llm_rows} == {"2", "3", "4+"}
    assert sum(r["bucket"] == "2" for r in llm_rows) == 32
    assert sum(r["bucket"] == "3" for r in llm_rows) == 20
    assert sum(r["bucket"] == "4+" for r in llm_rows) == 47
    assert {r["db_type"] for r in llm_rows} == {"declared_fks", "no_fks"}


@needs_data
def test_e2_invariants(llm_rows):
    for r in llm_rows:
        g = load_variant(load_schema(r["db"]), PRIMARY)
        gold = r["gold_tables"].split(";")
        assert r["connected"] == (r["n_components"] == 1), r["id"]
        assert 1 <= r["n_components"] <= r["n_gold"], r["id"]
        assert (r["steiner_extra"] is None) == (not r["connected"]), r["id"]
        if r["connected"]:
            assert 0 <= r["steiner_extra"] <= g.number_of_nodes() - r["n_gold"], r["id"]
            # 0 connectors <=> the gold tables already form a connected subgraph
            assert (r["steiner_extra"] == 0) == nx.is_connected(g.subgraph(gold)), r["id"]
            # two gold tables, unit weights: the Steiner tree is the shortest path
            if r["n_gold"] == 2:
                assert r["steiner_extra"] == r["mean_path_len"] - 1, r["id"]
        if r["mean_path_len"] is not None:
            assert r["mean_path_len"] >= 1, r["id"]


@needs_data
def test_e2_deterministic(llm_rows):
    assert coverage_rows(load_questions(), [PRIMARY]) == llm_rows
