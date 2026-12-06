"""E3 (RQ1c) expansion: breadth-first search and metrics on hand-made graphs, then invariants on the real data."""
import sys
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import pytest

from sgraph.data import DB_DIR, load_questions
from sgraph.schema import Schema, Table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import e3_expansion as e3  # noqa: E402

needs_data = pytest.mark.skipif(not DB_DIR.exists(), reason="run scripts/download_data.sh first")


@pytest.fixture
def toy():
    """s - a, s - b, a - c (c is 2 hops from s), d isolated."""
    g = nx.Graph()
    g.add_edges_from([("s", "a"), ("s", "b"), ("a", "c")], w=1.0)
    g.add_node("d")
    return g


# ---- breadth-first search ------------------------------------------------------------------------
def test_hop_levels(toy):
    assert e3.hop_levels(toy, "s") == [["a", "b"], ["c"]]  # seed excluded, d unreachable
    assert e3.hop_levels(toy, "s", hops=1) == [["a", "b"]]
    assert e3.hop_levels(toy, "d") == [[], []]


def test_bfs_expected(toy):
    levels = e3.hop_levels(toy, "s")
    # 1 of the 2 one-hop tables at random: gold a is picked half the time
    assert e3.bfs_expected(levels, 1, {"a"}) == {"recall": 0.5, "precision": 0.5, "n_added": 1}
    assert e3.bfs_expected(levels, 2, {"a"})["recall"] == 1.0
    # the whole first level comes before any 2-hop table
    assert e3.bfs_expected(levels, 2, {"c"})["recall"] == 0.0
    assert e3.bfs_expected(levels, 3, {"c"})["recall"] == 1.0
    # runs out: only 3 tables within 2 hops
    assert e3.bfs_expected(levels, 8, {"a", "c"}) == {"recall": 1.0, "precision": 2 / 3, "n_added": 3}
    assert e3.bfs_expected([[], []], 3, {"a"}) == {"recall": 0.0, "precision": None, "n_added": 0}


def test_random_expected():
    # 2 of 4 candidates at random: half of the others in expectation; precision = others / candidates
    assert e3.random_expected(2, 4, 1) == {"recall": 0.5, "precision": 0.25, "n_added": 2}
    assert e3.random_expected(9, 4, 1)["recall"] == 1.0  # budget above the candidates: all added


def test_question_rows_average_over_seeds(toy):
    schema = Schema("toy", {n: Table(n) for n in toy}, [])
    q = SimpleNamespace(id="q", db_id="toy", split="test", gold_tables=["s", "a"])
    rows = {(r["method"], r["n"]): r for r in e3.question_rows(q, schema, {"g": toy})}
    # seed s: 1-hop {a, b} -> a found half the time; seed a: 1-hop {s, c} -> s found half the time
    assert rows["g", 1]["recall"] == 0.5
    assert rows["g", 2]["recall"] == 1.0
    # 3 tables within 2 hops of either seed: budgets above 3 run out
    assert rows["g", 5]["exhausted"] == 1.0 and rows["g", 5]["n_added"] == 3
    assert {m for m, _ in rows} == {"g", "random"}
    assert rows["random", 1]["recall"] == 0.25  # 1 of 4 candidates at random


# ---- two-seed Steiner ----------------------------------------------------------------------------
def test_farthest_pair_and_steiner_row():
    g = nx.path_graph(["a", "b", "c", "d"])
    nx.set_edge_attributes(g, 1.0, "w")
    g.add_node("e")
    assert e3.farthest_pair(g, ["a", "c", "d", "e"]) == ("a", "d", 3)
    q = SimpleNamespace(id="q", db_id="x", gold_tables=["a", "c", "d"])
    r = e3.steiner_row(q, g, "g")
    assert (r["connectors"], r["gold_connectors"], r["recall_between"]) == (2, 1, 1.0)  # b and c; c is gold
    assert e3.steiner_row(SimpleNamespace(id="q", db_id="x", gold_tables=["a", "e"]), g, "g")["distance"] is None


def test_bootstrap_ci():
    lo, hi = e3.bootstrap_ci([0.0, 1.0] * 50)
    assert lo < 0.5 < hi
    assert e3.bootstrap_ci([0.3] * 10) == (0.3, 0.3)
    assert e3.bootstrap_ci([0.0, 1.0] * 50) == (lo, hi)  # seeded: reproducible


# ---- real data -----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real():
    return e3.run(load_questions())


@needs_data
def test_e3_population(real):
    rows, srows = real
    assert len({r["id"] for r in rows}) == 99
    assert len(rows) == 99 * len(e3.METHODS) * len(e3.BUDGETS)
    assert len(srows) == 67 * len(e3.GRAPHS)  # questions with 3+ gold tables


@needs_data
def test_e3_invariants(real):
    rows, srows = real
    by = {(r["id"], r["method"], r["n"]): r for r in rows}
    for r in rows:
        assert 0 <= r["recall"] <= 1 and r["n_added"] <= r["n"], r
        if r["method"] == "declared" and r["db_type"] == "no_fks":
            assert r["recall"] == 0 and r["n_added"] == 0  # no declared FKs: nothing to follow
    for (qid, m, n), r in by.items():
        if n != e3.BUDGETS[-1]:  # a bigger budget never finds fewer gold tables (prefix of the same order)
            nxt = e3.BUDGETS[e3.BUDGETS.index(n) + 1]
            assert by[qid, m, nxt]["recall"] >= r["recall"] - 1e-12, (qid, m, n)
    for r in srows:
        if r["distance"] is not None:
            assert r["gold_connectors"] <= r["connectors"] and r["connectors"] >= r["distance"] - 1, r


@needs_data
def test_e3_deterministic(real):
    dbs = {"chinook", "northwind", "Baseball"}  # a rerun on a few DBs (incl. one with no keys) matches
    again, sagain = e3.run([q for q in load_questions() if q.db_id in dbs])
    assert again == [r for r in real[0] if r["db"] in dbs]
    assert sagain == [r for r in real[1] if r["db"] in dbs]
