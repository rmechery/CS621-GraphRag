"""E4 (RQ2) retrieval + graph: selection logic on hand-made inputs, then checks on the cached embeddings and
the real results."""
import sys
from pathlib import Path

import networkx as nx
import pytest

from sgraph.data import DB_DIR, db_ids, load_questions, load_schema
from sgraph.embed import EMB_DIR, question_vector, rank_tables, table_vectors, threshold_tables
from sgraph.render import TOKENIZER_PATH, count_tokens, render_context
from sgraph.schema import Column, Schema, Table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import e4_retrieval as e4  # noqa: E402

needs_data = pytest.mark.skipif(not (DB_DIR.exists() and EMB_DIR.exists() and TOKENIZER_PATH.exists()),
                                reason="needs data/ with the embedding cache and tokenizer")


# ---- retrieval -----------------------------------------------------------------------------------
def test_threshold_tables():
    ranked = [("a", 0.9), ("b", 0.85), ("c", 0.7), ("d", 0.1)]
    assert threshold_tables(ranked, 0.1) == ["a", "b"]           # within 0.1 of the best
    assert threshold_tables(ranked, 0.0) == ["a"]                # at least the best table
    assert threshold_tables(ranked, 1.0, max_k=3) == ["a", "b", "c"]
    assert threshold_tables(ranked, 0.0, min_k=2) == ["a", "b"]


# ---- graph expansion -----------------------------------------------------------------------------
@pytest.fixture
def g():
    """a - b - c (b connects a and c), a - x, a - y, c - z; island q."""
    g = nx.Graph()
    g.add_edges_from([("a", "b"), ("b", "c"), ("a", "x"), ("a", "y"), ("c", "z")], w=1.0, on=["j"])
    g.add_node("q")
    return g


SCORE = {"a": .9, "b": .1, "c": .8, "x": .3, "y": .5, "z": .2, "q": .7}


def test_graph_expand(g):
    # seeds first, then the Steiner connector b, then neighbours by question score (y before x)
    assert e4.graph_expand(g, ["a", "c"], SCORE, 0) == ["a", "c", "b"]
    assert e4.graph_expand(g, ["a", "c"], SCORE, 1) == ["a", "c", "b", "y"]
    assert e4.graph_expand(g, ["a", "c"], SCORE, 3) == ["a", "c", "b", "y", "x", "z"]
    # a seed with no edges adds nothing; it is never removed
    assert e4.graph_expand(g, ["q"], SCORE, 2) == ["q"]
    # an empty graph (declared FKs in a DB with none) leaves rag unchanged
    empty = nx.Graph(); empty.add_nodes_from(g)
    assert e4.graph_expand(empty, ["a", "c"], SCORE, 2) == ["a", "c"]


def test_random_expected():
    toks = {t: 10 for t in "abcde"}
    # seeds {a}; rest b, c, d, e; gold {a, b}: 2 random tables find b with prob 2/4
    r = e4.random_expected(["a"], 2, list("abcde"), ["a", "b"], toks)
    assert r == {"recall": 0.75, "all_gold": 0.5, "n_tables": 3, "extra_tokens": 20}
    # fewer draws than missing gold tables: all gold is impossible
    assert e4.random_expected(["a"], 1, list("abcde"), ["a", "b", "c"], toks)["all_gold"] == 0.0
    # nothing to add
    assert e4.random_expected(["a"], 0, list("abcde"), ["a", "b"], toks)["recall"] == 0.5


# ---- rendering -----------------------------------------------------------------------------------
def test_render_context():
    s = Schema("t", {"b": Table("b", [Column("id", "int")], ["id"]),
                     "a": Table("a", [Column("id", "int"), Column("b_id", "int")], ["id"]),
                     "c": Table("c", [Column("x", "")])}, [])
    gr = nx.Graph()
    gr.add_edge("a", "b", on=["a.b_id = b.id"])
    gr.add_edge("b", "c", on=["b.id = c.x"])
    text = render_context(s, ["a", "b"], gr)
    assert text.index('CREATE TABLE "b"') < text.index('CREATE TABLE "a"')  # schema order
    assert "-- a.b_id = b.id" in text and "c.x" not in text                  # joins among chosen tables only
    assert '"id" INT PRIMARY KEY' in text
    assert "Join keys" not in render_context(s, ["a", "c"], gr)              # no edge between a and c
    assert '"x" TEXT' in render_context(s, ["c"])                            # missing type -> TEXT


# ---- real data -----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def out():
    return e4.run(load_questions())


@needs_data
def test_embedding_cache_matches():
    for d in db_ids():
        names, vecs = table_vectors(d)
        assert names == list(load_schema(d).tables) and vecs.shape[0] == len(names)
    for q in load_questions():
        assert question_vector(q.question).shape == (4096,)
        ranked = rank_tables(q.db_id, q.question)
        assert [s for _, s in ranked] == sorted((s for _, s in ranked), reverse=True)


@needs_data
def test_count_tokens():
    assert 0 < count_tokens("CREATE TABLE a (x INT);") < count_tokens("CREATE TABLE a (x INT, y TEXT, z REAL);")


@needs_data
def test_e4_population(out):
    rows = out["rows"]
    assert len({r["id"] for r in rows}) == 135  # untuned: every question, no dev/test split
    per_q = len(e4.KS) * (1 + len(e4.N_ROBUSTNESS) * (len(e4.GRAPHS) + 1)) + 1
    assert len(rows) == 135 * per_q


@needs_data
def test_e4_invariants(out):
    rows = out["rows"]
    by = {(r["id"], r["method"], r["k"], r["n_neighbours"]): r for r in rows}
    for r in rows:
        assert 0 <= r["recall"] <= 1
        if r["method"] == "full":
            assert r["recall"] == 1 and r["all_gold"] == 1
        elif r["method"] == "rag":
            assert r["n_tables"] == min(r["k"], r["db_tables"])
        elif r["method"] in e4.GRAPHS:  # the graph only adds: never below rag at the same k
            rag = by[r["id"], "rag", r["k"], None]
            assert r["recall"] >= rag["recall"] and r["tokens"] >= rag["tokens"]
            assert r["added_gold"] <= r["added"] and r["n_tables"] == rag["n_tables"] + r["added"]
            if r["n_neighbours"]:  # one more neighbour never loses a table
                prev = by[r["id"], r["method"], r["k"], r["n_neighbours"] - 1]
                assert r["recall"] >= prev["recall"]
        elif r["method"] == "random":  # size-matched to our graph step
            assert r["added"] == min(by[r["id"], "join_graph", r["k"], r["n_neighbours"]]["added"],
                                     r["db_tables"] - by[r["id"], "rag", r["k"], None]["n_tables"])
    for q in {r["id"] for r in rows}:  # a larger k never loses gold tables
        recs = [by[q, "rag", k, None]["recall"] for k in e4.KS]
        assert recs == sorted(recs)
    for m in out["missed"]:
        assert m["join_graph_hops"] is None or m["join_graph_hops"] >= 1
        assert not m["join_graph_recovered"] or m["join_graph_hops"] is not None


@needs_data
def test_e4_deterministic(out):
    qs = [q for q in load_questions() if q.db_id in {"chinook", "Baseball", "f1"}]
    again = e4.run(qs)
    ids = {q.id for q in qs}
    assert again["rows"] == [r for r in out["rows"] if r["id"] in ids]
