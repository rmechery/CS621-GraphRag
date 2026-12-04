from sgraph.connect import khop, ranked_khop, steiner_connect
from sgraph.construct import build_graph, filter_by_value, infer_name_edges, singular
from sgraph.metrics import gold_connected, mean_path_len, n_components, prf, recall, steiner_extra
from sgraph.schema import ForeignKey, load_sqlite_schema

from .conftest import make_db


def edge_set(fks):
    return {(f.src_table, f.src_col, f.dst_table, f.dst_col) for f in fks}


# ---- schema reader --------------------------------------------------------------------------------
def test_reader_views_broken_view_and_declared_fk(shop):
    assert "big_orders" in shop.tables
    assert "broken" not in shop.tables
    assert shop.tables["products"].primary_keys == ["id"]
    assert edge_set(shop.foreign_keys) == {("Reviews", "product_id", "products", "id")}


# ---- name inference --------------------------------------------------------------------------------
def test_singular():
    assert [singular(w) for w in ["categories", "addresses", "boxes", "orders", "class"]] == \
        ["category", "address", "box", "order", "class"]


def test_name_inference(shop):
    edges = edge_set(infer_name_edges(shop))
    assert ("orders", "customer_id", "customers", "customer_id") in edges
    assert ("orders", "product_id", "products", "id") in edges
    assert all(a != b for a, _, b, _ in edges)
    assert not any(c.lower() == "id" for _, c, _, _ in edges)
    # the declared pair is skipped unless declared FKs are hidden
    assert not any({a, b} == {"Reviews", "products"} for a, _, b, _ in edges)
    hidden = edge_set(infer_name_edges(shop, skip_declared=False))
    assert ("Reviews", "product_id", "products", "id") in hidden


def test_keyless_tables_linked_by_shared_id(tmp_path):
    s = load_sqlite_schema(make_db(tmp_path / "k.sqlite", """
        CREATE TABLE a_log (session_id TEXT, x INT);
        CREATE TABLE b_log (session_id TEXT, y INT);"""), "k")
    assert edge_set(infer_name_edges(s)) == {("a_log", "session_id", "b_log", "session_id")}


# ---- value check -----------------------------------------------------------------------------------
def test_value_filter_keeps_overlap_drops_disjoint(tmp_path):
    s = load_sqlite_schema(make_db(tmp_path / "v.sqlite", """
        CREATE TABLE users (user_id INTEGER PRIMARY KEY);
        CREATE TABLE good (g INTEGER PRIMARY KEY, user_id INTEGER);
        CREATE TABLE bad (b INTEGER PRIMARY KEY, user_id INTEGER);
        INSERT INTO users VALUES (1), (2), (3);
        INSERT INTO good VALUES (1, 1), (2, 2), (3, 3);
        INSERT INTO bad VALUES (1, 70), (2, 80), (3, 90);"""), "v")
    named = infer_name_edges(s)
    kept = filter_by_value(s, named, tau=0.8)
    assert {(f.src_table, f.dst_table) for f in kept} == {("good", "users")}
    assert all(f.source == "value" for f in kept)


# ---- graph -----------------------------------------------------------------------------------------
def test_build_graph_variants(shop):
    declared = build_graph(shop, {"declared"})
    assert set(map(frozenset, declared.edges)) == {frozenset({"Reviews", "products"})}

    g = build_graph(shop, {"declared", "name"})
    assert g.has_edge("orders", "customers") and g.has_edge("orders", "products")
    assert g.edges["Reviews", "products"]["w"] == 1.0
    assert g.edges["orders", "customers"]["sources"] == {"name"}
    assert g.edges["orders", "customers"]["on"] == ["orders.customer_id = customers.customer_id"]

    v = build_graph(shop, {"declared", "value"})
    assert v.edges["orders", "customers"]["sources"] == {"value"}
    assert v.edges["orders", "customers"]["w"] == 1.5


# ---- connection ------------------------------------------------------------------------------------
def test_steiner_connect(shop):
    g = build_graph(shop, {"declared", "name"})
    assert steiner_connect(g, ["customers", "products"]) == ["orders"]
    assert steiner_connect(g, ["customers"]) == []
    g.add_node("island")
    assert steiner_connect(g, ["customers", "island"]) == []  # disconnected seeds: nothing added
    assert "customers" not in steiner_connect(g, ["customers", "products", "orders"])


def test_khop(shop):
    g = build_graph(shop, {"declared", "name"})
    assert khop(g, ["customers"], 1) == {"customers", "orders"}
    assert ranked_khop(g, ["customers"], 2)[0] == "orders"


# ---- metrics ---------------------------------------------------------------------------------------
def test_metrics(shop):
    g = build_graph(shop, {"declared", "name"})
    assert recall(["a", "b"], ["b", "c"]) == 0.5
    assert prf({1, 2}, {2, 3}) == (0.5, 0.5, 0.5)
    assert gold_connected(g, ["customers", "products"])
    assert steiner_extra(g, ["customers", "products"]) == 1
    assert steiner_extra(g, ["customers", "orders"]) == 0
    assert mean_path_len(g, ["customers", "products"]) == 2
    g.add_node("island")
    assert n_components(g, ["customers", "island"]) == 2
    assert not gold_connected(g, ["customers", "island"])


def test_foreign_key_pair():
    assert ForeignKey("a", "x", "b", "y").pair == ForeignKey("b", "y", "a", "x").pair


def test_edge_quality_helpers():
    from sgraph.metrics import column_pairs, near_precision, table_pairs
    fks = [ForeignKey("Orders", "Customer_ID", "customers", "customer_id"),
           ForeignKey("customers", "customer_id", "orders", "customer_id"),  # same pair, other direction
           ForeignKey("emp", "boss_id", "emp", "id")]                          # self-reference: dropped
    assert table_pairs(fks) == {frozenset({"orders", "customers"})}
    assert len(column_pairs(fks)) == 1
    gold = {frozenset({"sales", "products"}), frozenset({"costs", "products"})}
    assert near_precision({frozenset({"sales", "costs"}), frozenset({"sales", "x"})}, gold) == 0.5
