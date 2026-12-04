import sqlite3

import pytest

from sgraph.schema import load_sqlite_schema


def make_db(path, ddl: str):
    conn = sqlite3.connect(path)
    conn.executescript(ddl)
    conn.commit()
    conn.close()
    return path


SHOP_DDL = """
CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE products (id INTEGER PRIMARY KEY, title TEXT);
CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER, product_id INTEGER, qty INTEGER);
CREATE TABLE Reviews (review_id INTEGER PRIMARY KEY, product_id INTEGER,
                      FOREIGN KEY (product_id) REFERENCES PRODUCTS (id));
CREATE VIEW big_orders AS SELECT qty FROM orders WHERE qty > 10;
CREATE VIEW broken AS SELECT * FROM no_such_table;
INSERT INTO customers VALUES (1, 'a'), (2, 'b');
INSERT INTO products VALUES (10, 'x'), (11, 'y');
INSERT INTO orders VALUES (100, 1, 10, 5), (101, 2, 11, 20);
INSERT INTO Reviews VALUES (1, 10);
"""


@pytest.fixture
def shop(tmp_path):
    """customers - orders - products, Reviews -> products declared (upper-case target), plus two views."""
    return load_sqlite_schema(make_db(tmp_path / "shop.sqlite", SHOP_DDL), "shop")
