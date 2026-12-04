"""Checks on the real Spider 2.0-lite local data (blueprint §3). Skipped if data/ is missing."""
from collections import Counter

import pytest

from sgraph.data import DB_DIR, db_ids, load_gold_tables, load_questions, load_schema

pytestmark = pytest.mark.skipif(not DB_DIR.exists(), reason="run scripts/download_data.sh first")


def test_questions_and_split():
    qs = load_questions()
    assert len(qs) == 135
    assert len({q.db_id for q in qs}) == 30
    assert Counter(q.split for q in qs) == {"dev": 37, "test": 98}


def test_gold_tables_match_schemas():
    raw = load_gold_tables()
    for q in load_questions():
        assert q.gold_tables, q.id
        assert len(q.gold_tables) == len({t.lower() for t in raw[q.id]}), q.id
    counts = Counter(min(len(q.gold_tables), 4) for q in load_questions())
    assert counts == {1: 36, 2: 32, 3: 20, 4: 47}


def test_schemas():
    ids = db_ids()
    assert len(ids) == 30
    assert sum(len(load_schema(d).tables) for d in ids) == 439
    assert sum(bool(load_schema(d).foreign_keys) for d in ids) == 10
    assert "match_view" in load_schema("EU_soccer").tables
