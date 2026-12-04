"""Spider 2.0-lite local questions, gold tables, dev/test split and schema loading (blueprint §3, §5)."""
import hashlib
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .schema import Schema, load_sqlite_schema

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SPIDER2_DIR = DATA_DIR / "spider2" / "spider2-lite"
DB_DIR = SPIDER2_DIR / "resource" / "databases" / "spider2-localdb"
DOCS_DIR = SPIDER2_DIR / "resource" / "documents"
GOLD_DIR = SPIDER2_DIR / "evaluation_suite" / "gold"
QUESTIONS_FILE = SPIDER2_DIR / "spider2-lite.jsonl"
GOLD_TABLES_FILE = DATA_DIR / "spider2" / "methods" / "gold-tables" / "spider2-lite-gold-tables.jsonl"
CACHE_DIR = DATA_DIR / "cache"

DEV_EVERY = 4  # positions 1, 5, 9, ... within each DB go to dev


@dataclass
class Question:
    id: str
    db_id: str
    question: str
    external_knowledge: str | None
    gold_tables: list[str] = field(default_factory=list)  # matched to schema names
    split: str = "test"


def db_ids() -> list[str]:
    return sorted(p.stem for p in DB_DIR.glob("*.sqlite"))


@lru_cache(maxsize=None)
def load_schema(db_id: str) -> Schema:
    return load_sqlite_schema(DB_DIR / f"{db_id}.sqlite", db_id)


@lru_cache(maxsize=1)
def load_gold_tables() -> dict[str, list[str]]:
    with GOLD_TABLES_FILE.open() as f:
        return {r["instance_id"]: r["gold_tables"] for r in map(json.loads, f)}


def match_gold_tables(schema: Schema, names: list[str], qid: str = "") -> list[str]:
    """Map gold table names to schema names case-insensitively; log any that do not match."""
    lower = {n.lower(): n for n in schema.tables}
    out = []
    for n in names:
        m = lower.get(n.lower())
        if m is None:
            log.warning("gold table %r of %s not in schema %s", n, qid, schema.db_id)
        elif m not in out:
            out.append(m)
    return out


@lru_cache(maxsize=1)
def load_questions() -> tuple[Question, ...]:
    """The 135 Spider 2.0-lite questions on local SQLite DBs (instance ids starting with 'local')."""
    gold = load_gold_tables()
    out = []
    with QUESTIONS_FILE.open() as f:
        for q in map(json.loads, f):
            iid = q["instance_id"]
            if not iid.startswith("local"):
                continue
            schema = load_schema(q["db"])
            out.append(Question(
                id=iid, db_id=q["db"], question=q["question"],
                external_knowledge=q.get("external_knowledge"),
                gold_tables=match_gold_tables(schema, gold.get(iid, []), iid),
            ))
    assign_splits(out)
    return tuple(out)


def assign_splits(questions: list[Question]) -> None:
    """Deterministic dev/test split stratified by DB: order each DB's questions by sha1(id); positions
    1, 5, 9, ... are dev (37 of 135). Starting at 1 keeps every one-question DB in test."""
    by_db = defaultdict(list)
    for q in questions:
        by_db[q.db_id].append(q)
    for qs in by_db.values():
        qs.sort(key=lambda q: hashlib.sha1(q.id.encode()).hexdigest())
        for i, q in enumerate(qs):
            q.split = "dev" if i % DEV_EVERY == 1 else "test"


def read_document(name: str) -> str:
    """External-knowledge document referenced by a question (resource/documents/<name>)."""
    return (DOCS_DIR / name).read_text()
