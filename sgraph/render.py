"""Schema context as prompt text, and its token count (blueprint E4/E5).

A context is CREATE TABLE statements for the chosen tables, followed by the join conditions among them taken
from a graph's edges (`on`), as `-- a.x = b.y` comments. Tokens are counted with the Qwen3 tokenizer
(data/cache/qwen3-tokenizer.json, copied from the old repo).
"""
from collections.abc import Iterable
from functools import lru_cache

import networkx as nx

from .data import CACHE_DIR
from .schema import Schema, Table

TOKENIZER_PATH = CACHE_DIR / "qwen3-tokenizer.json"


def render_table(t: Table) -> str:
    cols = []
    for c in t.columns:
        pk = " PRIMARY KEY" if t.primary_keys == [c.name] else ""
        cols.append(f'"{c.name}" {c.type.upper() or "TEXT"}{pk}')
    if len(t.primary_keys) > 1:
        cols.append("PRIMARY KEY (" + ", ".join(f'"{k}"' for k in t.primary_keys) + ")")
    return f'CREATE TABLE "{t.name}" (\n  ' + ",\n  ".join(cols) + "\n);"


def render_context(schema: Schema, tables: Iterable[str], g: nx.Graph | None = None) -> str:
    """CREATE TABLE text for the given tables (in schema order), then the join conditions among them in g."""
    keep = set(tables)
    names = [n for n in schema.tables if n in keep]
    parts = [render_table(schema.tables[n]) for n in names]
    if g is not None:
        joins = sorted({f"-- {on}" for a, b, e in g.subgraph(names).edges(data=True) for on in e["on"]})
        if joins:
            parts.append("-- Join keys:\n" + "\n".join(joins))
    return "\n\n".join(parts)


@lru_cache(maxsize=1)
def _tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(TOKENIZER_PATH))


def count_tokens(text: str) -> int:
    return len(_tokenizer().encode(text, add_special_tokens=False).ids)
