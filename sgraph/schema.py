"""Schema dataclasses and the SQLite reader (blueprint §5). Only declared FKs are read here;
inferred edges come from construct.py."""
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

EdgeSource = Literal["declared", "name", "value"]


@dataclass
class Column:
    name: str
    type: str


@dataclass
class Table:
    name: str
    columns: list[Column] = field(default_factory=list)
    primary_keys: list[str] = field(default_factory=list)

    def column(self, name: str) -> Column | None:
        """Case-insensitive column lookup."""
        n = name.lower()
        return next((c for c in self.columns if c.name.lower() == n), None)


@dataclass(frozen=True)
class ForeignKey:
    src_table: str
    src_col: str
    dst_table: str
    dst_col: str
    source: EdgeSource = "declared"

    @property
    def pair(self) -> frozenset[str]:
        """Undirected table pair, the unit of table-level edge metrics."""
        return frozenset((self.src_table, self.dst_table))

    def on(self) -> str:
        return f"{self.src_table}.{self.src_col} = {self.dst_table}.{self.dst_col}"


@dataclass
class Schema:
    db_id: str
    tables: dict[str, Table]
    foreign_keys: list[ForeignKey]  # declared only
    path: Path | None = None  # the SQLite file, needed for the value-overlap check

    def connect(self) -> sqlite3.Connection:
        if self.path is None:
            raise ValueError(f"schema {self.db_id} has no SQLite path")
        return sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)


def load_sqlite_schema(path: Path, db_id: str) -> Schema:
    """Read tables and views, columns, PKs and declared FKs from a SQLite file.

    Views are included because some gold queries use them (e.g. EU_soccer's match_view). A view whose
    definition is broken (oracle_sql) raises on PRAGMA table_info and is skipped.
    """
    path = Path(path)
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        names = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        lower = {n.lower(): n for n in names}
        tables, fks = {}, []
        for name in names:
            try:
                info = conn.execute(f'PRAGMA table_info("{name}")').fetchall()
            except sqlite3.OperationalError:
                continue
            t = Table(name, [Column(r[1], (r[2] or "").lower()) for r in info])
            t.primary_keys = [r[1] for r in sorted(info, key=lambda r: r[5]) if r[5]]  # column 5 = PK order
            tables[name] = t
            for r in conn.execute(f'PRAGMA foreign_key_list("{name}")').fetchall():
                dst = lower.get(r[2].lower())
                if dst:
                    fks.append(ForeignKey(name, r[3], dst, r[4] or r[3], "declared"))  # empty target col = same name
    finally:
        conn.close()
    # drop FKs that point at a skipped (broken) view
    fks = [fk for fk in fks if fk.dst_table in tables]
    return Schema(db_id, tables, fks, path)
