"""Run predicted SQL on a question's SQLite DB and score it against the gold result CSVs (blueprint E5).

Ported from the old repo's execution.py (single-DB part only). Matching mirrors the official Spider 2.0
evaluator: every gold column (or only the `condition_cols`) must equal some predicted column, compared as column
vectors, numbers with tolerance 1e-2, row order ignored when `ignore_order`. A question can have several
acceptable gold CSVs (local002_a.csv, local002_b.csv, ...); matching any one is correct.
"""
import csv
import json
import math
import re
import sqlite3
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .data import DB_DIR, SPIDER2_DIR

GOLD_SUITE = SPIDER2_DIR / "evaluation_suite" / "gold"
TOLERANCE = 1e-2


@dataclass
class ExecResult:
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    error: str | None = None


# ---- execution -----------------------------------------------------------------------------------
def run_sql(db_path: Path, sql: str, timeout: float = 30, max_rows: int = 100_000) -> ExecResult:
    """Execute read-only with a timeout; errors come back in ExecResult.error, never raised."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
    timer = threading.Timer(timeout, conn.interrupt)
    timer.start()
    try:
        cur = conn.execute(sql)
        return ExecResult([d[0] for d in cur.description or []], cur.fetchmany(max_rows))
    except Exception as e:
        return ExecResult(error=f"{type(e).__name__}: {e}")
    finally:
        timer.cancel()
        conn.close()


def run_question_sql(db_id: str, sql: str, **kw) -> ExecResult:
    return run_sql(DB_DIR / f"{db_id}.sqlite", sql, **kw)


def extract_sql(text: str) -> str:
    """The first fenced code block of a model reply if present, else the whole reply; no trailing ';'."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"```(?:sql|sqlite)?\s*\n?(.*?)```", text, re.S | re.I)
    if m:
        sql = m.group(1)
    else:  # no closing fence (e.g. a reply cut off at the token limit): drop an opening fence line
        sql = re.sub(r"^\s*```(?:sql|sqlite)?[^\n]*\n?", "", text, flags=re.I)
    return sql.strip().rstrip(";").strip()


# ---- gold ----------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def eval_standards() -> dict[str, dict]:
    with (GOLD_SUITE / "spider2lite_eval.jsonl").open() as f:
        return {r["instance_id"]: r for r in map(json.loads, f)}


def gold_files(qid: str) -> list[Path]:
    """Acceptable gold CSVs: <qid>.csv, or <qid>_a.csv, <qid>_b.csv, ..."""
    d = GOLD_SUITE / "exec_result"
    single = d / f"{qid}.csv"
    return [single] if single.exists() else sorted(d.glob(f"{qid}_*.csv"))


def gold_sql(qid: str) -> str | None:
    p = GOLD_SUITE / "sql" / f"{qid}.sql"
    return p.read_text() if p.exists() else None


@lru_cache(maxsize=None)
def read_gold_csv(path: Path) -> tuple[tuple[str, ...], ...]:
    with path.open(newline="") as f:
        return tuple(map(tuple, list(csv.reader(f))[1:]))


# ---- matching ------------------------------------------------------------------------------------
def _norm(v):
    if v is None or v == "":
        return 0
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)


def _sort_key(x):
    return (isinstance(x, float), x if isinstance(x, float) else 0, "" if isinstance(x, float) else str(x))


def vectors_match(a: list, b: list, ignore_order: bool) -> bool:
    if len(a) != len(b):
        return False
    if ignore_order:
        a, b = sorted(a, key=_sort_key), sorted(b, key=_sort_key)
    for x, y in zip(a, b):
        if isinstance(x, float) and isinstance(y, float):
            if not math.isclose(x, y, abs_tol=TOLERANCE):
                return False
        elif x != y:
            return False
    return True


def _columns(rows) -> list[list]:
    return [[_norm(v) for v in col] for col in zip(*rows)] if rows else []


def table_matches(pred_rows, gold_rows, condition_cols=None, ignore_order=True) -> bool:
    if not gold_rows:
        return not pred_rows
    pred_cols, gold_cols = _columns(pred_rows), _columns(gold_rows)
    if condition_cols:
        gold_cols = [gold_cols[i] for i in condition_cols if i < len(gold_cols)]
    return all(any(vectors_match(g, p, ignore_order) for p in pred_cols) for g in gold_cols)


def _per_file_conditions(standard: dict, n_files: int) -> list:
    """condition_cols is either one list shared by every gold file or one list per gold file."""
    cond = standard.get("condition_cols") or []
    return cond if cond and all(isinstance(c, list) for c in cond) else [cond] * n_files


def is_correct(result: ExecResult, qid: str) -> bool:
    files = gold_files(qid)
    if result.error or not files:
        return False
    std = eval_standards().get(qid, {})
    ignore_order = std.get("ignore_order", True)
    return any(table_matches(result.rows, read_gold_csv(p), c or None, ignore_order)
               for p, c in zip(files, _per_file_conditions(std, len(files))))


def score(db_id: str, qid: str, sql: str) -> dict:
    """Execute and score one predicted query: status is correct / wrong_result / sql_error / no_sql."""
    if not sql:
        return {"correct": False, "status": "no_sql", "error": "no SQL in reply", "pred_rows": 0}
    res = run_question_sql(db_id, sql)
    ok = is_correct(res, qid)
    return {"correct": ok, "status": "correct" if ok else "sql_error" if res.error else "wrong_result",
            "error": res.error, "pred_rows": len(res.rows)}
