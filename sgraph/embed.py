"""Embedding retrieval over cached vectors (blueprint E4). No network: the vectors were computed once with
qwen3-embedding-8b (OpenRouter) in the old repo and copied to data/cache/emb/qwen3-embedding-8b/.

Tables were embedded as "Table <name> with columns: a, b, c" (no prefix); questions as the question text only
(no external knowledge) with the prefix
"Instruct: Given a question, retrieve database tables that answer it\\nQuery: ". Vectors are unit length, so
the dot product is the cosine similarity.
"""
from functools import lru_cache

import numpy as np

from .data import CACHE_DIR, load_schema

EMBED_MODEL = "qwen3-embedding-8b"
EMB_DIR = CACHE_DIR / "emb" / EMBED_MODEL
MIN_TABLES, MAX_TABLES = 1, 20


@lru_cache(maxsize=None)
def table_vectors(db_id: str) -> tuple[list[str], np.ndarray]:
    """Table names (in schema order) and their unit vectors. Fails if the cache no longer matches the schema."""
    d = np.load(EMB_DIR / f"{db_id}.npz")
    names = [str(n) for n in d["names"]]
    if names != list(load_schema(db_id).tables):
        raise ValueError(f"cached vectors for {db_id} do not match its schema")
    return names, d["vectors"]


@lru_cache(maxsize=1)
def _question_vectors() -> dict[str, np.ndarray]:
    d = np.load(EMB_DIR / "questions.npz")
    return dict(zip((str(t) for t in d["texts"]), d["vectors"]))


def question_vector(question: str) -> np.ndarray:
    return _question_vectors()[question]


def rank_tables(db_id: str, question: str) -> list[tuple[str, float]]:
    """All tables of the DB by cosine similarity to the question, best first (ties: by name)."""
    names, vecs = table_vectors(db_id)
    scores = vecs @ question_vector(question)
    return sorted(zip(names, scores.tolist()), key=lambda x: (-x[1], x[0]))


def threshold_tables(ranked: list[tuple[str, float]], delta: float,
                     min_k: int = MIN_TABLES, max_k: int = MAX_TABLES) -> list[str]:
    """Adaptive retrieval: every table scoring within `delta` of the best one (at least min_k, at most max_k)."""
    top = ranked[0][1]
    keep = sum(s >= top - delta for _, s in ranked)
    return [n for n, _ in ranked[:max(min_k, min(keep, max_k))]]


# ---- free-text queries (E5b agent's search_tables) -------------------------------------------------
QUERY_PREFIX = "Instruct: Given a question, retrieve database tables that answer it\nQuery: "
QUERY_CACHE = EMB_DIR / "agent_queries.jsonl"
_query_cache: dict[str, np.ndarray] | None = None
_query_lock = __import__("threading").Lock()


def query_vector(text: str, embed_fn=None) -> np.ndarray:
    """Unit vector for any query text, embedded like the questions. Questions come from the cache; other texts
    are embedded once through OpenRouter (embed_fn, default sgraph.llm.embed) and appended to QUERY_CACHE."""
    import json
    global _query_cache
    if text in _question_vectors():
        return _question_vectors()[text]
    with _query_lock:  # the agent runs in threads; one embed + append per new text
        return _query_vector_locked(text, embed_fn)


def _query_vector_locked(text: str, embed_fn) -> np.ndarray:
    import json
    global _query_cache
    if _query_cache is None:
        _query_cache = {}
        if QUERY_CACHE.exists():
            for line in QUERY_CACHE.read_text().splitlines():
                r = json.loads(line)
                _query_cache[r["text"]] = np.asarray(r["vector"], dtype=np.float32)
    if text not in _query_cache:
        if embed_fn is None:
            from .llm import embed as embed_fn
        v = np.asarray(embed_fn([QUERY_PREFIX + text])[0], dtype=np.float32)
        v /= np.linalg.norm(v)
        _query_cache[text] = v
        with QUERY_CACHE.open("a") as f:
            f.write(json.dumps({"text": text, "vector": v.round(6).tolist()}) + "\n")
    return _query_cache[text]


def search_tables(db_id: str, query: str, embed_fn=None) -> list[tuple[str, float]]:
    """All tables of the DB by cosine similarity to a free-text query, best first."""
    names, vecs = table_vectors(db_id)
    scores = vecs @ query_vector(query, embed_fn)
    return sorted(zip(names, scores.tolist()), key=lambda x: (-x[1], x[0]))
