# Schema graph study

Does a foreign-key schema graph find the tables a Text-to-SQL question needs, and how does schema context built
from it affect LLM accuracy and token usage? Evaluated on the 135 local SQLite questions of Spider 2.0-lite.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
scripts/download_data.sh   # skip if data/spider2 is already there
.venv/bin/pytest
```

## Layout

| Path | What |
|---|---|
| `sgraph/schema.py` | `Column` / `Table` / `ForeignKey` / `Schema`, SQLite reader (views, broken-view skip, declared FKs) |
| `sgraph/data.py` | questions, gold tables (matched to schema names), dev/test split, `load_schema` |
| `sgraph/construct.py` | graph construction: declared / name / value edges, `build_graph`, `VARIANTS` |
| `sgraph/connect.py` | `steiner_connect`, `khop`, `ranked_khop` |
| `sgraph/metrics.py` | recall, precision, P/R/F1, components, `steiner_extra`, path length |
| `sgraph/embed.py` | embedding retrieval over cached `qwen3-embedding-8b` vectors (`data/cache/emb/`) |
| `sgraph/render.py` | schema context as `CREATE TABLE` text + join conditions, Qwen3 token count |
| `sgraph/sql_eval.py` | execute predicted SQL read-only and score it against the gold CSVs (Spider 2.0 rules) |
| `sgraph/llm.py` | OpenRouter client (one-shot and tool-calling chat, query embeddings); key from `.env` |
| `sgraph/agent.py` | E5b SQL agent: tools (search, describe, run_sql, + graph `neighbours`/`join_path`) and loop |
| `sgraph/annotations.py` | load the LLM construction: FK annotations and graphs (`load_llm_graph`) |
| `scripts/e4_retrieval.py` | E4 / RQ2: untuned RAG top-k (k = 1..10) vs RAG + LLM-inferred join graph / declared FKs / random, all 135 questions; coverage vs tokens |
| `scripts/e5_oneshot.py` | E5a / RQ3a: one-shot SQL with full / rag / rag+graph / oracle contexts, 2 models (paid; resumable, `--budget`) |
| `scripts/e5_agent.py` | E5b / RQ3b: the agent with vs without graph tools, 2 models (paid; resumable, `--budget`, `--dry-run` cost estimate) |
| `scripts/e3_expansion.py` | E3 / RQ1c: expansion from one gold table by breadth-first search, LLM-inferred join graph vs declared FKs vs random; plus the two-seed Steiner variant |
| `scripts/e2_coverage.py` | E2 / RQ1b: gold-table coverage (connected, components, Steiner connectors, path length) in the LLM graph, with declared FKs as baseline |
| `scripts/e1_edges.py` | E1 / RQ1a: edge precision/recall of each construction vs declared FKs and vs the LLM construction |
| `llm_construction/` | LLM-built foreign keys (`annotations/`) and graphs (`graphs/`) for all 30 DBs, the E1 reference |
| `notebooks/` | experiment results with figures (`e1_edges.ipynb`, `e2_coverage.ipynb`, `e3_expansion.ipynb`, `e4_retrieval.ipynb`, `e5_sql.ipynb`), read from `results/` |
| `viewer/` | static site (Astro) for GitHub Pages: the LLM join graph of each database (home page explains it with an example), an E5 results browser (every answer, its rows vs gold, agent traces), and the old-vs-LLM comparison; data from `scripts/export_viewer_data.py` |
| `tests/` | unit tests on in-memory fixtures + checks on the real data |

E5 needs `OPENROUTER_API_KEY` in `.env` (see `.env.example`). E4 needs the embedding cache and tokenizer in `data/cache/` (copied from `CS621-GraphRAG-Test/data/cache/`: `emb/openrouter_qwen_qwen3-embedding-8b/*.npz` to `emb/qwen3-embedding-8b/`, and `qwen3-tokenizer.json`). From E2 on, the LLM construction (`construct.load_variant(schema, "llm")`) is the graph; the rule-based variants are baselines only.
`value_discover` in `construct.py` is a TODO stub.

## Data

`data/` (gitignored) holds only the local subset, copied from `CS621-GraphRAG-Test` with the same paths as the
Spider2 repo:

```
data/spider2/
  methods/gold-tables/spider2-lite-gold-tables.jsonl        # local rows only
  spider2-lite/
    spider2-lite.jsonl                                      # 135 local questions
    resource/databases/spider2-localdb/*.sqlite             # 30 DBs + local-map.jsonl
    resource/documents/*.md                                 # the 8 external-knowledge docs local questions use
    evaluation_suite/gold/{exec_result,sql}/local*          # gold CSVs (E5), 24 gold SQL files
    evaluation_suite/gold/spider2lite_eval.jsonl            # local rows only
```
