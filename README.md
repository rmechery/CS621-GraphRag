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
| `sgraph/annotations.py` | load the LLM construction: FK annotations and graphs (`load_llm_graph`) |
| `scripts/e1_edges.py` | E1 / RQ1a: edge precision/recall of each construction vs declared FKs and vs the LLM construction |
| `llm_construction/` | LLM-built foreign keys (`annotations/`) and graphs (`graphs/`) for all 30 DBs, the E1 reference |
| `notebooks/` | experiment results with figures (`e1_edges.ipynb`), read from `results/` |
| `viewer/` | static site (Astro) comparing the old and LLM graph of each database, for GitHub Pages |
| `tests/` | unit tests on in-memory fixtures + checks on the real data |

Not built yet (blueprint §4): `embed.py`, `render.py`, `sql_eval.py`, and the `scripts/e2`–`e5` experiments.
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
