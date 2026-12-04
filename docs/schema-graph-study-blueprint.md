# Blueprint: Graph-based schema context for Text-to-SQL

A from-scratch build plan for a new repo. It is self-contained. The old repo (`CS621-GraphRAG-Test`) is
reference only; the "Reference" section at the end says which of its files hold working versions of each piece.

## 1. Main question and goal

**Main research question:** Does our proposed schema graph construction identify the tables a Text-to-SQL
question needs, and how does building an LLM's schema context from it affect the accuracy and token usage of the
generated SQL?

We propose a **schema graph construction**: tables are nodes, and edges are foreign keys, either declared
or inferred from column names (optionally checked against the data). Given seed tables from embedding retrieval,
the graph adds the join tables needed to connect them. The study is on Spider 2.0-lite's 135 local SQLite questions.

We answer the main question in three steps, each building on the last:
1. **Does the construction work?** Check the graph without retrieval or an LLM.
2. **Does it work with retrieval?** The graph starts from RAG seeds, so test that retrieval and what the graph adds to it.
3. **Does it help an LLM?** Accuracy and token usage when the schema context comes from the graph. The full schema
   and RAG alone are reference points, not the focus. The findings from steps 1 and 2 explain the result: where the
   graph fails, and where the bottleneck is the LLM's SQL ability, not finding tables.

**Goal of the paper:** show that the graph construction is sound and finds the tables a question needs with far
fewer tokens than the full schema. Spider 2.0 is hard enough that today's LLMs fail on many questions even with
the right tables, so accuracy gains may be small here. The argument is that as LLMs get better at complex SQL over
large databases, the bottleneck moves to finding where to look, and this method provides that cheaply: a small,
connected context in one step, instead of a full schema or many rounds of agent-style schema exploration.

## 2. Research questions

- **RQ1. Does the proposed graph construction work?** (E1–E3, no LLM)
  - *RQ1a, edges:* how accurately does name-based FK inference recover the declared FKs, and does a value-overlap
    check improve it?
  - *RQ1b, coverage:* for questions that use 2+ tables, how often does the graph connect all gold tables, and how
    many extra tables does connecting them take?
  - *RQ1c, expansion:* starting from one correct table, how well does following the graph recover the other gold
    tables, compared with adding the most similar tables?
- **RQ2. How well does retrieval work, and what does the graph add to it?** (E4) The graph depends on RAG seeds.
  How many gold tables does RAG find, which missed ones does the graph recover, and at what token cost? Each
  question searches only its own database.
- **RQ3. How does schema context built from the graph affect LLM accuracy and token usage?** (E5) Measured for
  RAG + graph, with the full schema and RAG alone as reference points and gold tables only (oracle) as the ceiling.
  RQ1 and RQ2 explain the outcome.

**Scope.** Every experiment uses each question's own database (the standard Spider 2.0 setup). Pooling all 30
databases into one search space and adding distractor tables are left out for now; distractors are likely out of
scope for this paper. Section 13 keeps notes on both in case they come back.

## 3. Data

Spider 2.0-lite, the local SQLite subset only.

- Clone `https://github.com/xlang-ai/Spider2` to `data/spider2` (depth 1).
- SQLite DBs: Google Drive file id `1coEVsCZq-Xvj9p2TnhBFoFTsY-UoYGmG` (~450 MB zip, `gdown`), unzipped into
  `data/spider2/spider2-lite/resource/databases/spider2-localdb/`. Delete macOS `._*` files.
- Questions: `data/spider2/spider2-lite/spider2-lite.jsonl`, rows whose `instance_id` starts with `local`
  (135 questions, 30 DBs). Fields: `instance_id`, `db`, `question`, `external_knowledge`.
- Gold tables, the main ground truth: `data/spider2/methods/gold-tables/spider2-lite-gold-tables.jsonl`
  (`{"instance_id", "gold_tables": [...]}`). Local names are bare table names; match them case-insensitively.
  Gold-table counts per question: 1 table 36, 2 tables 32, 3 tables 20, 4+ tables 47. That gives **99 multi-table questions**.
- Gold SQL ships for only 24 local questions (`evaluation_suite/gold/sql/`). That is too few to use as ground
  truth for joins; use it only for spot checks.
- Gold results (only needed for RQ3): `evaluation_suite/gold/exec_result/<id>.csv`, sometimes several acceptable
  variants (`<id>_a.csv`, `_b.csv`), plus `evaluation_suite/gold/spider2lite_eval.jsonl` (`condition_cols`,
  `ignore_order` per question).

Known data facts and pitfalls:
- Only **10 of 30 DBs declare FKs**. In the other 20, every edge is inferred.
- Load **views** as well as tables: some gold queries use them (e.g. EU_soccer `match_view`). The view
  `oracle_sql` in one DB is broken: catch `sqlite3.OperationalError` on `PRAGMA table_info` and skip it.
  Total: 439 tables and views.
- Dev/test split (needed only for anything tuned): within each DB, sort questions by `sha1(instance_id)`;
  positions 1, 5, 9, … go to dev (37 dev, 98 test). Report on test.

## 4. Repo layout

```
schema-graph-study/
  README.md
  requirements.txt            # networkx, numpy, requests, gdown, pytest, matplotlib, (tokenizers)
  scripts/
    download_data.sh
    e1_edges.py               # RQ1a
    e2_coverage.py            # RQ1b
    e3_expansion.py           # RQ1c
    e4_pipeline.py            # RQ2 (needs embeddings)
    e5_llm.py                 # RQ3 (needs an LLM key)
    make_report.py            # tables + figures -> results/
  sgraph/
    data.py                   # questions, gold tables, split, schema loading
    schema.py                 # Table/Column/FK/Schema dataclasses, SQLite reader
    construct.py              # graph construction variants  <- the contribution
    connect.py                # Steiner connection, k-hop expansion
    embed.py                  # table/question embeddings + cache
    metrics.py                # recall, precision, coverage, path stats
    render.py                 # schema -> prompt text, token count
    sql_eval.py               # RQ3 only: execute + compare to gold CSVs
  tests/
  results/                    # CSV + PNG outputs (committed)
  data/                       # gitignored
```

Rules: every experiment script is deterministic, writes `results/<exp>.csv` (one row per question × variant)
plus a small summary CSV, and prints a markdown table. Cache embeddings in `data/cache/`. E1–E3 make no network calls.

## 5. Schema loading (`schema.py`, `data.py`)

- `Column(name, type)`, `Table(name, columns, primary_keys)`,
  `ForeignKey(src_table, src_col, dst_table, dst_col, source)` where `source` is `"declared" | "name" | "value"`.
- `load_sqlite_schema(path, db_id)`: `sqlite_master` with `type IN ('table','view')`, `PRAGMA table_info`
  (PK order from column 5), `PRAGMA foreign_key_list` (resolve the target table case-insensitively; an empty
  target column means "same name").
- `load_questions()` → objects with `id, db_id, question, external_knowledge, gold_tables (matched to schema
  names), split`. Log any gold table that does not match the schema (there should be none or nearly none).

## 6. Graph construction (`construct.py`): the contribution

One function: `build_graph(schema, edges={"declared","name","value"}, weights=...) -> nx.Graph`.
Nodes are tables. Edges are undirected; each edge stores its join conditions (`a.x = b.y`) and its sources.

**Edge sources:**
1. **declared**: `PRAGMA foreign_key_list`.
2. **name** (heuristic inference). A table's key columns: its single-column PK if it has one; otherwise those of
   `id`, `<table>_id`, `<singular>_id`, `<table>id`, `<singular>id` that exist. Singularise with
   `ies→y`, `ses/xes→drop "es"`, `s→drop` (except `ss`). For column `A.c` and table `B ≠ A`:
   - `c` is a key of B, not a key of A, and `c != "id"`  →  `A.c = B.c`
   - `c` is `<b>_id`/`<b-singular>_id`/`<b>id`/`<b-singular>id` and B has key `id`  →  `A.c = B.id`
   - neither table has keys, `c` ends in `_id`, and B has a column `c` (emit once per pair)  →  `A.c = B.c`
   Skip pairs that already have a declared edge.
3. **value** (new; checks the data). For each name-inferred edge `A.x = B.y`, compute
   `containment = |distinct(A.x) ∩ distinct(B.y)| / |distinct(A.x)|` on up to 10k non-null values per column.
   Keep the edge if containment ≥ τ (start with τ = 0.8; report sensitivity at 0.5/0.8/0.95). Variant
   `value_discover`: also propose edges between same-type columns with high containment where one side is unique,
   capped per table, to find FKs that names miss.

**Construction variants to compare everywhere:**
`declared` · `name` · `declared+name` · `declared+value` (name edges filtered by value) · `declared+name+value_discover`.
Weights for path finding: declared 1, value-checked 1.5, name-only 2.

## 7. Connection and expansion (`connect.py`)

- `steiner_connect(g, seeds, weight="w")`: for each connected component containing 2+ seeds, run
  `networkx.algorithms.approximation.steiner_tree` and return the non-seed nodes (connectors). Seeds in separate
  components stay as they are; the method never removes seeds.
- `khop(g, seeds, k)`: all nodes within k hops.
- `ranked_khop(g, seeds, k, score)`: k-hop neighbours ordered by a score (e.g. embedding similarity), for
  size-matched comparisons.

## 8. Experiments

### E1: Edge quality (RQ1a). No retrieval, no LLM.
- Ground truth: declared FKs in the 10 DBs that have them, as undirected table pairs (and at column level).
- Run `name` and `value`-filtered inference on those DBs **with declared FKs hidden**.
- Report per DB and overall: precision, recall, F1 at table-pair level and column level; edges per table;
  share of each DB's tables left isolated.
- For the 20 DBs without declared FKs, report descriptive stats only: edge count, components, isolated tables, degree
  distribution, and over-connection (e.g. a `date`/`id`-like column linking everything).
- Weak extra ground truth for all 30 DBs: **co-used pairs**, i.e. pairs of gold tables that appear together in a
  question. Report the share of co-used pairs that are adjacent or within 2 hops. This is an approximation:
  co-use does not prove a direct join.

### E2: Coverage of gold tables (RQ1b). No retrieval, no LLM.
For each multi-table question (99) and each construction variant:
- `connected`: all gold tables in one component (bool).
- `n_components` among the gold tables.
- `steiner_extra`: connectors needed to join all gold tables (0 = they are already directly joined).
- mean pairwise shortest-path length among the gold tables.
Report: % connected and median `steiner_extra` per variant, split by number of gold tables (2, 3, 4+) and by
DB type (declared FKs vs not). This is the main table of the study.

### E3: Expansion from oracle seeds (RQ1c). No LLM.
Seed = one gold table (do every gold table as the seed in turn and average, or use the largest-degree one;
fix the choice and state it). Expansions:
- graph: 1-hop, 2-hop, and `ranked_khop` truncated to N tables
- baseline with no graph: the N tables most similar to the seed table (embedding cosine between table texts), or N random tables from the same DB
Report recall of the remaining gold tables vs number of added tables (N = 1, 2, 3, 5, 8). The graph method wins
if it recovers more gold tables per added table than the baseline. Also a variant with **two** gold seeds:
does `steiner_connect` recover the gold tables between them?

### E4: Retrieval and what the graph adds (RQ2). Needs embeddings.
- Embed each table as text (`table: name; columns: a, b, c`) and each question (+ external knowledge). Use
  `qwen3-embedding-8b` via OpenRouter with the instruction prefix
  `"Instruct: Given a question, retrieve database tables that answer it\nQuery: "` for the question side, or any
  local embedder. Cache vectors.
- **Seeds**: adaptive threshold, keep tables with `score ≥ top − δ` (min 1, max 20). Pick δ once on dev
  (F2 of gold-table recall; it was 0.19 for qwen3-embedding-8b in the old repo) and freeze it. Fixed top-k
  (k = 5) is an acceptable simpler alternative; either way, no sweeps.
- Methods: `rag` (seeds) and `rag+graph` (seeds + `steiner_connect`), for each construction variant.
- Report: recall, % questions with all gold tables, tables, tokens; `graph_added` and `graph_added_gold`
  (precision of what the graph adds); and for each gold table rag missed: **was it reachable** (FK-adjacent
  to a seed or on a path between seeds)? That share is the most the graph can recover.
- Search space: the question's own database only (pooling is out of scope for now, see §13).

### E5: LLM accuracy and token usage (RQ3).
- One model (e.g. `qwen/qwen3-32b` on OpenRouter, reasoning off, temperature 0, max output 2048), each question's own database,
  test split (98 questions).
- Contexts: `full` (all tables), `rag`, `rag+graph` (best construction), `oracle` (gold tables only).
- Prompt: schema as `CREATE TABLE` statements + join hints (`-- a.x = b.y`) + external knowledge + question,
  asking for one SQLite query in a ```sql block.
- Scoring follows Spider 2.0: execute, compare to any acceptable gold CSV; with `condition_cols`, only those
  columns must match (as column vectors, order ignored when `ignore_order`), numbers compared with tolerance 1e-2.
- Report per context: accuracy, prompt tokens (mean, median), tables in context, SQL error rate; and accuracy
  split by whether all gold tables were in the context.
- Expect low accuracy (old runs: 13–35%), and with 98 questions the 95% CI is about ±9 points. Interpret with
  RQ1/RQ2: the `oracle` vs `full` gap shows how much finding tables can matter on this dataset at all; questions
  that fail even with `oracle` are SQL-ability failures; and the token gap between `full` and `rag+graph` is the
  saving the method gives whenever the LLM can use the context.
- Future work (not built): compare tokens against an agent method such as Spider-Agent, which explores the schema
  over many calls.

## 9. Outputs for the report

- Table 1 (E1): edge precision/recall/F1 per construction, declared-FK DBs.
- Table 2 (E2): % gold-connected and median connectors per construction × gold-table count.
- Figure 1 (E3): gold recall vs tables added, graph expansion vs similarity baseline.
- Table 3 (E4): rag vs rag+graph: recall, all-gold %, tokens, graph_added(_gold), reachable-miss share.
- Table 4 (E5): accuracy and prompt tokens for full / rag / rag+graph / oracle.
- A short failure-analysis section: 5–10 questions where the graph helped or hurt, with the edges involved.

## 10. Tests (pytest, tiny in-memory SQLite fixtures)

- Schema reader: views included, broken view skipped, declared FKs resolved case-insensitively.
- Name inference: `orders.customer_id → customers.customer_id`, `orders.product_id → products.id`, no self-edges,
  no edge on bare `id`, keyless tables linked via a shared `*_id`.
- Value filter drops an edge whose values don't overlap; keeps one that does.
- `steiner_connect` adds `orders` between `customers` and `products`, adds nothing for disconnected seeds,
  never removes seeds.
- Split: 37 dev / 98 test, stable across runs.
- Metrics on hand-made examples (recall, connected, steiner_extra).

## 11. Milestones

1. Data download + loaders + tests (gold tables match the schemas).
2. Construction variants + E1.
3. E2 (the main result) + E3.
4. Embeddings + E4.
5. E5 (~$1 of API calls) + report tables/figures.

## 12. Reference: old repo (`CS621-GraphRAG-Test`)

Working code to copy from or compare against:
- `scripts/download_spider2.sh`: data download.
- `schemagraph/schema.py`: SQLite reader (views, broken-view skip) and `infer_foreign_keys` (name heuristic, §6.2).
- `schemagraph/datasets.py`: questions, gold-table loading, dev/test split.
- `schemagraph/graph.py`: `build_graph`.
- `schemagraph/methods/graph_retrieval.py`: Steiner connection (`graphrag_tables`), weighted graph.
- `schemagraph/methods/embedding.py`: embedding prefixes, `rank_tables`, `threshold_tables`.
- `schemagraph/corpus.py`: pooled schema naming, distractor generation (only if §13 comes back).
- `schemagraph/evaluate.py`, `schemagraph/execution.py`: Spider 2.0 result comparison (for E5).
- `scripts/tune_threshold.py`: δ selection on dev by F2.
- `results/mid1.jsonl`: earlier LLM results (fixed-k methods, Qwen3-Coder-Next and DeepSeek V4 Pro).

## 13. Out of scope for now: pooling and distractors

Not part of this study. Notes from the old repo in case they are added later:
- `pool`: all 30 DBs as one schema of 439 tables, named `<db>__<table>`, with edges only within each DB.
  SQLite reserves names starting with `sqlite_`, so `sqlite-sakila` becomes `sakila`; replace `-` with `_`.
  This tests whether retrieval can find the right database at all; in the old repo RAG recall fell from 0.93 to 0.84.
- `pool_distract`: `pool` plus one distractor per real table: an empty copy named with a suffix from
  `_archive/_old/_staging/_backup/_v2`, ~30% of non-key columns dropped, one column renamed with a suffix from
  `_raw/_usd/_text/_code/_alt`, PKs kept, edges re-inferred, seeded by `sha1` of the table name. Name inference links
  distractors to real tables; the value-overlap check would remove those edges, since distractors are empty.
- Prompts for the full pooled schema are ~48k tokens (pool) and ~110k (pool_distract), which most hosted models
  cannot take or rate-limit heavily.

## 14. Related work (for the final report)

The course does not require novelty: the project is judged on a clear question, a sound evaluation and
well-supported conclusions. So present the graph construction as a known design (a foreign-key schema graph with
Steiner join tables, as in the papers below) and the contribution as a careful evaluation of it on
Spider 2.0-lite. The notes below come from a quick search (Dec 2026). Check each paper's details before citing it.

**Graph-based schema linking (closest to our method)**
- **SchemaGraphSQL** (Safdarian et al., EACL 2026 Findings; [arXiv 2505.18363](https://arxiv.org/abs/2505.18363),
  [ACL Anthology](https://aclanthology.org/2026.findings-eacl.134)): tables as nodes, foreign keys as edges; an LLM
  picks source and target tables and shortest paths choose the joins. When keys are missing, an LLM proposes
  joinable columns first. Mainly evaluated on BIRD.
- **SteinerSQL** ([arXiv 2509.19623](https://arxiv.org/html/2509.19623)): a Steiner tree over a table graph
  (declared keys plus similarity links) gives a connected set of tables and guides SQL generation. Closest to our
  graph step.
- **GRAST-SQL**, "Scaling Text2SQL via LLM-efficient Schema Filtering with Functional Dependency Graph Rerankers"
  ([arXiv 2512.16083](https://arxiv.org/pdf/2512.16083)): infers keys from naming conventions and reused
  identifiers, and uses a Steiner step to put join keys back after column pruning. Runs on Spider 2.0-lite.
- **Graph-Link** ([listing](https://lacuna.tiptreesystems.com/work/graph-link-bridging-the-semantic-structural-gap-in-text-to-sql-via-constrained/wrk_49c0c3caeaead39253cb13bda6737fbe)):
  schema linking as constrained subgraph induction with a node-weighted Steiner tree, then an LLM prunes columns.

**Inferred foreign keys on Spider 2.0 (closest to RQ1)**
- **Calibrated Bayesian Selection of Schema Subgraphs for Database Question Answering**
  ([arXiv 2609.20294](https://arxiv.org/pdf/2609.20294)): reports that its 28 Spider 2.0 databases declare no
  foreign keys; learns an edge model from keys in other databases; thresholded inferred edges recover about 0.59 of
  the gain of a declared graph. Read this first and position RQ1 against it. Our difference: we check inferred
  edges directly against the declared keys of the 10 local databases that have them.

**Retrieval-based schema linking on Spider 2.0 (context for RQ2)**
- **LinkAlign** (EMNLP 2025; [paper](https://aclanthology.org/2025.emnlp-main.51.pdf),
  [arXiv 2503.18596](https://arxiv.org/pdf/2503.18596)): scalable schema linking for large databases with vector
  retrieval; reports 33.09 on Spider 2.0-lite with open-source LLMs.

**Earlier graph and schema-encoding work (background)**
- **RAT-SQL** ([arXiv 1911.04942](https://arxiv.org/pdf/1911.04942)): relation-aware encoding of the schema graph
  (including foreign keys) and question in one model.
- **ValueNet** ([arXiv 2006.00888](https://arxiv.org/pdf/2006.00888)): notes that shortest paths handle joins between
  two tables and a Steiner tree approximation generalises to more.

**Benchmark and agent baseline**
- **Spider 2.0** (Lei et al., ICLR 2025; [repo](https://github.com/xlang-ai/Spider2)): the benchmark, the
  gold-tables list, and Spider-Agent, the agent method for the token-usage argument (future work here).

**How our study differs (for the report's related-work paragraph):** the papers above propose systems and report
end-to-end accuracy. We evaluate the graph itself on Spider 2.0-lite's local databases: edge accuracy against
declared keys (RQ1a), whether the graph connects each question's gold tables (RQ1b), recovery from a correct
seed (RQ1c), what the graph adds to RAG and whether missed tables were reachable (RQ2), and how those results
explain LLM accuracy and token usage (RQ3).
