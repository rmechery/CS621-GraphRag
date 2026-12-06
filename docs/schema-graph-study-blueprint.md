# Blueprint: Graph-based schema context for Text-to-SQL

A from-scratch build plan for a new repo. It is self-contained. The old repo (`CS621-GraphRAG-Test`) is
reference only; the "Reference" section at the end says which of its files hold working versions of each piece.

## 1. Main question and goal

**Main research question:** Does an LLM-inferred join graph identify the tables a Text-to-SQL question needs,
and does it help an LLM write correct SQL, both as one-shot context and as a tool the LLM can query?

We propose an **LLM-inferred join graph**: tables are nodes, and edges are the joins between them (foreign keys
and shared keys), inferred by an LLM from each schema and sample rows (`llm_construction/`). Each edge carries its
join conditions (`a.x = b.y`). Hand-written name rules and the foreign keys a database declares are the
comparisons. The study is on Spider 2.0-lite's 135 local SQLite questions.

We answer the main question in three steps, each building on the last:
1. **Does the construction work?** Check the graph on its own, with no retrieval and no LLM writing SQL.
2. **Does it improve one-shot retrieval?** Add the graph to embedding retrieval and compare with simply
   retrieving more tables for the same context size.
3. **Does it help an LLM write SQL?** Accuracy and token usage with one-shot contexts built from the graph, and
   with an LLM agent that can query the graph as a tool. The findings from steps 1 and 2 explain the result.

**Goal of the paper:** show that the join graph is sound, then find out where it pays off. Results so far (E1–E4):
the graph is accurate and connects the tables questions need (RQ1), but put into every prompt up front it is only
slightly better than retrieving more tables for the same tokens, because these schemas are small (RQ2). The tables
retrieval misses are usually one step away in the graph, so RQ3 also tests the graph as a tool an agent queries
only when it needs to. Spider 2.0 is hard enough that today's LLMs fail on many questions even with the right
tables, so accuracy gains may be small; efficiency (tool calls and tokens to reach an answer) is reported
alongside accuracy.

## 2. Research questions

- **RQ1. Does the graph construction work?** (E1–E3, no LLM writing SQL)
  - *RQ1a, edges:* how accurately can a schema's join graph be inferred? We compare the LLM-inferred construction
    and name-based rules against the declared foreign keys.
  - *RQ1b, coverage:* for questions that use 2+ tables, how often does the graph connect all gold tables, and how
    many extra tables does connecting them take?
  - *RQ1c, expansion:* starting from one gold table, how well does following the graph recover the others,
    compared with declared foreign keys and random tables?
- **RQ2. Does the graph improve one-shot retrieval?** (E4) Given embedding retrieval of the top-k tables, how many
  missed gold tables does the graph step recover, and is that better than retrieving more tables for the same
  context size? Each question searches only its own database.
- **RQ3. Does the graph help an LLM write correct SQL?** (E5) RQ1 and RQ2 explain the outcome.
  - *RQ3a, one-shot:* how do accuracy and prompt tokens compare across contexts built from the full schema, RAG,
    RAG + graph, and the gold tables only (the ceiling)? And do the graph's join conditions help when the tables
    are held fixed?
  - *RQ3b, agent:* when an LLM agent explores the schema with tools, does adding graph tools (neighbours and join
    paths, with join conditions) improve accuracy, or reach the same accuracy with fewer tool calls and tokens?
    This is an ablation of one agent with and without the graph tools, an extra data point next to RQ3a, not a
    new system.

The hypothesis for RQ3b is neutral: on small schemas an agent without graph tools can read the whole schema
cheaply, so "no accuracy gain, fewer calls" and "no difference" are both valid outcomes.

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
  positions 1, 5, 9, … go to dev (37 dev, 98 test). Report on test. The experiments avoid tuning instead (E4
  sweeps k; the graph step's one setting is fixed in advance), so they use all 135 questions. Use dev only for
  prompt development in E5, and say so.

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
    e4_retrieval.py           # RQ2 (cached embeddings)
    e5_oneshot.py             # RQ3a (needs an LLM key)
    e5_agent.py               # RQ3b (needs an LLM key)
  sgraph/
    data.py                   # questions, gold tables, split, schema loading
    schema.py                 # Table/Column/FK/Schema dataclasses, SQLite reader
    construct.py              # rule-based constructions (E1 comparison) + load_variant ("llm" = ours)
    annotations.py            # load the LLM-inferred join graph
    connect.py                # Steiner connection, k-hop expansion
    embed.py                  # retrieval over cached qwen3-embedding-8b vectors
    metrics.py                # recall, precision, coverage, path stats
    render.py                 # schema -> prompt text, token count
    sql_eval.py               # RQ3: execute + compare to gold CSVs
    agent.py                  # RQ3b: tool definitions and the agent loop
  llm_construction/           # the LLM-inferred join graph (annotations + graphs, committed)
  notebooks/                  # one per experiment, figures read from results/
  tests/
  results/                    # CSV outputs (committed)
  data/                       # gitignored (DBs, embedding cache, tokenizer)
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

## 6. Graph construction

**The method: the LLM-inferred join graph** (`llm_construction/`, loaded with
`construct.load_variant(schema, "llm")`). Claude wrote the joins of each of the 30 databases from the schema
(tables, columns, types, keys, row counts, sample values, view definitions), without seeing the declared keys;
the result was checked by hand. Each entry has `kind` (`fk` or `shared_key`), `confidence` and a reason; the graph
files hold the undirected table pairs with their join conditions. Totals: 439 nodes, 464 edges, 552 column pairs.
In write-ups call it the **LLM-inferred join graph (ours)**. All edges have weight 1.

**The comparisons**, built by `build_graph` below: `declared` (the free graph a database comes with) everywhere,
and the rule-based variants in E1 only (they were dropped from later experiments as not accurate enough).

`build_graph(schema, edges={"declared","name","value"}, weights=...) -> nx.Graph`.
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

**Rule-based variants (E1):**
`declared` · `name` · `declared+name` · `declared+value` (name edges filtered by value). `value_discover` was not
built. Weights for path finding: declared 1, value-checked 1.5, name-only 2.

## 7. Connection and expansion (`connect.py`)

- `steiner_connect(g, seeds, weight="w")`: for each connected component containing 2+ seeds, run
  `networkx.algorithms.approximation.steiner_tree` and return the non-seed nodes (connectors). Seeds in separate
  components stay as they are; the method never removes seeds.
- `khop(g, seeds, k)`: all nodes within k hops.
- `ranked_khop(g, seeds, k, score)`: k-hop neighbours ordered by a score (e.g. embedding similarity), for
  size-matched comparisons.

## 8. Experiments

E1–E4 are built (`scripts/e1`–`e4`, `notebooks/e1`–`e4`); each section below says what was run and the main
result. Comparisons from E2 on: the LLM-inferred join graph (ours) vs declared FKs vs random.

### E1: Edge quality (RQ1a). Done.
- Name rules (with and without the value check) scored against the declared FKs of the 10 DBs that have them
  (declared FKs hidden from the rules), and against the LLM-inferred graph on all 30 DBs; the LLM-inferred graph
  is also scored against the declared FKs.
- Report: precision, recall, F1 at table-pair and column level; edges per table; isolated tables; error causes
  for the name rules.
- Result: the name rules reach table-level F1 0.54 against the LLM-inferred graph (precision 0.44, recall 0.70);
  their typical wrong edge joins two tables that both reference a third, and the value check cannot catch it when
  the values match. The LLM-inferred graph recovers 99% of the declared FKs and adds joins they leave out.
- Caveat: outside the 10 declared-FK DBs, the LLM-inferred graph's accuracy rests on the hand check, not on
  independent ground truth.

### E2: Coverage of gold tables (RQ1b). Done.
For each multi-table question (99), in each graph: `connected`, `n_components`, `steiner_extra` (blank if not
connected), mean pairwise path length; split by gold-table count (2, 3, 4+) and DB type.
- Result: the LLM-inferred graph connects the gold tables of 98% of the questions (declared FKs: 28%). 87 of 99
  need no connector table: the tables a question needs are usually joined directly. Report the mean or the
  distribution of connectors, since the median is 0 everywhere.

### E3: Expansion from one gold table (RQ1c). Done.
Every gold table takes a turn as the seed; average over seeds, then questions. Plain breadth-first search (all
1-hop neighbours, then 2-hop, random order within a hop, exact expected values), up to N = 1..8 tables (x-axis:
tables allowed). Baselines: the same search over declared FKs, and random tables. Also two gold seeds (farthest
apart) with `steiner_connect`.
- Result: the LLM-inferred graph finds 29% of the other gold tables with 1 added table, 49% with 2 and 83% with up
  to 8 (random: 9%, 18%, 66%). Where DBs declare FKs, declared FKs do as well (79% each); where they do not
  (66 questions), declared FKs find 0% and our graph 85%. With two seeds, Steiner connectors cover 58% of the
  remaining gold tables (declared FKs: 21%).
- Ordering neighbours by name similarity within a hop changed nothing (±1 point), so it was dropped.

### E4: One-shot retrieval and what the graph adds (RQ2). Done.
- Embeddings: `qwen3-embedding-8b`, cached from the old repo (tables as `Table <name> with columns: ...`,
  questions without external knowledge, with the instruction prefix). No API calls.
- RAG = top-k tables by cosine similarity, swept over k = 1..10 (no tuning, all 135 questions). Graph step on the
  same top-k: Steiner connectors + the best-scoring 1-hop neighbour (N = 1, fixed in advance; N = 0 and 2 as a
  robustness check). Baselines: the same step over declared FKs; the same number of random tables; full schema.
- Report: share of questions with all gold tables, recall, tables, tokens (same rendering for every method,
  Qwen3 tokenizer); what the graph adds and how much of it is gold; where the tables RAG misses sit in the graph.
- Result: at the same k the graph step helps a lot (k = 5: 60% → 77% of questions with every gold table, +140
  tokens; it recovers 57 of the 114 gold tables RAG misses, 87 of which are one hop away). **At equal tokens it is
  only slightly better than retrieving more** (+2 to +4 points from k = 3), about as good as declared FKs, and
  better than random (−2 to −8). The schemas are small (17 tables, about 1,300 tokens on average), so a few more
  retrieved tables catch most of what the graph adds.
- An earlier version tuned an adaptive threshold on dev; it made RAG a weaker baseline and overstated the gap.

### E5: Does the graph help an LLM write SQL? (RQ3)
Shared setup: two models on OpenRouter, `deepseek/deepseek-v4-pro` (main) and `qwen/qwen3-coder-next` (light;
old runs 34% and 19% on the full schema), reasoning off, temperature 0, max output 2048; each question's own database, all 135 questions (dev only for prompt development). Prompt
text: schema as `CREATE TABLE` statements + the join conditions among the chosen tables from our graph
(`-- a.x = b.y`, the E4 rendering, the same for every context) + external
knowledge + question, asking for one SQLite query in a ```sql block. Scoring follows Spider 2.0: execute, compare
to any acceptable gold CSV; with `condition_cols`, only those columns must match (as column vectors, order ignored
when `ignore_order`), numbers compared with tolerance 1e-2. Build `sql_eval.py` first (port the old repo's
`evaluate.py` and `execution.py`), and check it against the gold SQL of the 24 questions that have it. Done:
16 of 24 match; the other 8 differ from their gold CSVs in the data itself (ties broken differently, or a
different metric or column set).

**E5a, one-shot (RQ3a).** One call per question and context:
- `full` (all tables), `rag` (top-k), `rag+graph` (top-k + graph step), `oracle` (gold tables only), with k = 5
  (the blueprint's fixed top-k; E4 shows the graph step gives the largest gain there).
- Report per context: accuracy, prompt tokens (mean, median), tables, SQL error rate; accuracy split by whether
  all gold tables were in the context; paired McNemar tests between contexts.
- Run this first. The `oracle` vs `full` gap shows how much finding tables can matter on this dataset at all, and
  decides how to read E5b: if it is small, the agent's likely benefit is efficiency, not accuracy.

**E5b, agent with graph tools (RQ3b).** One agent loop (same model and prompt, at most 15 tool calls), two arms
that differ only in the tools:

| tool | baseline | + graph tools |
|---|:---:|:---:|
| `search_tables(query)`: embedding retrieval (top-k with scores) | ✓ | ✓ |
| `describe_table(name)`: columns, types, keys | ✓ | ✓ |
| `run_sql(query)`: execute (read-only, row cap, timeout), see results or the error | ✓ | ✓ |
| `neighbours(table)`: tables joined to it in our graph, with join conditions | | ✓ |
| `join_path(tables)`: the Steiner connection between tables, with join conditions | | ✓ |

The baseline can still read declared FKs through `run_sql` (`PRAGMA foreign_key_list`), so the graph tools add
only what the inferred graph contributes. The agent ends with one final SQL query, scored as above.
- Report: accuracy (paired McNemar between arms), tool calls and total tokens per question (input + output, all
  turns), how often the graph tools are used, and whether the final SQL uses tables the first `search_tables`
  call missed (direct evidence of recovery).
- Cost: roughly 5–15 calls per question, each re-sending the conversation; two arms × 135 questions is about
  10–30× the cost of E5a. Log every turn to `results/e5_agent_traces.jsonl` so runs can be re-scored without new
  calls.

Expect low accuracy (old runs: 13–35%); with 135 questions the 95% CI is about ±8 points, so paired comparisons
and efficiency numbers carry more weight than raw accuracy gaps. Questions that fail even with `oracle` are
SQL-ability failures.

## 9. Outputs for the report

- Table 1 (E1): edge precision/recall/F1 of the name rules and the LLM-inferred graph.
- Table 2 (E2): % gold-connected and connectors, LLM-inferred graph vs declared FKs, by gold-table count and DB type.
- Figure 1 (E3): other gold tables found vs tables allowed, LLM-inferred graph vs declared FKs vs random; split by
  DB type (the "why it is necessary" figure).
- Figure 2 (E4): questions with all gold tables vs context tokens, RAG top-k vs RAG + graph vs declared FKs vs
  random, plus the missed-table breakdown at k = 5.
- Table 3 (E5a): accuracy and prompt tokens for full / rag / rag+graph / oracle, per model.
- Table 4 (E5b): agent with vs without graph tools: accuracy, tool calls, tokens, graph-tool use.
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

1. Data download + loaders + tests (gold tables match the schemas). Done.
2. Construction variants + E1. Done.
3. E2 + E3. Done.
4. Embeddings + E4. Done.
5. `sql_eval.py`, then E5a (about $1 of API calls).
6. E5b agent (decide after E5a, from the `oracle` vs `full` gap) + report tables/figures.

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
  gold-tables list, and Spider-Agent, an agent that explores the schema over many calls; the closest reference
  for E5b's agent design.

**How our study differs (for the report's related-work paragraph):** the papers above propose systems and report
end-to-end accuracy. We evaluate the graph itself on Spider 2.0-lite's local databases: how accurately its edges
can be inferred (RQ1a), whether it connects each question's gold tables (RQ1b), recovery from a correct seed
(RQ1c), whether it beats retrieving more tables in one-shot retrieval (RQ2), and whether it helps an LLM write
SQL, as one-shot context and as an agent tool (RQ3).
