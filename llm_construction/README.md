# LLM construction

Foreign keys for all 30 local Spider 2.0-lite databases, written by Claude from each schema (tables, columns,
types, primary keys, row counts, sample values, view definitions) and checked by hand. The declared FKs were
not shown to it. E1 uses it as the reference for the name rules.

- `annotations/<db>.json`: the foreign keys, one entry per column pair, with `kind` (`fk` or `shared_key`),
  `group` (composite keys), `confidence` and a short `reason`.
- `graphs/<db>.json`: the same as a table graph. `nodes` are all tables and views (with `kind`, `columns`,
  `primary_key`). `edges` are undirected table pairs with their join conditions (`on`), `kinds` and `confidence`.
  Self-references are listed in `self_references`, not as edges.
- `INSTRUCTIONS.md`: the prompt given with each batch of schemas.

Load a graph as networkx (same edge attributes as `sgraph.construct.build_graph`):

```python
from sgraph.annotations import load_llm_graph
g = load_llm_graph("chinook")
g.edges["albums", "artists"]["on"]   # ['albums.ArtistId = artists.ArtistId']
```

Totals: 439 nodes, 464 edges, 552 foreign-key column pairs.
