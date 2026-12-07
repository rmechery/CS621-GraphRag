# Viewer site

A static site (Astro + Cytoscape.js):

- **Home** (`/`): what a schema join graph is, shown on one database's LLM graph; picking a question highlights
  the tables it needs and the tables the graph adds to connect them. Headline E5 accuracy.
- **Databases** (`/db/`, `/db/<id>/`): the LLM join graph of every database, with the same question highlighting.
  Click a table for its columns and joins, an edge for its join condition.
- **Results** (`/results/`): every answer from the last experiment (E5): per question, the gold result and, for
  each one-shot context and agent arm, the SQL, the rows it returned, the error, the full reply or the agent's
  trace. Filters for disagreements (agent vs agent + graph, RAG vs RAG + graph), unsolved questions and errors.
- **Compare** (`/db/<id>/compare/`): the old construction (declared FKs + name rules) next to the LLM one.

```bash
cd viewer
npm install
npm run dev        # live preview at http://localhost:4321/CS621-GraphRag/
npm run build      # static site in viewer/dist/
```

**Data:** made by `scripts/export_viewer_data.py` (needs `data/`): `src/data/graphs.json` (graphs and questions)
and `public/results/` (`index.json` + one file per question, loaded on demand). The results export reruns every
answer's SQL to show its first rows, so it takes a few minutes; `--graphs` skips it. Only models with a complete
E5 run are exported. Rerun after new results or a changed construction, then rebuild.

**GitHub Pages:** pages are served under `/CS621-GraphRag/` (set in `astro.config.mjs`). If the repo has a
different name, build with `BASE_PATH=/<repo-name> npm run build`; for a user site or a custom domain use
`BASE_PATH=/`. Then upload the contents of `dist/`: either push them to a `gh-pages` branch and pick that branch
in Settings → Pages, or use the "GitHub Actions" source with an upload step.
