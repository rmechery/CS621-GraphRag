# Graph viewer

A static site (Astro + Cytoscape.js) showing each database's old graph (declared FKs + name rules) next to the
LLM construction, with the same layout, synced pan/zoom, and edges coloured by which construction has them.

```bash
cd viewer
npm install
npm run dev        # live preview at http://localhost:4321/CS621-GraphRag/
npm run build      # static site in viewer/dist/
```

**Data:** `src/data/graphs.json`, made by `scripts/export_viewer_data.py` (needs `data/`). Rerun it after changing
a construction, then rebuild.

**GitHub Pages:** pages are served under `/CS621-GraphRag/` (set in `astro.config.mjs`). If the repo has a
different name, build with `BASE_PATH=/<repo-name> npm run build`; for a user site or a custom domain use
`BASE_PATH=/`. Then upload the contents of `dist/`: either push them to a `gh-pages` branch and pick that branch
in Settings → Pages, or use the "GitHub Actions" source with an upload step.
