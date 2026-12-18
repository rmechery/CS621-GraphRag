# GraphRAG for Text-to-SQL

**Website: <https://rmechery.github.io/CS621-GraphRag>** shows the join graph of every database and
every answer from our SQL experiments (the SQL, its rows vs the reference result, and the agent's trace).

The main results are on the **[Results page](https://rmechery.github.io/CS621-GraphRag/results/)**. It shows
the accuracy of each method, and you can click any of the 135 questions to see each method's SQL and output.

![Results page of the website](docs/images/results-page.png)

## Setup

Needs Python 3.10+ (we used 3.13).

```bash
git clone https://github.com/rmechery/CS621-GraphRag.git && cd CS621-GraphRag
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt requests
scripts/download_data.sh    # downloads Spider 2.0-lite and its 30 SQLite databases (~450 MB) into data/spider2/
.venv/bin/pytest            # checks the setup
```

## Running

Each experiment is one script in `scripts/` (`e1_*.py` to `e5_*.py`). Each one writes its output to `results/`.

```bash
.venv/bin/python scripts/e1_edges.py
.venv/bin/python scripts/e2_coverage.py
.venv/bin/python scripts/e3_expansion.py
```

- `e4_retrieval.py` uses table and question embeddings from `qwen3-embedding-8b`, called through OpenRouter.
- `e5_oneshot.py` and `e5_agent.py` have `qwen3-coder-next` write the SQL, also through OpenRouter. All of its
  answers are saved in `results/`.
