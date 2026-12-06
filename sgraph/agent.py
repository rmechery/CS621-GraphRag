"""E5b / RQ3b: a tool-using SQL agent, with and without graph tools (blueprint E5b).

The agent starts from the question (and its external knowledge) only: no schema. It explores with tools and ends
by calling submit_sql. Both arms share the model, the system prompt, the limit and the baseline tools; the graph
arm also has `neighbours` and `join_path` over our LLM-inferred join graph. Nothing else differs.

  search_tables(query)       embedding retrieval over the DB's tables (top 5 by default, with scores)
  describe_table(table)      CREATE TABLE: columns, types, primary key
  run_sql(query)             execute read-only (10 s timeout), see the first 20 rows or the error
  neighbours(table)          graph arm: tables joined to it in our graph, with the join conditions
  join_path(tables)          graph arm: the Steiner connection between tables, with the join conditions
  submit_sql(query)          the final answer; ends the run

At most MAX_CALLS tool calls (submit_sql not counted). When they are used up, the next turn is forced to
submit_sql. The baseline can still read declared FKs with run_sql (PRAGMA foreign_key_list), so the graph tools
add only what the inferred graph contributes.
"""
import json
import re
from dataclasses import dataclass, field

import networkx as nx

from . import llm
from .connect import steiner_connect
from .data import read_document
from .embed import search_tables
from .render import render_table
from .schema import Schema
from .sql_eval import run_question_sql

MAX_CALLS = 15
MAX_RESULT_CHARS = 4000
SHOW_ROWS = 20
ARMS = ["base", "graph"]

SYSTEM = """You are an expert SQLite developer answering a question about the SQLite database "{db}".
You cannot see the schema. Use the tools to find the tables you need, inspect their columns and values, and test
your query. When you are confident, call submit_sql with one SQLite query that answers the question.
You have at most {max_calls} tool calls before you must submit."""


def _fn(name: str, description: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": props, "required": required}}}


TOOLS = {
    "search_tables": _fn(
        "search_tables", "Find the tables most relevant to a description, by embedding similarity. Returns table "
        "names with similarity scores.",
        {"query": {"type": "string", "description": "what you are looking for, in words"},
         "k": {"type": "integer", "description": "how many tables to return (default 5, at most 10)"}}, ["query"]),
    "describe_table": _fn(
        "describe_table", "Show a table's columns, their types and its primary key, as CREATE TABLE.",
        {"table": {"type": "string"}}, ["table"]),
    "run_sql": _fn(
        "run_sql", f"Run a read-only SQLite query and see the first {SHOW_ROWS} rows (or the error).",
        {"query": {"type": "string"}}, ["query"]),
    "neighbours": _fn(
        "neighbours", "List the tables that join directly to a table, with the join conditions.",
        {"table": {"type": "string"}}, ["table"]),
    "join_path": _fn(
        "join_path", "Given tables you want to combine, return the tables needed to connect them and every join "
        "condition along the way.",
        {"tables": {"type": "array", "items": {"type": "string"}}}, ["tables"]),
    "submit_sql": _fn(
        "submit_sql", "Submit your final SQLite query. This ends the task.",
        {"query": {"type": "string"}}, ["query"]),
}
ARM_TOOLS = {"base": ["search_tables", "describe_table", "run_sql", "submit_sql"],
             "graph": ["search_tables", "describe_table", "run_sql", "neighbours", "join_path", "submit_sql"]}


# ---- tools ---------------------------------------------------------------------------------------
class Tools:
    def __init__(self, db_id: str, schema: Schema, g: nx.Graph, embed_fn=None):
        self.db_id, self.schema, self.g, self.embed_fn = db_id, schema, g, embed_fn
        self._lower = {n.lower(): n for n in schema.tables}

    def _table(self, name) -> str | None:
        return self._lower.get(str(name).strip().strip('"`[]').lower())

    def _unknown(self, name) -> str:
        return f"Error: no table named {name!r}. Use search_tables to find table names."

    def search_tables(self, query: str, k: int = 5) -> str:
        k = max(1, min(int(k or 5), 10))
        ranked = search_tables(self.db_id, str(query), self.embed_fn)[:k]
        return "\n".join(f"{t} ({s:.3f})" for t, s in ranked)

    def describe_table(self, table: str) -> str:
        t = self._table(table)
        return render_table(self.schema.tables[t]) if t else self._unknown(table)

    def run_sql(self, query: str) -> str:
        res = run_question_sql(self.db_id, str(query), timeout=10, max_rows=SHOW_ROWS + 1)
        if res.error:
            return f"Error: {res.error}"
        lines = ["\t".join(res.columns)]
        lines += ["\t".join(str(v)[:100] for v in row) for row in res.rows[:SHOW_ROWS]]
        more = len(res.rows) > SHOW_ROWS
        return "\n".join(lines) + (f"\n... (more than {SHOW_ROWS} rows)" if more else f"\n({len(res.rows)} rows)")

    def neighbours(self, table: str) -> str:
        t = self._table(table)
        if not t:
            return self._unknown(table)
        if t not in self.g or not self.g[t]:
            return f"{t} has no known joins."
        return "\n".join(f"{n}: " + "; ".join(self.g[t][n]["on"]) for n in sorted(self.g[t]))

    def join_path(self, tables: list) -> str:
        names = [self._table(x) for x in (tables if isinstance(tables, list) else [tables])]
        bad = [x for x, n in zip(tables, names) if n is None]
        if bad:
            return self._unknown(bad[0])
        connectors = steiner_connect(self.g, names)
        sub = self.g.subgraph(set(names) | set(connectors))
        joins = sorted({on for _, _, e in sub.edges(data=True) for on in e["on"]})
        parts = [f"connecting tables: {', '.join(connectors) if connectors else '(none needed)'}"]
        parts.append("join conditions:\n" + ("\n".join(joins) if joins else "(none)"))
        unreached = [c for c in nx.connected_components(sub) if len(c) < len(sub)] if len(sub) else []
        if len(unreached) > 1:
            parts.append("not connected to each other: " + " | ".join(", ".join(sorted(c)) for c in unreached))
        return "\n".join(parts)

    def call(self, name: str, args: dict) -> str:
        try:
            out = getattr(self, name)(**args)
        except TypeError as e:
            out = f"Error: bad arguments for {name}: {e}"
        return out if len(out) <= MAX_RESULT_CHARS else out[:MAX_RESULT_CHARS] + "\n... (truncated)"


# ---- loop ----------------------------------------------------------------------------------------
@dataclass
class AgentRun:
    sql: str = ""
    submitted: bool = False  # False: never called submit_sql (took the last ```sql block, if any)
    tool_calls: list[dict] = field(default_factory=list)  # {name, args}
    searches: list[list[str]] = field(default_factory=list)  # tables returned by each search_tables call
    turns: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0
    messages: list[dict] = field(default_factory=list)


def user_message(q) -> str:
    knowledge = read_document(q.external_knowledge) if q.external_knowledge else None
    k = f"\n\n### External knowledge\n{knowledge}" if knowledge else ""
    return f"### Question\n{q.question}{k}"


def run_agent(q, schema: Schema, g: nx.Graph, arm: str, model: str, chat=llm.chat, embed_fn=None,
              max_calls: int = MAX_CALLS, max_turns: int = 40) -> AgentRun:
    tools = Tools(q.db_id, schema, g, embed_fn)
    specs = [TOOLS[n] for n in ARM_TOOLS[arm]]
    msgs = [{"role": "system", "content": SYSTEM.format(db=q.db_id, max_calls=max_calls)},
            {"role": "user", "content": user_message(q)}]
    run = AgentRun(messages=msgs)
    nudged = False
    while run.turns < max_turns:
        used = sum(c["name"] != "submit_sql" for c in run.tool_calls)
        force = used >= max_calls
        turn = chat(msgs, model, tools=specs,
                    tool_choice={"type": "function", "function": {"name": "submit_sql"}} if force else None)
        run.turns += 1
        run.prompt_tokens += turn.prompt_tokens
        run.output_tokens += turn.output_tokens
        run.cost_usd += turn.cost_usd
        run.seconds += turn.seconds
        msg = turn.message
        msgs.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            m = re.findall(r"```(?:sql|sqlite)?\s*\n?(.*?)```", msg.get("content") or "", re.S | re.I)
            if m or nudged:  # an answer in text instead of submit_sql: take it
                run.sql = m[-1].strip().rstrip(";").strip() if m else ""
                return run
            nudged = True
            msgs.append({"role": "user", "content": "Call a tool, or call submit_sql with your final query."})
            continue
        for c in calls:
            name = c["function"]["name"]
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = None
            run.tool_calls.append({"name": name, "args": args})
            if name == "submit_sql" and isinstance(args, dict):
                run.sql, run.submitted = str(args.get("query", "")).strip().rstrip(";").strip(), True
                msgs.append({"role": "tool", "tool_call_id": c["id"], "content": "Submitted."})
                return run
            if args is None:
                out = "Error: arguments were not valid JSON."
            elif name not in ARM_TOOLS[arm] or force:
                out = f"Error: {name} is not available now."
            else:
                out = tools.call(name, args)
                if name == "search_tables" and not out.startswith("Error"):
                    run.searches.append([line.rsplit(" (", 1)[0] for line in out.splitlines()])
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": out})
    return run


# ---- analysis helpers ----------------------------------------------------------------------------
def tables_in_sql(sql: str, names) -> list[str]:
    """Schema tables named in the SQL (case-insensitive whole-word match, quoted or not)."""
    low = sql.lower()
    return [n for n in names if re.search(rf'(?<![\w$]){re.escape(n.lower())}(?![\w$])', low)]
