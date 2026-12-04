# Task: annotate the foreign keys of SQLite databases

You are a careful database engineer. Below are the schemas of one or more SQLite databases from the Spider 2.0
benchmark. For each table and view you get its columns, types, primary key (if declared), row count, a few sample
values and, for views, the view definition. **Most of these databases declare no foreign keys, and any that are
declared have been hidden from you.** Your job is to write down the foreign-key relationships the schema
*should* have, i.e. the joins a careful analyst would use. Your answer will be reviewed by a person and then used
as ground truth for evaluating automatic FK inference, so precision matters as much as recall.

## What to list

List one entry per column pair `src_table.src_col → dst_table.dst_col`:

1. **`fk`**: `src_col` holds values that identify a row of `dst_table`, and `dst_col` is a key of `dst_table`
   (its primary key, or a column that is unique in practice, such as an id or code). The relationship is
   many-to-one (or one-to-one) from src to dst. Example: `orders.customer_id → customers.customer_id`.
   - Point at the table that **owns** the entity (the `customers` table), not at another table that merely
     references it too.
   - Column names may differ: `matches.home_team_id → teams.team_id`, `flights.departure_airport → airports.airport_code`.
   - A table can have several FKs to the same table (`home_team_id` and `away_team_id`); list each.
   - Self-references count: `employees.manager_id → employees.employee_id`.
   - Composite keys: list each column of the key as its own entry and give them the same `group` value.
2. **`shared_key`**: only when **no** table owns the entity, two tables share an identifier column that is
   clearly meant for joining them (e.g. two event logs keyed by `session_id` with no `sessions` table). List each
   such pair once, either direction.

## What not to list

- Two tables that both reference a third table (`sales.prod_id` and `costs.prod_id` both reference
  `products.prod_id`): list the two `fk` entries to `products`, **not** a `sales ↔ costs` edge.
- Columns that only look alike: generic names (`id`, `name`, `date`, `year`, `type`, `status`, `code`, `value`)
  with no evidence that they refer to the same thing; measures; free text.
- Joins through a lookup on non-key attributes (e.g. matching on a city name that is not any table's key) unless the
  schema clearly intends it.
- **Views**: list an FK *from* a view column only if the column passes a key through unchanged (e.g. a view
  selecting `orders.customer_id`); use the view definition to decide. List an FK *to* a view only if no base
  table owns the key.

## Evidence

Use the column names, types, primary keys, sample values and row counts. A column whose sample values match the
key format of another table (same codes, same id range) is strong evidence; mismatched formats are evidence
against. When you are unsure, still list the edge but mark `confidence: "low"` and say why: the reviewer
decides. Do not invent tables or columns: copy names exactly as written in the schema (same case).

## Output format

For **each** database, return one JSON object in its own ```json code block, nothing else in the block:

```json
{
  "db": "<database name exactly as given>",
  "status": "unreviewed",
  "foreign_keys": [
    {
      "src_table": "orders",
      "src_col": "customer_id",
      "dst_table": "customers",
      "dst_col": "customer_id",
      "kind": "fk",
      "group": null,
      "confidence": "high",
      "reason": "customer_id is the PK of customers; sample values overlap"
    }
  ],
  "notes": "anything the reviewer should know: ambiguous entities, tables with no relationships, etc."
}
```

- `kind`: `"fk"` or `"shared_key"`.
- `group`: `null`, or the same short label on every column of one composite FK.
- `confidence`: `"high"`, `"medium"` or `"low"`.
- Tables with no relationships are fine; mention them in `notes`.
- Be thorough: go through every table and every column ending in `id`, `_id`, `_code`, `_key`, `_no` or naming
  another table, and decide each one.
