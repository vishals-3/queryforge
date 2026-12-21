# queryforge architecture

## Layout

One header, five layers:

1. **Storage** — `Table`/`Column`: typed contiguous arrays (`int64`,
   `double`), strings dictionary-encoded to `int32` codes with the
   dictionary kept alongside, nulls as a byte bitmap. `gather(selection)`
   materializes a column subset; dictionary is shared by copy of the
   (small) dict, codes are gathered.
2. **Expressions** — AST (`Col/Lit/Cmp/And/Or/Not/Arith`) with two
   evaluators: a row-wise interpreter (fallback, residuals, baseline) and
   the vectorized filter.
3. **Vectorized filter** — 1024-row batches. `AND` recurses over the
   shrinking selection vector, so later conjuncts touch fewer rows.
   Simple col-vs-literal comparisons are tight typed loops; string
   predicates evaluate once per dictionary entry into a `code_ok` table,
   then the scan is an integer lookup per row.
4. **Operators** — hash aggregate / hash join / DISTINCT hash on a
   byte-encoded key tuple (`encode_key`: null tag + fixed-width numerics /
   length-prefixed strings), avoiding a `vector<Value>` allocation per
   row. Top-k uses `partial_sort` (O(n log k)). Join output schema is
   always left-then-right regardless of build side.
5. **Parser + optimizer** — recursive-descent SQL subset; optimizer does
   predicate pushdown (WHERE conjuncts classified by side via qualifiers
   or column existence), projection pruning (referenced-column set from
   SELECT/WHERE/ON/GROUP/ORDER), build-side selection from estimated
   filtered rows, and EXPLAIN.

## Statistics & estimation

`stats_of` computes min/max and a HyperLogLog NDV estimate (p=12, 4096
registers, linear-counting correction for small cardinalities; tested at
50k distinct within ±10%). Selectivity: equality `1/ndv`, range predicates
by position within [min, max], AND multiplies (independence assumption),
OR uses inclusion-exclusion, NOT complements. Estimates only choose the
join build side and feed EXPLAIN — never correctness.

## Why not faster

The measured gap to a hand-written loop (82 ms vs 6 ms on filter+group) is
the classic interpreter tax: generic `Value` materialization in
aggregate/join output, hash-map probes per row, and no SIMD. Production
engines close it with expression codegen (DuckDB/Umbra-style), radix
partitioning for aggregation, and parallel morsel execution. Those are
the natural next steps, in that order.

## Correctness notes

- Three-valued logic in AND/OR/NOT and comparisons; filter keeps only TRUE.
- Aggregate over empty input with no GROUP BY returns one row
  (COUNT=0, SUM/AVG/MIN/MAX=NULL), matching SQL.
- MIN/MAX preserve the input column type (strings stay strings).
- Unknown tables/columns and malformed SQL throw `std::runtime_error`
  with the offending name/token.
