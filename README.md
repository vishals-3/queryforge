# queryforge

[![CI](https://github.com/vishals-3/queryforge/actions/workflows/ci.yml/badge.svg)](https://github.com/vishals-3/queryforge/actions/workflows/ci.yml)

A vectorized columnar SQL query engine in header-only C++17 — the execution
layer underneath DuckDB/ClickHouse-style analytics, built from the algorithms:

- **Columnar storage**: typed arrays, dictionary-encoded strings (predicates
  evaluate once per distinct value, then compare codes), null bitmaps
- **Vectorized execution**: 1024-row batches, selection vectors, late
  materialization — filters emit row indices and only referenced columns
  are gathered (projection pruning)
- **Operators**: hash aggregation, hash join (build side = smaller estimated
  input, multi-key, residual predicates), top-k heap for `ORDER BY ... LIMIT`,
  hash DISTINCT
- **Optimizer**: predicate pushdown below joins (single-side conjuncts go to
  that scan), projection pruning, selectivity estimation from column
  statistics (min/max range fraction, HyperLogLog NDV for equality),
  `EXPLAIN` with estimated rows per scan and the chosen build side
- **SQL subset**: `SELECT [DISTINCT] cols / COUNT|SUM|AVG|MIN|MAX FROM t
  [JOIN t2 ON ..] [WHERE ..] [GROUP BY ..] [ORDER BY ..] [LIMIT n]`,
  with AND/OR/NOT, arithmetic, qualified names and aliases
- **NULL semantics**: comparisons with NULL are unknown, aggregates skip
  NULLs, `COUNT(*)` counts rows, NULL group keys group together, NULL join
  keys never match

```cpp
#include "queryforge/queryforge.hpp"
using namespace queryforge;

Table orders; orders.name = "orders";
orders.add_column("user_id", Type::Int).add_column("amount", Type::Double)
      .add_column("status", Type::String);
orders.append_row({Value::Int(1), Value::Double(50), Value::Str("paid")});

Engine e; e.add_table(orders);
auto r = e.query("SELECT user_id, SUM(amount) AS total FROM orders "
                 "WHERE status = 'paid' GROUP BY user_id ORDER BY total DESC LIMIT 10");
std::printf("%s", render(r).c_str());
std::printf("%s", e.explain("SELECT * FROM orders WHERE amount > 10").c_str());
```

## Measured

1M-row orders table, 50k users, seed 7 (`bench/bench.cpp`, single thread):

| query | time |
|---|---|
| filter + GROUP BY region (4 groups) | 82 ms |
| row-at-a-time interpreter, same query (baseline) | 198 ms |
| hand-written specialized loop (lower bound, no SQL) | 6 ms |
| hash join orders×users + GROUP BY tier | 168 ms |
| top-10 by amount | 34 ms |
| GROUP BY user_id (50k groups) | 420 ms |

So ~2.4× over a row-at-a-time interpreter; a hand-specialized loop over raw
structs is still far faster — closing that gap needs codegen/JIT or SIMD
kernels, which this deliberately doesn't do (see ARCHITECTURE.md).

EXPLAIN for the join query (note pushdown to both scans, pruning 5→3 cols,
build side = filtered users):

```
Scan orders as o est_rows=249877 filter=(o.status = 'paid') cols=3/5
Scan users as u est_rows=24993 filter=(u.tier = 'pro') cols=2/2
HashJoin build=u keys=1
HashAggregate groups=1 aggs=1
```

## Build & test

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/bench_queryforge
```

CI runs the test suite in Release and ASan/UBSan builds.

## Honest limits

- Single-threaded; no parallelism, no morsel-driven execution
- No codegen/JIT or SIMD intrinsics — vectorization is batch + selection
  vectors, so a specialized loop wins (measured above)
- One join per query, inner only; no subqueries, HAVING, window functions,
  or DML; tables are built in memory via the C++ API (no file format)
- Statistics are computed on demand per estimate (no persisted catalog);
  selectivity assumes independence between conjuncts
- Aggregate/join output materializes `Value`s row-wise after hashing

MIT licensed.
