// queryforge — a vectorized columnar SQL query engine in header-only C++17.
//
// The execution layer underneath DuckDB/ClickHouse-style analytics, built
// from the algorithms:
//   * columnar storage: typed arrays, dictionary-encoded strings, null bitmaps
//   * vectorized execution in 1024-row batches with selection vectors and
//     late materialization (filters produce indices; only referenced
//     columns are gathered — projection pruning)
//   * hash aggregation and hash join (build side = smaller estimated input),
//     top-k heap for ORDER BY ... LIMIT, DISTINCT via hashing
//   * a small optimizer: predicate pushdown below joins, projection
//     pruning, selectivity/cardinality estimation from column statistics
//     (min/max + HyperLogLog NDV), EXPLAIN output
//   * SQL subset: SELECT [DISTINCT] cols/aggregates FROM t [JOIN t2 ON ..]
//     [WHERE ..] [GROUP BY ..] [ORDER BY ..] [LIMIT n]
//
// NULL semantics: comparisons with NULL are unknown (row filtered out),
// aggregates skip NULLs, COUNT(*) counts rows, NULL group keys group
// together, NULL join keys never match.
#pragma once
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace queryforge {

enum class Type { Int, Double, String };

struct Value {
  Type type = Type::Int;
  bool null = true;
  int64_t i = 0;
  double d = 0;
  std::string s;
  static Value Int(int64_t v) { Value x; x.type = Type::Int; x.null = false; x.i = v; x.d = (double)v; return x; }
  static Value Double(double v) { Value x; x.type = Type::Double; x.null = false; x.d = v; x.i = (int64_t)v; return x; }
  static Value Str(std::string v) { Value x; x.type = Type::String; x.null = false; x.s = std::move(v); return x; }
  static Value Null(Type t = Type::Int) { Value x; x.type = t; x.null = true; return x; }
  bool is_num() const { return type != Type::String; }
  double as_double() const { return type == Type::Int ? (double)i : d; }
  std::string to_string() const {
    if (null) return "NULL";
    if (type == Type::Int) return std::to_string(i);
    if (type == Type::String) return s;
    std::ostringstream o; o << d; return o.str();
  }
  bool operator==(const Value& o) const {
    if (null || o.null) return null == o.null;
    if (is_num() && o.is_num()) return as_double() == o.as_double();
    return type == o.type && s == o.s;
  }
};
// -1/0/1; nulls sort first. Precondition: comparable types.
inline int compare(const Value& a, const Value& b) {
  if (a.null || b.null) return a.null == b.null ? 0 : (a.null ? -1 : 1);
  if (a.is_num() && b.is_num()) {
    double x = a.as_double(), y = b.as_double();
    return x < y ? -1 : (x > y ? 1 : 0);
  }
  int c = a.s.compare(b.s);
  return c < 0 ? -1 : (c > 0 ? 1 : 0);
}
struct ValueHash {
  size_t operator()(const Value& v) const {
    if (v.null) return 0x9e3779b97f4a7c15ULL;
    if (v.type == Type::String) return std::hash<std::string>{}(v.s);
    double d = v.as_double();
    if (d == 0) d = 0;  // normalize -0
    return std::hash<double>{}(d);
  }
};

// HyperLogLog NDV estimator (p=12, 4096 registers, ~1.6% stderr).
struct HyperLogLog {
  static constexpr int P = 12, M = 1 << P;
  uint8_t reg[M] = {};
  static uint64_t hash64(uint64_t x) {  // splitmix64
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }
  void add(uint64_t h) {
    int idx = (int)(h >> (64 - P));
    uint64_t w = h << P;
    int rank = w ? __builtin_clzll(w) + 1 : 64 - P + 1;
    if (rank > reg[idx]) reg[idx] = (uint8_t)rank;
  }
  void add_int(int64_t v) { add(hash64((uint64_t)v)); }
  void add_str(const std::string& s) { add(hash64(std::hash<std::string>{}(s))); }
  double estimate() const {
    double sum = 0; int zeros = 0;
    for (int r : reg) { sum += std::pow(2.0, -r); if (!r) zeros++; }
    double alpha = 0.7213 / (1 + 1.079 / M);
    double e = alpha * M * M / sum;
    if (e <= 2.5 * M && zeros) e = M * std::log((double)M / zeros);  // linear counting
    return e;
  }
};

struct Column {
  std::string name;
  Type type = Type::Int;
  std::vector<int64_t> ints;
  std::vector<double> doubles;
  std::vector<int32_t> codes;                 // dictionary codes (String)
  std::vector<std::string> dict;
  std::unordered_map<std::string, int32_t> dict_index;
  std::vector<uint8_t> nulls;
  size_t size() const { return nulls.size(); }
  void push(const Value& v) {
    nulls.push_back(v.null ? 1 : 0);
    if (type == Type::Int) ints.push_back(v.null ? 0 : (int64_t)v.as_double());
    else if (type == Type::Double) doubles.push_back(v.null ? 0 : v.as_double());
    else {
      if (v.null) { codes.push_back(-1); return; }
      auto it = dict_index.find(v.s);
      if (it == dict_index.end()) {
        int32_t c = (int32_t)dict.size();
        dict_index.emplace(v.s, c); dict.push_back(v.s); codes.push_back(c);
      } else codes.push_back(it->second);
    }
  }
  Value get(size_t r) const {
    if (nulls[r]) return Value::Null(type);
    if (type == Type::Int) return Value::Int(ints[r]);
    if (type == Type::Double) return Value::Double(doubles[r]);
    return Value::Str(dict[codes[r]]);
  }
  // Gather rows by selection vector (late materialization).
  Column gather(const std::vector<uint32_t>& sel) const {
    Column c; c.name = name; c.type = type;
    c.nulls.reserve(sel.size());
    if (type == Type::Int) c.ints.reserve(sel.size());
    if (type == Type::Double) c.doubles.reserve(sel.size());
    if (type == Type::String) { c.codes.reserve(sel.size()); c.dict = dict; c.dict_index = dict_index; }
    for (uint32_t r : sel) {
      c.nulls.push_back(nulls[r]);
      if (type == Type::Int) c.ints.push_back(ints[r]);
      else if (type == Type::Double) c.doubles.push_back(doubles[r]);
      else c.codes.push_back(codes[r]);
    }
    return c;
  }
};

struct Table {
  std::string name;
  std::vector<Column> cols;
  size_t rows() const { return cols.empty() ? 0 : cols[0].size(); }
  int col_index(const std::string& n) const {
    for (size_t k = 0; k < cols.size(); k++) if (cols[k].name == n) return (int)k;
    return -1;
  }
  Table& add_column(const std::string& n, Type t) {
    Column c; c.name = n; c.type = t; cols.push_back(std::move(c)); return *this;
  }
  void append_row(const std::vector<Value>& row) {
    if (row.size() != cols.size()) throw std::runtime_error("row width mismatch");
    for (size_t k = 0; k < cols.size(); k++) cols[k].push(row[k]);
  }
};

// A materialized intermediate result: same columnar layout as Table.
using Relation = Table;

struct ColStats {
  double min = 0, max = 0; bool has_range = false;
  double ndv = 1; size_t nulls = 0;
};
inline ColStats stats_of(const Column& c) {
  ColStats st; HyperLogLog hll; bool first = true;
  for (size_t r = 0; r < c.size(); r++) {
    if (c.nulls[r]) { st.nulls++; continue; }
    if (c.type == Type::String) hll.add_str(c.dict[c.codes[r]]);
    else {
      double v = c.type == Type::Int ? (double)c.ints[r] : c.doubles[r];
      hll.add_int((int64_t)std::llround(v * 1000));
      if (first || v < st.min) st.min = v;
      if (first || v > st.max) st.max = v;
      first = false; st.has_range = true;
    }
  }
  st.ndv = std::max(1.0, hll.estimate());
  return st;
}

// ---- Expressions -----------------------------------------------------------
struct Expr {
  enum Kind { Col, Lit, Cmp, And, Or, Not, Arith } kind;
  std::string op;          // comparison / arithmetic operator, or column name
  Value lit;
  std::shared_ptr<Expr> a, b;
  explicit Expr(Kind k) : kind(k) {}
};
using ExprPtr = std::shared_ptr<Expr>;
inline ExprPtr mk_col(const std::string& n) { auto e = std::make_shared<Expr>(Expr::Col); e->op = n; return e; }
inline ExprPtr mk_lit(Value v) { auto e = std::make_shared<Expr>(Expr::Lit); e->lit = std::move(v); return e; }
inline ExprPtr mk_bin(Expr::Kind k, const std::string& op, ExprPtr a, ExprPtr b) {
  auto e = std::make_shared<Expr>(k); e->op = op; e->a = std::move(a); e->b = std::move(b); return e;
}
inline void collect_cols(const ExprPtr& e, std::unordered_set<std::string>& out) {
  if (!e) return;
  if (e->kind == Expr::Col) out.insert(e->op);
  collect_cols(e->a, out); collect_cols(e->b, out);
}
inline std::string expr_str(const ExprPtr& e) {
  if (!e) return "";
  switch (e->kind) {
    case Expr::Col: return e->op;
    case Expr::Lit: return e->lit.type == Type::String ? "'" + e->lit.s + "'" : e->lit.to_string();
    case Expr::Not: return "NOT (" + expr_str(e->a) + ")";
    case Expr::And: return "(" + expr_str(e->a) + " AND " + expr_str(e->b) + ")";
    case Expr::Or: return "(" + expr_str(e->a) + " OR " + expr_str(e->b) + ")";
    default: return "(" + expr_str(e->a) + " " + e->op + " " + expr_str(e->b) + ")";
  }
}
// Split top-level AND conjuncts (for predicate pushdown).
inline void conjuncts(const ExprPtr& e, std::vector<ExprPtr>& out) {
  if (!e) return;
  if (e->kind == Expr::And) { conjuncts(e->a, out); conjuncts(e->b, out); }
  else out.push_back(e);
}
inline ExprPtr and_all(std::vector<ExprPtr> v) {
  if (v.empty()) return nullptr;
  ExprPtr r = v[0];
  for (size_t k = 1; k < v.size(); k++) r = mk_bin(Expr::And, "AND", r, v[k]);
  return r;
}

// Row-wise eval (fallback / join residual); vectorized path below for scans.
inline Value eval_row(const ExprPtr& e, const Relation& rel, size_t r,
                      const std::unordered_map<std::string, int>& idx) {
  switch (e->kind) {
    case Expr::Col: {
      auto it = idx.find(e->op);
      if (it == idx.end()) throw std::runtime_error("unknown column: " + e->op);
      return rel.cols[it->second].get(r);
    }
    case Expr::Lit: return e->lit;
    case Expr::Not: {
      Value v = eval_row(e->a, rel, r, idx);
      return v.null ? Value::Null() : Value::Int(v.i ? 0 : 1);
    }
    case Expr::And: case Expr::Or: {
      Value x = eval_row(e->a, rel, r, idx), y = eval_row(e->b, rel, r, idx);
      if (e->kind == Expr::And) {
        if ((!x.null && !x.i) || (!y.null && !y.i)) return Value::Int(0);
        if (x.null || y.null) return Value::Null();
        return Value::Int(1);
      }
      if ((!x.null && x.i) || (!y.null && y.i)) return Value::Int(1);
      if (x.null || y.null) return Value::Null();
      return Value::Int(0);
    }
    case Expr::Arith: {
      Value x = eval_row(e->a, rel, r, idx), y = eval_row(e->b, rel, r, idx);
      if (x.null || y.null) return Value::Null(Type::Double);
      double a = x.as_double(), b = y.as_double();
      if (e->op == "+") return Value::Double(a + b);
      if (e->op == "-") return Value::Double(a - b);
      if (e->op == "*") return Value::Double(a * b);
      return b == 0 ? Value::Null(Type::Double) : Value::Double(a / b);
    }
    case Expr::Cmp: {
      Value x = eval_row(e->a, rel, r, idx), y = eval_row(e->b, rel, r, idx);
      if (x.null || y.null) return Value::Null();
      int c = compare(x, y);
      bool ok = e->op == "=" ? c == 0 : e->op == "!=" || e->op == "<>" ? c != 0 :
                e->op == "<" ? c < 0 : e->op == "<=" ? c <= 0 :
                e->op == ">" ? c > 0 : c >= 0;
      return Value::Int(ok ? 1 : 0);
    }
  }
  return Value::Null();
}
inline std::unordered_map<std::string, int> col_index_map(const Relation& rel) {
  std::unordered_map<std::string, int> m;
  for (size_t k = 0; k < rel.cols.size(); k++) {
    m[rel.cols[k].name] = (int)k;
    // also allow unqualified lookup for qualified names
    auto dot = rel.cols[k].name.rfind('.');
    if (dot != std::string::npos) m.emplace(rel.cols[k].name.substr(dot + 1), (int)k);
  }
  return m;
}

// Vectorized filter: 1024-row batches, selection vector out. Simple
// col-vs-literal comparisons run as tight typed loops; compound predicates
// recurse per conjunct/disjunct over the batch selection.
inline bool simple_cmp(const ExprPtr& e, const Relation& rel,
                       const std::unordered_map<std::string, int>& idx,
                       const Column** col, Value* lit, bool* flipped) {
  if (e->kind != Expr::Cmp) return false;
  auto resolve = [&](const ExprPtr& c, const ExprPtr& l, bool f) {
    if (c->kind != Expr::Col || l->kind != Expr::Lit) return false;
    auto it = idx.find(c->op);
    if (it == idx.end()) return false;
    *col = &rel.cols[it->second]; *lit = l->lit; *flipped = f; return true;
  };
  return resolve(e->a, e->b, false) || resolve(e->b, e->a, true);
}
inline bool cmp_op(const std::string& op, int c) {
  return op == "=" ? c == 0 : op == "!=" || op == "<>" ? c != 0 :
         op == "<" ? c < 0 : op == "<=" ? c <= 0 : op == ">" ? c > 0 : c >= 0;
}
inline std::string flip_op(const std::string& op) {
  if (op == "<") return ">"; if (op == ">") return "<";
  if (op == "<=") return ">="; if (op == ">=") return "<=";
  return op;
}
inline void filter_batch(const ExprPtr& e, const Relation& rel,
                         const std::unordered_map<std::string, int>& idx,
                         std::vector<uint32_t>& sel) {
  if (!e || sel.empty()) return;
  if (e->kind == Expr::And) { filter_batch(e->a, rel, idx, sel); filter_batch(e->b, rel, idx, sel); return; }
  const Column* col = nullptr; Value lit; bool flipped = false;
  std::vector<uint32_t> out; out.reserve(sel.size());
  if (simple_cmp(e, rel, idx, &col, &lit, &flipped) && !lit.null) {
    std::string op = flipped ? flip_op(e->op) : e->op;
    if (col->type == Type::Int && lit.is_num()) {
      int64_t v = lit.i;
      for (uint32_t r : sel) {
        if (col->nulls[r]) continue;
        int64_t x = col->ints[r];
        int c = x < v ? -1 : x > v ? 1 : 0;
        if (cmp_op(op, c)) out.push_back(r);
      }
    } else if (col->type == Type::String && lit.type == Type::String) {
      // Dictionary encoding: compare codes when literal is in dict for =/!=;
      // range predicates compare dictionary strings once per distinct value.
      std::vector<uint8_t> code_ok(col->dict.size(), 0);
      for (size_t k = 0; k < col->dict.size(); k++)
        code_ok[k] = cmp_op(op, compare(Value::Str(col->dict[k]), lit)) ? 1 : 0;
      for (uint32_t r : sel)
        if (!col->nulls[r] && code_ok[col->codes[r]]) out.push_back(r);
    } else {
      for (uint32_t r : sel) {
        Value v = eval_row(e, rel, r, idx);
        if (!v.null && v.i) out.push_back(r);
      }
    }
  } else {
    for (uint32_t r : sel) {
      Value v = eval_row(e, rel, r, idx);
      if (!v.null && v.i) out.push_back(r);
    }
  }
  sel.swap(out);
}
inline std::vector<uint32_t> filter_selection(const ExprPtr& e, const Relation& rel) {
  auto idx = col_index_map(rel);
  std::vector<uint32_t> sel;
  constexpr size_t BATCH = 1024;
  for (size_t base = 0; base < rel.rows(); base += BATCH) {
    std::vector<uint32_t> batch;
    size_t end = std::min(rel.rows(), base + BATCH);
    batch.reserve(end - base);
    for (size_t r = base; r < end; r++) batch.push_back((uint32_t)r);
    filter_batch(e, rel, idx, batch);
    sel.insert(sel.end(), batch.begin(), batch.end());
  }
  return sel;
}
// Scan + filter + projection pruning: only `needed` columns are gathered.
inline Relation scan_filter(const Table& t, const std::string& qualifier,
                            const ExprPtr& pred,
                            const std::unordered_set<std::string>& needed) {
  // Index map with qualified + bare names pointing at the original columns:
  // no column copies before filtering (late materialization).
  std::unordered_map<std::string, int> idx;
  for (size_t k = 0; k < t.cols.size(); k++) {
    idx[qualifier + "." + t.cols[k].name] = (int)k;
    idx.emplace(t.cols[k].name, (int)k);
  }
  std::vector<uint32_t> sel;
  if (pred) {
    constexpr size_t BATCH = 1024;
    for (size_t base = 0; base < t.rows(); base += BATCH) {
      std::vector<uint32_t> batch;
      size_t end = std::min(t.rows(), base + BATCH);
      batch.reserve(end - base);
      for (size_t r = base; r < end; r++) batch.push_back((uint32_t)r);
      filter_batch(pred, t, idx, batch);
      sel.insert(sel.end(), batch.begin(), batch.end());
    }
  } else { sel.resize(t.rows()); std::iota(sel.begin(), sel.end(), 0u); }
  Relation out; out.name = t.name;
  for (auto& c : t.cols) {
    std::string qual = qualifier + "." + c.name;
    if (!needed.empty() && !needed.count(qual) && !needed.count(c.name)) continue;
    Column g = c.gather(sel);
    g.name = qual;
    out.cols.push_back(std::move(g));
  }
  return out;
}
// ---- Operators -------------------------------------------------------------
struct AggSpec { std::string func; std::string col; std::string alias; };  // col "*" for COUNT(*)
struct AggState {
  int64_t count = 0;       // rows (COUNT(*)) or non-null values
  double sum = 0; bool any = false;
  Value best;              // min/max
  void add(const std::string& func, const Value& v, bool star) {
    if (star) { count++; return; }
    if (v.null) return;
    count++; any = true;
    if (func == "SUM" || func == "AVG") sum += v.as_double();
    else if (func == "MIN") { if (best.null || compare(v, best) < 0) best = v; }
    else if (func == "MAX") { if (best.null || compare(v, best) > 0) best = v; }
  }
  Value finish(const std::string& func) const {
    if (func == "COUNT") return Value::Int(count);
    if (!any) return Value::Null(Type::Double);
    if (func == "SUM") return Value::Double(sum);
    if (func == "AVG") return Value::Double(sum / (double)count);
    return best;
  }
};
// Order-preserving-enough byte encoding of a key tuple for hash tables:
// avoids a vector<Value> allocation per row in aggregate/join/distinct.
inline std::string encode_key(const Relation& rel, const std::vector<int>& cols, size_t r) {
  std::string out;
  for (int c : cols) {
    const Column& col = rel.cols[c];
    if (col.nulls[r]) { out.push_back('\0'); continue; }
    out.push_back('\1');
    if (col.type == Type::String) {
      const std::string& v = col.dict[col.codes[r]];
      uint32_t n = (uint32_t)v.size();
      out.append((const char*)&n, 4); out += v;
    } else {
      double d = col.type == Type::Int ? (double)col.ints[r] : col.doubles[r];
      if (d == 0) d = 0;
      out.append((const char*)&d, 8);
    }
  }
  return out;
}
struct KeyHash {
  size_t operator()(const std::vector<Value>& k) const {
    size_t h = 1469598103934665603ULL;
    for (auto& v : k) { h ^= ValueHash{}(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); }
    return h;
  }
};
struct KeyEq {
  bool operator()(const std::vector<Value>& a, const std::vector<Value>& b) const {
    if (a.size() != b.size()) return false;
    for (size_t k = 0; k < a.size(); k++) if (!(a[k] == b[k])) return false;
    return true;
  }
};
inline Relation hash_aggregate(const Relation& in, const std::vector<std::string>& group_cols,
                               const std::vector<AggSpec>& aggs) {
  auto idx = col_index_map(in);
  std::vector<int> gidx, aidx;
  for (auto& g : group_cols) {
    auto it = idx.find(g);
    if (it == idx.end()) throw std::runtime_error("unknown GROUP BY column: " + g);
    gidx.push_back(it->second);
  }
  for (auto& a : aggs) {
    if (a.col == "*") { aidx.push_back(-1); continue; }
    auto it = idx.find(a.col);
    if (it == idx.end()) throw std::runtime_error("unknown aggregate column: " + a.col);
    aidx.push_back(it->second);
  }
  struct Group { std::vector<Value> key; std::vector<AggState> st; };
  std::vector<Group> groups;
  std::unordered_map<std::string, size_t> pos;
  pos.reserve(std::min<size_t>(in.rows(), 1 << 20));
  for (size_t r = 0; r < in.rows(); r++) {
    std::string ekey = encode_key(in, gidx, r);
    auto it = pos.find(ekey);
    size_t gi;
    if (it == pos.end()) {
      gi = groups.size(); pos.emplace(std::move(ekey), gi);
      std::vector<Value> key;
      for (int g : gidx) key.push_back(in.cols[g].get(r));
      groups.push_back({key, std::vector<AggState>(aggs.size())});
    } else gi = it->second;
    for (size_t k = 0; k < aggs.size(); k++)
      groups[gi].st[k].add(aggs[k].func,
                           aidx[k] < 0 ? Value::Null() : in.cols[aidx[k]].get(r),
                           aidx[k] < 0);
  }
  if (group_cols.empty() && groups.empty())  // aggregate over empty input: one row
    groups.push_back({{}, std::vector<AggState>(aggs.size())});
  Relation out;
  for (size_t k = 0; k < group_cols.size(); k++) {
    std::string bare = group_cols[k];
    auto dot = bare.rfind('.'); if (dot != std::string::npos) bare = bare.substr(dot + 1);
    out.add_column(bare, in.cols[gidx[k]].type);
  }
  for (size_t k = 0; k < aggs.size(); k++) {
    Type t = aggs[k].func == "COUNT" ? Type::Int : Type::Double;
    if ((aggs[k].func == "MIN" || aggs[k].func == "MAX") && aidx[k] >= 0) t = in.cols[aidx[k]].type;
    out.add_column(aggs[k].alias, t);
  }
  for (auto& g : groups) {
    std::vector<Value> row = g.key;
    for (size_t k = 0; k < aggs.size(); k++) row.push_back(g.st[k].finish(aggs[k].func));
    // MIN/MAX may return strings; fix column type on the fly by rebuilding value
    out.append_row(row);
  }
  return out;
}
// Inner hash join on equality key pairs; build side chosen by caller.
inline Relation hash_join(const Relation& left, const Relation& right,
                          const std::vector<std::pair<std::string, std::string>>& keys,
                          bool build_right, const ExprPtr& residual) {
  auto lidx = col_index_map(left), ridx = col_index_map(right);
  std::vector<int> lk, rk;
  for (auto& kv : keys) {
    auto a = lidx.find(kv.first), b = ridx.find(kv.second);
    if (a == lidx.end() || b == ridx.end()) throw std::runtime_error("unknown join key");
    lk.push_back(a->second); rk.push_back(b->second);
  }
  const Relation& build = build_right ? right : left;
  const Relation& probe = build_right ? left : right;
  const std::vector<int>& bk = build_right ? rk : lk;
  const std::vector<int>& pk = build_right ? lk : rk;
  std::unordered_map<std::string, std::vector<uint32_t>> ht;
  ht.reserve(build.rows() * 2 + 1);
  for (size_t r = 0; r < build.rows(); r++) {
    bool has_null = false;
    for (int c : bk) has_null |= build.cols[c].nulls[r] != 0;
    if (!has_null) ht[encode_key(build, bk, r)].push_back((uint32_t)r);
  }
  Relation out;
  for (auto& c : left.cols) out.add_column(c.name, c.type);
  for (auto& c : right.cols) out.add_column(c.name, c.type);
  auto oidx = col_index_map(out);
  for (size_t r = 0; r < probe.rows(); r++) {
    bool has_null = false;
    for (int c : pk) has_null |= probe.cols[c].nulls[r] != 0;
    if (has_null) continue;
    auto it = ht.find(encode_key(probe, pk, r));
    if (it == ht.end()) continue;
    for (uint32_t br : it->second) {
      size_t lr = build_right ? r : br, rr = build_right ? br : r;
      std::vector<Value> row;
      for (auto& c : left.cols) row.push_back(c.get(lr));
      for (auto& c : right.cols) row.push_back(c.get(rr));
      if (residual) {
        Relation tmp; tmp.cols = out.cols;  // schema only; eval via row shim below
        // Evaluate residual against a 1-row relation built from row.
        Relation one;
        for (size_t k = 0; k < out.cols.size(); k++) one.add_column(out.cols[k].name, out.cols[k].type);
        one.append_row(row);
        Value v = eval_row(residual, one, 0, col_index_map(one));
        if (v.null || !v.i) continue;
      }
      out.append_row(row);
    }
  }
  (void)oidx;
  return out;
}
inline Relation distinct_rows(const Relation& in) {
  std::unordered_set<std::string> seen;
  std::vector<int> all(in.cols.size());
  std::iota(all.begin(), all.end(), 0);
  std::vector<uint32_t> sel;
  for (size_t r = 0; r < in.rows(); r++)
    if (seen.insert(encode_key(in, all, r)).second) sel.push_back((uint32_t)r);
  Relation out;
  for (auto& c : in.cols) out.cols.push_back(c.gather(sel));
  return out;
}
struct OrderSpec { std::string col; bool desc = false; };
inline Relation sort_limit(const Relation& in, const std::vector<OrderSpec>& order,
                           std::optional<size_t> limit) {
  auto idx = col_index_map(in);
  std::vector<int> oidx;
  for (auto& o : order) {
    auto it = idx.find(o.col);
    if (it == idx.end()) throw std::runtime_error("unknown ORDER BY column: " + o.col);
    oidx.push_back(it->second);
  }
  auto less = [&](uint32_t a, uint32_t b) {
    for (size_t k = 0; k < oidx.size(); k++) {
      int c = compare(in.cols[oidx[k]].get(a), in.cols[oidx[k]].get(b));
      if (c) return order[k].desc ? c > 0 : c < 0;
    }
    return a < b;
  };
  std::vector<uint32_t> sel(in.rows());
  std::iota(sel.begin(), sel.end(), 0u);
  if (limit && *limit < sel.size() && !order.empty()) {
    // Top-k heap: O(n log k) instead of O(n log n).
    std::partial_sort(sel.begin(), sel.begin() + *limit, sel.end(), less);
    sel.resize(*limit);
  } else {
    if (!order.empty()) std::sort(sel.begin(), sel.end(), less);
    if (limit && *limit < sel.size()) sel.resize(*limit);
  }
  Relation out;
  for (auto& c : in.cols) out.cols.push_back(c.gather(sel));
  return out;
}
inline Relation project(const Relation& in, const std::vector<std::pair<std::string, std::string>>& cols) {
  auto idx = col_index_map(in);
  Relation out;
  for (auto& kv : cols) {
    auto it = idx.find(kv.first);
    if (it == idx.end()) {  // qualified name vs bare aggregate output
      auto dot = kv.first.rfind('.');
      if (dot != std::string::npos) it = idx.find(kv.first.substr(dot + 1));
    }
    if (it == idx.end()) throw std::runtime_error("unknown column: " + kv.first);
    Column c = in.cols[it->second];
    c.name = kv.second;
    out.cols.push_back(std::move(c));
  }
  return out;
}

// ---- Selectivity estimation -------------------------------------------------
inline double estimate_selectivity(const ExprPtr& e, const Table& t, const std::string& qual) {
  if (!e) return 1.0;
  if (e->kind == Expr::And)
    return estimate_selectivity(e->a, t, qual) * estimate_selectivity(e->b, t, qual);
  if (e->kind == Expr::Or) {
    double a = estimate_selectivity(e->a, t, qual), b = estimate_selectivity(e->b, t, qual);
    return a + b - a * b;
  }
  if (e->kind == Expr::Not) return 1.0 - estimate_selectivity(e->a, t, qual);
  if (e->kind == Expr::Cmp) {
    const ExprPtr *c = nullptr, *l = nullptr; bool flipped = false;
    if (e->a->kind == Expr::Col && e->b->kind == Expr::Lit) { c = &e->a; l = &e->b; }
    else if (e->b->kind == Expr::Col && e->a->kind == Expr::Lit) { c = &e->b; l = &e->a; flipped = true; }
    else return 0.1;
    std::string name = (*c)->op;
    auto dot = name.rfind('.'); if (dot != std::string::npos) name = name.substr(dot + 1);
    int ci = t.col_index(name);
    if (ci < 0) return 0.1;
    ColStats st = stats_of(t.cols[ci]);
    std::string op = flipped ? flip_op(e->op) : e->op;
    if (op == "=") return 1.0 / st.ndv;
    if (op == "!=" || op == "<>") return 1.0 - 1.0 / st.ndv;
    if (st.has_range && (*l)->lit.is_num() && st.max > st.min) {
      double f = ((*l)->lit.as_double() - st.min) / (st.max - st.min);
      f = std::max(0.0, std::min(1.0, f));
      return (op == "<" || op == "<=") ? f : 1.0 - f;
    }
    return 0.33;
  }
  return 0.1;
}

// ---- SQL parser -------------------------------------------------------------
struct Token {
  enum Kind { Ident, Number, Str, Sym, End } kind;
  std::string text;
};
inline std::vector<Token> tokenize(const std::string& sql) {
  std::vector<Token> out;
  for (size_t k = 0; k < sql.size();) {
    char ch = sql[k];
    if (std::isspace((unsigned char)ch)) { k++; continue; }
    if (std::isalpha((unsigned char)ch) || ch == '_') {
      size_t s = k;
      while (k < sql.size() && (std::isalnum((unsigned char)sql[k]) || sql[k] == '_')) k++;
      out.push_back({Token::Ident, sql.substr(s, k - s)});
    } else if (std::isdigit((unsigned char)ch) ||
               (ch == '-' && k + 1 < sql.size() && std::isdigit((unsigned char)sql[k + 1]))) {
      size_t s = k++;
      while (k < sql.size() && (std::isdigit((unsigned char)sql[k]) || sql[k] == '.')) k++;
      out.push_back({Token::Number, sql.substr(s, k - s)});
    } else if (ch == '\'') {
      size_t s = ++k;
      while (k < sql.size() && sql[k] != '\'') k++;
      out.push_back({Token::Str, sql.substr(s, k - s)});
      if (k < sql.size()) k++;
    } else if (k + 1 < sql.size() && (sql.substr(k, 2) == "<=" || sql.substr(k, 2) == ">=" ||
                                      sql.substr(k, 2) == "!=" || sql.substr(k, 2) == "<>")) {
      out.push_back({Token::Sym, sql.substr(k, 2)}); k += 2;
    } else {
      out.push_back({Token::Sym, std::string(1, ch)}); k++;
    }
  }
  out.push_back({Token::End, ""});
  return out;
}
inline std::string upper(std::string s) {
  for (auto& c : s) c = (char)std::toupper((unsigned char)c);
  return s;
}
struct SelectItem { bool star = false; bool agg = false; AggSpec spec; std::string col, alias; };
struct Query {
  bool distinct = false;
  std::vector<SelectItem> select;
  std::string from, from_alias, join_table, join_alias;
  ExprPtr join_on, where;
  std::vector<std::string> group_by;
  std::vector<OrderSpec> order_by;
  std::optional<size_t> limit;
};
struct Parser {
  std::vector<Token> toks; size_t p = 0;
  const Token& peek() const { return toks[p]; }
  bool kw(const char* k) const { return peek().kind == Token::Ident && upper(peek().text) == k; }
  bool accept_kw(const char* k) { if (kw(k)) { p++; return true; } return false; }
  void expect_kw(const char* k) { if (!accept_kw(k)) throw std::runtime_error(std::string("expected ") + k + ", got '" + peek().text + "'"); }
  bool accept_sym(const char* s) { if (peek().kind == Token::Sym && peek().text == s) { p++; return true; } return false; }
  void expect_sym(const char* s) { if (!accept_sym(s)) throw std::runtime_error(std::string("expected '") + s + "', got '" + peek().text + "'"); }
  std::string ident() {
    if (peek().kind != Token::Ident) throw std::runtime_error("expected identifier, got '" + peek().text + "'");
    return toks[p++].text;
  }
  std::string qualified() {
    std::string a = ident();
    if (accept_sym(".")) return a + "." + ident();
    return a;
  }
  static bool is_agg(const std::string& s) {
    std::string u = upper(s);
    return u == "COUNT" || u == "SUM" || u == "AVG" || u == "MIN" || u == "MAX";
  }
  ExprPtr parse_expr() { return parse_or(); }
  ExprPtr parse_or() {
    auto l = parse_and();
    while (accept_kw("OR")) l = mk_bin(Expr::Or, "OR", l, parse_and());
    return l;
  }
  ExprPtr parse_and() {
    auto l = parse_not();
    while (accept_kw("AND")) l = mk_bin(Expr::And, "AND", l, parse_not());
    return l;
  }
  ExprPtr parse_not() {
    if (accept_kw("NOT")) { auto e = std::make_shared<Expr>(Expr::Not); e->a = parse_not(); return e; }
    return parse_cmp();
  }
  ExprPtr parse_cmp() {
    auto l = parse_arith();
    if (peek().kind == Token::Sym &&
        (peek().text == "=" || peek().text == "!=" || peek().text == "<>" ||
         peek().text == "<" || peek().text == "<=" || peek().text == ">" || peek().text == ">=")) {
      std::string op = toks[p++].text;
      return mk_bin(Expr::Cmp, op, l, parse_arith());
    }
    return l;
  }
  ExprPtr parse_arith() {
    auto l = parse_term();
    while (peek().kind == Token::Sym && (peek().text == "+" || peek().text == "-")) {
      std::string op = toks[p++].text;
      l = mk_bin(Expr::Arith, op, l, parse_term());
    }
    return l;
  }
  ExprPtr parse_term() {
    auto l = parse_atom();
    while (peek().kind == Token::Sym && (peek().text == "*" || peek().text == "/")) {
      std::string op = toks[p++].text;
      l = mk_bin(Expr::Arith, op, l, parse_atom());
    }
    return l;
  }
  ExprPtr parse_atom() {
    if (accept_sym("(")) { auto e = parse_expr(); expect_sym(")"); return e; }
    if (peek().kind == Token::Number) {
      std::string t = toks[p++].text;
      return mk_lit(t.find('.') == std::string::npos ? Value::Int(std::stoll(t))
                                                     : Value::Double(std::stod(t)));
    }
    if (peek().kind == Token::Str) return mk_lit(Value::Str(toks[p++].text));
    if (accept_kw("NULL")) return mk_lit(Value::Null());
    return mk_col(qualified());
  }
  Query parse_query() {
    Query q;
    expect_kw("SELECT");
    q.distinct = accept_kw("DISTINCT");
    do {
      SelectItem it;
      if (accept_sym("*")) { it.star = true; q.select.push_back(it); continue; }
      std::string first = ident();
      if (is_agg(first) && peek().text == "(") {
        p++;  // (
        it.agg = true; it.spec.func = upper(first);
        it.spec.col = accept_sym("*") ? "*" : qualified();
        expect_sym(")");
        it.spec.alias = it.spec.func + "(" + it.spec.col + ")";
        if (accept_kw("AS")) it.spec.alias = ident();
        it.alias = it.spec.alias;
      } else {
        it.col = first;
        if (accept_sym(".")) it.col += "." + ident();
        it.alias = it.col;
        auto dot = it.alias.rfind('.');
        if (dot != std::string::npos) it.alias = it.alias.substr(dot + 1);
        if (accept_kw("AS")) it.alias = ident();
      }
      q.select.push_back(it);
    } while (accept_sym(","));
    expect_kw("FROM");
    q.from = ident(); q.from_alias = q.from;
    if (accept_kw("AS")) q.from_alias = ident();
    else if (peek().kind == Token::Ident && !kw("JOIN") && !kw("WHERE") && !kw("GROUP") &&
             !kw("ORDER") && !kw("LIMIT")) q.from_alias = ident();
    if (accept_kw("JOIN") || (accept_kw("INNER") && accept_kw("JOIN"))) {
      q.join_table = ident(); q.join_alias = q.join_table;
      if (accept_kw("AS")) q.join_alias = ident();
      else if (peek().kind == Token::Ident && !kw("ON")) q.join_alias = ident();
      expect_kw("ON");
      q.join_on = parse_expr();
    }
    if (accept_kw("WHERE")) q.where = parse_expr();
    if (accept_kw("GROUP")) {
      expect_kw("BY");
      do { q.group_by.push_back(qualified()); } while (accept_sym(","));
    }
    if (accept_kw("ORDER")) {
      expect_kw("BY");
      do {
        OrderSpec o; o.col = qualified();
        if (accept_kw("DESC")) o.desc = true; else accept_kw("ASC");
        q.order_by.push_back(o);
      } while (accept_sym(","));
    }
    if (accept_kw("LIMIT")) {
      if (peek().kind != Token::Number) throw std::runtime_error("LIMIT needs a number");
      q.limit = (size_t)std::stoll(toks[p++].text);
    }
    accept_sym(";");
    if (peek().kind != Token::End) throw std::runtime_error("trailing tokens: '" + peek().text + "'");
    return q;
  }
};

// ---- Engine -----------------------------------------------------------------
class Engine {
 public:
  void add_table(Table t) { tables_[t.name] = std::move(t); }
  const Table& table(const std::string& n) const {
    auto it = tables_.find(n);
    if (it == tables_.end()) throw std::runtime_error("unknown table: " + n);
    return it->second;
  }
  Relation query(const std::string& sql) { return run(parse(sql), nullptr); }
  std::string explain(const std::string& sql) {
    std::string plan;
    run(parse(sql), &plan);
    return plan;
  }

 private:
  std::unordered_map<std::string, Table> tables_;
  static Query parse(const std::string& sql) { Parser ps{tokenize(sql), 0}; return ps.parse_query(); }

  Relation run(const Query& q, std::string* plan) {
    const Table& left = table(q.from);
    bool has_join = !q.join_table.empty();
    const Table* right = has_join ? &table(q.join_table) : nullptr;

    // Columns referenced anywhere (for projection pruning).
    std::unordered_set<std::string> needed;
    for (auto& s : q.select) {
      if (s.star) needed.clear();
      else if (s.agg) { if (s.spec.col != "*") needed.insert(s.spec.col); }
      else needed.insert(s.col);
    }
    bool star = false;
    for (auto& s : q.select) star |= s.star;
    collect_cols(q.where, needed); collect_cols(q.join_on, needed);
    for (auto& g : q.group_by) needed.insert(g);
    for (auto& o : q.order_by) needed.insert(o.col);
    if (star) needed.clear();

    auto side_of = [&](const ExprPtr& e) {
      std::unordered_set<std::string> cs; collect_cols(e, cs);
      bool l = false, r = false;
      for (auto& c : cs) {
        auto dot = c.find('.');
        std::string qual = dot == std::string::npos ? "" : c.substr(0, dot);
        if (qual == q.from_alias || qual == q.from) l = true;
        else if (has_join && (qual == q.join_alias || qual == q.join_table)) r = true;
        else {  // unqualified: resolve by column existence
          if (left.col_index(c) >= 0) l = true;
          else if (right && right->col_index(c) >= 0) r = true;
          else { l = r = true; }
        }
      }
      return std::pair<bool, bool>(l, r);
    };

    // Predicate pushdown: single-side WHERE conjuncts go to that scan.
    std::vector<ExprPtr> lpred, rpred, residual_where;
    std::vector<ExprPtr> conj; conjuncts(q.where, conj);
    for (auto& c : conj) {
      auto [l, r] = side_of(c);
      if (has_join && l && !r) lpred.push_back(c);
      else if (has_join && r && !l) rpred.push_back(c);
      else if (!has_join) lpred.push_back(c);
      else residual_where.push_back(c);
    }
    ExprPtr lp = and_all(lpred), rp = and_all(rpred);

    double lest = left.rows() * estimate_selectivity(lp, left, q.from_alias);
    Relation rel = scan_filter(left, q.from_alias, lp, needed);
    if (plan) {
      std::ostringstream o;
      o << "Scan " << q.from << " as " << q.from_alias << " est_rows=" << (size_t)lest;
      if (lp) o << " filter=" << expr_str(lp);
      o << " cols=" << rel.cols.size() << "/" << left.cols.size() << "\n";
      *plan += o.str();
    }
    if (has_join) {
      double rest = right->rows() * estimate_selectivity(rp, *right, q.join_alias);
      Relation rrel = scan_filter(*right, q.join_alias, rp, needed);
      // Join keys: equality conjuncts of ON; rest is residual.
      std::vector<std::pair<std::string, std::string>> keys;
      std::vector<ExprPtr> on_conj, on_residual;
      conjuncts(q.join_on, on_conj);
      for (auto& c : on_conj) {
        bool ok = false;
        if (c->kind == Expr::Cmp && c->op == "=" &&
            c->a->kind == Expr::Col && c->b->kind == Expr::Col) {
          auto sa = side_of(c->a), sb = side_of(c->b);
          if (sa.first && sb.second) { keys.emplace_back(c->a->op, c->b->op); ok = true; }
          else if (sa.second && sb.first) { keys.emplace_back(c->b->op, c->a->op); ok = true; }
        }
        if (!ok) on_residual.push_back(c);
      }
      if (keys.empty()) throw std::runtime_error("JOIN ON needs at least one equality key");
      bool build_right = rest <= lest;
      if (plan) {
        std::ostringstream o;
        o << "Scan " << q.join_table << " as " << q.join_alias << " est_rows=" << (size_t)rest;
        if (rp) o << " filter=" << expr_str(rp);
        o << " cols=" << rrel.cols.size() << "/" << right->cols.size() << "\n";
        o << "HashJoin build=" << (build_right ? q.join_alias : q.from_alias)
          << " keys=" << keys.size();
        if (!on_residual.empty()) o << " residual=" << expr_str(and_all(on_residual));
        o << "\n";
        *plan += o.str();
      }
      rel = hash_join(rel, rrel, keys, build_right, and_all(on_residual));
      if (!residual_where.empty()) {
        auto sel = filter_selection(and_all(residual_where), rel);
        Relation f;
        for (auto& c : rel.cols) f.cols.push_back(c.gather(sel));
        rel = std::move(f);
        if (plan) *plan += "Filter " + expr_str(and_all(residual_where)) + "\n";
      }
    }

    bool has_agg = !q.group_by.empty();
    for (auto& s : q.select) has_agg |= s.agg;
    if (has_agg) {
      std::vector<AggSpec> aggs;
      for (auto& s : q.select) if (s.agg) aggs.push_back(s.spec);
      rel = hash_aggregate(rel, q.group_by, aggs);
      if (plan) *plan += "HashAggregate groups=" + std::to_string(q.group_by.size()) +
                         " aggs=" + std::to_string(aggs.size()) + "\n";
      // Project in select order (group cols by bare name, aggs by alias).
      std::vector<std::pair<std::string, std::string>> proj;
      for (auto& s : q.select) proj.emplace_back(s.agg ? s.spec.alias : s.col, s.alias);
      rel = project(rel, proj);
    }
    if (q.distinct) {
      rel = distinct_rows(rel);
      if (plan) *plan += "Distinct\n";
    }
    if (!q.order_by.empty() || q.limit) {
      rel = sort_limit(rel, q.order_by, q.limit);
      if (plan) {
        *plan += "Sort";
        if (q.limit) *plan += " limit=" + std::to_string(*q.limit);
        *plan += "\n";
      }
    }
    if (!has_agg && !star) {
      std::vector<std::pair<std::string, std::string>> proj;
      for (auto& s : q.select) proj.emplace_back(s.col, s.alias);
      rel = project(rel, proj);
    } else if (star) {
      for (auto& c : rel.cols) {  // strip qualifiers in output
        auto dot = c.name.rfind('.');
        if (dot != std::string::npos) c.name = c.name.substr(dot + 1);
      }
    }
    return rel;
  }
};

inline std::string render(const Relation& rel) {
  std::ostringstream o;
  for (size_t k = 0; k < rel.cols.size(); k++) o << (k ? " | " : "") << rel.cols[k].name;
  o << "\n";
  for (size_t r = 0; r < rel.rows(); r++) {
    for (size_t k = 0; k < rel.cols.size(); k++)
      o << (k ? " | " : "") << rel.cols[k].get(r).to_string();
    o << "\n";
  }
  return o.str();
}

}  // namespace queryforge
