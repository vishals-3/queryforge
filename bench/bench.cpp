#include "queryforge/queryforge.hpp"
#include <chrono>
#include <cstdio>
#include <random>
using namespace queryforge;
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

int main() {
  const int N = 1000000, U = 50000;
  std::mt19937_64 rng(7);
  Table orders; orders.name = "orders";
  orders.add_column("id", Type::Int).add_column("user_id", Type::Int)
        .add_column("amount", Type::Double).add_column("status", Type::String)
        .add_column("region", Type::String);
  struct Row { int64_t user; double amount; int status; int region; };
  std::vector<Row> rows; rows.reserve(N);
  const char* statuses[] = {"paid", "open", "refunded", "pending"};
  const char* regions[] = {"us", "eu", "apac", "latam"};
  for (int i = 0; i < N; i++) {
    Row r{(int64_t)(rng() % U), (double)(rng() % 100000) / 100.0, (int)(rng() % 4), (int)(rng() % 4)};
    rows.push_back(r);
    orders.append_row({Value::Int(i), Value::Int(r.user), Value::Double(r.amount),
                       Value::Str(statuses[r.status]), Value::Str(regions[r.region])});
  }
  Table users; users.name = "users";
  users.add_column("id", Type::Int).add_column("tier", Type::String);
  for (int i = 0; i < U; i++)
    users.append_row({Value::Int(i), Value::Str(i % 5 == 0 ? "pro" : "free")});
  Engine e; e.add_table(orders); e.add_table(users);

  auto bench = [&](const char* name, auto&& fn) {
    auto t0 = Clock::now(); auto out = fn(); auto t1 = Clock::now();
    std::printf("%-42s %8.2f ms  (%s)\n", name, ms(t0, t1), out.c_str());
  };

  bench("filter+group by region (1M rows)", [&] {
    auto r = e.query("SELECT region, COUNT(*) AS n, SUM(amount) AS s FROM orders "
                     "WHERE status = 'paid' AND amount > 100 GROUP BY region");
    return std::to_string(r.rows()) + " groups";
  });
  bench("hand-written specialized loop (lower bound)", [&] {
    double sums[4] = {}; int64_t ns[4] = {};
    for (auto& r : rows) if (r.status == 0 && r.amount > 100) { sums[r.region] += r.amount; ns[r.region]++; }
    return std::to_string(ns[0] + ns[1] + ns[2] + ns[3]) + " matched";
  });
  bench("row-at-a-time interpreter, same query", [&] {
    // Baseline: per-row expression eval + Value keys, no vectorization.
    auto idx = col_index_map(orders);
    Parser ps{tokenize("SELECT region FROM orders WHERE status = 'paid' AND amount > 100"), 0};
    Query q = ps.parse_query();
    std::unordered_map<std::string, double> sums;
    for (size_t r = 0; r < orders.rows(); r++) {
      Value v = eval_row(q.where, orders, r, idx);
      if (!v.null && v.i) sums[orders.cols[4].get(r).s] += orders.cols[2].get(r).as_double();
    }
    return std::to_string(sums.size()) + " groups";
  });
  bench("hash join orders x users + group by tier", [&] {
    auto r = e.query("SELECT u.tier AS tier, COUNT(*) AS n, SUM(o.amount) AS s FROM orders o "
                     "JOIN users u ON o.user_id = u.id WHERE o.status = 'paid' GROUP BY u.tier");
    return std::to_string(r.rows()) + " groups";
  });
  bench("top-10 by amount", [&] {
    auto r = e.query("SELECT id, amount FROM orders ORDER BY amount DESC LIMIT 10");
    return "max=" + r.cols[1].get(0).to_string();
  });
  bench("group by user_id (50k groups)", [&] {
    auto r = e.query("SELECT user_id, SUM(amount) AS s FROM orders GROUP BY user_id");
    return std::to_string(r.rows()) + " groups";
  });
  std::printf("\n%s", e.explain("SELECT u.tier AS tier, SUM(o.amount) AS s FROM orders o "
                                "JOIN users u ON o.user_id = u.id WHERE o.status = 'paid' "
                                "AND u.tier = 'pro' GROUP BY u.tier").c_str());
  return 0;
}
