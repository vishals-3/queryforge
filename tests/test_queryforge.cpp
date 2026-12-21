#include "queryforge/queryforge.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
using namespace queryforge;

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); failures++; } } while (0)
static bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

static Engine make_engine() {
  Table users; users.name = "users";
  users.add_column("id", Type::Int).add_column("name", Type::String).add_column("region", Type::String);
  users.append_row({Value::Int(1), Value::Str("ana"), Value::Str("us")});
  users.append_row({Value::Int(2), Value::Str("bo"), Value::Str("eu")});
  users.append_row({Value::Int(3), Value::Str("cy"), Value::Str("us")});
  Table orders; orders.name = "orders";
  orders.add_column("id", Type::Int).add_column("user_id", Type::Int)
        .add_column("amount", Type::Double).add_column("status", Type::String);
  orders.append_row({Value::Int(10), Value::Int(1), Value::Double(50), Value::Str("paid")});
  orders.append_row({Value::Int(11), Value::Int(1), Value::Double(30), Value::Str("paid")});
  orders.append_row({Value::Int(12), Value::Int(2), Value::Double(20), Value::Str("open")});
  orders.append_row({Value::Int(13), Value::Int(3), Value::Null(Type::Double), Value::Str("paid")});
  orders.append_row({Value::Int(14), Value::Null(), Value::Double(99), Value::Str("paid")});
  Engine e; e.add_table(users); e.add_table(orders);
  return e;
}

int main() {
  Engine e = make_engine();

  // Filter + projection + order + limit
  auto r = e.query("SELECT id, amount FROM orders WHERE status = 'paid' AND amount > 25 ORDER BY amount DESC LIMIT 1");
  CHECK(r.rows() == 1 && r.cols[0].get(0).i == 14);

  // NULL comparison filters out; COUNT(*) vs COUNT(col)
  r = e.query("SELECT COUNT(*) AS n, COUNT(amount) AS na, SUM(amount) AS s FROM orders");
  CHECK(r.rows() == 1 && r.cols[0].get(0).i == 5 && r.cols[1].get(0).i == 4);
  CHECK(near(r.cols[2].get(0).as_double(), 199));

  // Group by with aggregate, order by alias
  r = e.query("SELECT status, COUNT(*) AS n, AVG(amount) AS a FROM orders GROUP BY status ORDER BY status");
  CHECK(r.rows() == 2);
  CHECK(r.cols[0].get(0).s == "open" && r.cols[1].get(0).i == 1);
  CHECK(r.cols[0].get(1).s == "paid" && r.cols[1].get(1).i == 4);
  CHECK(near(r.cols[2].get(1).as_double(), (50 + 30 + 99) / 3.0));

  // Hash join: NULL key never matches; predicate pushdown both sides
  r = e.query("SELECT u.name AS name, SUM(o.amount) AS total FROM users u "
              "JOIN orders o ON o.user_id = u.id WHERE u.region = 'us' AND o.status = 'paid' "
              "GROUP BY u.name ORDER BY total DESC");
  CHECK(r.rows() == 2);  // ana (80), cy (NULL sum)
  CHECK(r.cols[0].get(0).s == "ana" && near(r.cols[1].get(0).as_double(), 80));
  CHECK(r.cols[0].get(1).s == "cy" && r.cols[1].get(1).null);

  // EXPLAIN shows pushdown + build side
  std::string plan = e.explain("SELECT u.name FROM users u JOIN orders o ON o.user_id = u.id "
                               "WHERE u.region = 'us' AND o.amount > 10");
  CHECK(plan.find("filter=(u.region = 'us')") != std::string::npos);
  CHECK(plan.find("filter=(o.amount > 10)") != std::string::npos);
  CHECK(plan.find("HashJoin build=") != std::string::npos);

  // DISTINCT + OR / NOT / arithmetic
  r = e.query("SELECT DISTINCT region FROM users ORDER BY region");
  CHECK(r.rows() == 2 && r.cols[0].get(0).s == "eu");
  r = e.query("SELECT id FROM orders WHERE NOT (status = 'open') AND (amount < 40 OR amount > 90) ORDER BY id");
  CHECK(r.rows() == 2 && r.cols[0].get(0).i == 11 && r.cols[0].get(1).i == 14);

  // MIN/MAX on strings, empty aggregate
  r = e.query("SELECT MIN(name) AS lo, MAX(name) AS hi FROM users");
  CHECK(r.cols[0].get(0).s == "ana" && r.cols[1].get(0).s == "cy");
  r = e.query("SELECT COUNT(*) AS n, SUM(amount) AS s FROM orders WHERE amount > 1000");
  CHECK(r.rows() == 1 && r.cols[0].get(0).i == 0 && r.cols[1].get(0).null);

  // Top-k correctness on larger input
  Table big; big.name = "big";
  big.add_column("k", Type::Int).add_column("v", Type::Int);
  for (int i = 0; i < 10000; i++) big.append_row({Value::Int(i % 10), Value::Int((i * 7919) % 100003)});
  Engine e2; e2.add_table(big);
  r = e2.query("SELECT v FROM big ORDER BY v DESC LIMIT 3");
  CHECK(r.rows() == 3);
  CHECK(r.cols[0].get(0).i >= r.cols[0].get(1).i && r.cols[0].get(1).i >= r.cols[0].get(2).i);
  auto full = e2.query("SELECT v FROM big ORDER BY v DESC");
  CHECK(r.cols[0].get(0).i == full.cols[0].get(0).i);
  r = e2.query("SELECT k, COUNT(*) AS n FROM big GROUP BY k");
  CHECK(r.rows() == 10);
  for (size_t i = 0; i < r.rows(); i++) CHECK(r.cols[1].get(i).i == 1000);

  // HLL NDV sanity
  HyperLogLog h;
  for (int i = 0; i < 50000; i++) h.add_int(i);
  double est = h.estimate();
  CHECK(est > 45000 && est < 55000);

  // Errors are loud
  bool threw = false;
  try { e.query("SELECT nope FROM users"); } catch (const std::exception&) { threw = true; }
  CHECK(threw);

  std::printf(failures ? "%d FAILURES\n" : "all tests passed\n", failures);
  return failures ? 1 : 0;
}
