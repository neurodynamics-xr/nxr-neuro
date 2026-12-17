// THE QUERY LAYER of the object store: conditions written on the mapped classes' columns become SQL, run on the store, and come back as typed rows.
//   query<orm::Manifold>(db).filter(orm::Manifold::col::rank < 1).all()
// gives every manifold of rank 0 as {object, own}: its base row (orm::Object) and its class row (orm::Manifold). A class table (manifold, field,
// selection, operator) is always read with its base row, so a condition may name either (`orm::Object::col::derivation_id.is_null()`: imported).
// The columns (`orm::<Table>::col::<column>`) are generated with the rows (tools/gen_store_orm.py); values are always bound, never spliced into the SQL.
#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "nxr/io/database.h"
#include "nxr/io/store/column.h"
#include "nxr/io/store/orm.h"

namespace nxr::io::orm {

// a row of a class table with its base row
template <class Own>
struct Entity {
  Object object;
  Own own;
};

template <class T>
struct is_entity : std::false_type {};
template <class Own>
struct is_entity<Entity<Own>> : std::true_type {};

namespace detail {
template <class Own>
constexpr bool is_class_table() {
  const std::string_view t = Own::table;
  return t == "manifold" || t == "field" || t == "selection" || t == "operator";
}
}  // namespace detail

// A QUERY of one table's rows: filter (several are joined by AND), order_by, limit; `all`, `first`, `count` run it. A class table's rows come with
// their base rows (Entity<Own>); any other table's as its row type.
template <class Own>
class Query {
 public:
  using Result = std::conditional_t<detail::is_class_table<Own>(), Entity<Own>, Own>;
  explicit Query(const Database& db) : db_(&db) {}
  Query& filter(Expr e) {
    where_.push_back(std::move(e));
    return *this;
  }
  template <class T>
  Query& order_by(const Column<T>& c, bool ascending = true) {
    order_.push_back(c.sql() + (ascending ? " ASC" : " DESC"));
    return *this;
  }
  Query& limit(std::int64_t n) {
    limit_ = n;
    return *this;
  }
  std::vector<Result> all() const {
    std::vector<Result> out;
    for (const auto& r : db_->all(select("*"), values())) out.push_back(make(r));
    return out;
  }
  std::optional<Result> first() const {
    Query q = *this;
    q.limit_ = 1;
    auto rows = q.all();
    return rows.empty() ? std::nullopt : std::optional<Result>(std::move(rows.front()));
  }
  std::int64_t count() const { return integer(*db_->one(select("count(*) AS n"), values()), "n"); }
  // the SQL it runs (for a reader, and for EXPLAIN QUERY PLAN in a test)
  std::string sql() const { return select("*"); }
  std::vector<Value> values() const {
    std::vector<Value> v;
    for (const auto& e : where_) v.insert(v.end(), e.values.begin(), e.values.end());
    return v;
  }

 private:
  std::string select(const std::string& what) const {
    std::string s = "SELECT " + (what == "*" && detail::is_class_table<Own>() ? std::string("object.*, ") + Own::table + ".*" : what) + " FROM ";
    s += detail::is_class_table<Own>() ? std::string("object JOIN ") + Own::table + " ON " + Own::table + ".object_id = object.id" : std::string(Own::table);
    for (std::size_t k = 0; k < where_.size(); ++k) s += (k ? " AND " : " WHERE ") + where_[k].sql;
    for (std::size_t k = 0; k < order_.size(); ++k) s += (k ? ", " : " ORDER BY ") + order_[k];
    if (limit_) s += " LIMIT " + std::to_string(*limit_);
    return s;
  }
  static Result make(const Row& r) {
    if constexpr (detail::is_class_table<Own>()) return Result{Object::from_row(r), Own::from_row(r)};
    else return Own::from_row(r);
  }
  const Database* db_;
  std::vector<Expr> where_;
  std::vector<std::string> order_;
  std::optional<std::int64_t> limit_;
};

template <class Own>
Query<Own> query(const Database& db) { return Query<Own>(db); }

}  // namespace nxr::io::orm
