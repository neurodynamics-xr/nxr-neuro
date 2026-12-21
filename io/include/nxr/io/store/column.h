// A COLUMN of the object store's tables, for conditions written on the mapped classes (`orm::Manifold::col::rank < 1`): an Expr is the condition's SQL
// with ? for each value, and the values it binds (never spliced into the SQL). Included by the generated rows (orm.h); queries: query.h.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "nxr/io/database.h"

namespace nxr::io::orm {

// a condition: its SQL (with ? for each value) and the values it binds
struct Expr {
  std::string sql;
  std::vector<Value> values;
};
inline Expr operator&&(Expr a, Expr b) {
  a.sql = "(" + a.sql + " AND " + b.sql + ")";
  a.values.insert(a.values.end(), b.values.begin(), b.values.end());
  return a;
}
inline Expr operator||(Expr a, Expr b) {
  a.sql = "(" + a.sql + " OR " + b.sql + ")";
  a.values.insert(a.values.end(), b.values.begin(), b.values.end());
  return a;
}
inline Expr operator!(Expr a) {
  a.sql = "NOT (" + a.sql + ")";
  return a;
}

// a column of a table, typed by what it holds (std::int64_t, double or std::string)
template <class T>
struct Column {
  const char* table;
  const char* name;
  std::string sql() const { return std::string(table) + "." + name; }
  Expr compare(const char* op, const T& v) const { return {sql() + " " + op + " ?", {Value(v)}}; }
  Expr operator==(const T& v) const { return compare("=", v); }
  Expr operator!=(const T& v) const { return compare("<>", v); }
  Expr operator<(const T& v) const { return compare("<", v); }
  Expr operator<=(const T& v) const { return compare("<=", v); }
  Expr operator>(const T& v) const { return compare(">", v); }
  Expr operator>=(const T& v) const { return compare(">=", v); }
  Expr is_null() const { return {sql() + " IS NULL", {}}; }
  Expr is_not_null() const { return {sql() + " IS NOT NULL", {}}; }
  Expr in(const std::vector<T>& vs) const {
    Expr e{sql() + " IN (", {}};
    for (std::size_t k = 0; k < vs.size(); ++k) {
      e.sql += k ? ", ?" : "?";
      e.values.push_back(Value(vs[k]));
    }
    e.sql += vs.empty() ? "NULL)" : ")";
    return e;
  }
};
}  // namespace nxr::io::orm
