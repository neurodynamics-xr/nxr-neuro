// The object store's schema (io/schema/store.sql, format 100): made on an empty file, its vocabularies seeded, its rules refuse rows that break
// them, and the lookups the store makes (reuse by derivation, what was made from an object, a ref, an object's names, the operators that take a field
// on a manifold, what lives on a manifold) each use an index, never a scan of a table. Synthetic only.
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <sstream>

#include "check.h"
#include "nxr/io.h"

using namespace nxr::io;
namespace fs = std::filesystem;

namespace {
std::string store_sql() {
  std::ifstream in(std::string(NXR_IO_SCHEMA_DIR) + "/store.sql");
  std::stringstream s;
  s << in.rdbuf();
  return s.str();
}
bool refused(Database& d, const std::string& sql, const std::vector<Value>& params = {}) {
  try { d.execute(sql, params); return false; } catch (const Error&) { return true; }
}
// the plan of a query: true when no step scans a whole table
bool indexed(Database& d, const std::string& sql, const std::vector<Value>& params) {
  for (const auto& row : d.all("EXPLAIN QUERY PLAN " + sql, params)) {
    const std::string detail = text(row, "detail");
    if (detail.rfind("SCAN", 0) == 0) { std::printf("  scan: %s :: %s\n", sql.c_str(), detail.c_str()); return false; }
  }
  return true;
}
}  // namespace

int main() {
  const fs::path dir = fs::temp_directory_path() / ("nxr_store_schema_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);
  Database d = Database::open_plain(dir / "store.sqlite", true);
  d.exec_script(store_sql());

  CHECK_EQ(integer(*d.one("PRAGMA user_version"), "user_version"), 100);
  CHECK_EQ(integer(*d.one("SELECT count(*) AS n FROM value_structure"), "n"), 5);
  CHECK_EQ(integer(*d.one("SELECT count(*) AS n FROM family"), "n"), 14);
  CHECK_EQ(integer(*d.one("SELECT layer FROM toolbox WHERE name = 'spectral geometry'"), "layer"), 1);
  CHECK_EQ(integer(*d.one("SELECT bytes FROM dtype WHERE name = 'complex64'"), "bytes"), 8);

  // an imported manifold (a triangle: 3 vertices, 3 edges, 1 face) and a field on its vertices
  const std::string now = "2026-12-17T00:00:00Z";
  d.execute("INSERT INTO object (id, class, import_source, created_utc) VALUES ('m', 'manifold', '{\"path\":\"t.obj\"}', ?)", {V(now)});
  d.execute("INSERT INTO manifold_type (object_id, n0, n1, n2) VALUES ('m', 3, 3, 1)");
  d.execute("INSERT INTO object (id, class, import_source, created_utc) VALUES ('f', 'field', '{\"path\":\"f.npy\"}', ?)", {V(now)});
  d.execute("INSERT INTO field_type (object_id, value_structure, number_system, unit) VALUES ('f', 'ordered_vector_space', 'real', 'mm-1')");
  d.execute("INSERT INTO factor (object_id, position, manifold_id, degree) VALUES ('f', 0, 'm', 0)");
  d.execute("INSERT INTO array (object_id, part, layout, dtype, shape, path) VALUES ('f', 'values', 'dense', 'float32', '[3]', 'source/f')");
  // an operator and a field made by it: the derivation names both
  d.execute("INSERT INTO object (id, class, import_source, created_utc) VALUES ('op', 'operator', '{\"library\":\"L-E01\"}', ?)", {V(now)});
  d.execute("INSERT INTO operator_type (object_id, library_id, form, family, toolbox, linearity) VALUES ('op', 'L-E01', 'sparse', 'endomorphism', 'exterior calculus', 'linear')");
  d.execute("INSERT INTO slot (operator_id, direction, position, name, class, manifold_id, degree) VALUES ('op', 'in', 0, 'x', 'field', 'm', 0)");
  d.execute("INSERT INTO slot (operator_id, direction, position, name, class, manifold_id, degree) VALUES ('op', 'out', 0, 'y', 'field', 'm', 0)");
  d.tx_begin();
  d.execute("INSERT INTO object (id, class, derivation_id, output, created_utc) VALUES ('g', 'field', 'dg', 'y', ?)", {V(now)});
  d.execute("INSERT INTO derivation (id, operator_id, parameters, code_version) VALUES ('dg', 'op', '{}', '0.5.38')");
  d.execute("INSERT INTO derivation_input (derivation_id, slot, object_id) VALUES ('dg', 'x', 'f')");
  d.tx_commit();
  d.execute("INSERT INTO ref (subject_id, name, object_id, set_utc) VALUES ('', 'laplacian of f', 'g', ?)", {V(now)});

  // the rules
  CHECK(refused(d, "INSERT INTO object (id, class, created_utc) VALUES ('x1', 'field', 'now')"));                                       // neither made nor imported
  CHECK(refused(d, "INSERT INTO object (id, class, derivation_id, output, import_source, created_utc) VALUES ('x2', 'field', 'dg', 'z', '{}', 'now')"));   // both
  CHECK(refused(d, "INSERT INTO object (id, class, derivation_id, output, created_utc) VALUES ('x3', 'field', 'dg', 'y', 'now')"));  // the same output made twice
  CHECK(refused(d, "INSERT INTO object (id, class, import_source, created_utc) VALUES ('x4', 'tensor', '{}', 'now')"));             // not a class
  d.execute("INSERT INTO object (id, class, import_source, created_utc) VALUES ('h', 'field', '{}', 'now')");
  CHECK(refused(d, "INSERT INTO field_type (object_id, value_structure, number_system, values_in) VALUES ('h', 'group', 'real', 'm')"));   // a group AND a map
  CHECK(refused(d, "INSERT INTO field_type (object_id) VALUES ('h')"));                                                                     // neither
  CHECK(refused(d, "INSERT INTO field_type (object_id, value_structure, number_system, bundle) VALUES ('h', 'vector_space', 'real', 'tangent')"));   // no connection
  CHECK(refused(d, "INSERT INTO manifold_type (object_id, n0, n2) VALUES ('h', 3, 1)"));                                                    // faces without edges
  CHECK(refused(d, "INSERT INTO array (object_id, part, layout, dtype, shape, path) VALUES ('h', 'values', 'csr', 'float32', '[3]', 'p')"));   // csr without nnz
  CHECK(refused(d, "INSERT INTO array (object_id, part, layout, dtype, shape) VALUES ('h', 'values', 'dense', 'float32', '[3]')"));             // dense without a path
  CHECK(refused(d, "INSERT INTO factor (object_id, position, manifold_id, degree) VALUES ('h', 0, 'nowhere', 0)"));                         // no such manifold

  // every lookup through an index
  CHECK(indexed(d, "SELECT id FROM object WHERE derivation_id = ? AND output = ?", {V("dg"), V("y")}));
  CHECK(indexed(d, "SELECT derivation_id FROM derivation_input WHERE object_id = ?", {V("f")}));
  CHECK(indexed(d, "SELECT object_id FROM ref WHERE subject_id = ? AND acquisition_id = ? AND name = ?", {V(""), V(""), V("laplacian of f")}));
  CHECK(indexed(d, "SELECT name FROM ref WHERE object_id = ?", {V("g")}));
  CHECK(indexed(d, "SELECT operator_id FROM slot WHERE direction = 'in' AND manifold_id = ?", {V("m")}));
  CHECK(indexed(d, "SELECT object_id FROM factor WHERE manifold_id = ? AND degree = ? AND dual = 0", {V("m"), V(0)}));
  CHECK(indexed(d, "SELECT object_id FROM operator_type WHERE library_id = ?", {V("L-E01")}));
  CHECK_EQ(text(*d.one("SELECT o.id FROM object o JOIN derivation_input i ON i.derivation_id = o.derivation_id WHERE i.object_id = 'f'"), "id"), std::string("g"));

  d.close();
  fs::remove_all(dir);
  return nxrtest::finish("test_store_schema");
}
