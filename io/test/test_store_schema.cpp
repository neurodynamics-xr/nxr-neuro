// The object store's schema (io/schema/store.sql, format 103): made on an empty file, its vocabularies seeded, its rules refuse rows that break
// them, and the lookups the store makes (what was made from an object, a ref, an object's names, the operators that take a field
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

  CHECK_EQ(integer(*d.one("PRAGMA user_version"), "user_version"), 103);
  CHECK_EQ(integer(*d.one("SELECT count(*) AS n FROM value_structure"), "n"), 5);
  CHECK_EQ(integer(*d.one("SELECT count(*) AS n FROM family"), "n"), 14);
  CHECK_EQ(integer(*d.one("SELECT layer FROM toolbox WHERE name = 'spectral geometry'"), "layer"), 1);
  CHECK_EQ(integer(*d.one("SELECT bytes FROM dtype WHERE name = 'complex64'"), "bytes"), 8);

  // an imported manifold (a triangle: 3 vertices, 3 edges, 1 face, rank 2) with its cells, primal and dual, and a field on its vertices
  const std::string now = "2026-12-17T00:00:00Z";
  d.execute("INSERT INTO object (id, class, import_source, created_utc) VALUES ('m', 'manifold', '{\"path\":\"t.obj\"}', ?)", {V(now)});
  d.execute("INSERT INTO manifold (object_id, rank) VALUES ('m', 2)");
  d.execute("INSERT INTO cells (manifold_id, degree, dual, n) VALUES ('m', 0, 0, 3), ('m', 1, 0, 3), ('m', 2, 0, 1), ('m', 0, 1, 1), ('m', 1, 1, 3), ('m', 2, 1, 3)");
  // a line (rank 1: 4 vertices, 3 edges)
  d.execute("INSERT INTO object (id, class, import_source, created_utc) VALUES ('l', 'manifold', '{\"path\":\"l\"}', ?)", {V(now)});
  d.execute("INSERT INTO manifold (object_id, rank) VALUES ('l', 1)");
  d.execute("INSERT INTO cells (manifold_id, degree, dual, n) VALUES ('l', 0, 0, 4), ('l', 1, 0, 3), ('l', 0, 1, 3), ('l', 1, 1, 4)");
  d.execute("INSERT INTO object (id, class, import_source, created_utc) VALUES ('f', 'field', '{\"path\":\"f.npy\"}', ?)", {V(now)});
  d.execute("INSERT INTO field (object_id, value_structure, number_system, unit) VALUES ('f', 'ordered_vector_space', 'real', 'mm-1')");
  d.execute("INSERT INTO factor (object_id, position, manifold_id, degree) VALUES ('f', 0, 'm', 0)");
  d.execute("INSERT INTO array (object_id, part, layout, dtype, shape, path) VALUES ('f', 'values', 'dense', 'float32', '[3]', 'source/f')");
  // an operator and a field made by it: the made field names the operator and its input
  d.execute("INSERT INTO object (id, class, import_source, created_utc) VALUES ('op', 'operator', '{\"library\":\"L-E01\"}', ?)", {V(now)});
  d.execute("INSERT INTO operator (object_id, library_id, form, linearity, in_manifold_id, in_degree, in_dual, out_manifold_id, out_degree, out_dual) "
            "VALUES ('op', 'L-E01', 'sparse', 'linear', 'm', 0, 0, 'm', 0, 0)");
  d.tx_begin();
  d.execute("INSERT INTO object (id, class, operator_id, parameters, code_version, output, created_utc) VALUES ('g', 'field', 'op', '{}', '0.5.38', 'y', ?)", {V(now)});
  d.execute("INSERT INTO input (object_id, slot, input_id) VALUES ('g', 'x', 'f')");
  d.tx_commit();
  d.execute("INSERT INTO ref (subject_id, name, object_id, set_utc) VALUES ('', 'laplacian of f', 'g', ?)", {V(now)});

  // the rules
  CHECK(refused(d, "INSERT INTO object (id, class, created_utc) VALUES ('x1', 'field', 'now')"));                                       // neither made nor imported
  CHECK(refused(d, "INSERT INTO object (id, class, operator_id, parameters, code_version, output, import_source, created_utc) "
                   "VALUES ('x2', 'field', 'op', '{}', '1', 'z', '{}', 'now')"));                                                            // both
  CHECK(refused(d, "INSERT INTO object (id, class, operator_id, parameters, code_version, created_utc) VALUES ('x3', 'field', 'op', '{}', '1', 'now')"));   // no output
  CHECK(refused(d, "INSERT INTO object (id, class, import_source, created_utc) VALUES ('x4', 'tensor', '{}', 'now')"));             // not a class
  d.execute("INSERT INTO object (id, class, import_source, created_utc) VALUES ('h', 'field', '{}', 'now')");
  CHECK(refused(d, "INSERT INTO field (object_id, value_structure, number_system, values_in) VALUES ('h', 'group', 'real', 'm')"));   // a group AND a map
  CHECK(refused(d, "INSERT INTO field (object_id) VALUES ('h')"));                                                                     // neither
  CHECK(refused(d, "INSERT INTO field (object_id, value_structure, number_system, bundle) VALUES ('h', 'vector_space', 'real', 'tangent')"));   // no connection
  CHECK(refused(d, "INSERT INTO array (object_id, part, layout, dtype, shape, path) VALUES ('h', 'values', 'csr', 'float32', '[3]', 'p')"));   // csr without nnz
  CHECK(refused(d, "INSERT INTO array (object_id, part, layout, dtype, shape) VALUES ('h', 'values', 'dense', 'float32', '[3]')"));             // dense without a path
  CHECK(refused(d, "INSERT INTO factor (object_id, position, manifold_id, degree) VALUES ('h', 0, 'nowhere', 0)"));                         // no such manifold
  // a degree is a set of cells the manifold has: degree 2 on a line (rank 1) is refused, on a surface it is accepted
  CHECK(refused(d, "INSERT INTO factor (object_id, position, manifold_id, degree) VALUES ('h', 0, 'l', 2)"));
  CHECK(!refused(d, "INSERT INTO factor (object_id, position, manifold_id, degree) VALUES ('h', 0, 'm', 2)"));
  d.execute("INSERT INTO object (id, class, import_source, created_utc) VALUES ('op2', 'operator', '{}', 'now'), ('op3', 'operator', '{}', 'now')");
  CHECK(refused(d, "INSERT INTO operator (object_id, form, linearity, in_manifold_id, in_degree, in_dual) VALUES ('op2', 'sparse', 'linear', 'l', 2, 0)"));
  CHECK(refused(d, "INSERT INTO operator (object_id, form, linearity, out_manifold_id, out_degree, out_dual) VALUES ('op2', 'sparse', 'linear', 'l', 2, 0)"));
  CHECK(refused(d, "INSERT INTO operator (object_id, form, linearity, in_manifold_id, in_degree) VALUES ('op2', 'sparse', 'linear', 'm', 0)"));   // a degree without its side
  CHECK(!refused(d, "INSERT INTO operator (object_id, form, linearity, in_manifold_id, in_degree, in_dual, out_manifold_id, out_degree, out_dual) "
                    "VALUES ('op2', 'sparse', 'linear', 'm', 2, 0, 'l', 1, 1)"));
  CHECK(!refused(d, "INSERT INTO operator (object_id, form, linearity) VALUES ('op3', 'operation', 'general')"));   // any manifold: no ends

  // every lookup through an index
  CHECK(indexed(d, "SELECT object_id FROM input WHERE input_id = ?", {V("f")}));
  CHECK(indexed(d, "SELECT slot, input_id FROM input WHERE object_id = ?", {V("g")}));
  CHECK(indexed(d, "SELECT object_id FROM manifold WHERE rank = ?", {V(2)}));
  CHECK(indexed(d, "SELECT n FROM cells WHERE manifold_id = ?", {V("m")}));
  CHECK(indexed(d, "SELECT object_id FROM ref WHERE subject_id = ? AND acquisition_id = ? AND name = ?", {V(""), V(""), V("laplacian of f")}));
  CHECK(indexed(d, "SELECT name FROM ref WHERE object_id = ?", {V("g")}));
  CHECK(indexed(d, "SELECT object_id FROM operator WHERE in_manifold_id = ?", {V("m")}));
  CHECK(indexed(d, "SELECT object_id FROM factor WHERE manifold_id = ? AND degree = ? AND dual = 0", {V("m"), V(0)}));
  CHECK(indexed(d, "SELECT object_id FROM operator WHERE library_id = ?", {V("L-E01")}));
  CHECK_EQ(text(*d.one("SELECT object_id FROM input WHERE input_id = 'f'"), "object_id"), std::string("g"));

  d.close();
  fs::remove_all(dir);
  return nxrtest::finish("test_store_schema");
}
