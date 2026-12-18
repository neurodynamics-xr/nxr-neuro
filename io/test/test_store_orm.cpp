// The object store's ORM (nxr/io/store/orm.h, generated from store.sql): every lookup uses its index (no scan); typed rows read back what was kept;
// the derived attributes (a manifold's kind, a field's domain) are the classes' computed properties (properties_of). Synthetic only.
#include <unistd.h>

#include <cstdio>
#include <filesystem>

#include "check.h"
#include "nxr/io/classes/object_properties.h"
#include "nxr/io/object_store.h"
#include "nxr/io/store/orm.h"

using namespace nxr::io;
namespace fs = std::filesystem;

namespace {
ObjectRecord manifold(const std::string& path, Json type, std::vector<Json> arrays = {}) {
  ObjectRecord r;
  r.cls = "manifold";
  r.source = ImportSource{path, 1, 1, "test", "1"};
  r.type = std::move(type);
  r.arrays = std::move(arrays);
  return r;
}
ObjectRecord field(const std::string& path, std::vector<std::string> on, Json type = Json{{"value_structure", "ordered_vector_space"}, {"number_system", "real"}}) {
  ObjectRecord r;
  r.cls = "field";
  r.source = ImportSource{path, 1, 1, "test", "1"};
  r.type = std::move(type);
  for (std::size_t k = 0; k < on.size(); ++k) r.factors.push_back(Json{{"position", static_cast<std::int64_t>(k)}, {"manifold_id", on[k]}, {"degree", 0}});
  return r;
}
}  // namespace

int main() {
  const fs::path dir = fs::temp_directory_path() / ("nxr_store_orm_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);
  ObjectStore s = ObjectStore::create(dir / "store.sqlite");
  const Database& db = s.database();

  // every generated lookup uses an index or a primary key: none scans a table
  for (const auto& l : orm::lookups()) {
    std::vector<Value> params(static_cast<std::size_t>(l.n_params), Value(std::string("x")));
    bool scans = false;
    for (const auto& row : db.all(std::string("EXPLAIN QUERY PLAN ") + l.sql, params)) {
      const std::string detail = text(row, "detail");
      if (detail.rfind("SCAN", 0) == 0) { std::printf("  %s scans: %s\n", l.name, detail.c_str()); scans = true; }
    }
    CHECK(!scans);
  }

  // kinds: points, line, curve, graph, surface, tetrahedral
  const std::string pts = s.keep(manifold("pts", Json{{"n0", 4}}));
  const std::string t = s.keep(manifold("t", Json{{"n0", 10}, {"n1", 9}}));
  const std::string x = s.keep(manifold("x", Json{{"n0", 5}, {"n1", 4}})), y = s.keep(manifold("y", Json{{"n0", 6}, {"n1", 5}})),
                    z = s.keep(manifold("z", Json{{"n0", 7}, {"n1", 6}}));
  const std::string fibre = s.keep(manifold("fibre", Json{{"n0", 3}, {"n1", 2}}));
  s.keep(field("fibre positions", {fibre}, Json{{"value_structure", "torsor"}, {"number_system", "real"}, {"n_components", 3}}));
  const std::string net = s.keep(manifold("net", Json{{"n0", 3}, {"n1", 3}},
                                          {Json{{"part", "cells_1"}, {"layout", "dense"}, {"dtype", "int32"}, {"shape", {3, 2}}, {"path", "net/edges"}}}));
  const std::string cortex = s.keep(manifold("cortex", Json{{"n0", 4}, {"n1", 5}, {"n2", 2}}));
  const std::string tet = s.keep(manifold("tet", Json{{"n0", 4}, {"n1", 6}, {"n2", 4}, {"n3", 1}}));
  const auto kind = [&](const std::string& id) { return classes::properties_of(db, id)["kind"].get<std::string>(); };
  CHECK(kind(pts) == "points" && kind(t) == "line" && kind(fibre) == "curve" && kind(net) == "graph" && kind(cortex) == "surface" && kind(tet) == "volume");
  CHECK(classes::properties_of(db, tet)["topology_kind"] == "simplicial");   // a volume meshed by tetrahedra, not a lattice
  CHECK(classes::properties_of(db, cortex)["rank"] == 2);

  // domains: one factor (its kind), image, volume, product
  const auto domain = [&](const std::string& id) { return classes::properties_of(db, id)["domain"].get<std::string>(); };
  const std::string thickness = s.keep(field("thickness", {cortex}));
  const std::string slice = s.keep(field("slice", {x, y}));
  const std::string mri = s.keep(field("mri", {x, y, z}));
  const std::string recording = s.keep(field("recording", {pts, t}));
  CHECK(domain(thickness) == "surface" && domain(slice) == "image" && domain(mri) == "volume" && domain(recording) == "product");
  CHECK(classes::properties_of(db, mri)["n_factors"] == 3);

  // selections: a threshold on a field, kept by its value side. A stored pick (cells), a cut around centres at extents (centres), a field's value set
  // with its code read in a lookup table (values); a manifold's grid; a factor read at a grid level
  {
    ObjectRecord picked;
    picked.cls = "selection";
    picked.source = ImportSource{"picked", 1, 1, "test", "1"};
    picked.factors = {Json{{"position", 0}, {"manifold_id", pts}, {"degree", 0}}};
    picked.arrays = {Json{{"part", "members"}, {"layout", "dense"}, {"dtype", "int64"}, {"shape", {2}}, {"path", "picked"}}};
    ObjectRecord around;
    around.cls = "selection";
    around.derivation = Derivation{library_operator("L-S05").id(), {{"on", {t}}},
                                   Json{{"function", "distance"}, {"centres", {1.5, 4.0}}, {"extents", {0.5, 0.25}}, {"unit", "s"}}, "test"};
    around.output = "selection";
    around.factors = {Json{{"position", 0}, {"manifold_id", t}, {"degree", 1}, {"level", 2}}};
    ObjectRecord lookup;
    lookup.cls = "manifold";
    lookup.source = ImportSource{"lookup", 1, 1, "test", "1"};
    lookup.type = Json{{"n0", 2}};
    lookup.labels = {Json{{"point", 0}, {"code", 7}, {"name", "left"}}, Json{{"point", 1}, {"code", 9}, {"name", "right"}, {"colour", {1, 0, 0}}}};
    const std::string lookup_id = s.keep(lookup);
    const std::string sides = s.keep(field("sides", {pts}, Json{{"values_in", lookup_id}}));
    ObjectRecord right;
    right.cls = "selection";
    right.derivation = Derivation{library_operator("L-S05").id(), {{"field", {sides}}}, Json{{"values", {9}}}, "test"};
    right.output = "selection";
    right.factors = {Json{{"position", 0}, {"manifold_id", pts}, {"degree", 0}}};
    right.type = Json{{"code", 9}, {"lookup", lookup_id}};
    const auto sel = [&](const std::string& id) { return classes::properties_of(db, id); };
    CHECK(sel(s.keep(picked))["kind"] == "cells" && sel(picked.id())["n_elements"] == 2);
    CHECK(sel(s.keep(around))["kind"] == "centres" && sel(around.id())["n_centres"] == 2 && sel(around.id())["level"] == 2);
    CHECK(sel(s.keep(right))["kind"] == "values" && sel(right.id())["code"] == 9);
    // the selections of a category, through its lookup table; a code by its name
    const auto coded = orm::selection_code(db, std::optional<std::string>(lookup_id), std::optional<std::int64_t>(9));
    CHECK(coded.size() == 1 && coded[0].object_id == right.id());
    const auto found = orm::point_label_name(db, std::string("right"));
    CHECK(found.size() == 1 && found[0].manifold_id == lookup_id && found[0].point == 1 && found[0].code == 9);
    CHECK(s.object(lookup_id)->labels.size() == 2 && s.object(lookup_id)->labels[1]["colour"] == Json::array({1, 0, 0}));
    // a grid on a manifold, read back with it
    ObjectRecord tiled;
    tiled.cls = "manifold";
    tiled.source = ImportSource{"tiled", 1, 1, "test", "1"};
    tiled.type = Json{{"n0", 8}};
    tiled.grid = Json{{"kind", "dyadic"}, {"depth", 3}, {"parameters", Json{{"pieces", 1}}}};
    const std::string tiled_id = s.keep(tiled);
    CHECK(s.object(tiled_id)->grid["depth"] == 3 && s.object(tiled_id)->grid["parameters"]["pieces"] == 1);
  }

  // THE OPERATIONS LIBRARY is the code's: every connection reads its declarations (no object id); a store holds an operator only when an object it
  // keeps was made by it (the selections above, by L-S05), never the whole library
  CHECK(operations_library().operations.size() > 100);
  const auto threshold = orm::operator_library(db, std::string("L-S05"));
  CHECK(threshold.size() == 1 && threshold[0].object_id == library_operator("L-S05").id());
  const Json placed = classes::properties_of(db, threshold[0].object_id);
  CHECK(placed["toolbox"] == "grids and selections" && placed["layer"] == 1 && placed["library_id"] == "L-S05");
  CHECK(orm::operator_library(db, std::string("L-E01")).empty());   // no object here was made by it
  {
    ObjectStore other = ObjectStore::create(dir / "other.sqlite");   // a new store holds no operator at all
    CHECK_EQ(integer(*other.database().one("SELECT count(*) AS n FROM object WHERE class = 'operator'"), "n"), std::int64_t(0));
    other.close();
  }

  // typed rows and lookups: what lives on a manifold, the object's row, a ref
  CHECK(orm::factor_on(db, cortex).size() == 1 && orm::factor_on(db, cortex)[0].object_id == thickness);
  CHECK(orm::object_key(db, mri)->class_ == "field");
  CHECK(orm::cells_key(db, t, 1, 0)->n == 9 && orm::cells_key(db, t, 0, 1)->n == 9 && orm::manifold_key(db, t)->rank == 1);
  s.close();
  fs::remove_all(dir);
  return nxrtest::finish("test_store_orm");
}
