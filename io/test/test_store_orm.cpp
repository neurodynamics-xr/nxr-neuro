// The object store's ORM (nxr/io/store/orm.h, generated from store.sql): every lookup uses its index (no scan); typed rows read back what was kept;
// the derived attributes (a manifold's kind, a field's domain) come from the schema's views. Synthetic only.
#include <unistd.h>

#include <cstdio>
#include <filesystem>

#include "check.h"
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
  const auto kind = [&](const std::string& id) { return orm::manifold_attributes_of(db, id)->kind.value_or(""); };
  CHECK(kind(pts) == "points" && kind(t) == "line" && kind(fibre) == "curve" && kind(net) == "graph" && kind(cortex) == "surface" && kind(tet) == "tetrahedral");
  CHECK(orm::manifold_attributes_of(db, cortex)->rank == 2);

  // domains: one factor (its kind), image, volume, product
  const auto domain = [&](const std::string& id) { return orm::field_attributes_of(db, id)->domain.value_or(""); };
  const std::string thickness = s.keep(field("thickness", {cortex}));
  const std::string slice = s.keep(field("slice", {x, y}));
  const std::string mri = s.keep(field("mri", {x, y, z}));
  const std::string recording = s.keep(field("recording", {pts, t}));
  CHECK(domain(thickness) == "surface" && domain(slice) == "image" && domain(mri) == "volume" && domain(recording) == "product");
  CHECK(orm::field_attributes_of(db, mri)->n_factors == 3);

  // selections by their convenience kind: a stored members array (indices), a made one (its maker's type, though it has an analytic members row), a member of a map field
  {
    ObjectRecord picked;
    picked.cls = "selection";
    picked.source = ImportSource{"picked", 1, 1, "test", "1"};
    picked.factors = {Json{{"position", 0}, {"manifold_id", pts}, {"degree", 0}}};
    picked.arrays = {Json{{"part", "members"}, {"layout", "dense"}, {"dtype", "int64"}, {"shape", {2}}, {"path", "picked"}}};
    ObjectRecord tiles;
    tiles.cls = "selection";
    tiles.derivation = Derivation{*s.resolve(RefScope{"", ""}, "L-S04"), {{"on", {t}}}, Json{{"type", "spans"}, {"n_members", 3}}, "test"};
    tiles.output = "selection";
    tiles.factors = {Json{{"position", 0}, {"manifold_id", t}, {"degree", 1}}};
    tiles.arrays = {Json{{"part", "members"}, {"layout", "analytic"}, {"shape", {3}}}};
    ObjectRecord regions;
    regions.cls = "manifold";
    regions.source = ImportSource{"regions", 1, 1, "test", "1"};
    regions.type = Json{{"n0", 2}};
    regions.labels = {Json{{"point", 0}, {"code", 7}, {"name", "left"}}, Json{{"point", 1}, {"code", 9}, {"name", "right"}, {"colour", {1, 0, 0}}}};
    const std::string regions_id = s.keep(regions);
    const std::string sides = s.keep(field("sides", {pts}, Json{{"values_in", regions_id}}));
    ObjectRecord right;
    right.cls = "selection";
    right.source = ImportSource{"sides#right", 1, 1, "test", "1"};
    right.factors = {Json{{"position", 0}, {"manifold_id", pts}, {"degree", 0}}};
    right.type = Json{{"map_field", sides}, {"point", 1}};
    const auto sel = [&](const std::string& id) { return *orm::selection_attributes_of(db, id); };
    CHECK(sel(s.keep(picked)).kind == std::optional<std::string>("indices") && sel(picked.id()).n_elements == 2);
    CHECK(sel(s.keep(tiles)).kind == std::optional<std::string>("spans") && sel(tiles.id()).n_members == 3 && sel(tiles.id()).degree == 1);
    CHECK(sel(s.keep(right)).kind == std::optional<std::string>("member") && sel(right.id()).map_field == std::optional<std::string>(sides));
    // a region by its name; the labels come back with the manifold
    const auto found = orm::point_label_name(db, std::string("right"));
    CHECK(found.size() == 1 && found[0].manifold_id == regions_id && found[0].point == 1 && found[0].code == 9);
    CHECK(s.object(regions_id)->labels.size() == 2 && s.object(regions_id)->labels[1]["colour"] == Json::array({1, 0, 0}));
  }

  // the operations library is in every store: an operator per row, found by its library id, with its toolbox's layer
  const auto laplacian = orm::operator_library(db, std::string("L-E01"));
  CHECK(laplacian.size() == 1 && laplacian[0].linearity == "linear" && laplacian[0].toolbox == std::optional<std::string>("exterior calculus"));
  const auto placed = orm::operator_attributes_of(db, laplacian[0].object_id);
  CHECK(placed && placed->layer == 1 && placed->family == std::optional<std::string>("endomorphism"));
  CHECK(s.resolve(RefScope{"", ""}, "L-B01").has_value());
  CHECK_EQ(integer(*db.one("SELECT count(*) AS n FROM operator_type WHERE library_id IS NOT NULL"), "n"),
           static_cast<std::int64_t>(operations_library().operators.size()));
  CHECK(operations_library().operators.size() > 100);
  // the same library gives the same operator ids in every store
  {
    ObjectStore other = ObjectStore::create(dir / "other.sqlite");
    CHECK(orm::operator_library(other.database(), std::string("L-E01"))[0].object_id == laplacian[0].object_id);
    other.close();
  }

  // typed rows and lookups: what lives on a manifold, the object's row, a ref
  CHECK(orm::factor_on(db, cortex).size() == 1 && orm::factor_on(db, cortex)[0].object_id == thickness);
  CHECK(orm::object_key(db, mri)->class_ == "field");
  CHECK(orm::manifold_type_key(db, t)->n1 == 9);
  s.close();
  fs::remove_all(dir);
  return nxrtest::finish("test_store_orm");
}
