// A schema-56 package's manifolds and fields as the object store's records (nxr/io/store_from_56.h): a surface with its positions, a field on it with
// its coefficient structure and array row, a vector field's components, ids stable across two mappings, and everything kept in a new store. Synthetic only.
#include <unistd.h>

#include <filesystem>

#include "check.h"
#include "nxr/io/array_writer.h"
#include "nxr/io/store_from_56.h"
#include "nxr/io/subject_package.h"
#include "nxr/io/task/task.h"

using namespace nxr::io;
using namespace nxr::io::task;
namespace fs = std::filesystem;

int main() {
  const fs::path root = fs::temp_directory_path() / ("nxr_io_store_from_56_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  CreatePackageOptions opt;
  opt.home_dataset = "demo";
  {
    DatasetWriter w = create_package(root / "S.nxr.zarr", "S", opt);
    SubjectWriter sub = SubjectWriter::open(w, "S");
    const std::vector<double> v(12, 1.0);
    const std::vector<std::int32_t> f = {0, 1, 2, 0, 2, 3};
    ManifoldSpec m;
    m.name = "cortex";
    m.path = "source/cortex";
    m.type = "surface";
    m.n_vertices = 4;
    m.topology = {"simplicial", 2, 1, std::string("ccw-outward"), {{2, "source/cortex/faces"}}};
    GeometrySpec g;
    g.form = "stored";
    g.cs_key = "scs";
    g.positions_path = "source/cortex/vertices";
    m.geometry = g;
    m.populate = [&](Store&, const std::string&) {
      sub.write_array("source/cortex/vertices", view(v, {4, 3}));
      sub.write_array("source/cortex/faces", view(f, {2, 3}));
    };
    const std::string mid = sub.manifold(m);
    const std::vector<float> a(4, 2.0f), arrows(12, 1.0f);
    FieldSpec fa;
    fa.name = "thickness"; fa.path = "source/thickness"; fa.kind = "map"; fa.manifold_id = mid; fa.cols.set("unit", "mm"); fa.data = view(a, {4});
    sub.field(fa);
    FieldSpec fv;
    fv.name = "arrows"; fv.path = "source/arrows"; fv.kind = "map"; fv.manifold_id = mid; fv.value_type = "vector3"; fv.data = view(arrows, {4, 3});
    sub.field(fv);
    // a factored field (a cross-spectrum kept as its draws and weights, never as dense values): 2 draws, 2 bins, 4 cells, complex as float32 pairs
    const std::vector<float> draws(2 * 2 * 4 * 2, 0.5f);
    const std::vector<double> weights = {0.5, 2.0};
    FieldSpec fc;
    fc.name = "cross"; fc.path = "source/cross"; fc.kind = "cross-spectrum"; fc.manifold_id = mid; fc.value_type = "complex";
    fc.factored = SparseArrays{{{"weights", view(weights, {2})}, {"draws", view(draws, {2, 2, 4, 2})}}};
    sub.field(fc);
    sub.complete();
  }
  const fs::path pkg = root / "S.nxr.zarr";
  Database db = Database::open_plain(pkg / kPackageDatabaseFile, false);
  const Mapped56 one = map_package_56(db, pkg);
  const Mapped56 two = map_package_56(db, pkg);
  CHECK(one.ids == two.ids);   // the same package state gives the same ids
  {   // a later write to the package leaves the ids of what was already there unchanged (an import is its node, not the package's state)
    DatasetWriter w = open_package_writer(pkg);
    SubjectWriter sub = SubjectWriter::open(w, "S");
    const std::vector<float> b(4, 3.0f);
    FieldSpec fb;
    fb.name = "later"; fb.path = "source/later"; fb.kind = "map"; fb.manifold_id = one.ids.begin()->first; fb.data = view(b, {4});
    for (const auto& [id56, oid] : one.ids)
      if (db.one("SELECT 1 FROM manifold WHERE id = ?", {id56})) fb.manifold_id = id56;
    sub.field(fb);
    sub.complete();
  }
  {
    Database again = Database::open_plain(pkg / kPackageDatabaseFile, false);
    const Mapped56 three = map_package_56(again, pkg);
    for (const auto& [id56, oid] : one.ids) CHECK(three.ids.count(id56) && three.ids.at(id56) == oid);
    CHECK(three.ids.size() == one.ids.size() + 1);
  }

  const auto find = [&](const std::string& name) -> const ObjectRecord* {
    for (const auto& [scope, n, id] : one.refs)
      if (n == name)
        for (const auto& r : one.records)
          if (r.id() == id) return &r;
    return nullptr;
  };
  const ObjectRecord* cortex = find("cortex");
  CHECK(cortex && cortex->cls == "manifold" && cortex->type["n0"] == 4 && cortex->type["n1"] == 5 && cortex->type["n2"] == 2);
  CHECK(cortex && cortex->arrays.size() == 1 && cortex->arrays[0]["part"] == "cells_2" && cortex->arrays[0]["shape"] == Json::array({2, 3}));
  const ObjectRecord* pos = find("cortex positions");
  CHECK(pos && pos->type["value_structure"] == "torsor" && pos->factors[0]["manifold_id"] == cortex->id() &&
        pos->arrays[0]["dtype"] == "float64" && pos->arrays[0]["shape"] == Json::array({4, 3}));
  const ObjectRecord* thick = find("thickness");
  CHECK(thick && thick->type["value_structure"] == "ordered_vector_space" && thick->type["unit"] == "mm" && thick->type["n_components"] == 1 &&
        thick->factors.size() == 1 && thick->factors[0]["degree"] == 0 && thick->arrays[0]["shape"] == Json::array({4}) &&
        thick->arrays[0]["path"] == "source/thickness");
  const ObjectRecord* arr = find("arrows");
  CHECK(arr && arr->type["value_structure"] == "vector_space" && arr->type["n_components"] == 3 && arr->arrays[0]["shape"] == Json::array({4, 3}));
  // a factored field is carried with its parts: one array row a part, each of layout factored at the path the package's parts_json names
  const ObjectRecord* cross = find("cross");
  CHECK(cross && cross->cls == "field" && cross->arrays.size() == 2);
  if (cross) {
    for (const auto& a : cross->arrays) {
      CHECK(a["layout"] == "factored");
      CHECK(a["path"] == (a["part"] == "draws" ? "source/cross/draws" : "source/cross/weights"));
      CHECK(a["part"] == "draws" ? a["shape"] == Json::array({2, 2, 4}) || a["shape"] == Json::array({2, 2, 4, 2}) : a["shape"] == Json::array({2}));
    }
    CHECK(cross->arrays[0]["part"] != cross->arrays[1]["part"]);
  }
  // a converted object keeps its row's id: what a caller held before the conversion names the same object after it
  for (const char* table : {"manifold", "field"})
    for (const auto& r : db.all(std::string("SELECT id FROM ") + table + " WHERE name IN ('cortex', 'thickness', 'arrows')")) {
      const std::string id56 = text(r, "id");
      CHECK(one.ids.count(id56) && one.ids.at(id56) == id56);
    }
  CHECK(cortex && thick && arr);

  // every record is accepted by the store, and kept again it is the same object
  ObjectStore s = ObjectStore::create(root / "store.sqlite");
  s.add_subject(one.subject_id, "S");
  for (const auto& r : one.records) CHECK_EQ(s.keep(r), r.id());
  for (const auto& [scope, n, id] : one.refs) s.set_ref(scope, n, id);
  if (thick) {
    CHECK(s.resolve(RefScope{one.subject_id, ""}, "thickness") == thick->id());
    CHECK(s.object(thick->id())->arrays[0]["path"] == "source/thickness");
  }
  s.close();
  db.close();
  fs::remove_all(root);
  return nxrtest::finish("test_store_from_56");
}
