// Object files (nxr/io/classes/object_file.h): each class saved to a file of its own and opened from it alone, its properties from its rows (no array
// read to learn a kind or a shape), its arrays read back equal; a folder's index filters by class and grouping labels; references resolved through
// the folder, or the embedded copy. Synthetic objects only.
//   test_object_files               write and read in this process
//   test_object_files write <dir>   write the files and what to expect of them (a second process reads them: the files, not this process's rows, supply them)
//   test_object_files read <dir>
#include <cstring>
#include <filesystem>
#include <fstream>

#include "check.h"
#include "nxr/io/array_reader.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/classes/object_file.h"
#include "nxr/io/errors.h"
#include "nxr/io/object_store.h"

using namespace nxr::io;
using namespace nxr::io::classes;
namespace fs = std::filesystem;

namespace {

const char* kProperties[] = {"kind", "rank", "n_vertices", "n_edges", "n_faces", "shape", "voxel_to_mm", "unit", "spacing", "origin", "value_type", "n_values",
                             "cells", "factors", "form", "linear", "from_cells", "to_cells"};

Json some_properties(const Instance& o) {
  Json out = Json::object();
  for (const char* p : kProperties) {
    try {
      out[p] = o.property(p);
    } catch (const Error&) {   // a property its class lacks
    }
  }
  return out;
}

std::vector<double> as_doubles(const ArraySource& a) {
  const auto bytes = a.read();
  const std::string dt = a.dtype();
  std::vector<double> out;
  auto take = [&](auto zero) {
    using T = decltype(zero);
    for (std::size_t k = 0; k + sizeof(T) <= bytes.size(); k += sizeof(T)) { T v; std::memcpy(&v, bytes.data() + k, sizeof(T)); out.push_back(static_cast<double>(v)); }
  };
  if (dt == "float64") take(double{});
  else if (dt == "float32") take(float{});
  else if (dt == "int32") take(std::int32_t{});
  else if (dt == "int64") take(std::int64_t{});
  return out;
}

Json arrays_of(const Node& o) {
  Json out = Json::object();
  for (const auto& name : o.array_names()) out[name] = as_doubles(*o.array(name));
  return out;
}

// every object, written under `dir`; returns what a reader should find: {file: {id, class, properties, arrays}}
Json write_all(const fs::path& dir) {
  fs::remove_all(dir);
  fs::create_directories(dir);
  Json expect = Json::object();
  auto keep = [&](const Node& o, const std::string& file, const SaveOptions& opt = {}) {
    save_object(o, dir / file, opt);
    expect[file] = Json{{"id", o.id()}, {"class", schema::table_of(o.class_of())}, {"properties", some_properties(o)}, {"arrays", arrays_of(o)}};
  };
  // three manifolds: a line, a lattice volume, a triangle surface (a tetrahedron's boundary)
  const auto line = Manifold::line(8, 0.5, "s", 1.0, "clock", "time");
  const auto volume = Manifold::volume({4, 3, 2}, {2, 0, 0, -4, 0, 2, 0, -3, 0, 0, 2, -2, 0, 0, 0, 1}, {"i", "j", "k"}, "head");
  const auto surface = Manifold::surface(memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1}, {4, 3}),
                                         memory_source(std::vector<std::int32_t>{0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3}, {4, 3}), "shell");
  const auto modes = Manifold::line(3, 1.0, "", 0, "modes", "mode");
  keep(*line, "clock" + object_file_extension("manifold"));
  keep(*volume, "head" + object_file_extension("manifold"), SaveOptions{true, Json{{"dataset", "phantoms"}}});
  keep(*surface, "shell" + object_file_extension("manifold"), SaveOptions{true, Json{{"dataset", "phantoms"}, {"container", "shells"}}});
  keep(*modes, "modes" + object_file_extension("manifold"));
  // a field on each: the line's and the surface's embed their manifold, the volume's only names it
  std::vector<double> ramp(8);
  for (int k = 0; k < 8; ++k) ramp[k] = 0.5 * k;
  keep(*Field::made(line, memory_source(std::move(ramp), {8}), "ramp", "scalar", "V"), "ramp.field.zarr");
  std::vector<float> density(24);
  for (int k = 0; k < 24; ++k) density[k] = static_cast<float>(k) / 4;
  keep(*Field::made(volume, memory_source(std::move(density), {24}), "density", "scalar", "kg/m^3"), "density.field.zarr",
       SaveOptions{false, Json{{"dataset", "phantoms"}}});
  keep(*Field::made(surface, memory_source(std::vector<double>{1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1}, {4, 3}), "normal", "vector3"), "normal.field.zarr",
       SaveOptions{true, Json{{"dataset", "phantoms"}, {"container", "shells"}}});
  // a selection: two vertices of the surface, only named
  keep(*Selection::cells(surface, memory_source(std::vector<std::int32_t>{0, 2}, {2}), 0, "apex"), "apex.selection.zarr", SaveOptions{false});
  // a sparse operator on the surface (its graph Laplacian), both ends the same manifold: embedded once
  std::vector<double> data{3, -1, -1, -1, -1, 3, -1, -1, -1, -1, 3, -1, -1, -1, -1, 3};
  std::vector<std::int32_t> indices{0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3}, indptr{0, 4, 8, 12, 16};
  keep(*Operator::csr(surface, surface, memory_source(std::move(data), {16}), memory_source(std::move(indices), {16}), memory_source(std::move(indptr), {5}), "laplacian"),
       "laplacian.operator.zarr");
  // an eigenvector operator: from the modes line to the surface's vertices, [vertices x modes]; both ends only named
  keep(*Operator::made(modes, surface, memory_source(std::vector<double>{0.5, 0.1, 0.2, 0.5, -0.1, 0.3, 0.5, 0.2, -0.4, 0.5, -0.2, -0.1}, {4, 3}), "eigenvectors"),
       "eigenvectors.operator.zarr", SaveOptions{false});
  // the same content under another id and name has the same content hash
  const auto twin = Manifold::line(8, 0.5, "s", 1.0, "another clock", "time");
  CHECK(twin->id() != line->id());
  CHECK_EQ(save_object(*twin, dir.parent_path() / (dir.filename().string() + "-twin.manifold.zarr"), SaveOptions{true, Json::object(), true})["content_hash"],
           read_object_attributes(dir / "clock.manifold.zarr")["content_hash"]);
  std::ofstream(dir / "expect.json") << expect.dump();
  return expect;
}

void read_all(const fs::path& dir) {
  Json expect;
  std::ifstream(dir / "expect.json") >> expect;

  // ALONE, no folder (first, before anything of the folder is opened): a file that embeds its manifold opens; one that only names it is refused, naming it
  const fs::path alone = dir.parent_path() / (dir.filename().string() + "-alone");
  fs::remove_all(alone);
  fs::create_directories(alone);
  fs::copy(dir / "ramp.field.zarr", alone / "ramp.field.zarr", fs::copy_options::recursive);
  fs::copy(dir / "density.field.zarr", alone / "density.field.zarr", fs::copy_options::recursive);
  const auto ramp = open_object(alone / "ramp.field.zarr");
  CHECK_EQ(ramp->property("value_type"), Json("scalar"));
  CHECK_EQ(std::get<std::shared_ptr<Manifold>>(ramp->relation("manifold"))->property("kind"), Json("line"));
  bool refused = false;
  try {
    ObjectFolder::open(alone)->open_object("density");
  } catch (const Error& err) {
    refused = err.code() == code::not_found && std::string(err.what()).find(expect["head.manifold.zarr"]["id"].get<std::string>()) != std::string::npos;
  }
  CHECK(refused);

  // THE INDEX: rows from each file's zarr.json, no array opened
  const auto before = arrays_opened();
  const auto folder = ObjectFolder::open(dir);
  CHECK_EQ(folder->rows().size(), expect.size());
  CHECK_EQ(folder->list("manifold").size(), std::size_t(4));
  CHECK_EQ(folder->list("field").size(), std::size_t(3));
  CHECK_EQ(folder->list("", Json{{"dataset", "phantoms"}}).size(), std::size_t(4));
  CHECK_EQ(folder->list("field", Json{{"container", "shells"}}).size(), std::size_t(1));
  CHECK_EQ(folder->find("shell").value_or(Json())["kind"], Json("surface"));
  CHECK_EQ(folder->find("head").value_or(Json())["kind"], Json("volume"));

  // EVERY OBJECT opened through the folder: the same properties, from its rows; no array read to learn them
  std::map<std::string, std::shared_ptr<Node>> opened;
  for (const auto& [file, e] : expect.items()) {
    const auto o = folder->open_object(e["id"].get<std::string>());
    opened[file] = o;
    CHECK_EQ(o->id(), e["id"].get<std::string>());
    CHECK(!o->stored());
    const Json p = some_properties(*o);
    for (const auto& [name, value] : e["properties"].items())
      if (p.value(name, Json()) != value) {
        std::printf("  %s: property %s is %s, was %s\n", file.c_str(), name.c_str(), p.value(name, Json()).dump().c_str(), value.dump().c_str());
        ++nxrtest::failures();
      }
  }
  CHECK_EQ(arrays_opened(), before);   // the index, the objects and their properties: rows only

  // the arrays, read lazily, equal to what was written
  for (const auto& [file, e] : expect.items()) {
    const Json got = arrays_of(*opened[file]);
    if (got != e["arrays"]) {
      std::printf("  %s: its arrays read back differ\n", file.c_str());
      ++nxrtest::failures();
    }
  }
  CHECK(arrays_opened() > before);

  // references: through the folder, one instance a manifold (the field that only names the volume, and the one that embeds the surface)
  const auto rel = [](const std::shared_ptr<Node>& n, const char* r) { return std::get<std::shared_ptr<Manifold>>(n->relation(r)); };
  CHECK(rel(opened["density.field.zarr"], "manifold") == opened["head.manifold.zarr"]);
  CHECK(rel(opened["normal.field.zarr"], "manifold") == opened["shell.manifold.zarr"]);
  CHECK(rel(opened["apex.selection.zarr"], "manifold") == opened["shell.manifold.zarr"]);
  CHECK(rel(opened["eigenvectors.operator.zarr"], "from_manifold") == opened["modes.manifold.zarr"]);
  CHECK(rel(opened["laplacian.operator.zarr"], "to_manifold") == opened["shell.manifold.zarr"]);
  CHECK_EQ(opened["head.manifold.zarr"]->property("kind"), Json("volume"));
  CHECK_EQ(std::dynamic_pointer_cast<Manifold>(opened["head.manifold.zarr"])->factor_manifolds().size(), std::size_t(3));

  // the content hash recomputed from the bytes on request
  CHECK_EQ(verify_object(dir / "normal.field.zarr")["same"], Json(true));
  CHECK_EQ(verify_object(dir / "laplacian.operator.zarr")["same"], Json(true));
  // a record read back from its JSON keeps its id
  const Json a = read_object_attributes(dir / "normal.field.zarr");
  CHECK_EQ(object_record_from_json(a["records"].back()).id(), a["records"].back()["id"].get<std::string>());
  CHECK(!a["description"]["arrays"].empty());
}

// A PRODUCT MANIFOLD saved names its factors (each a manifold file of its own, embedded) and opens as the product of them; REPLACE rewrites the file from the
// object as it is, made, or opened from that very file
void product_and_replace(const fs::path& base) {
  const fs::path dir = base.parent_path() / (base.filename().string() + "-product");
  fs::remove_all(dir);
  fs::create_directories(dir);
  const auto first = Manifold::line(6, 0.5, "s", 0.0, "clock", "time");
  const auto second = Manifold::line(4, 2.0, "mm", 1.0, "ruler", "x");
  const auto grid = product({first, second});
  CHECK(grid->made_by().has_value());
  const fs::path file = dir / ("grid" + object_file_extension("manifold"));
  const Json written = save_object(*grid, file);
  CHECK_EQ(written["references"].size(), std::size_t(2));
  CHECK_EQ(written["references"]["factor0"]["id"], Json(first->id()));
  CHECK_EQ(written["references"]["factor1"]["id"], Json(second->id()));
  CHECK_EQ(verify_object(file)["same"], Json(true));

  // alone, with nothing known: the factors come from the file, in order, and the product keeps its id, its numbers and its content hash
  const auto opened = std::dynamic_pointer_cast<Manifold>(open_object(file));
  CHECK(opened != nullptr && opened != grid);
  CHECK_EQ(opened->id(), grid->id());
  CHECK(!opened->stored());
  const auto by = opened->made_by();
  CHECK(by.has_value() && by->of.size() == 2);
  if (by && by->of.size() == 2) {
    CHECK_EQ(by->of[0]->id(), first->id());
    CHECK_EQ(by->of[1]->id(), second->id());
    CHECK_EQ(by->of[1]->property("n_vertices"), Json(4));
  }
  CHECK_EQ(opened->property("n_vertices"), grid->property("n_vertices"));
  CHECK_EQ(opened->property("rank"), grid->property("rank"));
  CHECK_EQ(read_object_attributes(file)["content_hash"], written["content_hash"]);

  // a field on the product embeds it (and its factors under it)
  std::vector<double> values(24);
  for (int k = 0; k < 24; ++k) values[k] = k;
  const auto field = Field::made(grid, memory_source(values, {24}), "plane", "scalar", "V");
  const fs::path field_file = dir / ("plane" + object_file_extension("field"));
  save_object(*field, field_file);
  const auto back = open_object(field_file);
  const auto on = std::get<std::shared_ptr<Manifold>>(back->relation("manifold"));
  CHECK(on && on->made_by() && on->made_by()->of.size() == 2);
  CHECK_EQ(as_doubles(*back->array("values")), values);

  // REPLACE: the made object again, an object opened from the very file, and a refusal that leaves the file as it was
  CHECK_EQ(save_object(*grid, file, SaveOptions{true, Json::object(), true})["content_hash"], written["content_hash"]);
  const auto before = read_object_attributes(field_file)["content_hash"];
  save_object(*back, field_file, SaveOptions{true, Json::object(), true});   // its arrays are still to be read from the file it replaces
  CHECK_EQ(read_object_attributes(field_file)["content_hash"], before);
  CHECK_EQ(as_doubles(*back->array("values")), values);
  CHECK_EQ(as_doubles(*open_object(field_file)->array("values")), values);
  CHECK_EQ(verify_object(field_file)["same"], Json(true));
  bool refused = false;
  try {
    save_object(*field, field_file);
  } catch (const Error& err) {
    refused = std::string(err.what()).find("replace") != std::string::npos;
  }
  CHECK(refused);
  CHECK(!fs::exists(field_file.string() + ".replacing"));
}

// RESIDENT ONCE READ: an opened object's array read whole is kept, so a later read (whole or a region) does not go to the store again; it is released
// with the object (a new open reads the file)
void resident_once_read(const fs::path& dir) {
  std::vector<float> values(24);
  for (int k = 0; k < 24; ++k) values[k] = static_cast<float>(k) - 3.5f;
  const auto volume = Manifold::volume({3, 2, 2}, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {"i", "j", "k"}, "box");   // 12 points, two channels a point
  const fs::path file = dir / ("resident" + object_file_extension("field"));
  fs::remove_all(file);
  save_object(*Field::made(volume, memory_source(values, {12, 2}), "resident", "vector2", "V"), file);
  std::vector<double> want(values.begin(), values.end());
  {
    const auto opened = open_object(file);
    const auto source = opened->array("values");
    CHECK_EQ(as_doubles(*source), want);
    // the array's own files gone: a store read would fail now
    std::vector<fs::path> gone;
    for (const auto& e : fs::recursive_directory_iterator(file))
      if (e.is_directory() && e.path().filename() == "values") gone.push_back(e.path());
    CHECK(!gone.empty());
    for (const auto& g : gone) fs::remove_all(g);
    CHECK_EQ(as_doubles(*opened->array("values")), want);   // whole, from the resident bytes
    const auto region = [&](std::vector<std::int64_t> from, std::vector<std::int64_t> to) {
      const auto bytes = source->read(from, to);
      std::vector<float> got(bytes.size() / sizeof(float));
      std::memcpy(got.data(), bytes.data(), bytes.size());
      return got;
    };
    CHECK_EQ(region({1, 0}, {3, 2}), (std::vector<float>{values[2], values[3], values[4], values[5]}));   // points 1 and 2, both channels
    CHECK_EQ(region({2, 1}, {5, 2}), (std::vector<float>{values[5], values[7], values[9]}));             // the second channel of points 2 to 4
  }
  // released with the object: opened anew, the array is read from the store, which no longer holds it
  bool refused = false;
  try {
    as_doubles(*open_object(file)->array("values"));
  } catch (const std::exception&) {
    refused = true;
  }
  CHECK(refused);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::strcmp(argv[1], "write") == 0) {
      write_all(argv[2]);
      return nxrtest::finish("test_object_files write");
    }
    if (argc == 3 && std::strcmp(argv[1], "read") == 0) {
      read_all(argv[2]);
      return nxrtest::finish("test_object_files read");
    }
    // the test's folders (the objects' folder and its -twin, -alone and -product siblings) inside one folder of its own, never beside the system's
    const fs::path dir = fs::temp_directory_path() / "nxr-test-object-files" / "objects";
    write_all(dir);
    read_all(dir);
    product_and_replace(dir);
    resident_once_read(dir);
  } catch (const std::exception& e) {
    std::printf("  threw: %s\n", e.what());
    ++nxrtest::failures();
  }
  return nxrtest::finish("test_object_files");
}
