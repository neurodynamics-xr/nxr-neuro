// A manifold's Betti numbers are rows (the `homology` table of the object store): written with the manifold from a record's `betti`, or kept on request
// for a manifold stored without; read as the properties `betti` and `euler_characteristic` from the rows, null when not computed; a store made before the
// table gains it when it is opened for writing and reads null when opened read-only; made manifolds (a line, points, a volume) carry theirs; a manifold's
// rows go with it. Synthetic only.
#include <unistd.h>

#include <algorithm>
#include <filesystem>

#include "check.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/classes/made_objects.h"
#include "nxr/io/classes/object_properties.h"
#include "nxr/io/errors.h"
#include "nxr/io/object_store.h"

using namespace nxr::io;
namespace fs = std::filesystem;
using Betti = std::vector<std::int64_t>;

namespace {
// a closed surface of the counts of a sphere's smallest mesh (the tetrahedron's boundary): 4 vertices, 6 edges, 4 faces
ObjectRecord sphere() {
  ObjectRecord r;
  r.cls = "manifold";
  r.source = ImportSource{"sphere.obj", 1, 1, "obj", "1"};
  r.type = Json{{"n0", 4}, {"n1", 6}, {"n2", 4}};
  r.betti = {1, 0, 1};
  return r;
}
ObjectRecord torus() {   // the counts of the smallest torus triangulation: 7 vertices, 21 edges, 14 faces; its rows are asked for afterwards
  ObjectRecord r;
  r.cls = "manifold";
  r.source = ImportSource{"torus.obj", 1, 2, "obj", "1"};
  r.type = Json{{"n0", 7}, {"n1", 21}, {"n2", 14}};
  return r;
}
Json properties(const ObjectStore& s, const std::string& id) { return classes::properties_of(s.database(), id); }
}  // namespace

int main() {
  const fs::path dir = fs::temp_directory_path() / ("nxr_manifold_homology_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);
  const fs::path file = dir / "store.sqlite";
  std::string sphere_id, torus_id;
  {
    ObjectStore s = ObjectStore::create(file);
    sphere_id = s.keep(sphere());
    torus_id = s.keep(torus());
    // written with the manifold: rows, read back as its properties (the Euler characteristic is their alternating sum)
    CHECK(s.homology(sphere_id) == (Betti{1, 0, 1}));
    CHECK(s.object(sphere_id)->betti == (Betti{1, 0, 1}));
    Json p = properties(s, sphere_id);
    CHECK(p["betti"] == Json::array({1, 0, 1}) && p["euler_characteristic"] == 2);
    // a manifold stored without rows: the properties are null, not a guess from its counts
    CHECK(s.homology(torus_id).empty());
    p = properties(s, torus_id);
    CHECK(p["betti"].is_null() && p["euler_characteristic"].is_null());
    // on request: kept once; again with the same numbers is nothing; different numbers are refused; the wrong count of ranks is refused
    s.keep_homology(torus_id, {1, 2, 1});
    s.keep_homology(torus_id, {1, 2, 1});
    p = properties(s, torus_id);
    CHECK(p["betti"] == Json::array({1, 2, 1}) && p["euler_characteristic"] == 0);
    bool refused = false;
    try { s.keep_homology(torus_id, {1, 1, 1}); } catch (const Error&) { refused = true; }
    CHECK(refused);
    ObjectRecord short_record = sphere();
    short_record.source->path = "short.obj";
    short_record.betti = {1, 0};
    refused = false;
    try { s.keep(short_record); } catch (const Error&) { refused = true; }
    CHECK(refused);
    CHECK(!s.object(short_record.id()));   // the refused record left nothing behind
    // rows go with the manifold: removing its rows and object removes its Betti numbers (the foreign key cascades)
    Database& db = s.database();
    db.execute("DELETE FROM cells WHERE manifold_id = ?", {Value(torus_id)});
    db.execute("DELETE FROM manifold WHERE object_id = ?", {Value(torus_id)});
    db.execute("DELETE FROM object WHERE id = ?", {Value(torus_id)});
    CHECK(integer(*db.one("SELECT count(*) AS n FROM homology WHERE manifold_id = ?", {Value(torus_id)}), "n") == 0);
    CHECK(s.homology(sphere_id) == (Betti{1, 0, 1}));
    s.close();
  }
  // a store made before the table: opened read-only it reads null; opened for writing it gains the table and keeps rows
  {
    ObjectStore s = ObjectStore::open(file);
    s.database().execute("DROP TABLE homology");
    s.close();
  }
  {
    ObjectStore s = ObjectStore::open(file, true);
    CHECK(s.homology(sphere_id).empty());
    const Json p = properties(s, sphere_id);
    CHECK(p["betti"].is_null() && p["euler_characteristic"].is_null());
  }
  {
    ObjectStore s = ObjectStore::open(file);
    s.keep_homology(sphere_id, {1, 0, 1});
    CHECK(s.homology(sphere_id) == (Betti{1, 0, 1}));
    s.close();
  }
  // made manifolds: a line is a path, points are their count of pieces, a volume a lattice of paths: nothing computed
  {
    const auto line = classes::Manifold::line(5, 1.0);
    CHECK(line->property("betti") == Json::array({1, 0}) && line->property("euler_characteristic") == 1);
    const auto volume = classes::Manifold::volume({3, 4, 5});
    CHECK(volume->property("betti") == Json::array({1, 0, 0, 0}) && volume->property("euler_characteristic") == 1);
    const auto names = classes::Instance::own_property_names(classes::Class::manifold);
    CHECK(std::find(names.begin(), names.end(), "betti") != names.end() && std::find(names.begin(), names.end(), "euler_characteristic") != names.end());
  }
  fs::remove_all(dir);
  return nxrtest::finish("test_manifold_homology");
}
