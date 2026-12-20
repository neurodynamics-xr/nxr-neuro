// The object store (nxr/io/object_store.h): objects kept whole and read back with their types; a recipe kept twice is one object (reuse by one
// lookup); two writers keeping one recipe at once make one object; refs name objects and move without changing them; what was made from an object;
// the operators that take a field on a manifold; an object kept as a recipe (rows, no arrays) and filled later; a kept object that breaks a rule leaves nothing behind; another format is refused. Synthetic only.
#include <unistd.h>

#include <filesystem>
#include <thread>

#include "check.h"
#include "nxr/io/errors.h"
#include "nxr/io/object_store.h"

using namespace nxr::io;
namespace fs = std::filesystem;

namespace {
ObjectRecord triangle() {
  ObjectRecord r;
  r.cls = "manifold";
  r.source = ImportSource{"t.obj", 120, 1700000000000000000, "obj", "1"};
  r.type = Json{{"n0", 3}, {"n1", 3}, {"n2", 1}};
  r.arrays = {Json{{"part", "boundary_1"}, {"layout", "csr"}, {"dtype", "int8"}, {"shape", {3, 3}}, {"nnz", 6}, {"path", "source/t/b1"}}};
  return r;
}
ObjectRecord curvature(const std::string& on) {
  ObjectRecord r;
  r.cls = "field";
  r.source = ImportSource{"k.npy", 12, 1700000000000000001, "numpy", "1"};
  r.type = Json{{"value_structure", "ordered_vector_space"}, {"number_system", "real"}, {"unit", "mm-1"}};
  r.factors = {Json{{"position", 0}, {"manifold_id", on}, {"degree", 0}}};
  r.arrays = {Json{{"part", "values"}, {"layout", "dense"}, {"dtype", "float32"}, {"shape", {3}}, {"path", "source/k"}}};
  return r;
}
ObjectRecord laplacian(const std::string& on) {
  ObjectRecord r;
  r.cls = "operator";
  r.source = ImportSource{"library", 0, 0, "operations", "L-E01"};
  r.type = Json{{"library_id", "L-E01"}, {"form", "sparse"}, {"linearity", "linear"},
                {"in_manifold_id", on}, {"in_degree", 0}, {"out_manifold_id", on}, {"out_degree", 0}};   // its two ends: one space to one other
  return r;
}
ObjectRecord applied(const std::string& op, const std::string& x, double scale) {
  ObjectRecord r;
  r.cls = "field";
  r.derivation = Derivation{op, {{"x", {x}}}, Json{{"scale", scale}}, "0.5.38"};
  r.output = "y";
  r.type = Json{{"value_structure", "ordered_vector_space"}, {"number_system", "real"}, {"unit", "mm-3"}};
  r.factors = {Json{{"position", 0}, {"manifold_id", "unused"}, {"degree", 0}}};
  return r;
}
}  // namespace

int main() {
  const fs::path dir = fs::temp_directory_path() / ("nxr_object_store_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);
  const fs::path file = dir / "store.sqlite";
  {
    ObjectStore s = ObjectStore::create(file);
    const std::string m = s.keep(triangle());
    const std::string k = s.keep(curvature(m));
    const std::string op = s.keep(laplacian(m));
    CHECK_EQ(m, triangle().id());
    CHECK_EQ(s.keep(triangle()), m);   // kept again: the same object, nothing written

    // a made field: its id is its recipe's; kept twice it is one object, found by its derivation
    ObjectRecord lk = applied(op, k, 1.0);
    lk.factors[0]["manifold_id"] = m;
    const std::string made = s.keep(lk);
    CHECK_EQ(made, made_id(lk.derivation->id(), "y"));
    CHECK_EQ(s.keep(lk), made);
    CHECK_EQ(integer(*s.database().one("SELECT count(*) AS n FROM object WHERE class <> 'operator' OR import_source NOT LIKE '%operations library%'"), "n"), 4);   // the shipped library aside, before the other package's
    CHECK(s.find(lk.derivation->id(), "y") == made);
    ObjectRecord other = lk;
    other.derivation->parameters = Json{{"scale", 2.0}};
    CHECK(!s.find(other.derivation->id(), "y"));

    // what was made from the curvature; the operators that take a field on the triangle
    CHECK(s.made_from(k) == std::vector<std::string>{made});
    CHECK(s.operators_taking(m) == std::vector<std::string>{op});

    // refs: names apart from identity
    s.add_subject("s1", "S1");
    s.set_ref(RefScope{"s1", ""}, "laplacian of curvature", made);
    CHECK(s.resolve(RefScope{"s1", ""}, "laplacian of curvature") == made);
    CHECK(!s.resolve(RefScope{"", ""}, "laplacian of curvature"));
    const std::string made2 = s.keep([&] { ObjectRecord r = other; r.factors[0]["manifold_id"] = m; return r; }());
    s.set_ref(RefScope{"s1", ""}, "laplacian of curvature", made2);   // a recompute moves the ref
    CHECK(s.resolve(RefScope{"s1", ""}, "laplacian of curvature") == made2);
    CHECK(s.object(made).has_value());                                // the old object stays
    CHECK(s.names_of(made2) == std::vector<std::string>{"laplacian of curvature"});

    // read back: the class, the derivation, the types, the arrays with their lists parsed
    const auto back = s.object(k);
    CHECK(back && back->cls == "field" && !back->derivation_id && back->import_source["importer"] == "numpy");
    CHECK(back->type["unit"] == "mm-1" && back->factors.size() == 1 && back->factors[0]["manifold_id"] == m);
    CHECK(back->arrays.size() == 1 && back->arrays[0]["shape"] == Json::array({3}));
    const auto opb = s.object(op);
    CHECK(opb && opb->type["in_manifold_id"] == m && opb->type["out_degree"] == 0 && opb->type["out_dual"] == 0 && opb->type["linearity"] == "linear");
    const auto mb = s.object(made);
    CHECK(mb && mb->derivation_id == lk.derivation->id() && mb->output == "y");

    // an object of another package: its row and type rows here, its arrays at home
    ObjectRecord theirs = triangle();
    theirs.source->path = "template/pial.obj";
    theirs.home = "template-subject";
    const std::string t = s.keep(theirs);
    CHECK(s.object(t)->home == "template-subject" && s.object(t)->type["n2"] == 1 && s.object(m)->home.empty());

    // A RECIPE: an unwritten input of a written object, kept as its rows and derivation with no array; never a cache hit (the caller asks stored_state);
    // kept again as a recipe it is nothing; kept WRITTEN later it is filled in place (same id, its array rows the record's) and a recipe no more
    ObjectRecord rc = applied(op, k, 3.0);
    rc.factors[0]["manifold_id"] = m;
    rc.arrays = {Json{{"part", "values"}, {"layout", "dense"}, {"dtype", "float32"}, {"shape", {3}}, {"path", "objects/r/values"}}};
    const std::string rid = s.keep(rc, StoredState::recipe);
    CHECK(s.stored_state(rid) == StoredState::recipe);
    CHECK(s.stored_state(made) == StoredState::written);
    CHECK(!s.stored_state("no such object"));
    CHECK(s.find(rc.derivation->id(), "y") == rid);   // its rows are found; that it is a recipe is its state
    CHECK(s.object(rid)->state == StoredState::recipe && s.object(rid)->arrays.size() == 1 && s.object(rid)->type["unit"] == "mm-3");   // attributes from its rows
    CHECK_EQ(s.keep(rc, StoredState::recipe), rid);
    rc.arrays[0]["chunks"] = Json::array({3});
    CHECK_EQ(s.keep(rc), rid);   // filled in place
    CHECK(s.stored_state(rid) == StoredState::written);
    CHECK(s.object(rid)->arrays[0]["chunks"] == Json::array({3}));
    CHECK_EQ(s.keep(rc, StoredState::recipe), rid);   // a recipe of a written object: nothing
    CHECK(s.stored_state(rid) == StoredState::written);
    const std::string rid2 = s.keep([&] { ObjectRecord r = rc; r.derivation->parameters = Json{{"scale", 4.0}}; return r; }(), StoredState::recipe);
    CHECK(s.remove(rid2).empty() && !s.stored_state(rid2));   // removed with its recipe row
    CHECK(!s.database().one("SELECT 1 AS present FROM recipe WHERE object_id = ?", {rid2}));

    // THE NODE THAT MADE AN OBJECT: kept with it outside its id (the same id with or without it); recorded once; removed with the object; none for an import
    {
      ObjectRecord with_node = applied(op, k, 5.0);
      with_node.factors[0]["manifold_id"] = m;
      ObjectRecord without_node = with_node;
      with_node.node = "a.registered_node";
      CHECK_EQ(with_node.id(), without_node.id());
      const std::string nid = s.keep(without_node);
      CHECK(s.object(nid)->node.empty());
      CHECK_EQ(s.keep(with_node), nid);   // kept before its node was recorded: recorded now, the object unchanged
      CHECK(s.object(nid)->node == "a.registered_node");
      ObjectRecord other_node = with_node;
      other_node.node = "another.node";
      s.keep(other_node);
      CHECK(s.object(nid)->node == "a.registered_node");   // recorded once
      CHECK(s.object(t)->node.empty());
      CHECK(s.remove(nid).empty() && !s.database().one("SELECT 1 AS present FROM made_by_node WHERE object_id = ?", {nid}));
    }

    // a record that breaks a rule leaves nothing behind
    ObjectRecord bad = curvature(m);
    bad.source->path = "bad.npy";
    bad.type["values_in"] = m;   // a group AND a map: refused by the schema
    bool refused = false;
    try { s.keep(bad); } catch (const Error&) { refused = true; }
    CHECK(refused);
    CHECK(!s.object(bad.id()));
    s.close();
  }
  {
    // two writers keep the same recipe at once: one object, no error
    ObjectStore a = ObjectStore::open(file), b = ObjectStore::open(file);
    ObjectRecord r = curvature("x");
    r.source->path = "shared.npy";
    r.factors[0]["manifold_id"] = triangle().id();
    std::string ia, ib;
    std::thread ta([&] { ia = a.keep(r); }), tb([&] { ib = b.keep(r); });
    ta.join();
    tb.join();
    CHECK(!ia.empty() && ia == ib);
    CHECK_EQ(integer(*a.database().one("SELECT count(*) AS n FROM object WHERE id = ?", {ia}), "n"), 1);
    a.close();
    b.close();
  }
  {
    // read-only opens a closed store, whose writer left no -wal or -shm file; another format refused with the reason
    CHECK(!fs::exists(file.string() + "-wal") && !fs::exists(file.string() + "-shm"));
    ObjectStore r = ObjectStore::open(file, true);
    CHECK(r.object(triangle().id()).has_value());
    r.close();
    const fs::path old = dir / "old.sqlite";
    Database d = Database::open_plain(old, true);
    d.execute("PRAGMA user_version = 56");
    d.close();
    std::string why;
    try { ObjectStore::open(old); } catch (const Error& e) { why = e.what(); }
    CHECK(why.find("convert it first") != std::string::npos);
    {
      bool again = false;
      try { ObjectStore::create(file); } catch (const Error&) { again = true; }
      CHECK(again);
    }
  }
  fs::remove_all(dir);
  return nxrtest::finish("test_object_store");
}
