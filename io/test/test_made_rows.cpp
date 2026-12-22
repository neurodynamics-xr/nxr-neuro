// Made objects are rows too: each maker (Manifold::line, Field::made, ...) keeps a made object's rows in the memory store, and its attributes read from those rows (properties_of) are the
// ones the classes give the made object today (the oracle of the class switch). Synthetic objects only.
#include <cstring>

#include "check.h"
#include "nxr/core/kunneth.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/classes/made_objects.h"
#include "nxr/io/classes/object_properties.h"

using namespace nxr::io;
using namespace nxr::io::classes;

namespace {
Json attributes(const std::string& id) {
  std::lock_guard<std::mutex> l(memory_lock());
  return properties_of(memory_store().database(), id);
}
bool same(const Json& made, const Json& rows, const std::string& name) {
  const Json a = made.value(name, Json()), b = rows.value(name, Json());
  const bool ok = a == b || (a.is_number() && b.is_number() && std::abs(a.get<double>() - b.get<double>()) < 1e-12);
  if (!ok) std::printf("  %s: the class gives %s, the rows %s\n", name.c_str(), a.dump().c_str(), b.dump().c_str());
  return ok;
}
}  // namespace

int main() {
  // a time line
  const auto line = Manifold::line(5, 0.25, "s", 1.0, "clock", "time");
  const Json lp = line->properties(), lr = attributes(line->id());
  for (const char* p : {"kind", "n_vertices", "n_edges", "rank", "unit", "origin", "spacing", "rate", "measure"}) CHECK(same(lp, lr, p));

  // a surface: two triangles
  const auto positions = memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0}, {4, 3});
  const auto faces = memory_source(std::vector<std::int32_t>{0, 1, 2, 1, 3, 2}, {2, 3});
  const auto surface = Manifold::surface(positions, faces, "cortex");
  const Json sp = surface->properties(), sr = attributes(surface->id());
  for (const char* p : {"kind", "n_vertices", "n_faces", "rank", "measure", "n_edges"}) CHECK(same(sp, sr, p));

  // points
  const auto pts = Manifold::points(memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 0, 1, 0}, {3, 3}), "sensors");
  const Json pp = pts->properties(), pr = attributes(pts->id());
  for (const char* p : {"kind", "n_vertices", "rank"}) CHECK(same(pp, pr, p));

  // A GRAPH (Manifold::graph): a triangle with a tail, four vertices and four edges; its kind, counts and rank read the same from the class and from its rows
  // (rank 1 with edges kept as its cells of rank 1: kind graph, as a stored graph's); its edges are its array; refusals with the reason
  {
    const auto corners = memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 0, 1, 0, 2, 0, 0}, {4, 3});
    const auto links = memory_source(std::vector<std::int32_t>{0, 1, 1, 2, 2, 0, 1, 3}, {4, 2});
    const auto net = Manifold::graph(corners, links, "network", Json{{"name", "scs"}, {"unit", "mm"}});
    const Json np = net->properties(), nr = attributes(net->id());
    CHECK_EQ(np.value("kind", Json()), Json("graph"));
    CHECK_EQ(nr.value("kind", Json()), Json("graph"));
    for (const char* p : {"n_vertices", "n_edges", "rank"}) CHECK(same(np, nr, p));
    CHECK_EQ(np.value("n_vertices", Json()), Json(4));
    CHECK_EQ(np.value("n_edges", Json()), Json(4));
    CHECK_EQ(np.value("rank", Json()), Json(1));
    CHECK(net->cells(0) && *net->cells(0) == 4 && net->cells(1) && *net->cells(1) == 4);
    CHECK(net->array("edges") && net->array("edges")->shape() == (std::vector<std::int64_t>{4, 2}));
    CHECK(net->array("positions") && net->array("positions")->shape() == (std::vector<std::int64_t>{4, 3}));
    CHECK_EQ(net->property("coordinate_system").value("name", Json()), Json("scs"));
    const auto refused_graph = [](auto&& make, const std::string& words) {
      try { make(); } catch (const Error& e) { return std::string(e.what()).find(words) != std::string::npos; }
      return false;
    };
    CHECK(refused_graph([&] { Manifold::graph(corners, memory_source(std::vector<std::int32_t>{0, 4}, {1, 2})); }, "outside 0 .. 3"));
    CHECK(refused_graph([&] { Manifold::graph(corners, memory_source(std::vector<std::int32_t>{2, 2}, {1, 2})); }, "joins vertex 2 to itself"));
    CHECK(refused_graph([&] { Manifold::graph(corners, memory_source(std::vector<std::int32_t>{0, 1, 2}, {1, 3})); }, "[m x 2]"));
    CHECK(refused_graph([&] { Manifold::graph(corners, memory_source(std::vector<double>{0, 1}, {1, 2})); }, "int32 or int64"));
  }

  // a field on the points, and a complex one
  const auto gain = Field::made(pts, memory_source(std::vector<double>{1, 2, 3}, {3}), "gain", "scalar", "V");
  const Json gp = gain->properties(), gr = attributes(gain->id());
  for (const char* p : {"value_type", "n_components", "unit", "data_type", "layout"}) CHECK(same(gp, gr, p));
  CHECK_EQ(gr.value("factors", Json()), Json::array({pts->id()}));

  // a recording: a field on the product of the points and the time line
  const std::string on = keep_product({pts->id(), line->id()});
  const std::string rec_id = "recording-1";
  keep_field(rec_id, {Json{{"manifold_id", pts->id()}}, Json{{"manifold_id", line->id()}}}, "scalar", "T", MadeArray{"values", "float32", {15}});
  const Json rr = attributes(rec_id);
  CHECK_EQ(rr.value("rate", Json()), Json(4.0));
  CHECK_EQ(rr.value("n_samples", Json()), Json(5));
  CHECK_EQ(rr.value("n_channels", Json()), Json(3));
  CHECK_EQ(keep_product({pts->id(), line->id()}), on);   // the same factors give the same product
  CHECK_EQ(product({pts, line})->id(), on);              // and a made product is that one
  CHECK_EQ(attributes(on).value("n_vertices", Json()), Json(15));

  // a PRODUCT ABOVE RANK 3 (a volume x a line: rank 4): its rows and its class say the same, its Betti numbers are its factors' by Kunneth to the full rank (#404), and its
  // cells above rank 3 are picked and labelled by bidegree (#403)
  {
    const auto box = Manifold::volume({3, 4, 5});
    const auto clock = Manifold::line(6, 0.001, "s", 0, "clock", "time");
    const auto spacetime = product({box, clock});
    const Json cp = spacetime->properties(), cr = attributes(spacetime->id());
    CHECK_EQ(cp.value("rank", Json()), Json(4));
    CHECK(same(cp, cr, "rank"));   // the rows too: not capped at 3
    CHECK_EQ(cp.value("betti", Json()), Json::array({1, 0, 0, 0, 0}));
    CHECK(same(cp, cr, "betti") && same(cp, cr, "euler_characteristic"));
    CHECK_EQ(cr.value("euler_characteristic", Json()), Json(1));
    const auto sensors = Manifold::points(memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 0, 1, 0}, {3, 3}), "channels");
    const auto sensors_in_time = product({sensors, box, clock});   // three points x a box x a line: three separate copies
    CHECK_EQ(sensors_in_time->property("betti"), Json::array({3, 0, 0, 0, 0}));
    CHECK_EQ(attributes(sensors_in_time->id()).value("betti", Json()), Json::array({3, 0, 0, 0, 0}));
    CHECK_EQ(nxr::core::kunneth({{1, 1}, {1, 1}}), (std::vector<std::int64_t>{1, 2, 1}));   // a torus: the circle's twice
    CHECK_EQ(nxr::core::kunneth({{2, 1}, {}}), (std::vector<std::int64_t>{0}));            // a factor with no cell: nothing
    spacetime->keep_homology({1, 0, 0, 0, 0});   // the same numbers: nothing to keep, nothing refused
    bool refused_homology = false;
    try { spacetime->keep_homology({1, 1, 0, 0, 0}); } catch (const Error&) { refused_homology = true; }
    CHECK(refused_homology);

    // the tesseract cells: cubes x steps (24 x 5 = 120)
    const auto pick = Selection::cells(spacetime, memory_source(std::vector<std::int32_t>{0, 5, 119}, {3}), 0, "tesseracts", "", {3, 1});
    const Json kr = attributes(pick->id());
    CHECK_EQ(kr.value("n_elements", Json()), Json(3));
    CHECK_EQ(kr.value("cell", Json()), Json("3,1"));
    CHECK_EQ(kr.value("degree", Json()), Json(4));   // its cells' total rank
    CHECK_EQ(kr.value("factors", Json()), Json::array({box->id(), clock->id()}));
    const Related on_which = pick->relation("manifold");   // the product itself, not its first factor
    CHECK(std::get_if<std::shared_ptr<Manifold>>(&on_which) && std::get<std::shared_ptr<Manifold>>(on_which)->id() == spacetime->id());
    CHECK_EQ(pick->property("cell"), Json("3,1"));
    bool refused_pick = false;
    try { Selection::cells(spacetime, memory_source(std::vector<std::int32_t>{120}, {1}), 0, "past the end", "", {3, 1}); } catch (const Error&) { refused_pick = true; }
    CHECK(refused_pick);   // 120 cells of that bidegree: 0 .. 119
    refused_pick = false;
    try { Selection::cells(spacetime, memory_source(std::vector<std::int32_t>{0}, {1}), 4); } catch (const Error&) { refused_pick = true; }
    CHECK(refused_pick);   // rank 4 by its total alone: name the bidegree
    refused_pick = false;
    try { Selection::cells(spacetime, memory_source(std::vector<std::int32_t>{0}, {1}), 0, "x", "", {4, 0}); } catch (const Error&) { refused_pick = true; }
    CHECK(refused_pick);   // a rank outside its factor's
    refused_pick = false;
    try { Selection::cells(spacetime, memory_source(std::vector<std::int32_t>{0}, {1}), 3, "x", "", {3, 1}); } catch (const Error&) { refused_pick = true; }
    CHECK(refused_pick);   // a rank that is not their sum
    const auto below = Selection::cells(spacetime, memory_source(std::vector<std::int32_t>{0, 1}, {2}), 0, "vertices");   // the cells of rank 0 as before
    CHECK_EQ(attributes(below->id()).value("cell", Json()), Json("0"));

    std::vector<std::int32_t> codes(120, 0);
    codes[7] = 1;
    codes[119] = -1;
    const auto regions = Field::labelling(spacetime, memory_source(std::move(codes), {120}), {"quiet", "burst"}, 0, "regions", "", {3, 1});
    CHECK_EQ(regions->property("cells")["key"], Json("3,1"));
    CHECK_EQ(regions->property("n_values"), Json(120));
    CHECK_EQ(attributes(regions->id()).value("degree", Json()), Json(4));   // its cells' total rank: one degree a factor
    bool refused_labelling = false;
    try { Field::labelling(spacetime, memory_source(std::vector<std::int32_t>(60, 0), {60}), {}, 0, "short", "", {3, 1}); } catch (const Error&) { refused_labelling = true; }
    CHECK(refused_labelling);   // a code for each of the 120 cells of that bidegree
  }

  // a pick of cells, and an operator
  const auto pick = Selection::cells(pts, memory_source(std::vector<std::int32_t>{0, 2}, {2}), 0, "two");
  const Json kr = attributes(pick->id());
  CHECK_EQ(kr.value("kind", Json()), Json("cells"));
  CHECK_EQ(kr.value("n_elements", Json()), Json(2));
  CHECK_EQ(kr.value("manifold", Json()), Json(pts->id()));
  const auto mix = Operator::made(pts, pts, memory_source(std::vector<double>(9, 0.0), {3, 3}), "mix");
  const Json mr = attributes(mix->id());
  CHECK_EQ(mr.value("n_rows", Json()), Json(3));
  CHECK_EQ(mr.value("n_cols", Json()), Json(3));
  CHECK_EQ(mr.value("in_manifold", Json()), Json(pts->id()));
  CHECK_EQ(mr.value("linear", Json()), Json(true));
  // a volume's factors: three lines from its attributes, with the volume's id and the axis as their ids; no array is read
  const auto volume = Manifold::volume({4, 3, 2}, {2, 0, 0, -10, 0, 3, 0, -20, 0, 0, 4, 5, 0, 0, 0, 1}, {"i", "j", "k"}, "grid");
  const auto lines = volume->factor_manifolds();
  CHECK_EQ(lines.size(), std::size_t(3));
  const std::int64_t counts[3] = {4, 3, 2};
  const double steps[3] = {2, 3, 4};
  const char* axes[3] = {"i", "j", "k"};
  for (std::size_t a = 0; a < 3 && lines.size() == 3; ++a) {
    CHECK_EQ(lines[a]->id(), volume->id() + "#" + axes[a]);
    CHECK_EQ(lines[a]->kind().value_or(""), std::string("line"));
    CHECK_EQ(lines[a]->property("n_vertices"), Json(counts[a]));
    CHECK_EQ(lines[a]->property("spacing"), Json(steps[a]));
    CHECK_EQ(lines[a]->property("unit"), Json("mm"));
    CHECK_EQ(lines[a]->property("dimensions")[0].value("name", Json()), Json(axes[a]));
    const Json lr2 = attributes(lines[a]->id());   // the rows the line keeps say the same
    CHECK_EQ(lr2.value("n_vertices", Json()), Json(counts[a]));
    CHECK_EQ(lr2.value("spacing", Json()), Json(steps[a]));
  }
  CHECK_EQ(volume->property("factors"), Json::array({volume->id() + "#i", volume->id() + "#j", volume->id() + "#k"}));
  const auto again = volume->factor_manifolds();   // the same volume, the same lines
  for (std::size_t a = 0; a < 3 && again.size() == 3 && lines.size() == 3; ++a) CHECK_EQ(again[a]->id(), lines[a]->id());
  const auto other = Manifold::volume({4, 3, 2}, {}, {"x", "y", "z"}, "other");   // another volume, other lines, named for its axes
  CHECK(other->factor_manifolds()[0]->id() != lines[0]->id() && other->factor_manifolds()[2]->property("dimensions")[0].value("name", Json()) == Json("z"));
  bool refused = false;
  try { line->factor_manifolds(); } catch (const Error& e) { refused = std::string(e.what()).find("no volume") != std::string::npos; }
  CHECK(refused);   // a line is no volume: a product's factors are read with `factor`
  CHECK_EQ(line->property("factors"), Json());

  // ONE ID, ONE OBJECT (#440): a made object kept again under its id, as it is, is found; another object under that id (another value type, another
  // class) is refused, and the id still reads the first object's rows
  const auto refused_with = [](auto&& keep_again) {
    try { keep_again(); } catch (const Error& e) { return std::string(e.what()).find("never kept again") != std::string::npos || std::string(e.what()).find("names a field") != std::string::npos; }
    return false;
  };
  keep_field("reused-id", {Json{{"manifold_id", pts->id()}}}, "scalar", "V", MadeArray{"values", "float64", {3}});
  keep_field("reused-id", {Json{{"manifold_id", pts->id()}}}, "scalar", "V", MadeArray{"values", "float64", {3}});   // the same object: found, nothing refused
  CHECK(refused_with([&] { keep_field("reused-id", {Json{{"manifold_id", pts->id()}}}, "vector3", "V", MadeArray{"values", "float64", {3, 3}}); }));
  CHECK(refused_with([&] { keep_field("reused-id", {Json{{"manifold_id", pts->id()}}}, "scalar", "T", MadeArray{"values", "float64", {3}}); }));
  CHECK(refused_with([&] { keep_selection("reused-id", "cells", pts->id(), 0, MadeArray{"members", "int64", {2}}); }));
  const Json reused = attributes("reused-id");
  CHECK_EQ(reused.value("value_type", Json()), Json("scalar"));
  CHECK_EQ(reused.value("unit", Json()), Json("V"));
  return nxrtest::finish("test_made_rows");
}
