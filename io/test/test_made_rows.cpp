// Made objects are rows too: each maker keeps a made object's rows in the memory store, and its attributes read from those rows (properties_of) are the
// ones the classes give the made object today (the oracle of the class switch). Synthetic objects only.
#include <cstring>

#include "check.h"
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
  keep_line(line->id(), 5, 0.25, "s", 1.0, "time");
  const Json lp = line->properties(), lr = attributes(line->id());
  for (const char* p : {"kind", "n_vertices", "n_edges", "rank", "unit", "origin", "spacing", "rate", "measure"}) CHECK(same(lp, lr, p));

  // a surface: two triangles
  const auto positions = memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0}, {4, 3});
  const auto faces = memory_source(std::vector<std::int32_t>{0, 1, 2, 1, 3, 2}, {2, 3});
  const auto surface = Manifold::surface(positions, faces, "cortex");
  keep_surface(surface->id(), 4, 5, 2, MadeArray{"positions", "float64", {4, 3}}, MadeArray{"cells_2", "int32", {2, 3}}, std::nullopt, Json(),
               Json{{"measure", surface->property("measure")}, {"bounding_box", surface->property("bounding_box")}}, std::nullopt, Json());
  const Json sp = surface->properties(), sr = attributes(surface->id());
  for (const char* p : {"kind", "n_vertices", "n_faces", "rank", "measure"}) CHECK(same(sp, sr, p));
  CHECK_EQ(sr.value("n_edges", Json()), Json(5));

  // points
  const auto pts = Manifold::points(memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 0, 1, 0}, {3, 3}), "sensors");
  keep_points(pts->id(), MadeArray{"positions", "float64", {3, 3}}, Json());
  const Json pp = pts->properties(), pr = attributes(pts->id());
  for (const char* p : {"kind", "n_vertices", "rank"}) CHECK(same(pp, pr, p));

  // a field on the points, and a complex one
  const auto gain = Field::made(pts, memory_source(std::vector<double>{1, 2, 3}, {3}), "gain", "scalar", "V");
  keep_field(gain->id(), {Json{{"manifold_id", pts->id()}}}, "scalar", "V", MadeArray{"values", "float64", {3}});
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
  CHECK_EQ(attributes(on).value("n_vertices", Json()), Json(15));

  // a pick of cells, and an operator
  const auto pick = Selection::cells(pts, memory_source(std::vector<std::int32_t>{0, 2}, {2}), 0, "two");
  keep_selection(pick->id(), "cells", pts->id(), 0, MadeArray{"values", "int32", {2}});
  const Json kr = attributes(pick->id());
  CHECK_EQ(kr.value("kind", Json()), Json("cells"));
  CHECK_EQ(kr.value("n_elements", Json()), Json(2));
  CHECK_EQ(kr.value("manifold", Json()), Json(pts->id()));
  const auto mix = Operator::made(pts, pts, memory_source(std::vector<double>(9, 0.0), {3, 3}), "mix");
  keep_operator(mix->id(), "dense", "", "linear", pts->id(), 0, false, "", pts->id(), 0, false, "", {MadeArray{"values", "float64", {3, 3}}}, Json());
  const Json mr = attributes(mix->id());
  CHECK_EQ(mr.value("n_rows", Json()), Json(3));
  CHECK_EQ(mr.value("n_cols", Json()), Json(3));
  CHECK_EQ(mr.value("in_manifold", Json()), Json(pts->id()));
  CHECK_EQ(mr.value("linear", Json()), Json(true));
  return nxrtest::finish("test_made_rows");
}
