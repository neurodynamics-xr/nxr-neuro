// A VOLUME'S SLICES (the face `slice`: L-M14 sliceOfVolume on the generic route, its objects io's; the form `restriction`): a slice is the cells of the lattice with one axis at one voxel,
// the product of the two remaining factor lines placed in millimetres, and a field on it made from the volume's field by a gather. Synthetic only.
//   the cell order  a volume's values are [D, H, W] as (i, j, k), the LAST axis fastest (flat index (i H + j) W + k); a slice keeps the other two axes in that
//                   order, the later one fastest: its value at (a, b) is the volume's, and the slice manifold lists its factors fastest first (the later axis,
//                   then the earlier), a product's first factor being fastest
//   values          for each axis, several indices (the first, a middle one, the last): every value equals direct indexing
//   placement       the slice manifold's origin and steps put each in-plane voxel where the volume's voxel-to-mm transform puts it; the normal is the fixed axis' step
//   ids             the same volume, axis and index make the same ids (in another call, in another session); another index, another slice and operator
//   refusals        an axis the volume lacks, an index outside it, a manifold that is no volume, a field on another manifold, an operator whose to manifold is the
//                   slice of another volume or of another index, parameters outside the lattice
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <array>

#include "nxr/io/classes/classes.h"
#include "nxr/session/describe.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
using namespace nxr::session;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
template <class T>
std::vector<T> values_of(const cl::ArraySource& s) {
  const auto b = s.read();
  std::vector<T> v(b.size() / sizeof(T));
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}
bool refused_with(const std::function<void()>& f, const std::string& words) {
  try {
    f();
  } catch (const std::exception& e) {
    const bool found = std::string(e.what()).find(words) != std::string::npos;
    if (!found) std::printf("  refused, but not as expected (wanted \"%s\"): %s\n", words.c_str(), e.what());
    return found;
  }
  std::printf("  not refused (wanted \"%s\")\n", words.c_str());
  return false;
}
std::string result_of(Session& s, const std::string& volume, const std::string& axis, std::int64_t index) {
  return s.run("slice", {{"volume", volume}, {"axis", axis}, {"index", index}}).result;
}
}  // namespace

int main() {
  const std::array<std::int64_t, 3> shape{4, 3, 5};   // D, H, W: all different, so a wrong axis shows
  const std::vector<double> to_mm = {2, 0, 0, -10, 0, 3, 0, -20, 0, 0, 4, 5, 0, 0, 0, 1};
  const auto volume = cl::Manifold::volume({shape[0], shape[1], shape[2]}, to_mm, {"i", "j", "k"}, "grid", Json{{"name", "scs"}});
  std::vector<float> data(60);
  for (std::int64_t i = 0; i < shape[0]; ++i)
    for (std::int64_t j = 0; j < shape[1]; ++j)
      for (std::int64_t k = 0; k < shape[2]; ++k) data[static_cast<std::size_t>((i * shape[1] + j) * shape[2] + k)] = static_cast<float>(100 * i + 10 * j + k);
  const auto field = cl::Field::made(volume, cl::memory_source(data, {60}), "intensity", "scalar", "1");
  std::vector<float> pairs(120);   // two channels: the value and its negative
  for (std::size_t c = 0; c < 60; ++c) { pairs[2 * c] = data[c]; pairs[2 * c + 1] = -data[c]; }
  const auto two = cl::Field::made(volume, cl::memory_source(pairs, {60, 2}), "pair", "vector2", "1");

  Session session;
  session.put_made(volume);
  session.put_made(field);
  session.put_made(two);

  const char* names[3] = {"i", "j", "k"};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const std::size_t earlier = axis == 0 ? 1 : 0, later = axis == 2 ? 1 : 2;   // the remaining axes in the stored order
    for (const std::int64_t index : {std::int64_t{0}, shape[axis] / 2, shape[axis] - 1}) {
      const Operation op = session.run("slice", {{"volume", volume->id()}, {"axis", names[axis]}, {"index", index}});
      CHECK(op.applied());
      if (!op.applied()) { std::printf("  %s\n", op.result.c_str()); continue; }
      const Json made = op.arguments["made"];
      const auto plane = std::dynamic_pointer_cast<cl::Manifold>(session.object(made["manifold"]));
      const auto restriction = std::dynamic_pointer_cast<cl::Operator>(session.object(made["operator"]));
      const auto first = std::dynamic_pointer_cast<cl::Manifold>(session.object(made["first_line"]));
      const auto second = std::dynamic_pointer_cast<cl::Manifold>(session.object(made["second_line"]));
      CHECK(plane && restriction && first && second);
      if (!(plane && restriction && first && second)) continue;
      // what it is: a product of the two remaining lines, fastest first, with the volume's lines' ids
      const auto lines = plane->made_by();
      CHECK(lines && lines->operation == "product" && lines->of.size() == 2 && lines->of[0]->id() == first->id() && lines->of[1]->id() == second->id());
      CHECK(first->id() == volume->id() + "#" + names[later] && second->id() == volume->id() + "#" + names[earlier]);
      CHECK(plane->property("n_vertices") == shape[earlier] * shape[later]);
      // a product has no kind of its own, read as an object or as its properties (once kept, its rows must not call it points)
      CHECK(!plane->kind());
      CHECK(plane->properties()["kind"].is_null());
      CHECK(plane->properties()["factors"].size() == 2);
      CHECK(plane->property("slice_of") == (Json{{"volume", volume->id()}, {"axis", names[axis]}, {"axis_position", axis}, {"index", index}}));
      CHECK(plane->property("coordinate_system") == volume->property("coordinate_system"));
      CHECK(restriction->form() == "restriction" && restriction->property("library") == "L-M14" && restriction->property("linear") == true);
      CHECK(restriction->property("params") == (Json{{"axis", names[axis]}, {"axis_position", axis}, {"index", index}}));
      // its placement: each in-plane voxel where the volume's transform puts it
      const Json placement = plane->property("placement");
      auto place = [&](std::int64_t a, std::int64_t b, std::size_t c) {   // the voxel of the slice (a along the first factor, b along the second), coordinate c
        std::array<std::int64_t, 3> voxel{};
        voxel[axis] = index;
        voxel[later] = a;
        voxel[earlier] = b;
        return to_mm[4 * c] * voxel[0] + to_mm[4 * c + 1] * voxel[1] + to_mm[4 * c + 2] * voxel[2] + to_mm[4 * c + 3];
      };
      CHECK(placement["unit"] == "mm" && placement["first_axis"] == names[later] && placement["second_axis"] == names[earlier]);
      for (std::size_t c = 0; c < 3; ++c) {
        const double expected_origin = place(0, 0, c), expected_first = place(1, 0, c) - place(0, 0, c), expected_second = place(0, 1, c) - place(0, 0, c);
        CHECK(std::abs(placement["origin"][c].get<double>() - expected_origin) < 1e-12);
        CHECK(std::abs(placement["first"][c].get<double>() - expected_first) < 1e-12);
        CHECK(std::abs(placement["second"][c].get<double>() - expected_second) < 1e-12);
        CHECK(std::abs(placement["normal"][c].get<double>() - to_mm[4 * c + axis]) < 1e-12);
      }
      // the values: the restriction applied to the volume's field is direct indexing, the later axis fastest
      const Composition c{{field}, {{restriction, {{"x", field->id()}}, "slice", "slice"}}, {"slice"}};
      const Json fits = check_fits(c);
      CHECK(fits.size() == 2 && fits[1]["manifold"]["id"] == plane->id() && fits[1]["channels"] == 1 && fits[1]["manifold"]["count"] == shape[earlier] * shape[later]);
      const auto held = execute(c);
      const auto out = std::dynamic_pointer_cast<cl::Field>(held.at("slice"));
      CHECK(out && std::get<std::shared_ptr<cl::Manifold>>(out->relation("manifold"))->id() == plane->id());
      if (!out) continue;
      const auto got = values_of<float>(*out->array("values"));
      CHECK(got.size() == static_cast<std::size_t>(shape[earlier] * shape[later]));
      bool all = got.size() == static_cast<std::size_t>(shape[earlier] * shape[later]);
      for (std::int64_t a = 0; a < shape[earlier] && all; ++a)
        for (std::int64_t b = 0; b < shape[later]; ++b) {
          std::array<std::int64_t, 3> voxel{};
          voxel[axis] = index;
          voxel[earlier] = a;
          voxel[later] = b;
          const float direct = data[static_cast<std::size_t>((voxel[0] * shape[1] + voxel[1]) * shape[2] + voxel[2])];
          all = all && got[static_cast<std::size_t>(a * shape[later] + b)] == direct;
        }
      CHECK(all);
      // channels travel with the cells
      const Composition both{{two}, {{restriction, {{"x", two->id()}}, "pair slice", "pair slice"}}, {"pair slice"}};
      const auto two_out = std::dynamic_pointer_cast<cl::Field>(execute(both).at("pair slice"));
      CHECK(two_out && two_out->array("values")->shape() == (std::vector<std::int64_t>{shape[earlier] * shape[later], 2}));
      if (two_out) {
        const auto pair = values_of<float>(*two_out->array("values"));
        bool ok = pair.size() == 2 * got.size();
        for (std::size_t n = 0; ok && n < got.size(); ++n) ok = pair[2 * n] == got[n] && pair[2 * n + 1] == -got[n];
        CHECK(ok);
      }
    }
  }

  {   // the same volume, axis and index make the same ids, in this session and in another; another index or axis, other ones
    const Operation a = session.run("slice", {{"volume", volume->id()}, {"axis", "k"}, {"index", 2}});
    const Operation b = session.run("slice", {{"volume", volume->id()}, {"axis", "k"}, {"index", 2}});
    CHECK(a.applied() && b.applied() && a.arguments["made"] == b.arguments["made"]);
    Session other;
    other.put_made(volume);
    const Operation c = other.run("slice", {{"volume", volume->id()}, {"axis", "k"}, {"index", 2}});
    CHECK(c.applied() && c.arguments["made"] == a.arguments["made"]);
    const Operation d = session.run("slice", {{"volume", volume->id()}, {"axis", "k"}, {"index", 3}});
    const Operation e = session.run("slice", {{"volume", volume->id()}, {"axis", "j"}, {"index", 2}});
    CHECK(d.applied() && e.applied());
    for (const char* role : {"manifold", "operator"}) CHECK(d.arguments["made"][role] != a.arguments["made"][role] && e.arguments["made"][role] != a.arguments["made"][role]);
    CHECK(d.arguments["made"]["first_line"] == a.arguments["made"]["first_line"]);   // the lines are the volume's, not the slice's
  }

  {   // refusals, with the reason
    CHECK(result_of(session, volume->id(), "w", 0).find("'w' is not an axis of 'grid' (its axes: i, j, k)") != std::string::npos);
    CHECK(result_of(session, volume->id(), "k", 5).find("index 5 is not a voxel of axis k") != std::string::npos);
    CHECK(result_of(session, volume->id(), "i", -1).find("index -1 is not a voxel of axis i") != std::string::npos);
    CHECK(result_of(session, volume->id(), "k", 0).rfind("applied", 0) == 0);
    const auto line = cl::Manifold::line(4, 1.0, "s");
    session.put_made(line);
    CHECK(result_of(session, line->id(), "i", 0).find("`volume` is a volume manifold") != std::string::npos);
    CHECK(result_of(session, "no such manifold", "i", 0).find("`volume` is a volume manifold") != std::string::npos || result_of(session, "no such manifold", "i", 0).rfind("refused", 0) == 0);
    CHECK(session.run("slice", {{"volume", volume->id()}, {"index", 0}}).result.find("the parameter `axis` (the name of one of the volume's axes) is not stated") != std::string::npos);
    CHECK(session.run("slice", {{"volume", volume->id()}, {"axis", "k"}, {"index", 1.5}}).result.find("`index` is a whole number") != std::string::npos);
    CHECK(refused_with([&] { cl::Manifold::slice(volume, "k", 9); }, "not a voxel of axis k"));
    CHECK(refused_with([&] { cl::Manifold::slice(line, "k", 0); }, "slice is of a volume of closed form"));

    // check_fits: a field on another manifold, parameters outside the lattice, a to manifold that is the slice of another volume or another index
    const auto plane = cl::Manifold::slice(volume, "k", 2);
    const auto restriction = cl::Operator::function("restriction", volume, plane, {{"axis", "k"}, {"axis_position", 2}, {"index", 2}}, {}, "restriction");
    const auto elsewhere = cl::Manifold::volume({4, 3, 5}, to_mm, {"i", "j", "k"}, "elsewhere");
    const auto stranger = cl::Field::made(elsewhere, cl::memory_source(data, {60}), "stranger", "scalar", "1");
    CHECK(refused_with([&] { check_fits(Composition{{stranger}, {{restriction, {{"x", stranger->id()}}, "y", "y"}}, {"y"}}); }, "not on its from manifold"));
    const auto beyond = cl::Operator::function("restriction", volume, plane, {{"axis", "k"}, {"axis_position", 3}, {"index", 2}}, {}, "beyond");
    CHECK(refused_with([&] { check_fits(Composition{{field}, {{beyond, {{"x", field->id()}}, "y", "y"}}, {"y"}}); }, "are not its to manifold's slice"));
    const auto other_index = cl::Operator::function("restriction", volume, plane, {{"axis", "k"}, {"axis_position", 2}, {"index", 3}}, {}, "other index");
    CHECK(refused_with([&] { check_fits(Composition{{field}, {{other_index, {{"x", field->id()}}, "y", "y"}}, {"y"}}); }, "are not its to manifold's slice"));
    const auto of_elsewhere = cl::Operator::function("restriction", volume, cl::Manifold::slice(elsewhere, "k", 2), {{"axis", "k"}, {"axis_position", 2}, {"index", 2}}, {}, "of elsewhere");
    CHECK(refused_with([&] { check_fits(Composition{{field}, {{of_elsewhere, {{"x", field->id()}}, "y", "y"}}, {"y"}}); }, "is a slice of another volume"));
    const auto no_slice = cl::Operator::function("restriction", volume, line, {{"axis", "k"}, {"axis_position", 2}, {"index", 2}}, {}, "no slice");
    CHECK(refused_with([&] { check_fits(Composition{{field}, {{no_slice, {{"x", field->id()}}, "y", "y"}}, {"y"}}); }, "is no slice of a volume"));
    const auto not_volume_in = cl::Operator::function("restriction", line, plane, {{"axis", "k"}, {"axis_position", 2}, {"index", 2}}, {}, "from a line");
    const auto on_line = cl::Field::made(line, cl::memory_source(std::vector<float>(4, 1.0f), {4}), "on a line", "scalar", "1");
    CHECK(refused_with([&] { check_fits(Composition{{on_line}, {{not_volume_in, {{"x", on_line->id()}}, "y", "y"}}, {"y"}}); }, "is a slice of another volume"));
  }
  if (failures) std::printf("test_volume_slices: %d failures\n", failures);
  else std::printf("test_volume_slices: ok\n");
  return failures ? 1 : 0;
}
