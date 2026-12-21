// THE ANALYTIC ROUTE (design 8e): manifolds made from attributes, fields defined by formulas in the manifold's own coordinates, operators applied and a
// selection made by a threshold, planned (check_fits, describe) and run by the C++ engine (execute), with no stored data and no file opened.
//   1. a time line: sin(2 pi 10 time) evaluated at its samples; a formula in a coordinate the line does not offer is refused, naming what it offers;
//   2. a lattice: f = x^2 + y^2 + z^2; its grid Laplacian is -6 inside; the threshold f < 9 keeps exactly the voxels inside the ball of radius 3;
//      one composition (formula -> Laplacian -> add 6, and the threshold) run at once, every object made, none stored.
//   3. the declared result of an expression (components, value type, frame, unit, rank): the accepted cases with their attributes, and every refusal,
//      each naming the attribute and checked against the manifold's own attributes before anything runs;
//   4. a product offers its factors' coordinates together: sin(2 pi 10 time) exp(-x^2) on sensors x time, values checked (the first factor fastest).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>

#include "check.h"
#include "nxr/io/classes/classes.h"
#include "nxr/session/describe.h"

namespace cl = nxr::io::classes;
namespace ss = nxr::session;
using nxr::io::Json;

namespace {
// a made field's values as floats, whichever precision it is held in (precision follows the input: float64 inputs give float64 values)
std::vector<float> floats_of(const cl::ArraySource& a) {
  const auto bytes = a.read();
  if (a.dtype() == "float64") {
    std::vector<double> d(bytes.size() / 8);
    std::memcpy(d.data(), bytes.data(), bytes.size());
    return std::vector<float>(d.begin(), d.end());
  }
  std::vector<float> v(bytes.size() / 4);
  std::memcpy(v.data(), bytes.data(), bytes.size());
  return v;
}
template <class F>
std::string refusal(F f) {
  try { f(); } catch (const std::exception& e) { return e.what(); }
  return "";
}
}  // namespace

int main() {
  // 1. a time line, 1000 samples at 1 kHz
  const auto clock = cl::Manifold::line(1000, 0.001, "s", 0.0, "clock", "time");
  const auto wave = cl::Operator::function("expression", clock, clock, {{"expression", "sin(2*pi*10*time)"}}, {}, "wave");
  CHECK(wave->property("library") == "L-P11" && wave->property("linear") == false);
  {
    const auto out = ss::execute(ss::Composition{{}, {{wave, {}, "w", "wave"}}, {"w"}});
    const auto f = std::dynamic_pointer_cast<cl::Field>(out.at("w"));
    CHECK(f && !f->stored());
    const auto v = floats_of(*f->array("values"));
    CHECK_EQ(v.size(), std::size_t(1000));
    double worst = 0;
    for (std::size_t k = 0; k < v.size(); ++k) worst = std::max(worst, std::fabs(v[k] - std::sin(2 * M_PI * 10 * 0.001 * double(k))));
    CHECK(worst < 1e-6);
    const auto wrong = cl::Operator::function("expression", clock, clock, {{"expression", "sin(x)"}}, {}, "wrong");
    const std::string why = refusal([&] { ss::check_fits(ss::Composition{{}, {{wrong, {}, "w", ""}}, {"w"}}); });
    CHECK(why.find("reads 'x'") != std::string::npos && why.find("\"time\"") != std::string::npos);
    const auto broken = cl::Operator::function("expression", clock, clock, {{"expression", "sin(time"}}, {}, "broken");
    CHECK(refusal([&] { ss::check_fits(ss::Composition{{}, {{broken, {}, "w", ""}}, {"w"}}); }).find("expected ')'") != std::string::npos);
  }

  // 2. a 9 x 9 x 9 lattice of unit voxels centred on the origin
  const auto ball = cl::Manifold::volume({9, 9, 9}, {1, 0, 0, -4, 0, 1, 0, -4, 0, 0, 1, -4, 0, 0, 0, 1}, {"i", "j", "k"}, "lattice");
  const auto radius2 = cl::Operator::function("expression", ball, ball, {{"expression", "x^2 + y^2 + z^2"}}, {}, "radius squared");
  const auto laplacian = cl::Operator::function("laplacian", ball, ball, {}, {}, "grid laplacian");
  const auto plus6 = cl::Operator::function("add", ball, ball, {{"c", 6.0}}, {}, "plus 6");
  const auto inside = cl::Operator::function("threshold", ball, ball, {{"high", 9.0}}, {}, "inside radius 3");
  CHECK(laplacian->property("library") == "L-E02" && inside->property("library") == "L-S05");
  const ss::Composition c{{},
                          {{radius2, {}, "f", "f"},
                           {laplacian, {{"x", "f"}}, "Lf", "Lf"},
                           {plus6, {{"x", "Lf"}}, "Lf+6", "Lf+6"},
                           {inside, {{"x", "f"}}, "in", "inside"}},
                          {"f", "Lf+6", "in"}};
  const Json fields = ss::check_fits(c);   // attributes only
  CHECK(fields.size() == 4 && fields[3]["value_type"] == "binary" && fields[1]["manifold"]["kind"] == "lattice");
  const auto out = ss::execute(c);
  const auto f = std::dynamic_pointer_cast<cl::Field>(out.at("f"));
  const auto zero = std::dynamic_pointer_cast<cl::Field>(out.at("Lf+6"));
  const auto sel = std::dynamic_pointer_cast<cl::Selection>(out.at("in"));
  CHECK(f && zero && sel && !sel->stored());
  const auto fv = floats_of(*f->array("values")), zv = floats_of(*zero->array("values"));
  CHECK(fv[0] == 48.0f && fv[4 * 81 + 4 * 9 + 4] == 0.0f);   // the corner (-4,-4,-4) and the centre
  bool interior_zero = true;
  for (int i = 1; i < 8; ++i)
    for (int j = 1; j < 8; ++j)
      for (int k = 1; k < 8; ++k) interior_zero = interior_zero && zv[i * 81 + j * 9 + k] == 0.0f;
  CHECK(interior_zero);
  std::set<std::int64_t> expected;
  for (int i = 0; i < 9; ++i)
    for (int j = 0; j < 9; ++j)
      for (int k = 0; k < 9; ++k)
        if ((i - 4) * (i - 4) + (j - 4) * (j - 4) + (k - 4) * (k - 4) < 9) expected.insert(i * 81 + j * 9 + k);
  const auto bytes = sel->array("values")->read();
  std::set<std::int64_t> kept;
  for (std::size_t k = 0; k < bytes.size() / 8; ++k) {
    std::int64_t v;
    std::memcpy(&v, bytes.data() + 8 * k, 8);
    kept.insert(v);
  }
  CHECK(kept == expected && kept.size() == 93);
  std::printf("  %zu of 729 voxels inside radius 3; the Laplacian of x^2+y^2+z^2 is -6 at every interior voxel\n", kept.size());

  // 3. the declared result
  {
    auto fits = [&](const std::shared_ptr<cl::Manifold>& on, const Json& params) {
      return ss::check_fits(ss::Composition{{}, {{cl::Operator::function("expression", on, on, params, {}, "declared"), {}, "d", "d"}}, {"d"}});
    };
    auto why = [&](const std::shared_ptr<cl::Manifold>& on, const Json& params) { return refusal([&] { fits(on, params); }); };
    auto has = [](const std::string& text, const char* part) { return text.find(part) != std::string::npos; };

    // accepted, with their attributes: two formulas are the two components of a vector, the components fastest; the unit is recorded, never inferred
    {
      const Json params{{"expression", Json::array({"sin(time)", "cos(time)"})}, {"unit", "nA*m"}};
      const Json made = fits(clock, params)[0];
      CHECK(made["components"] == 2 && made["channels"] == 2 && made["value_type"] == "vector2" && made["unit"] == "nA*m" && made["rank"] == 0 && made["frame"] == "ambient");
      const auto c = ss::Composition{{}, {{cl::Operator::function("expression", clock, clock, params, {}, "pair"), {}, "p", "pair"}}, {"p"}};
      const Json document = ss::describe(c).document["fields"][0];
      CHECK(document["components"] == 2 && document["value_type"] == "vector2" && document["unit"] == "nA*m" && document["rank"] == 0);
      const auto f = std::dynamic_pointer_cast<cl::Field>(ss::execute(c).at("p"));
      CHECK(f && f->property("value_type") == "vector2" && f->property("unit") == "nA*m" && f->property("n_components") == 2);
      const auto v = floats_of(*f->array("values"));
      CHECK_EQ(v.size(), std::size_t(2000));
      double worst = 0;
      for (std::size_t k = 0; k < 1000; ++k)
        worst = std::max({worst, std::fabs(v[2 * k] - std::sin(0.001 * double(k))), std::fabs(v[2 * k + 1] - std::cos(0.001 * double(k)))});
      CHECK(worst < 1e-6);
    }
    {   // one formula, no unit: a scalar, dimensionless (stated: the empty unit)
      const Json made = fits(clock, {{"expression", "time"}})[0];
      CHECK(made["components"] == 1 && made["value_type"] == "scalar" && made["unit"] == "" && !made.contains("frame"));
      const Json three = fits(clock, {{"expression", Json::array({"time", "2*time", "3*time"})}, {"components", 3}})[0];
      CHECK(three["value_type"] == "vector3" && three["components"] == 3);
    }
    {   // a labelling: one formula's integer codes
      const auto c = ss::Composition{{}, {{cl::Operator::function("expression", clock, clock, {{"expression", "floor(time * 10)"}, {"value_type", "labelling"}}, {}, "tenths"), {}, "l", "tenths"}}, {"l"}};
      CHECK(ss::check_fits(c)[0]["value_type"] == "integer");
      const auto f = std::dynamic_pointer_cast<cl::Field>(ss::execute(c).at("l"));
      CHECK(f && f->property("value_type") == "integer" && f->array("values")->dtype() == "int32");
      const auto bytes = f->array("values")->read();
      std::int32_t at_half = -1, at_end = -1;
      std::memcpy(&at_half, bytes.data() + 4 * 500, 4);
      std::memcpy(&at_end, bytes.data() + 4 * 999, 4);
      CHECK(at_half == 5 && at_end == 9);
    }
    // the components, the value type, the frame, the unit and the rank are each checked, naming the attribute
    CHECK(has(why(clock, {{"expression", "time"}, {"components", 2}}), "components is 2 but 1 formula is given"));
    CHECK(has(why(clock, {{"expression", Json::array({"time", "time"})}, {"components", 3}}), "components is 3 but 2 formulas are given"));
    CHECK(has(why(clock, {{"expression", Json::array({"time", "time"})}, {"value_type", "scalar"}}), "value_type 'scalar' takes one formula"));
    CHECK(has(why(clock, {{"expression", "time"}, {"value_type", "vector"}}), "value_type 'vector' takes 2 or 3 formulas"));
    CHECK(has(why(clock, {{"expression", Json::array({"time", "time", "time", "time"})}}), "value_type 'vector' takes 2 or 3 formulas"));
    CHECK(has(why(clock, {{"expression", "time"}, {"value_type", "complex"}}), "'complex' is not supported"));
    CHECK(has(why(clock, {{"expression", "time"}, {"value_type", "tensor"}}), "value_type is scalar, vector or labelling"));
    CHECK(has(why(clock, {{"expression", "time"}, {"unit", 5}}), "unit is text"));
    CHECK(has(why(clock, {{"expression", "time"}, {"value_type", "labelling"}, {"unit", "mm"}}), "codes have no unit"));
    CHECK(has(why(clock, {{"expression", Json::array({"time", "time"})}, {"frame", "tangent"}}), "needs a surface"));
    CHECK(has(why(clock, {{"expression", "time"}, {"frame", "tangent"}}), "'tangent' is for 2 or 3 components"));
    CHECK(has(why(clock, {{"expression", "time"}, {"frame", "body"}}), "frame is ambient or tangent"));
    CHECK(has(why(ball, {{"expression", Json::array({"x", "y", "z"})}, {"frame", "tangent"}}), "needs a surface"));   // a volume has no tangent frame
    // a surface offers a tangent frame (the field then states it); the C++ engine does not realise one yet, and says so
    {
      const auto sheet = cl::Manifold::surface(cl::memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0}, {4, 3}), cl::memory_source(std::vector<std::int32_t>{0, 1, 2, 0, 2, 3}, {2, 3}), "sheet",
                                               nullptr, Json(), Json(), "", cl::memory_source(std::vector<std::int32_t>{0, 1, 1, 2, 2, 0, 2, 3, 3, 0}, {5, 2}));   // its five edges are given
      const Json params{{"expression", Json::array({"x", "y"})}, {"frame", "tangent"}};
      const Json made = fits(sheet, params)[0];
      CHECK(made["frame"] == "tangent" && made["value_type"] == "vector2");
      CHECK(has(refusal([&] { ss::execute(ss::Composition{{}, {{cl::Operator::function("expression", sheet, sheet, params, {}, "t"), {}, "t", ""}}, {"t"}}); }), "tangent frame"));
      // values on edges are integrals over the cells: composition with the exterior derivative, never a point value
      CHECK(has(why(sheet, {{"expression", "x"}, {"rank", 1}}), "apply d0"));
      CHECK(has(why(sheet, {{"expression", "x"}, {"rank", 2}}), "apply d1"));
      CHECK(has(why(sheet, {{"expression", "x"}, {"rank", 7}}), "rank is 0, 1, 2 or 3"));
    }
    // a rank the manifold has no cells of: points have no edges, a surface no volumes
    {
      const auto sensors = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 2, 0, 0}, {3, 3}), "sensors");
      CHECK(has(why(sensors, {{"expression", "x"}, {"rank", 1}}), "has no cells of rank 1"));
      CHECK(fits(sensors, {{"expression", "x"}})[0]["rank"] == 0);
    }
  }

  // 4. a product: sensors x time offers x y z and time together; a formula on it is one value a cell, the first factor (the sensors) fastest
  {
    const auto sensors = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 2, 0, 0}, {3, 3}), "sensors");
    const auto time = cl::Manifold::line(5, 0.025, "s", 0.0, "short time", "time");
    const auto both = cl::product({sensors, time});
    const auto wave = cl::Operator::function("expression", both, both, {{"expression", "sin(2*pi*10*time) * exp(-x^2)"}}, {}, "wave on sensors x time");
    const ss::Composition c{{}, {{wave, {}, "w", "wave"}}, {"w"}};
    const Json made = ss::check_fits(c)[0];
    CHECK(made["manifold"]["count"] == 15 && made["channels"] == 1);
    const auto f = std::dynamic_pointer_cast<cl::Field>(ss::execute(c).at("w"));
    CHECK(f);
    const auto v = floats_of(*f->array("values"));
    CHECK_EQ(v.size(), std::size_t(15));
    double worst = 0;
    for (int t = 0; t < 5; ++t)
      for (int sensor = 0; sensor < 3; ++sensor)
        worst = std::max(worst, std::fabs(v[sensor + 3 * t] - std::sin(2 * M_PI * 10 * 0.025 * t) * std::exp(-double(sensor) * sensor)));
    CHECK(worst < 1e-6);
    CHECK(std::fabs(v[1 + 3 * 1] - std::sin(2 * M_PI * 10 * 0.025) * std::exp(-1.0)) < 1e-6);   // sensor 1 at the second sample
    // each factor's names are refused where they are not offered; a name two factors both offer is refused, naming both
    const auto bad = cl::Operator::function("expression", both, both, {{"expression", "sin(frequency)"}}, {}, "bad");
    const std::string why = refusal([&] { ss::check_fits(ss::Composition{{}, {{bad, {}, "w", ""}}, {"w"}}); });
    CHECK(why.find("reads 'frequency'") != std::string::npos && why.find("\"time\"") != std::string::npos && why.find("\"x\"") != std::string::npos);
    const auto other = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 1, 0, 0, 2, 0}, {2, 3}), "landmarks");
    const auto clash = cl::product({sensors, other});
    const auto op = cl::Operator::function("expression", clash, clash, {{"expression", "x"}}, {}, "clash");
    const std::string clashed = refusal([&] { ss::check_fits(ss::Composition{{}, {{op, {}, "w", ""}}, {"w"}}); });
    CHECK(clashed.find("'sensors' and 'landmarks'") != std::string::npos && clashed.find("'x'") != std::string::npos);
    // a lattice factor too: voxel axes and x y z with the time line; the lattice's voxels fastest
    const auto cube = cl::Manifold::volume({2, 2, 2}, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {"i", "j", "k"}, "cube");
    const auto movie = cl::product({cube, time});
    const auto tick = cl::Operator::function("expression", movie, movie, {{"expression", "100 * time + 4 * i + 2 * j + k"}}, {}, "tick");
    const auto g = std::dynamic_pointer_cast<cl::Field>(ss::execute(ss::Composition{{}, {{tick, {}, "g", ""}}, {"g"}}).at("g"));
    const auto gv = floats_of(*g->array("values"));
    CHECK_EQ(gv.size(), std::size_t(40));
    CHECK(std::fabs(gv[7 + 8 * 2] - (100 * 0.05 + 7)) < 1e-4 && std::fabs(gv[0] - 0) < 1e-6);
  }

  return nxrtest::finish("test_analytic_route");
}
