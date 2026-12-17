// THE ANALYTIC ROUTE (design 8e): manifolds made from attributes, fields defined by formulas in the manifold's own coordinates, operators applied and a
// selection made by a threshold, planned (check_fits, describe) and run by the C++ engine (execute), with no stored data and no file opened.
//   1. a time line: sin(2 pi 10 time) evaluated at its samples; a formula in a coordinate the line does not offer is refused, naming what it offers;
//   2. a lattice: f = x^2 + y^2 + z^2; its grid Laplacian is -6 inside; the threshold f < 9 keeps exactly the voxels inside the ball of radius 3;
//      one composition (formula -> Laplacian -> add 6, and the threshold) run at once, every object made, none stored.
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
std::vector<float> floats_of(const cl::ArraySource& a) {
  const auto bytes = a.read();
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
  return nxrtest::finish("test_analytic_route");
}
