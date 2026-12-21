// THE MAKE `interpolate_sensors` (L-M23 topography interpolation; session/src/makes.h): the spherical spline of the sensors' values onto the points of a
// surface, as one dense operator [surface vertices x sensors]. Synthetic only: sensors on the upper cap of a sphere (a Fibonacci spiral), the surface a
// made icosahedral sphere of the same radius (the `parametric` make), both in one coordinate system. The spline itself equals MNE-Python's (test_spherical_spline).
//   operator   dense, from the sensors to the surface, [vertices x sensors]; each row sums to 1; a smooth field on the sensors carried to the surface where
//              the sensors cover it is the field itself, to a stated tolerance
//   options    stated back in the operator's producer; another stiffness or a given centre makes another operator (another id); the same make again the same id
//   refusals   a coordinate system that differs, `from` that is no points manifold, an option out of range, fewer than four sensors
// THE MAKE `fit_sphere` (L-M23, the sphere the points lie on): sensors on a cap of a sphere about an offset centre give back that centre and radius (the geometric and
// the algebraic cost), in the note; nothing is made; refusals: fewer than four points, an unknown cost.
#include <cmath>
#include <cstdio>
#include <cstring>

#include "nxr/io/classes/classes.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
using nxr::io::Json;
using namespace nxr::session;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
std::vector<double> doubles(const cl::ArraySource& s) {
  const auto b = s.read();
  std::vector<double> v(static_cast<std::size_t>(s.size()));
  for (std::size_t k = 0; k < v.size(); ++k) {
    if (s.dtype() == "float64") std::memcpy(&v[k], b.data() + 8 * k, 8);
    else { float f; std::memcpy(&f, b.data() + 4 * k, 4); v[k] = f; }
  }
  return v;
}
// a smooth field of low degree on the sphere of radius R
double smooth(const double* p, double R) { return p[2] / R + 0.5 * p[0] * p[1] / (R * R) - 0.3 * p[0] / R; }
}  // namespace

int main() {
  const double R = 0.09;
  Session session;
  const Json frame{{"name", "head"}, {"unit", "m"}};
  const Operation made_surface = session.run("parametric", Json{{"domain", {{"icosahedral", {{"subdivisions", 3}}}}}, {"positions", Json::array({"0.09*x", "0.09*y", "0.09*z"})}, {"coordinate_system", frame}});
  CHECK(made_surface.applied());
  if (!made_surface.applied()) { std::printf("  %s\n", made_surface.result.c_str()); return 1; }
  const auto surface = std::dynamic_pointer_cast<cl::Manifold>(session.object(made_surface.arguments["made"]["surface"].get<std::string>()));
  const auto vertices = doubles(*surface->array("positions"));
  const std::size_t V = vertices.size() / 3;

  // 40 sensors on the cap z > 0.1 R (a Fibonacci spiral)
  std::vector<double> sensors;
  const int S = 40;
  for (int i = 0; i < S; ++i) {
    const double z = 0.1 + 0.9 * (i + 0.5) / S, r = std::sqrt(1 - z * z), phi = i * 2.399963229728653;
    sensors.insert(sensors.end(), {R * r * std::cos(phi), R * r * std::sin(phi), R * z});
  }
  const auto from = cl::Manifold::points(cl::memory_source(std::vector<double>(sensors), {S, 3}), "sensors", frame);
  session.put_made(from);

  const Operation op = session.run("interpolate_sensors", Json{{"from", from->id()}, {"to", surface->id()}});
  CHECK(op.applied());
  if (!op.applied()) { std::printf("  %s\n", op.result.c_str()); return 1; }
  const auto interpolation = std::dynamic_pointer_cast<cl::Operator>(session.object(op.arguments["made"]["interpolation"].get<std::string>()));
  CHECK(interpolation && std::get<std::shared_ptr<cl::Manifold>>(interpolation->relation("from_manifold")) == from && std::get<std::shared_ptr<cl::Manifold>>(interpolation->relation("to_manifold")) == surface);
  const auto w = doubles(*interpolation->array("values"));
  CHECK(w.size() == V * S);

  // rows sum to 1; a smooth field on the sensors is carried to the surface where the sensors cover it
  double worst_row = 0, worst_field = 0;
  std::size_t covered = 0;
  for (std::size_t v = 0; v < V; ++v) {
    double sum = 0, got = 0;
    for (int k = 0; k < S; ++k) { sum += w[v * S + k]; got += w[v * S + k] * smooth(&sensors[3 * k], R); }
    worst_row = std::max(worst_row, std::abs(sum - 1));
    if (vertices[3 * v + 2] > 0.3 * R) { ++covered; worst_field = std::max(worst_field, std::abs(got - smooth(&vertices[3 * v], R))); }
  }
  std::printf("  rows sum to 1 within %.2e; the smooth field is carried within %.3f over %zu covered vertices\n", worst_row, worst_field, covered);
  CHECK(worst_row < 1e-9 && covered > 50);
  CHECK(worst_field < 0.01);

  // the producer states the options; the same make again, the same id; another option, another operator
  const Json producer = interpolation ? interpolation->property("producer") : Json();
  CHECK(producer.is_object() && producer["parameters"]["stiffness"] == 4 && producer["parameters"]["legendre_terms"] == 50 && producer["parameters"]["centre"] == "fitted");
  const Operation again = session.run("interpolate_sensors", Json{{"from", from->id()}, {"to", surface->id()}});
  CHECK(again.applied() && again.arguments["made"] == op.arguments["made"]);
  const Operation stiffer = session.run("interpolate_sensors", Json{{"from", from->id()}, {"to", surface->id()}, {"stiffness", 3}, {"centre", Json::array({0, 0, 0})}});
  CHECK(stiffer.applied() && stiffer.arguments["made"] != op.arguments["made"]);

  // refusals, with their reasons
  const auto refusal = [&](Json args, const std::string& words) {
    const Operation r = session.run("interpolate_sensors", args);
    const bool found = !r.applied() && r.result.find(words) != std::string::npos;
    if (!found) std::printf("  wanted a refusal with \"%s\", got: %s\n", words.c_str(), r.result.c_str());
    return found;
  };
  const auto elsewhere = cl::Manifold::points(cl::memory_source(std::vector<double>(sensors), {S, 3}), "elsewhere", Json{{"name", "scanner"}, {"unit", "m"}});
  session.put_made(elsewhere);
  CHECK(refusal(Json{{"from", elsewhere->id()}, {"to", surface->id()}}, "different coordinate systems"));
  CHECK(refusal(Json{{"from", surface->id()}, {"to", surface->id()}}, "points manifold"));
  CHECK(refusal(Json{{"from", from->id()}, {"to", surface->id()}, {"stiffness", 0}}, "above 0"));
  CHECK(refusal(Json{{"from", from->id()}, {"to", surface->id()}, {"centre", Json::array({0, 0})}}, "three finite numbers"));
  const auto few = cl::Manifold::points(cl::memory_source(std::vector<double>(sensors.begin(), sensors.begin() + 9), {3, 3}), "few", frame);
  session.put_made(few);
  CHECK(refusal(Json{{"from", few->id()}, {"to", surface->id()}}, "at least 4 sensors"));

  // fit_sphere: the cap's sensors moved to an offset centre; the sphere comes back (both costs), nothing is made
  const double offset[3] = {0.01, -0.02, 0.03};
  std::vector<double> moved(sensors);
  for (std::size_t i = 0; i < moved.size(); ++i) moved[i] += offset[i % 3];
  const auto shifted = cl::Manifold::points(cl::memory_source(std::vector<double>(moved), {S, 3}), "shifted sensors", frame);
  session.put_made(shifted);
  for (const char* cost : {"geometric", "algebraic"}) {
    const Operation fit = session.run("fit_sphere", Json{{"points", shifted->id()}, {"cost", cost}});
    CHECK(fit.applied());
    if (!fit.applied()) { std::printf("  %s\n", fit.result.c_str()); continue; }
    const Json sphere = Json::parse(fit.note);
    double error = std::abs(sphere["radius"].get<double>() - R);
    for (int d = 0; d < 3; ++d) error = std::max(error, std::abs(sphere["centre"][d].get<double>() - offset[d]));
    std::printf("  fit_sphere (%s): centre and radius within %.2e m, rms distance %.2e m\n", cost, error, sphere["rms_distance"].get<double>());
    CHECK(error < 1e-6 && sphere["rms_distance"].get<double>() < 1e-6 && sphere["unit"] == "m" && sphere["cost"] == cost);
    CHECK(!fit.arguments.contains("made") || fit.arguments["made"].empty());
  }
  const auto fit_refused = [&](Json args, const std::string& words) {
    const Operation r = session.run("fit_sphere", args);
    const bool found = !r.applied() && r.result.find(words) != std::string::npos;
    if (!found) std::printf("  wanted a refusal with \"%s\", got: %s\n", words.c_str(), r.result.c_str());
    return found;
  };
  CHECK(fit_refused(Json{{"points", few->id()}}, "at least 4"));
  CHECK(fit_refused(Json{{"points", shifted->id()}, {"cost", "robust"}}, "`cost`"));

  if (failures == 0) std::printf("PASS test_make_interpolate_sensors\n");
  return failures == 0 ? 0 : 1;
}
