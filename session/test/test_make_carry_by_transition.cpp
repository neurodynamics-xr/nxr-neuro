// THE MAKE `carry_by_transition` (L-M23 for positions, L-M25 for a field on a lattice; session/src/makes.h): what lies in a transition's from volume (a
// template's surfaces, its brain mask) carried into its to volume. Synthetic only; the transition is made directly (register_affine's are of the same kind).
//   surfaces   each vertex through the affine exactly, the faces kept, in the to volume's coordinate system
//   field      a box mask on the template's 2 mm lattice carried by a shift of whole voxels: nearest gives the box shifted, exactly; trilinear with a level the
//              same; voxels of the to lattice outside the from lattice take the fill
//   ids        derived from the inputs and the options: the same make again has the same ids; another interpolation, other ids
//   refusals   no interpolation (it has no default), a field on another lattice than the transition's from volume, nothing to carry, a surface in another
//              coordinate system than the from volume's, a field option without a field, a transition that is no transition
#include <array>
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
std::shared_ptr<cl::Manifold> volume(std::array<std::int64_t, 3> shape, std::array<double, 3> origin, const std::string& name, const std::string& system) {
  const std::vector<double> to_mm = {2, 0, 0, origin[0], 0, 2, 0, origin[1], 0, 0, 2, origin[2], 0, 0, 0, 1};
  return cl::Manifold::volume({shape[0], shape[1], shape[2]}, to_mm, {"i", "j", "k"}, name, Json{{"name", system}, {"unit", "mm"}});
}
bool inBox(const double* p) { return std::abs(p[0]) <= 10 && std::abs(p[1]) <= 10 && std::abs(p[2]) <= 10; }
}  // namespace

int main() {
  // the template: 24^3 voxels of 2 mm from -23 mm; the subject's volume: 26^3 voxels of 2 mm from -25 mm; the map: a shift of whole voxels
  const auto templateVolume = volume({24, 24, 24}, {-23, -23, -23}, "template", "template_mm");
  const auto subjectVolume = volume({26, 26, 26}, {-25, -25, -25}, "subject", "subject_mm");
  const std::array<double, 3> shift = {6, -4, 8};
  const std::vector<double> affine = {1, 0, 0, shift[0], 0, 1, 0, shift[1], 0, 0, 1, shift[2]};
  const auto transition = cl::Operator::transition(templateVolume, subjectVolume, cl::memory_source(std::vector<double>(affine), {3, 4}), Json::object(), Json::object(),
                                                   "template to subject");
  // the brain mask: the box |x|, |y|, |z| <= 10 mm on the template's lattice
  std::vector<float> mask(24 * 24 * 24);
  for (int i = 0; i < 24; ++i)
    for (int j = 0; j < 24; ++j)
      for (int k = 0; k < 24; ++k) {
        const double p[3] = {-23 + 2.0 * i, -23 + 2.0 * j, -23 + 2.0 * k};
        mask[static_cast<std::size_t>((i * 24 + j) * 24 + k)] = inBox(p) ? 1.0f : 0.0f;
      }
  const auto brain = cl::Field::made(templateVolume, cl::memory_source(std::move(mask), {24 * 24 * 24}), "brain", "scalar", "1");
  // a surface in the template's millimetres: a tetrahedron
  const std::vector<double> corners = {0, 0, 0, 10, 0, 0, 0, 10, 0, 0, 0, 10};
  const auto tetra = cl::Manifold::surface(cl::memory_source(std::vector<double>(corners), {4, 3}), cl::memory_source(std::vector<std::int32_t>{0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3}, {4, 3}),
                                           "tetrahedron", nullptr, Json(), Json{{"name", "template_mm"}, {"unit", "mm"}});

  Session session;
  for (const auto& o : std::vector<std::shared_ptr<cl::Instance>>{templateVolume, subjectVolume, transition, brain, tetra}) session.put_made(o);

  const Json inputs{{"transition", transition->id()}, {"surfaces", Json::array({tetra->id()})}, {"field", brain->id()}, {"interpolation", "nearest"}};
  const Operation op = session.run("carry_by_transition", inputs);
  CHECK(op.applied());
  if (!op.applied()) { std::printf("  %s\n", op.result.c_str()); return 1; }
  const Json made = op.arguments["made"];

  // the surface: each vertex shifted, the faces kept, in the subject's coordinate system
  const auto carried = std::dynamic_pointer_cast<cl::Manifold>(session.object(made["surface_0"].get<std::string>()));
  CHECK(carried && carried->kind() == std::optional<std::string>("surface"));
  const auto positions = doubles(*carried->array("positions"));
  bool exact = positions.size() == corners.size();
  for (std::size_t k = 0; exact && k < corners.size(); ++k) exact = positions[k] == corners[k] + shift[k % 3];
  CHECK(exact);
  CHECK(carried->property("coordinate_system")["name"] == "subject_mm");

  // the field: the box shifted, on the subject's lattice; outside the template's lattice, the fill (0)
  const auto field = std::dynamic_pointer_cast<cl::Field>(session.object(made["field"].get<std::string>()));
  CHECK(field && std::get<std::shared_ptr<cl::Manifold>>(field->relation("manifold"))->id() == subjectVolume->id());
  const auto values = doubles(*field->array("values"));
  CHECK(values.size() == 26 * 26 * 26);
  std::int64_t wrong = 0, inside = 0;
  for (int i = 0; i < 26; ++i)
    for (int j = 0; j < 26; ++j)
      for (int k = 0; k < 26; ++k) {
        const double q[3] = {-25 + 2.0 * i - shift[0], -25 + 2.0 * j - shift[1], -25 + 2.0 * k - shift[2]};   // the template point this voxel reads
        const double expected = inBox(q) ? 1 : 0;
        const double got = values[static_cast<std::size_t>((i * 26 + j) * 26 + k)];
        wrong += got != expected;
        inside += expected == 1;
      }
  std::printf("  nearest: %lld voxels of %lld inside wrong\n", (long long)wrong, (long long)inside);
  CHECK(wrong == 0 && inside > 0);

  // trilinear with a level: the same mask (a shift of whole voxels reads the voxels themselves)
  Json trilinear = inputs;
  trilinear["interpolation"] = "trilinear";
  trilinear["level"] = 0.5;
  const Operation tri = session.run("carry_by_transition", trilinear);
  CHECK(tri.applied());
  if (tri.applied()) CHECK(doubles(*std::dynamic_pointer_cast<cl::Field>(session.object(tri.arguments["made"]["field"].get<std::string>()))->array("values")) == values);

  // ids: the same make again, the same ids; another interpolation, other ids; the surfaces alone, the surface's id differs (other inputs)
  const Operation again = session.run("carry_by_transition", inputs);
  CHECK(again.applied() && again.arguments["made"] == made);
  CHECK(tri.arguments["made"]["field"] != made["field"]);
  const Operation surfacesOnly = session.run("carry_by_transition", Json{{"transition", transition->id()}, {"surfaces", Json::array({tetra->id()})}});
  CHECK(surfacesOnly.applied() && !surfacesOnly.arguments["made"].contains("field"));

  // refusals, with their reasons
  const auto refusal = [&](Json args, const std::string& words) {
    const Operation r = session.run("carry_by_transition", args);
    const bool found = !r.applied() && r.result.find(words) != std::string::npos;
    if (!found) std::printf("  wanted a refusal with \"%s\", got: %s\n", words.c_str(), r.result.c_str());
    return found;
  };
  Json noInterpolation = inputs;
  noInterpolation.erase("interpolation");
  CHECK(refusal(noInterpolation, "no default"));
  const auto other = volume({4, 4, 4}, {0, 0, 0}, "other", "template_mm");
  const auto onOther = cl::Field::made(other, cl::memory_source(std::vector<float>(64, 1.0f), {64}), "elsewhere", "scalar", "1");
  session.put_made(other);
  session.put_made(onOther);
  Json wrongLattice = inputs;
  wrongLattice["field"] = onOther->id();
  CHECK(refusal(wrongLattice, "transition.from"));   // refused at plan time: the field lies on another manifold than the transition's from volume
  CHECK(refusal(Json{{"transition", transition->id()}}, "nothing to make"));   // (plan time: none of the objects it makes follows an object it is given)
  const auto elsewhere = cl::Manifold::surface(cl::memory_source(std::vector<double>(corners), {4, 3}), cl::memory_source(std::vector<std::int32_t>{0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3}, {4, 3}),
                                               "tetrahedron elsewhere", nullptr, Json(), Json{{"name", "scanner_mm"}, {"unit", "mm"}});
  session.put_made(elsewhere);
  CHECK(refusal(Json{{"transition", transition->id()}, {"surfaces", Json::array({elsewhere->id()})}}, "not in the transition's from system"));
  CHECK(refusal(Json{{"transition", transition->id()}, {"surfaces", Json::array({tetra->id()})}, {"interpolation", "nearest"}}, "reads a field"));
  CHECK(refusal(Json{{"transition", brain->id()}, {"surfaces", Json::array({tetra->id()})}}, "not a operator"));   // refused at plan time: `transition` is a field

  if (failures == 0) std::printf("PASS test_make_carry_by_transition\n");
  return failures == 0 ? 0 : 1;
}
