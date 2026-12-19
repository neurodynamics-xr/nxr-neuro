// THE MAKE `register_affine` (L-M28, nxr::geometry::registerAffine; session/src/makes.h): a moving volume's field registered affinely to a template volume's, the
// result a transition operator from the template's millimetres to the moving volume's, and a record of the loss, the start kept and the cut share. Synthetic only.
//   recovery   a template of three soft ellipsoids and a copy of it shifted, rotated and scaled by a known affine: the transition's affine maps the outer ellipsoid's
//              points to within 0.5 mm of the known map (the tolerance of the function's own test), the loss is small and the cut share nil
//   objects    the transition is an operator of layout `transition` from the template volume to the moving volume, one [3 x 4] float64 array, its options stated; the
//              record is a manifold of one point holding the four scalar fields
//   ids        derived from the inputs and the options: the same make again has the same ids and computes nothing; another option, other ids
//   subjects   the moving image stored in one subject and the template in another (a package opened by reference): registered as when both are made
//   refusals   a brain mask that is not on the template's lattice, a field that is on no volume, levels and iterations of different lengths, a share out of range,
//              and a moving volume holding only a slab of the head (the cut share above `max_cut`, refused naming cut_fraction)
#include <unistd.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/uuid.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
using namespace nxr::session;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
using Mat4 = std::array<double, 16>;
const double CENTRES[3][3] = {{0, 0, 0}, {25, 10, -5}, {-20, -15, 15}};
const double RADII[3][3] = {{45, 35, 30}, {12, 8, 10}, {10, 14, 8}};
const double LEVELS[3] = {1.0, 2.0, 0.5};

double phantom(const double* p) {
  double out = 0;
  for (int e = 0; e < 3; ++e) {
    double d = 0;
    for (int a = 0; a < 3; ++a) d += std::pow((p[a] - CENTRES[e][a]) / RADII[e][a], 2);
    out += LEVELS[e] / (1 + std::exp((std::sqrt(d) - 1) * 12));
  }
  return out;
}
Mat4 mul(const Mat4& a, const Mat4& b) {
  Mat4 c{};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      for (int k = 0; k < 4; ++k) c[i * 4 + j] += a[i * 4 + k] * b[k * 4 + j];
  return c;
}
Mat4 rotation(int axis, double degrees) {
  const double t = degrees * M_PI / 180, c = std::cos(t), s = std::sin(t);
  Mat4 r{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  const int i = axis == 0 ? 1 : 0, j = axis == 2 ? 1 : 2;
  r[i * 4 + i] = c; r[i * 4 + j] = -s; r[j * 4 + i] = s; r[j * 4 + j] = c;
  return r;
}
Mat4 inverse(const Mat4& m) {   // of an affine [L t; 0 1]
  const double* a = m.data();
  const double det = a[0] * (a[5] * a[10] - a[6] * a[9]) - a[1] * (a[4] * a[10] - a[6] * a[8]) + a[2] * (a[4] * a[9] - a[5] * a[8]);
  Mat4 r{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  r[0] = (a[5] * a[10] - a[6] * a[9]) / det;  r[1] = (a[2] * a[9] - a[1] * a[10]) / det; r[2] = (a[1] * a[6] - a[2] * a[5]) / det;
  r[4] = (a[6] * a[8] - a[4] * a[10]) / det;  r[5] = (a[0] * a[10] - a[2] * a[8]) / det; r[6] = (a[2] * a[4] - a[0] * a[6]) / det;
  r[8] = (a[4] * a[9] - a[5] * a[8]) / det;   r[9] = (a[1] * a[8] - a[0] * a[9]) / det;  r[10] = (a[0] * a[5] - a[1] * a[4]) / det;
  for (int i = 0; i < 3; ++i) r[i * 4 + 3] = -(r[i * 4] * a[3] + r[i * 4 + 1] * a[7] + r[i * 4 + 2] * a[11]);
  return r;
}
void apply(const double* m, int stride, const double* p, double* q) {   // the first three rows of an affine, row stride 4
  for (int r = 0; r < 3; ++r) q[r] = m[r * stride] * p[0] + m[r * stride + 1] * p[1] + m[r * stride + 2] * p[2] + m[r * stride + 3];
}

// a field of 2 mm voxels from `origin`: f(world mm)
struct VolumeAndField {
  std::shared_ptr<cl::Manifold> volume;
  std::shared_ptr<cl::Field> field;
};
template <class F>
VolumeAndField volume_field(std::array<std::int64_t, 3> shape, std::array<double, 3> origin, const std::string& name, F f) {
  const std::vector<double> to_mm = {2, 0, 0, origin[0], 0, 2, 0, origin[1], 0, 0, 2, origin[2], 0, 0, 0, 1};
  auto volume = cl::Manifold::volume({shape[0], shape[1], shape[2]}, to_mm, {"i", "j", "k"}, name, nxr::io::Json{{"name", "mni"}, {"unit", "mm"}});
  std::vector<float> values(static_cast<std::size_t>(shape[0] * shape[1] * shape[2]));
  for (std::int64_t i = 0; i < shape[0]; ++i)
    for (std::int64_t j = 0; j < shape[1]; ++j)
      for (std::int64_t k = 0; k < shape[2]; ++k) {
        const double ijk[3] = {double(i), double(j), double(k)};
        double p[3];
        apply(to_mm.data(), 4, ijk, p);
        values[static_cast<std::size_t>((i * shape[1] + j) * shape[2] + k)] = static_cast<float>(f(p));
      }
  const auto n = static_cast<std::int64_t>(values.size());
  return {volume, cl::Field::made(volume, cl::memory_source(std::move(values), {n}), name + " intensity", "scalar", "1")};
}
std::vector<double> doubles(const cl::ArraySource& s) {
  const auto b = s.read();
  std::vector<double> v(b.size() / sizeof(double));
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}
double scalar_of(Session& session, const std::string& id) {
  const auto f = std::dynamic_pointer_cast<cl::Field>(session.object(id));
  return f ? doubles(*f->array("values")).at(0) : -1;
}
}  // namespace

int main() {
  // a known affine: a few degrees about each axis, a little scale, and a shift
  Mat4 truth = mul(mul(mul(rotation(0, 8), rotation(1, 5)), rotation(2, -6)), Mat4{1.05, 0, 0, 0, 0, 0.97, 0, 0, 0, 0, 1.02, 0, 0, 0, 0, 1});
  truth[3] = 6; truth[7] = -4; truth[11] = 9;
  const Mat4 inv = inverse(truth);

  const VolumeAndField fixed = volume_field({48, 48, 48}, {-47, -47, -47}, "template", phantom);
  const VolumeAndField moving = volume_field({52, 52, 52}, {-50, -52, -49}, "moving", [&](const double* p) { double q[3]; apply(inv.data(), 4, p, q); return phantom(q); });
  const auto brain = [&] {   // the template's foreground, a field on the template's lattice
    std::vector<float> mask(48 * 48 * 48);
    const auto intensity = fixed.field->array("values")->read();
    for (std::size_t k = 0; k < mask.size(); ++k) { float v; std::memcpy(&v, intensity.data() + 4 * k, 4); mask[k] = v > 0.5f ? 1.0f : 0.0f; }
    const auto n = static_cast<std::int64_t>(mask.size());
    return cl::Field::made(fixed.volume, cl::memory_source(std::move(mask), {n}), "brain", "scalar", "");
  }();

  Session session;
  const auto fill = [&](Session& into) {
    for (const auto& m : {fixed, moving}) {
      into.put_made(m.volume);
      into.put_made(m.field);
    }
    into.put_made(brain);
  };
  fill(session);

  const nxr::io::Json inputs{{"moving", moving.field->id()}, {"template", fixed.field->id()}, {"brain", brain->id()}};
  const Operation op = session.run("register_affine", inputs);
  CHECK(op.applied());
  if (!op.applied()) { std::printf("  %s\n", op.result.c_str()); return 1; }
  const auto made = op.arguments["made"];

  // the transition: an operator of layout `transition` from the template volume to the moving volume, one [3 x 4] float64 array
  const auto transition = std::dynamic_pointer_cast<cl::Operator>(session.object(made["transition"].get<std::string>()));
  CHECK(transition != nullptr);
  CHECK(transition->row().value("layout", std::string()) == "transition" && transition->row().value("kind", std::string()) == "transition");
  CHECK(std::get<std::shared_ptr<cl::Manifold>>(transition->relation("from_manifold"))->id() == fixed.volume->id());
  CHECK(std::get<std::shared_ptr<cl::Manifold>>(transition->relation("to_manifold"))->id() == moving.volume->id());
  CHECK(transition->form().empty());
  const auto values = transition->array("values");
  CHECK(values->dtype() == "float64" && values->shape() == (std::vector<std::int64_t>{3, 4}));
  const auto affine = doubles(*values);
  // its options are stated, every one, with the function's values for those not given
  const nxr::io::Json params = transition->property("params");
  CHECK(params["levels"] == nxr::io::Json::array({4.0, 2.0, 1.0}) && params["iterations"] == nxr::io::Json::array({200.0, 100.0, 50.0}));
  CHECK(params["learning_rate"] == 0.01 && params["foreground"] == 0.05 && params["head_level"] == 0.05 && params["max_cut"] == 0.01);
  CHECK(params["start_pitches"].size() == 5 && params["start_rises"].size() == 3);
  CHECK(transition->property("producer")["output_unit"] == "mm");

  // recovery: the largest distance between the found and the true map at points of the outer ellipsoid
  std::mt19937 rng(0);
  std::normal_distribution<double> normal(0, 1);
  double worst = 0;
  for (int k = 0; k < 2000; ++k) {
    double u[3] = {normal(rng), normal(rng), normal(rng)};
    const double r = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    for (int a = 0; a < 3; ++a) u[a] = u[a] / r * RADII[0][a];
    double found[3], known[3];
    apply(affine.data(), 4, u, found);
    apply(truth.data(), 4, u, known);
    worst = std::max(worst, std::sqrt(std::pow(found[0] - known[0], 2) + std::pow(found[1] - known[1], 2) + std::pow(found[2] - known[2], 2)));
  }
  std::printf("  recovered: worst error %.3f mm\n", worst);
  CHECK(worst < 0.5);

  // the record: a manifold of one point and its scalar fields
  const auto record = std::dynamic_pointer_cast<cl::Manifold>(session.object(made["record"].get<std::string>()));
  CHECK(record && record->property("n_vertices") == 1);
  const double loss = scalar_of(session, made["loss"].get<std::string>()), cut = scalar_of(session, made["cut_fraction"].get<std::string>());
  const double pitch = scalar_of(session, made["start_pitch"].get<std::string>()), rise = scalar_of(session, made["start_rise"].get<std::string>());
  std::printf("  record: loss %.4f, cut %.4f, start pitch %.0f, rise %.0f\n", loss, cut, pitch, rise);
  CHECK(loss >= 0 && loss < 0.05 && cut >= 0 && cut < 0.01);
  CHECK(std::find(params["start_pitches"].begin(), params["start_pitches"].end(), nxr::io::Json(pitch)) != params["start_pitches"].end());
  CHECK(std::find(params["start_rises"].begin(), params["start_rises"].end(), nxr::io::Json(rise)) != params["start_rises"].end());
  CHECK(std::dynamic_pointer_cast<cl::Field>(session.object(made["loss"].get<std::string>()))->property("unit") == "1");

  // ids: derived from the inputs and the options (the same again: the same ids, held; another option: other ids)
  const Operation again = session.run("register_affine", inputs);
  CHECK(again.applied() && again.arguments["made"] == made);
  nxr::io::Json other = inputs;
  other["max_cut"] = 0.02;
  const Operation different = session.run("register_affine", other);
  CHECK(different.applied() && different.arguments["made"]["transition"] != made["transition"]);
  CHECK(different.arguments["made"] != made);
  {   // the same recipe in another session makes the same ids
    Session second;
    fill(second);
    CHECK(second.run("register_affine", inputs).arguments["made"] == made);
  }

  {   // a pipeline names the ids itself (#401): the objects are made under the ids given, not under the make's own
    nxr::io::Json named = inputs;
    named["made"] = nxr::io::Json::object();
    for (const char* role : {"transition", "record", "loss", "start_pitch", "start_rise", "cut_fraction"}) named["made"][role] = nxr::io::uuid7();
    const Operation by_pipeline = session.run("register_affine", named);
    CHECK(by_pipeline.applied() && by_pipeline.arguments["made"] == named["made"]);
    if (by_pipeline.applied()) {
      CHECK(session.object(named["made"]["transition"].get<std::string>()) != nullptr && named["made"]["transition"] != made["transition"]);
      CHECK(std::dynamic_pointer_cast<cl::Manifold>(session.object(named["made"]["record"].get<std::string>())) != nullptr);
    }
  }

  {   // a made transition is not stored: the store has no coordinate systems for it yet, and says so
    const Operation stored = session.run("store", {{"object", made["transition"]}, {"subject", "none"}});
    CHECK(!stored.applied());
  }

  // refusals, with their reasons
  const auto refusal = [&](nxr::io::Json args, const std::string& words) {
    const Operation r = session.run("register_affine", args);
    const bool found = !r.applied() && r.result.find(words) != std::string::npos;
    if (!found) std::printf("  wanted a refusal with \"%s\", got: %s\n", words.c_str(), r.result.c_str());
    return found;
  };
  const VolumeAndField other_lattice = volume_field({4, 4, 4}, {0, 0, 0}, "small", [](const double*) { return 1.0; });
  session.put_made(other_lattice.volume);
  session.put_made(other_lattice.field);
  auto with = [&](const char* key, nxr::io::Json value) { nxr::io::Json a = inputs; a[key] = std::move(value); return a; };
  CHECK(refusal(with("brain", other_lattice.field->id()), "lies on another lattice"));
  const auto points = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 0}, {1, 3}), "one point");
  session.put_made(points);
  const auto on_points = cl::Field::made(points, cl::memory_source(std::vector<double>{1.0}, {1}), "a number", "scalar", "");
  session.put_made(on_points);
  CHECK(refusal(with("moving", on_points->id()), "which is no volume"));
  CHECK(refusal(with("levels", nxr::io::Json::array({4, 2})), "one entry for each level"));
  CHECK(refusal(with("max_cut", 2.0), "from 0 to 1"));
  CHECK(refusal(with("learning_rate", -1.0), "above 0"));
  CHECK(refusal(with("moving", "no-such-object"), "no field"));
  // a slab of the head: most of the template's brain falls outside it, so the registration is refused with its share
  const VolumeAndField slab = volume_field({52, 52, 20}, {-50, -52, -49}, "slab", [&](const double* p) { return phantom(p); });
  session.put_made(slab.volume);
  session.put_made(slab.field);
  CHECK(refusal(with("moving", slab.field->id()), "cut_fraction"));

  {   // the image stored in one subject, the template and its brain in another: the operation reads the image as made (an operator's manifolds lie in one subject).
      // Last: storing the made objects makes them stored ones, held by these subjects
    namespace fs = std::filesystem;
    const char* tmp = std::getenv("TMPDIR");
    const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_register_subjects_" + std::to_string(::getpid()));
    fs::remove_all(root);
    struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
    const std::string work = (root / "work").string();
    nxr::io::task::create_dataset({.dataset = work, .created_by = "test_make_register_affine"});
    for (const char* name : {"atlas", "person"}) nxr::io::task::create_subject({.dataset = work, .name = name, .created_by = "test_make_register_affine"});
    Session stored;
    CHECK(stored.run("open_subject", {{"dataset", work}, {"subject", "atlas"}}).applied() && stored.run("open_subject", {{"dataset", work}, {"subject", "person"}}).applied());
    fill(stored);
    const auto keep = [&](const std::string& id, const char* name, const char* subject) {
      const Operation r = stored.run("store", {{"id", id}, {"name", name}, {"subject", subject}});
      if (!r.applied()) std::printf("  store %s: %s\n", name, r.result.c_str());
      CHECK(r.applied());
    };
    keep(fixed.volume->id(), "template lattice", "atlas"); keep(fixed.field->id(), "template", "atlas"); keep(brain->id(), "brain", "atlas");
    keep(moving.volume->id(), "image lattice", "person"); keep(moving.field->id(), "image", "person");
    const auto atlas = stored.subject("atlas"), person = stored.subject("person");
    const Operation across = stored.run("register_affine", {{"moving", person->field("image")->id()}, {"template", atlas->field("template")->id()}, {"brain", atlas->field("brain")->id()}});
    if (!across.applied()) std::printf("  %s\n", across.result.c_str());
    CHECK(across.applied());
    if (across.applied()) {
      const auto found = doubles(*std::dynamic_pointer_cast<cl::Operator>(stored.object(across.arguments["made"]["transition"].get<std::string>()))->array("values"));
      double largest = 0;
      for (int k = 0; k < 12; ++k) largest = std::max(largest, std::fabs(found[k] - affine[k]));
      std::printf("  stored in two subjects: largest difference from the made run's transition %.2e\n", largest);
      CHECK(largest < 1e-6);
    }
  }

  if (failures == 0) std::printf("PASS test_make_register_affine\n");
  return failures == 0 ? 0 : 1;
}
