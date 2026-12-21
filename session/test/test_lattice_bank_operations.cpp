// THE OPERATIONS OF A BANK READ ON A LATTICE AND THEIR POINTWISE STEPS (session/src/lattice_operations.h): lattice_bank (L-F02 on the frequency radius), lattice_symmetric_eigen (L-P12),
// lattice_argmax_levels (L-P13) and lattice_monogenic (L-T02). Synthetic only: a plane wave on a 16 x 12 x 10 lattice of 0.5 mm voxels, read through two log-Gabor levels.
//   bank order 1   level 0 centred on the wave: even part the wave, odd parts -(k_a / |k|) sin; level 1 (an octave up) holds the shape's gain there; a read at twice the points
//   bank order 2   the Hessian of the wave: its eigenvalues (G, 0, 0 at a crest of the dark wave) and the largest's direction the wave's
//   monogenic      amplitude 1 at level 0
//   argmax         the best level is the first, its value the first level's
//   ids            derived from the inputs and the options: held on a repeat; refusals say why
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "nxr/io/classes/classes.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
using Json = nxr::io::Json;
using namespace nxr::session;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
constexpr double kPi = 3.14159265358979323846;
const std::int64_t N0 = 16, N1 = 12, N2 = 10;
const double H = 0.5;
const int MX = 3, MY = 2, MZ = 1;
double kx() { return MX / (N0 * H); }
double ky() { return MY / (N1 * H); }
double kz() { return MZ / (N2 * H); }
double knorm() { return std::sqrt(kx() * kx() + ky() * ky() + kz() * kz()); }
double phase(double i, double j, double l) { return 2 * kPi * (kx() * i * H + ky() * j * H + kz() * l * H); }

std::vector<double> reals(const std::shared_ptr<cl::Instance>& object) {
  const auto b = std::dynamic_pointer_cast<cl::Field>(object)->array("values")->read();
  std::vector<double> v(b.size() / sizeof(double));
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}
}  // namespace

int main() {
  const std::vector<double> to_mm{H, 0, 0, 1, 0, H, 0, 2, 0, 0, H, 3, 0, 0, 0, 1};
  const auto volume = cl::Manifold::volume({N0, N1, N2}, to_mm, {"i", "j", "k"}, "phantom");
  std::vector<double> values(static_cast<std::size_t>(N0 * N1 * N2));
  for (std::int64_t i = 0; i < N0; ++i)
    for (std::int64_t j = 0; j < N1; ++j)
      for (std::int64_t l = 0; l < N2; ++l) values[static_cast<std::size_t>((i * N1 + j) * N2 + l)] = std::cos(phase(double(i), double(j), double(l)));
  const auto field = cl::Field::made(volume, cl::memory_source(std::vector<double>(values), {N0 * N1 * N2}), "wave", "scalar", "a.u.");
  Session session;
  session.put_made(volume);
  session.put_made(field);
  const auto put = [&](const Operation& op) { return op.applied(); };
  const Operation fourier = session.run("lattice_fourier", {{"direction", "forward"}, {"field", field->id()}});
  if (!put(fourier)) { std::printf("  %s\n", fourier.result.c_str()); return 1; }
  const std::string spectrum = fourier.arguments["made"]["spectrum"];

  const double k = knorm();
  const Json members = Json::array({Json{{"shape", "log_gabor"}, {"parameters", {{"centre", k}, {"kappa", 0.55}}}, {"multiplier", 1.0}},
                                    Json{{"shape", "log_gabor"}, {"parameters", {{"centre", 2 * k}, {"kappa", 0.55}}}, {"multiplier", 1.0}}});
  const double octave_gain = std::exp(-std::pow(std::log(0.5), 2) / (2 * std::pow(std::log(0.55), 2)));
  const Operation bank = session.run("lattice_bank", {{"spectrum", spectrum}, {"volume", volume->id()}, {"members", members}, {"riesz_order", 1}});
  CHECK(bank.applied());
  if (!put(bank)) { std::printf("  %s\n", bank.result.c_str()); return 1; }
  const Json made = bank.arguments["made"];
  {
    const auto even = reals(session.object(made["even"].get<std::string>()));
    const auto odd0 = reals(session.object(made["odd_0"].get<std::string>()));
    CHECK(static_cast<std::int64_t>(even.size()) == 2 * N0 * N1 * N2);
    double worst = 0;
    for (std::int64_t i = 0; i < N0; ++i)
      for (std::int64_t j = 0; j < N1; ++j)
        for (std::int64_t l = 0; l < N2; ++l) {
          const std::size_t v = static_cast<std::size_t>((i * N1 + j) * N2 + l);
          const double w = std::cos(phase(double(i), double(j), double(l))), s = std::sin(phase(double(i), double(j), double(l)));
          worst = std::max({worst, std::abs(even[2 * v] - w), std::abs(even[2 * v + 1] - octave_gain * w), std::abs(odd0[2 * v] + (kx() / k) * s)});
        }
    std::printf("  bank order 1: worst error %.2e\n", worst);
    CHECK(worst < 1e-12);
    const auto gains = reals(session.object(made["noise_gain"].get<std::string>()));
    CHECK(gains.size() == 2 && gains[0] > 0 && gains[0] < 1);
  }
  CHECK(session.run("lattice_bank", {{"spectrum", spectrum}, {"volume", volume->id()}, {"members", members}, {"riesz_order", 1}}).arguments["made"] == made);

  // the monogenic parts
  const Operation mono = session.run("lattice_monogenic", {{"even", made["even"]}, {"odd_0", made["odd_0"]}, {"odd_1", made["odd_1"]}, {"odd_2", made["odd_2"]}});
  CHECK(mono.applied());
  if (mono.applied()) {
    const auto amplitude = reals(session.object(mono.arguments["made"]["amplitude"].get<std::string>()));
    double worst = 0;
    for (std::size_t v = 0; v < amplitude.size() / 2; ++v) worst = std::max({worst, std::abs(amplitude[2 * v] - 1), std::abs(amplitude[2 * v + 1] - octave_gain)});
    CHECK(worst < 1e-12);
    // the best level of the amplitude is the first
    const Operation best = session.run("lattice_argmax_levels", {{"score", mono.arguments["made"]["amplitude"]}, {"level_values", Json::array({1.0, 2.0})}, {"logarithmic", true}});
    CHECK(best.applied());
    if (best.applied()) {
      const auto level = reals(session.object(best.arguments["made"]["level"].get<std::string>()));
      const auto top = reals(session.object(best.arguments["made"]["best"].get<std::string>()));
      double w2 = 0;
      for (std::size_t v = 0; v < level.size(); ++v) w2 = std::max({w2, std::abs(level[v] - 1.0), std::abs(top[v] - 1.0)});
      CHECK(w2 < 1e-12);
    }
    CHECK(!session.run("lattice_argmax_levels", {{"score", mono.arguments["made"]["amplitude"]}, {"level_values", Json::array({1.0, 2.0, 3.0})}, {"logarithmic", true}}).applied());
    CHECK(!session.run("lattice_argmax_levels", {{"score", mono.arguments["made"]["amplitude"]}, {"level_values", Json::array({1.0, 2.0})}}).applied());
  }

  // the Hessian: order 2 at the wave's scale and a finer read
  const double t = 0.5 / (4 * kPi * kPi * k * k);   // t lambda = 1/2 at the wave: a gain 2 t lambda e^(-t lambda) = e^(-1/2)
  const Json hat = Json::array({Json{{"shape", "mexhat_scale"}, {"parameters", {{"t", t}}}, {"multiplier", 2.0}}});
  const Operation hessian = session.run("lattice_bank", {{"spectrum", spectrum}, {"volume", volume->id()}, {"members", hat}, {"riesz_order", 2}, {"read_shape", Json::array({2 * N0, 2 * N1, 2 * N2})}});
  CHECK(hessian.applied());
  if (hessian.applied()) {
    const Json h = hessian.arguments["made"];
    const auto lattice = std::dynamic_pointer_cast<cl::Manifold>(session.object(h["lattice"].get<std::string>()));
    CHECK(lattice && lattice->property("shape") == Json::array({2 * N0, 2 * N1, 2 * N2}));
    const Operation eigen = session.run("lattice_symmetric_eigen", {{"h_00", h["h_00"]}, {"h_11", h["h_11"]}, {"h_22", h["h_22"]}, {"h_01", h["h_01"]}, {"h_02", h["h_02"]}, {"h_12", h["h_12"]}});
    CHECK(eigen.applied());
    if (eigen.applied()) {
      const Json e = eigen.arguments["made"];
      const auto largest = reals(session.object(e["largest"].get<std::string>())), middle = reals(session.object(e["middle"].get<std::string>())), smallest = reals(session.object(e["smallest"].get<std::string>()));
      const auto d0 = reals(session.object(e["direction_0"].get<std::string>())), d1 = reals(session.object(e["direction_1"].get<std::string>())), d2 = reals(session.object(e["direction_2"].get<std::string>()));
      const double G = std::exp(-0.5);   // the wave's Hessian is -(dir dir^T) G cos: at a crest of the dark wave (cos = -1) the eigenvalues are G, 0, 0
      double worst = 0;
      std::int64_t checked = 0;
      for (std::int64_t i = 0; i < 2 * N0; ++i)
        for (std::int64_t j = 0; j < 2 * N1; ++j)
          for (std::int64_t l = 0; l < 2 * N2; ++l) {
            const std::size_t v = static_cast<std::size_t>((i * 2 * N1 + j) * 2 * N2 + l);
            const double w = std::cos(phase(0.5 * i, 0.5 * j, 0.5 * l));
            if (w > -0.5) continue;
            ++checked;
            worst = std::max({worst, std::abs(largest[v] + w * G), std::abs(middle[v]), std::abs(smallest[v]), std::abs(d0[v] - kx() / k), std::abs(d1[v] - ky() / k), std::abs(d2[v] - kz() / k)});
          }
      std::printf("  Hessian eigen: %lld voxels checked, worst error %.2e\n", static_cast<long long>(checked), worst);
      CHECK(checked > 100 && worst < 1e-12);
    }
  }

  // refusals, with their reasons
  const auto refusal = [&](const char* name, Json args, const std::string& words) {
    const Operation r = session.run(name, args);
    const bool found = !r.applied() && r.result.find(words) != std::string::npos;
    if (!found) std::printf("  wanted a refusal with \"%s\", got: %s\n", words.c_str(), r.result.c_str());
    return found;
  };
  CHECK(refusal("lattice_bank", {{"spectrum", spectrum}, {"volume", volume->id()}, {"members", members}}, "the parameter `riesz_order`"));
  CHECK(refusal("lattice_bank", {{"spectrum", spectrum}, {"volume", volume->id()}, {"members", members}, {"riesz_order", 3}}, "0, 1 or 2, not 3"));
  CHECK(refusal("lattice_bank", {{"spectrum", spectrum}, {"volume", volume->id()}, {"riesz_order", 0}}, "the parameter `members`"));
  CHECK(refusal("lattice_bank", {{"spectrum", spectrum}, {"volume", volume->id()}, {"riesz_order", 0}, {"members", Json::array({Json{{"shape", "log_gabor"}, {"parameters", {{"centre", k}}}}})}}, "`multiplier`"));
  CHECK(refusal("lattice_bank", {{"spectrum", spectrum}, {"volume", volume->id()}, {"riesz_order", 0}, {"members", Json::array({Json{{"shape", "no_such_shape"}, {"multiplier", 1.0}}})}}, "no_such_shape"));
  CHECK(refusal("lattice_bank", {{"spectrum", spectrum}, {"volume", volume->id()}, {"riesz_order", 0}, {"members", Json::array({Json{{"shape", "quadrature"}, {"multiplier", 1.0}}})}}, "complex"));

  if (failures == 0) std::printf("PASS test_lattice_bank_operations\n");
  return failures == 0 ? 0 : 1;
}
