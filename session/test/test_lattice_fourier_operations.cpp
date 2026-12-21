// THE OPERATION `lattice_fourier` (L-B01 on a lattice's axes, nxr::geometry::lattice_spectrum; session/src/lattice_operations.h): the Fourier transform of a field on a volume, forward and inverse.
// Synthetic only: a few plane waves on a 12 x 10 x 8 lattice of 0.5 mm voxels.
//   forward   the frequencies (a points manifold of the half spectrum's bins, positions the signed frequencies in cycles per mm), the complex spectrum and the frequency radius |k|:
//             the wave's bin holds its amplitude, the radius is the length of the frequency
//   inverse   the field back to rounding; read at a lattice twice as fine (`read_shape`) it equals the waves at the finer points, on a made volume whose steps are half
//   ids       derived from the inputs and the options: the same operation again is held and has the same ids, another read shape another id
//   refusals  a direction not stated, a spectrum of another lattice, a read lattice with fewer points, a field on no volume
#include <algorithm>
#include <cmath>
#include <complex>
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
const std::int64_t N0 = 12, N1 = 10, N2 = 8;
double wave(double x, double y, double z) { return std::cos(2 * kPi * (2 * x / N0 + 1 * y / N1)) + 0.5 * std::sin(2 * kPi * (-3 * x / N0 + 2 * y / N1 + 1 * z / N2)) + 0.25; }

std::vector<double> reals(const std::shared_ptr<cl::Field>& f) {
  const auto b = f->array("values")->read();
  std::vector<double> v(b.size() / sizeof(double));
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}
std::shared_ptr<cl::Field> field_in(Session& s, const Json& made, const char* role) { return std::dynamic_pointer_cast<cl::Field>(s.object(made[role].get<std::string>())); }
}  // namespace

int main() {
  const std::vector<double> to_mm{0.5, 0, 0, 1, 0, 0.5, 0, 2, 0, 0, 0.5, 3, 0, 0, 0, 1};
  const auto volume = cl::Manifold::volume({N0, N1, N2}, to_mm, {"i", "j", "k"}, "phantom");
  std::vector<double> values(static_cast<std::size_t>(N0 * N1 * N2));
  for (std::int64_t i = 0; i < N0; ++i)
    for (std::int64_t j = 0; j < N1; ++j)
      for (std::int64_t k = 0; k < N2; ++k) values[static_cast<std::size_t>((i * N1 + j) * N2 + k)] = wave(double(i), double(j), double(k));
  const auto field = cl::Field::made(volume, cl::memory_source(std::vector<double>(values), {N0 * N1 * N2}), "waves", "scalar", "a.u.");
  Session session;
  session.put_made(volume);
  session.put_made(field);

  const Operation forward = session.run("lattice_fourier", {{"direction", "forward"}, {"field", field->id()}});
  CHECK(forward.applied());
  if (!forward.applied()) { std::printf("  %s\n", forward.result.c_str()); return 1; }
  const Json made = forward.arguments["made"];
  const std::int64_t bins = N0 * N1 * (N2 / 2 + 1);
  const auto frequencies = std::dynamic_pointer_cast<cl::Manifold>(session.object(made["frequencies"].get<std::string>()));
  CHECK(frequencies && frequencies->kind() == std::optional<std::string>("points") && frequencies->property("n_vertices") == bins);
  const auto spectrum = field_in(session, made, "spectrum"), radius = field_in(session, made, "radius");
  CHECK(spectrum && spectrum->property("value_type") == "complex" && spectrum->property("unit") == "a.u." && spectrum->array("values")->dtype() == "complex128");
  CHECK(std::get<std::shared_ptr<cl::Manifold>>(spectrum->relation("manifold"))->id() == frequencies->id());
  const auto r = reals(radius);
  // the wave cos(2 pi (2 x / 12 + y / 10)) with x, y in voxels: its frequency is (2 / 12, 1 / 10, 0) per voxel, i.e. (2 / 6, 1 / 5, 0) cycles per mm at 0.5 mm voxels; its bin (2, 1, 0)
  const std::int64_t at = (2 * N1 + 1) * (N2 / 2 + 1) + 0;
  const double expected = std::sqrt((2.0 / 6) * (2.0 / 6) + (1.0 / 5) * (1.0 / 5));
  CHECK(std::abs(r[static_cast<std::size_t>(at)] - expected) < 1e-12);
  const auto bytes = spectrum->array("values")->read();
  std::complex<double> bin;
  std::memcpy(&bin, bytes.data() + 16 * at, 16);
  CHECK(std::abs(bin - std::complex<double>(0.5 * N0 * N1 * N2, 0)) < 1e-9);   // half the lattice's voxels: the wave's amplitude 1 splits between +k and -k

  // inverse at the lattice's own points: the field back
  const Operation back = session.run("lattice_fourier", {{"direction", "inverse"}, {"spectrum", made["spectrum"]}, {"volume", volume->id()}});
  CHECK(back.applied());
  if (back.applied()) {
    const auto v = reals(field_in(session, back.arguments["made"], "values"));
    double worst = 0;
    for (std::size_t i = 0; i < v.size(); ++i) worst = std::max(worst, std::abs(v[i] - values[i]));
    std::printf("  inverse: worst error %.2e\n", worst);
    CHECK(worst < 1e-12);
    CHECK(std::get<std::shared_ptr<cl::Manifold>>(field_in(session, back.arguments["made"], "values")->relation("manifold"))->id() == volume->id());
  }
  // read at a lattice twice as fine
  const Json fine_shape{2 * N0, 2 * N1, 2 * N2};
  const Operation fine = session.run("lattice_fourier", {{"direction", "inverse"}, {"spectrum", made["spectrum"]}, {"volume", volume->id()}, {"read_shape", fine_shape}});
  CHECK(fine.applied());
  if (fine.applied()) {
    const auto lattice = std::dynamic_pointer_cast<cl::Manifold>(session.object(fine.arguments["made"]["lattice"].get<std::string>()));
    CHECK(lattice && lattice->property("shape") == fine_shape);
    const Json m = lattice->property("voxel_to_mm");
    CHECK(std::abs(m[0][0].get<double>() - 0.25) < 1e-14 && std::abs(m[0][3].get<double>() - 1.0) < 1e-14 && std::abs(m[2][2].get<double>() - 0.25) < 1e-14);   // half the step, the same first point
    const auto v = reals(field_in(session, fine.arguments["made"], "values"));
    CHECK(static_cast<std::int64_t>(v.size()) == 8 * N0 * N1 * N2);
    double worst = 0;
    for (std::int64_t i = 0; i < 2 * N0; ++i)
      for (std::int64_t j = 0; j < 2 * N1; ++j)
        for (std::int64_t k = 0; k < 2 * N2; ++k) worst = std::max(worst, std::abs(v[static_cast<std::size_t>((i * 2 * N1 + j) * 2 * N2 + k)] - wave(0.5 * i, 0.5 * j, 0.5 * k)));
    std::printf("  read at a lattice twice as fine: worst error %.2e\n", worst);
    CHECK(worst < 1e-12);
    CHECK(fine.arguments["made"]["values"] != back.arguments["made"]["values"]);
  }

  // ids: held on a repeat, the same in another session
  CHECK(session.run("lattice_fourier", {{"direction", "forward"}, {"field", field->id()}}).arguments["made"] == made);
  {
    Session second;
    second.put_made(volume);
    second.put_made(field);
    CHECK(second.run("lattice_fourier", {{"direction", "forward"}, {"field", field->id()}}).arguments["made"] == made);
  }

  // refusals, with their reasons
  const auto refusal = [&](Json args, const std::string& words) {
    const Operation r = session.run("lattice_fourier", args);
    const bool found = !r.applied() && r.result.find(words) != std::string::npos;
    if (!found) std::printf("  wanted a refusal with \"%s\", got: %s\n", words.c_str(), r.result.c_str());
    return found;
  };
  CHECK(refusal({{"field", field->id()}}, "`direction` is one of forward, inverse (it has no default)"));
  CHECK(refusal({{"direction", "inverse"}, {"spectrum", made["spectrum"]}, {"volume", volume->id()}, {"read_shape", Json{N0, N1 - 1, N2}}}, "at least the source's points"));
  const auto other = cl::Manifold::volume({6, 6, 6}, {}, {"i", "j", "k"}, "other");
  session.put_made(other);
  CHECK(refusal({{"direction", "inverse"}, {"spectrum", made["spectrum"]}, {"volume", other->id()}}, "bins, the half spectrum of the 6 x 6 x 6 lattice"));
  CHECK(refusal({{"direction", "forward"}, {"field", field->id()}, {"read_shape", fine_shape}}, "`read_shape` is for the inverse transform"));
  const auto line = cl::Manifold::line(4, 1.0, "mm", 0, "a line", "x");
  const auto on_line = cl::Field::made(line, cl::memory_source(std::vector<double>{1, 2, 3, 4}, {4}), "on a line");
  session.put_made(line);
  session.put_made(on_line);
  CHECK(refusal({{"direction", "forward"}, {"field", on_line->id()}}, "volume manifold"));

  // lattice_gain (L-F02 on the spectrum): a stored gain of 2 and the box of nothing (width 0) leave twice the field; the derived id repeats
  {
    std::vector<double> twos(static_cast<std::size_t>(bins), 2.0);
    const auto stored = cl::Field::made(frequencies, cl::memory_source(std::move(twos), {bins}), "two");
    session.put_made(stored);
    const Json factors = Json::array({Json{{"kind", "stored"}, {"gain", stored->id()}}, Json{{"kind", "box"}, {"width", {0, 0, 0}}}});
    const Operation gained = session.run("lattice_gain", {{"spectrum", made["spectrum"]}, {"volume", volume->id()}, {"factors", factors}});
    CHECK(gained.applied());
    if (gained.applied()) {
      const auto g = field_in(session, gained.arguments["made"], "spectrum");
      CHECK(g->property("value_type") == "complex" && std::get<std::shared_ptr<cl::Manifold>>(g->relation("manifold"))->id() == frequencies->id());
      const Operation twice = session.run("lattice_fourier", {{"direction", "inverse"}, {"spectrum", gained.arguments["made"]["spectrum"]}, {"volume", volume->id()}});
      CHECK(twice.applied());
      if (twice.applied()) {
        const auto v = reals(field_in(session, twice.arguments["made"], "values"));
        double worst = 0;
        for (std::size_t k = 0; k < v.size(); ++k) worst = std::max(worst, std::abs(v[k] - 2 * values[k]));
        CHECK(worst < 1e-12);
      }
      CHECK(session.run("lattice_gain", {{"spectrum", made["spectrum"]}, {"volume", volume->id()}, {"factors", factors}}).arguments["made"] == gained.arguments["made"]);
    }
    CHECK(!session.run("lattice_gain", {{"spectrum", made["spectrum"]}, {"volume", volume->id()}, {"factors", Json::array({Json{{"kind", "twist"}}})}}).applied());
  }

  if (failures == 0) std::printf("PASS test_lattice_fourier_operations\n");
  return failures == 0 ? 0 : 1;
}
