// THE KERNEL COMPOSED ONTO THE MODES through the runner (`run source_pair_operators`), on a synthetic subject (an icosphere, its solved Hodge-Dirac package, a free kernel on 6 channels):
//   - the three operators are stored in the kernel's precision (float32), [K x 15], [K x 21], [K0 x 21], and equal the compute function on the package's own modes and complex
//     (the maths against a direct dense computation: compute/test/test_source_flow.cpp);
//   - a rerun is a cache hit; a changed input (the solve made again) is another key: composed again and stored anew, never the old operators reused.
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <random>

#include "check.h"
#include "mesh_helpers.h"
#include "run_definition.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/io.h"
#include "nxr/pipelines/eigen.h"
#include "nxr/pipelines/face.h"
#include "nxr/pipelines/input.h"
#include "nxr/spectral_geometry/source_flow.h"
#include "nxr/spectral_geometry/intrinsic_forms.h"
#include "nxr/spectral_geometry/mode_spectrum.h"

using namespace nxr::io;
using namespace nxr::pipelines;
namespace fs = std::filesystem;
using Eigen::MatrixXd;

namespace {
MatrixXd stored(const std::string& D, const std::string& name, std::string* dtype) {
  face::ReadNodeRequest r; r.dataset = D; r.subject = "S1"; r.name = name;
  const auto back = face::read_operator(r);
  const auto& a = back.arrays.at(0);
  *dtype = a.dtype;
  MatrixXd m(a.shape.at(0), a.shape.at(1));
  for (Eigen::Index i = 0; i < m.rows(); ++i) for (Eigen::Index j = 0; j < m.cols(); ++j) {
    float f; std::memcpy(&f, a.bytes.data() + 4 * (i * m.cols() + j), 4); m(i, j) = f;
  }
  return m;
}
double relative(const MatrixXd& a, const MatrixXd& b) { return (a - b).cwiseAbs().maxCoeff() / std::max(1e-300, b.cwiseAbs().maxCoeff()); }
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_source_pairs_" + std::to_string(::getpid()));
  fs::remove_all(root);
  std::mt19937 rng(7);
  std::normal_distribution<double> nd;
  std::vector<double> Vx;
  std::vector<std::int32_t> Fx;
  icosphere(1, Vx, Fx, 0.08);                                  // 42 vertices
  const std::int64_t M = 6, N = static_cast<std::int64_t>(Vx.size() / 3);
  MatrixXd K(3 * N, M);
  for (auto& v : K.reshaped()) v = static_cast<float>(nd(rng) * 1e-3);
  DatasetWriter ds = create_dataset(root, "demo");
  {
    SubjectWriter sub = SubjectWriter::create(ds, "S1");
    sub.compose([&] { add_surface(sub, {.name = "cortex"}, Vx, Fx); });
  }
  SubjectWriter sub = SubjectWriter::open(ds, "S1");
  EigenSolveOptions eo;
  eo.modes = 16;
  (void)eigen_solve(ds, sub, eo);
  const SurfaceInput surf = read_surface(sub, std::string("cortex"));
  sub.compose([&] {
    const std::string cid = uuid7();
    std::vector<float> pos(static_cast<std::size_t>(M * 3));
    for (auto& p : pos) p = static_cast<float>(nd(rng) * 0.1);
    ManifoldSpec m;
    m.id = cid; m.name = "sensors"; m.path = "sensor/sensors"; m.type = "points"; m.n_vertices = M;
    m.topology = {"none", 0, 1, std::nullopt, {}};
    GeometrySpec g; g.form = "stored"; g.cs_key = "scs"; g.positions_path = "sensor/sensors"; m.geometry = g;
    m.populate = [&](nxr::io::Store&, const std::string&) { sub.write_array("sensor/sensors", view(pos, {M, 3}), {}, std::nullopt, "manifold", cid); };
    sub.manifold(std::move(m));
    std::vector<std::int32_t> chans(static_cast<std::size_t>(M));
    for (int i = 0; i < M; ++i) chans[static_cast<std::size_t>(i)] = i;
    SelectionSpec ss; ss.name = "kern_channels"; ss.path = ss.name; ss.type = "indices"; ss.manifold_id = cid; ss.data = view(chans, {M}); ss.picked = true;
    const std::string sel = sub.selection(std::move(ss));
    std::vector<float> kf(static_cast<std::size_t>(K.rows() * M));
    for (int i = 0; i < K.rows(); ++i) for (int j = 0; j < M; ++j) kf[static_cast<std::size_t>(i * M + j)] = static_cast<float>(K(i, j));
    OperatorSpec op;
    op.name = "kern"; op.path = "kern"; op.kind = "inverse kernel"; op.from_manifold_id = cid; op.layout = "dense"; op.n_rows = K.rows(); op.n_cols = M;
    op.data = view(kf, {K.rows(), M}); op.array.compress = false;
    op.cols.set("to_manifold_id", surf.id).set("from_selection_id", sel).set("from_value_type", "scalar").set("to_value_type", "vector3");
    sub.operator_(std::move(op));
  });
  const Json set = Json{{"kernel", "kern"}, {"glued", "hodgeDirac"}, {"batch_bytes", 8 * (15 + 16) * 10}};   // batches of about ten edges
  const auto ran = nxrtest::run_definition(ds, sub, "source_pair_operators", set);
  CHECK(!ran.empty() && !ran[0].value("hit", false));
  const std::string D = (root / "demo").string();
  std::string dtype;
  const MatrixXd Q = stored(D, "kern__in__hodgeDirac_eigenvectors_current", &dtype);
  CHECK(dtype == "float32");
  const MatrixXd R = stored(D, "kern__in__hodgeDirac_eigenvectors_standing", &dtype), Pw = stored(D, "kern__in__hodgeDirac_eigenvectors_power", &dtype);
  // the same from the package's own modes and complex, here
  const HodgePackageData h = hodge_package_data(sub, "hodgeDirac_eigenvectors", std::nullopt);
  const HodgePackageForms f = hodge_package_forms(sub, h);
  const std::int64_t Kn = h.basis.P.rows();
  nxr::geometry::IntrinsicOptions io; io.mollify = f.mollify; io.flipEps = f.flip_eps;
  const nxr::spectral::IntrinsicComplex cx = nxr::spectral::intrinsicComplex(
      nxr::geometry::surfaceArrays(h.basis.positions.data(), static_cast<int>(N), h.basis.faces.data(), static_cast<int>(h.basis.faces.rows()), io), f.star1_floor);
  Eigen::MatrixXf X2(f.nF, Kn);
  for (std::int64_t r = 0; r < f.nF; ++r) for (std::int64_t k = 0; k < Kn; ++k) X2(r, k) = f.forms2[static_cast<std::size_t>(r * f.K + k)];
  const MatrixXd P = h.basis.P.transpose();
  const nxr::spectral::ModeAnalysis ma = nxr::spectral::modeAnalysis(P, h.basis.mass, h.basis.kind, nxr::spectral::ModeKinds::exact_and_constant, nxr::spectral::ModeNormalisation::unit_mass);
  const MatrixXd Kf = K.unaryExpr([](double v) { return static_cast<double>(static_cast<float>(v)); });
  const auto want = nxr::spectral::sourcePairOperators(cx, P, X2, h.basis.mu, h.basis.kind, Kf, ma.rows, std::int64_t(1) << 28, 1);
  CHECK(Q.rows() == Kn && Q.cols() == 15 && R.cols() == 21 && Pw.rows() == ma.rows.rows() && Pw.cols() == 21);
  std::printf("  stored vs compute: Q %.1e, R %.1e, power %.1e\n", relative(Q, want.current), relative(R, want.standing), relative(Pw, want.power));
  CHECK(relative(Q, want.current) < 1e-6 && relative(R, want.standing) < 1e-6 && relative(Pw, want.power) < 1e-6);
  { const auto again = nxrtest::run_definition(ds, sub, "source_pair_operators", set); CHECK(!again.empty() && again[0].value("hit", false)); }
  // A CHANGED INPUT: the solve made again (fewer modes) is another input; the stored operators are not reused
  EigenSolveOptions e2; e2.modes = 12; e2.replace = true;
  (void)eigen_solve(ds, sub, e2);
  const auto after = nxrtest::run_definition(ds, sub, "source_pair_operators", set);
  CHECK(!after.empty() && !after[0].value("hit", false));                  // another key: composed again, never the stored operators of the old solve
  const MatrixXd Q2 = stored(D, "kern__in__hodgeDirac_eigenvectors_current", &dtype);
  CHECK(Q2.rows() == hodge_package_data(sub, "hodgeDirac_eigenvectors", std::nullopt).basis.P.rows() && Q2.rows() != Kn);
  ds.close();
  fs::remove_all(root);
  return nxrtest::finish("test_source_pair_operators");
}
