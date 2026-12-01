// `migrate frame` (io/migrate_frame.h) on a synthetic package: a surface in FreeSurfer's surface RAS with a second manifold reading the same positions, a
// registered sphere, a curve stored under the wrong system name, a frames field (matrix3, rows), a vector field, a scalar field. The positions and the vectors
// turn (each shared array once), the sphere and the scalar do not, the geometries move to scs, the producers record the turn, the digests follow (verify),
// a second run turns nothing, and a reflection, a shared array of a system not turned and a dry run change nothing.
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>

#include "check.h"
#include "nxr/io/array_reader.h"
#include "nxr/io/migrate_frame.h"
#include "nxr/io/subject_package.h"
#include "nxr/io/task/commands.h"

using namespace nxr::io;
namespace fs = std::filesystem;

namespace {
std::string code_of(const std::function<void()>& f) {
  try { f(); } catch (const Error& e) { return e.code(); }
  return "";
}

ManifoldSpec mesh(const std::string& name, const std::string& positions, const std::string& cs, const std::string& type = "surface") {
  ManifoldSpec m;
  m.name = name;
  m.path = "source/" + name;
  m.type = type;
  m.n_vertices = 4;
  if (type == "surface") m.topology = {"simplicial", 2, 1, std::string("ccw-outward"), {{2, positions.substr(0, positions.rfind('/')) + "/faces"}}};
  else m.topology = {"none", 0, 1, std::nullopt, {}};
  GeometrySpec g;
  g.form = "stored";
  g.cs_key = cs;
  g.positions_path = positions;
  m.geometry = g;
  return m;
}

template <class T>
std::vector<T> read_all(const Store& s, const std::string& key) {
  ArrayReader r = ArrayReader::open(s, key);
  const auto raw = r.read();
  std::vector<T> v(raw.size() / sizeof(T));
  std::memcpy(v.data(), raw.data(), raw.size());
  return v;
}

std::string cs_of(Database& db, const std::string& manifold) {
  const auto r = db.one("SELECT c.name FROM manifold m JOIN geometry g ON g.id = m.geometry_id JOIN coordinate_system c ON c.id = g.coordinate_system_id WHERE m.name = ?", {V(manifold)});
  return r ? text(*r, "name") : "";
}
}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / ("nxr_io_test_migrate_frame_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  CreatePackageOptions opt;
  opt.home_dataset = "demo";
  const fs::path pkg = root / "T.nxr.zarr";

  // RAS positions (x right, y anterior, z up): a left-hemisphere point at x < 0
  const std::vector<double> pos = {-0.03, 0.01, 0.02, -0.02, -0.05, 0.01, 0.03, 0.02, 0.04, 0.01, 0.06, -0.01};
  const std::vector<double> sph = {1, 0, 0, 0, 1, 0, 0, 0, 1, -1, 0, 0};
  const std::vector<std::int32_t> faces = {0, 1, 2, 0, 2, 3};
  std::vector<float> frames(4 * 9), vec(4 * 3), scal = {1, 2, 3, 4};
  for (std::size_t i = 0; i < frames.size(); ++i) frames[i] = static_cast<float>(0.1 * static_cast<double>(i % 7) - 0.2);
  for (std::size_t i = 0; i < vec.size(); ++i) vec[i] = static_cast<float>(i) * 0.5f;
  {
    DatasetWriter w = create_package(pkg, "T", opt);
    SubjectWriter sub = SubjectWriter::open(w, "T");
    ManifoldSpec a = mesh("cortex", "source/cortex/vertices", "freesurfer-tkr");
    a.populate = [&](Store&, const std::string&) { sub.write_array("source/cortex/vertices", view(pos, {4, 3})); sub.write_array("source/cortex/faces", view(faces, {2, 3})); };
    const std::string aid = sub.manifold(a);
    sub.manifold(mesh("cortex_part", "source/cortex/vertices", "freesurfer-tkr"));   // reads the same positions
    ManifoldSpec s = mesh("cortex_sphere", "source/cortex_sphere/vertices", "freesurfer-sphere");
    s.populate = [&](Store&, const std::string&) { sub.write_array("source/cortex_sphere/vertices", view(sph, {4, 3})); sub.write_array("source/cortex_sphere/faces", view(faces, {2, 3})); };
    sub.manifold(s);
    ManifoldSpec c = mesh("fibres", "fibre/fibres/points", "scs", "points");    // claims scs, holds RAS
    c.populate = [&](Store&, const std::string&) { sub.write_array("fibre/fibres/points", view(pos, {4, 3})); };
    sub.manifold(c);
    FieldSpec f;
    f.name = "cortex_frames"; f.path = "source/cortex_frames"; f.kind = "frames"; f.manifold_id = aid; f.value_type = "matrix3"; f.data = view(frames, {4, 3, 3});
    sub.field(f);
    FieldSpec v;
    v.name = "cortex_vec"; v.path = "source/cortex_vec"; v.kind = "map"; v.manifold_id = aid; v.value_type = "vector3"; v.data = view(vec, {4, 3});
    sub.field(v);
    FieldSpec k;
    k.name = "cortex_scalar"; k.path = "source/cortex_scalar"; k.kind = "map"; k.manifold_id = aid; k.data = view(scal, {4});
    sub.field(k);
    sub.complete();
  }
  CHECK(task::verify_package({pkg.string(), true}).result["ok"].get<bool>());

  FrameTurn t;
  t.rotation = parse_rotation("ras-to-scs");
  t.systems = {"freesurfer-tkr"};
  t.manifolds = {"fibres"};
  t.by = "test";
  {
    // refusals change nothing: a reflection, an empty request
    DatasetWriter w = open_package_writer(pkg);
    SubjectWriter sub = SubjectWriter::open(w, "T");
    FrameTurn bad = t;
    bad.rotation = {1, 0, 0, 0, -1, 0, 0, 0, 1};
    CHECK_EQ(code_of([&] { migrate_frame(sub, bad); }), std::string(code::invalid_argument));
    FrameTurn none = t;
    none.systems.clear(); none.manifolds.clear();
    CHECK_EQ(code_of([&] { migrate_frame(sub, none); }), std::string(code::invalid_argument));
    CHECK_EQ(code_of([&] { parse_rotation("1,2,3"); }), std::string(code::invalid_argument));
    // a dry run reports and writes nothing
    FrameTurn dry = t;
    dry.dry_run = true;
    const Json r = migrate_frame(sub, dry);
    CHECK_EQ(r["positions"].size(), std::size_t(2));      // the cortex's array once, the fibres'
    CHECK_EQ(r["manifolds"].size(), std::size_t(3));      // cortex, cortex_part, fibres
    CHECK_EQ(r["fields"].size(), std::size_t(2));         // frames and the vector; not the scalar
    CHECK_EQ(cs_of(w.db(), "cortex"), std::string("freesurfer-tkr"));
    CHECK(read_all<double>(sub.store(), "source/cortex/vertices") == pos);
  }
  {
    DatasetWriter w = open_package_writer(pkg);
    SubjectWriter sub = SubjectWriter::open(w, "T");
    const Json r = migrate_frame(sub, t);
    CHECK_EQ(r["status"], Json("turned"));
    const auto p = read_all<double>(sub.store(), "source/cortex/vertices");
    for (int i = 0; i < 4; ++i) {
      CHECK(std::abs(p[i * 3 + 0] - pos[i * 3 + 1]) < 1e-15);    // x = y_ras
      CHECK(std::abs(p[i * 3 + 1] + pos[i * 3 + 0]) < 1e-15);    // y = -x_ras
      CHECK(std::abs(p[i * 3 + 2] - pos[i * 3 + 2]) < 1e-15);
    }
    CHECK(p[1] > 0);                                               // the left point at +y
    CHECK(read_all<double>(sub.store(), "source/cortex_sphere/vertices") == sph);
    const auto fb = read_all<double>(sub.store(), "fibre/fibres/points");
    CHECK(fb[0] == pos[1] && fb[1] == -pos[0]);
    const auto fr = read_all<float>(sub.store(), "source/cortex_frames");
    for (int v = 0; v < 4; ++v) for (int row = 0; row < 3; ++row) {
      const std::size_t b = static_cast<std::size_t>(v * 9 + row * 3);
      CHECK(std::abs(fr[b] - frames[b + 1]) < 1e-7 && std::abs(fr[b + 1] + frames[b]) < 1e-7 && fr[b + 2] == frames[b + 2]);
    }
    const auto vv = read_all<float>(sub.store(), "source/cortex_vec");
    CHECK(vv[0] == vec[1] && vv[1] == -vec[0] && vv[2] == vec[2]);
    CHECK(read_all<float>(sub.store(), "source/cortex_scalar") == scal);
    for (const char* m : {"cortex", "cortex_part", "fibres"}) CHECK_EQ(cs_of(w.db(), m), std::string("scs"));
    CHECK_EQ(cs_of(w.db(), "cortex_sphere"), cs_of(w.db(), "cortex_sphere"));
    CHECK(cs_of(w.db(), "cortex_sphere") != "scs");
    const auto pr = w.db().one("SELECT producer_json FROM manifold WHERE name = 'cortex_part'");
    CHECK(Json::parse(text(*pr, "producer_json")).contains("frame_turn"));
    const auto fp = w.db().one("SELECT producer_json FROM field WHERE name = 'cortex_frames'");
    CHECK(Json::parse(text(*fp, "producer_json"))["frame_turn"]["to"] == "scs");
    const auto sp = w.db().one("SELECT producer_json FROM field WHERE name = 'cortex_scalar'");
    CHECK(!opt_text(*sp, "producer_json") || !Json::parse(text(*sp, "producer_json")).contains("frame_turn"));
  }
  CHECK(task::verify_package({pkg.string(), true}).result["ok"].get<bool>());
  {
    // idempotent: nothing turns twice
    DatasetWriter w = open_package_writer(pkg);
    SubjectWriter sub = SubjectWriter::open(w, "T");
    const Json r = migrate_frame(sub, t);
    CHECK_EQ(r["status"], Json("nothing to turn"));
    CHECK_EQ(r["skipped"].size(), std::size_t(1));
    CHECK(read_all<double>(sub.store(), "source/cortex/vertices")[1] > 0);
  }
  {
    // a positions array shared with a geometry of a system not turned is refused
    const fs::path p2 = root / "U.nxr.zarr";
    DatasetWriter w = create_package(p2, "U", opt);
    SubjectWriter sub = SubjectWriter::open(w, "U");
    ManifoldSpec a = mesh("cortex", "source/cortex/vertices", "freesurfer-tkr");
    a.populate = [&](Store&, const std::string&) { sub.write_array("source/cortex/vertices", view(pos, {4, 3})); sub.write_array("source/cortex/faces", view(faces, {2, 3})); };
    sub.manifold(a);
    sub.manifold(mesh("other", "source/cortex/vertices", "mni"));
    sub.complete();
    FrameTurn u = t;
    u.manifolds.clear();
    CHECK_EQ(code_of([&] { migrate_frame(sub, u); }), std::string(code::invalid_argument));
    CHECK(read_all<double>(sub.store(), "source/cortex/vertices") == pos);
  }
  fs::remove_all(root);
  return nxrtest::finish("test_migrate_frame");
}
