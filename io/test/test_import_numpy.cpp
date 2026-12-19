// `import numpy` (nxr/io/task/commands.h): a .npy array onto a manifold of a subject as a Field (equal to the array, its unit and kind kept), a boolean .npz member as a set
// Selection (its one member the true elements), the template as the target, the file's SHA-256 in each origin record; the refusals (a length that does not fit, naming both;
// an object array; an .npz with no --key, listing its members; a field without its unit and kind). Synthetic files only, written in the test.
#include <unistd.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>

#include "check.h"
#include "nxr/formats/byte_source.h"
#include "nxr/formats/zip.h"
#include "nxr/io/array_reader.h"
#include "nxr/io/npy.h"
#include "nxr/io/selection_store.h"
#include "nxr/io/subject_package.h"
#include "nxr/io/task/commands.h"

using namespace nxr::io;
namespace fs = std::filesystem;

namespace {
std::string what_of(const std::function<void()>& f) {
  try { f(); } catch (const std::exception& e) { return e.what(); }
  return "";
}
bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }
template <class T>
std::vector<std::uint8_t> raw(const std::vector<T>& v) {
  std::vector<std::uint8_t> b(v.size() * sizeof(T));
  if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
  return b;
}
std::vector<unsigned char> bytes_of(const fs::path& f) {
  std::ifstream in(f, std::ios::binary);
  return std::vector<unsigned char>(std::istreambuf_iterator<char>(in), {});
}
}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / ("nxr_io_test_import_numpy_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root / "in");
  const std::string D = (root / "study").string();
  {
    task::CreateDatasetRequest cd;
    cd.dataset = D;
    cd.name = "study";
    cd.created_by = "test";
    task::create_dataset(cd);
  }
  for (const auto& [name, kind] : std::vector<std::pair<std::string, std::string>>{{"S1", "subject"}, {"atlas", "template"}}) {
    task::CreateSubjectRequest cs;
    cs.dataset = D;
    cs.name = name;
    cs.kind = kind;
    cs.created_by = "test";
    task::create_subject(cs);
    // a manifold of six points (an octahedron's vertices)
    const std::vector<double> pos = {1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1};
    task::AddPointsRequest ap;
    ap.dataset = D;
    ap.subject = name;
    ap.name = "octa";
    ap.positions = task::ArrayInput::memory("octa.npy", "float64", {6, 3}, raw(pos));
    ap.created_by = "test";
    task::add_points(ap);
  }

  // ---- the command line states a frame (#425): positions [n x 3] or a mesh with none are refused, never put in the subject's reference frame
  {
    const std::vector<double> pos = {1, 0, 0, -1, 0, 0, 0, 1, 0};
    task::AddPointsRequest ap;
    ap.dataset = D; ap.subject = "S1"; ap.name = "framed"; ap.created_by = "test";
    ap.positions = task::ArrayInput::memory("p.npy", "float64", {3, 3}, raw(pos));
    ap.require_coordinate_system = true;
    CHECK(has(what_of([&] { task::add_points(ap); }), "--coordinate-system is required"));
    ap.coordinate_system = "scs";
    task::add_points(ap);   // stated: stored
    task::AddPointsRequest line;   // one coordinate each [n]: its own name, no frame needed
    line.dataset = D; line.subject = "S1"; line.name = "ticks"; line.created_by = "test";
    line.positions = task::ArrayInput::memory("t.npy", "float64", {3}, raw(std::vector<double>{0, 1, 2}));
    line.require_coordinate_system = true;
    task::add_points(line);
    task::AddSurfaceRequest as;
    as.dataset = D; as.subject = "S1"; as.name = "tri"; as.created_by = "test";
    as.vertices = task::ArrayInput::memory("v.npy", "float64", {3, 3}, raw(pos));
    as.faces = task::ArrayInput::memory("f.npy", "int32", {1, 3}, raw(std::vector<std::int32_t>{0, 1, 2}));
    as.require_coordinate_system = true;
    CHECK(has(what_of([&] { task::add_surface(as); }), "--coordinate-system is required"));
  }

  // ---- a .npy of six values: a field equal to the array, float32 kept, with its unit and kind; its origin names the file and its SHA-256
  const std::vector<float> thickness = {2.5f, 3.0f, 1.25f, 4.0f, 2.0f, 3.5f};
  const fs::path npy = root / "in" / "thickness.npy";
  write_npy(npy, "float32", {6}, raw(thickness));
  task::ImportNumpyRequest rq;
  rq.dataset = D;
  rq.subject = "S1";
  rq.from = npy.string();
  rq.manifold = "octa";
  rq.name = "thickness";
  rq.created_by = "test";
  CHECK(has(what_of([&] { task::import_numpy(rq); }), "--unit"));   // a field states its unit and kind
  rq.unit = "mm";
  rq.kind = "thickness";
  const Json r = task::import_numpy(rq).result;
  CHECK_EQ(r["stored"].size(), std::size_t(1));
  CHECK_EQ(r["stored"][0]["class"].get<std::string>(), std::string("field"));
  CHECK_EQ(r["sha256"].get<std::string>().size(), std::size_t(64));
  {
    SubjectPackage p = SubjectPackage::open(fs::path(D) / ("S1" + std::string(kPackageSuffix)));
    const auto f = p.db().one("SELECT * FROM field WHERE name = 'thickness'");
    CHECK(f.has_value());
    CHECK_EQ(text(*f, "unit"), std::string("mm"));
    CHECK_EQ(text(*f, "kind"), std::string("thickness"));
    const auto got = ArrayReader::open(p.store(), text(*f, "path")).read({0}, {6});
    std::vector<float> v(6);
    std::memcpy(v.data(), got.data(), got.size());
    CHECK(v == thickness);
    const auto o = origin_of(p.db(), "field", text(*f, "id"));
    CHECK(o.has_value() && has(o->source, "thickness.npy") && has(o->source, "#sha256=" + r["sha256"].get<std::string>()));
  }
  // the same name again is refused unless --replace
  CHECK(has(what_of([&] { task::import_numpy(rq); }), "--replace"));

  // ---- a length that does not fit the manifold: refused, naming both
  const fs::path seven = root / "in" / "seven.npy";
  write_npy(seven, "float64", {7}, raw(std::vector<double>(7, 1.0)));
  task::ImportNumpyRequest bad = rq;
  bad.from = seven.string();
  bad.name = "seven";
  const std::string why = what_of([&] { task::import_numpy(bad); });
  CHECK(has(why, "[7]") && has(why, "octa") && has(why, "[6]"));

  // ---- an object (pickled) array is never read
  {
    std::string head = "{'descr': '|O', 'fortran_order': False, 'shape': (6,), }";
    head.append(128 - 10 - head.size() - 1, ' ');   // the header padded to 128 bytes with the preamble
    head += '\n';
    std::string file = std::string("\x93NUMPY\x01\x00", 8);
    file += static_cast<char>(head.size() & 0xff);
    file += static_cast<char>(head.size() >> 8);
    file += head;
    file.append(48, '\0');
    const fs::path pickled = root / "in" / "pickled.npy";
    std::ofstream(pickled, std::ios::binary) << file;
    task::ImportNumpyRequest obj = rq;
    obj.from = pickled.string();
    obj.name = "pickled";
    CHECK(has(what_of([&] { task::import_numpy(obj); }), "pickle"));
  }

  // ---- an .npz on the TEMPLATE: a boolean member is a set selection whose one member is the true elements; without --key the members are listed
  const std::vector<std::uint8_t> mask = {1, 0, 1, 1, 0, 0};
  const fs::path m_npy = root / "in" / "m.npy", w_npy = root / "in" / "w.npy";
  write_npy(m_npy, "bool", {6}, mask);
  write_npy(w_npy, "float64", {6}, raw(std::vector<double>{1, 2, 3, 4, 5, 6}));
  const fs::path npz = root / "in" / "maps.npz";
  {
    nxr::formats::FileSink sink(npz.string());
    nxr::formats::zip::write(sink, {{"cortex.npy", bytes_of(m_npy)}, {"weights.npy", bytes_of(w_npy)}});
    sink.close();
  }
  task::ImportNumpyRequest z;
  z.dataset = D;
  z.subject = "atlas";
  z.from = npz.string();
  z.manifold = "octa";
  z.created_by = "test";
  const std::string listed = what_of([&] { task::import_numpy(z); });
  CHECK(has(listed, "cortex") && has(listed, "weights"));
  z.key = {"cortex=cortex_mask"};
  const Json zr = task::import_numpy(z).result;
  CHECK_EQ(zr["stored"][0]["class"].get<std::string>(), std::string("selection"));
  CHECK_EQ(zr["stored"][0]["member"].get<std::string>(), std::string("cortex"));
  {
    SubjectPackage p = SubjectPackage::open(fs::path(D) / ("atlas" + std::string(kPackageSuffix)));
    const auto s = p.db().one("SELECT * FROM selection WHERE name = 'cortex_mask'");
    CHECK(s.has_value());
    const selection::ElementMembers em = selection::read_element_members(p.db(), p.store(), text(*s, "id"));
    CHECK_EQ(em.member_codes.size(), std::size_t(1));
    std::vector<std::int32_t> want = {0, -1, 0, 0, -1, -1};
    CHECK(em.member_of == want);
    CHECK(origin_of(p.db(), "selection", text(*s, "id")).has_value());
  }
  // a boolean array takes no unit; a member the archive lacks is refused
  task::ImportNumpyRequest zu = z;
  zu.key = {"cortex=again"};
  zu.unit = "mm";
  CHECK(has(what_of([&] { task::import_numpy(zu); }), "boolean"));
  task::ImportNumpyRequest zk = z;
  zk.key = {"nothing"};
  CHECK(has(what_of([&] { task::import_numpy(zk); }), "no member 'nothing'"));

  fs::remove_all(root);
  return nxrtest::finish("test_import_numpy");
}
