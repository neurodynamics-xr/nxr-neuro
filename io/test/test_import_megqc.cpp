// `import megqc` (nxr/io/task/commands.h): a meg-qc archive's `*_megqc.json` session metrics as measurements `megqc_<metric>` over the recording's span `<recording>_span`.
// Synthetic archive only, written in the test.
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>

#include "check.h"
#include "nxr/formats/tar.h"
#include "nxr/io/array_reader.h"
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
void write_text(const fs::path& f, const std::string& t) { std::ofstream(f, std::ios::binary) << t; }

// a dataset with one subject S1: six points "octa", a partition "parcels" of three named regions (two points each), a time line "t" of ten samples and a recording "rest" on both
std::string make_dataset(const fs::path& root) {
  fs::remove_all(root);
  fs::create_directories(root / "in");
  const std::string D = (root / "study").string();
  task::CreateDatasetRequest cd;
  cd.dataset = D; cd.name = "study"; cd.created_by = "test";
  task::create_dataset(cd);
  task::CreateSubjectRequest cs;
  cs.dataset = D; cs.name = "S1"; cs.kind = "subject"; cs.created_by = "test";
  task::create_subject(cs);
  const std::vector<double> pos = {1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1};
  task::AddPointsRequest ap;
  ap.dataset = D; ap.subject = "S1"; ap.name = "octa"; ap.created_by = "test";
  ap.positions = task::ArrayInput::memory("octa.npy", "float64", {6, 3}, raw(pos));
  task::add_points(ap);
  task::AddSelectionRequest sel;
  sel.dataset = D; sel.subject = "S1"; sel.name = "parcels"; sel.manifold = "octa"; sel.type = "partition"; sel.created_by = "test";
  sel.members = task::ArrayInput::memory("parcels.npy", "int32", {6}, raw(std::vector<std::int32_t>{0, 0, 1, 1, 2, 2}));
  sel.entries = {"frontal", "parietal", "occipital"};
  task::add_selection(sel);
  task::AddLineRequest al;
  al.dataset = D; al.subject = "S1"; al.name = "t"; al.n = 10; al.spacing = 0.5; al.unit = "s"; al.created_by = "test";
  task::add_line(al);
  task::AddFieldRequest af;
  af.dataset = D; af.subject = "S1"; af.name = "rest"; af.manifold = "octa"; af.time = "t"; af.kind = "recording"; af.created_by = "test";
  af.values = task::ArrayInput::memory("rest.npy", "float64", {6, 10}, raw(std::vector<double>(60, 1.0)));
  task::add_field(af);
  return D;
}

// the values of a measure over a selection of S1, as stored: one array [1 x members]
std::vector<double> measure_of(const std::string& D, const std::string& selection, const std::string& measure) {
  SubjectPackage p = SubjectPackage::open(fs::path(D) / ("S1" + std::string(kPackageSuffix)));
  const auto row = p.db().one("SELECT m.array_path AS ap FROM selection_measurement m JOIN selection s ON s.id = m.selection_id WHERE s.name = ? AND m.measure = ?", {Value(selection), Value(measure)});
  CHECK(row.has_value());
  const std::string path = text(*row, "ap");
  const auto info = ArrayReader::open(p.store(), path);
  std::int64_t n = 1;
  for (const std::int64_t d : info.shape()) n *= d;
  const auto got = info.read();
  std::vector<double> v(static_cast<std::size_t>(n));
  CHECK_EQ(got.size(), v.size() * sizeof(double));
  std::memcpy(v.data(), got.data(), got.size());
  return v;
}
}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / ("nxr_io_test_import_megqc_" + std::to_string(::getpid()));
  const std::string D = make_dataset(root);
  const std::string json = R"({"sessions": [{"session": "01", "snr": 12.5, "n_bad": 3, "note": "text"}]})";
  const auto tar = nxr::formats::tar::write({{"x_megqc.json", std::vector<unsigned char>(json.begin(), json.end())}});
  const fs::path file = root / "in" / "x.tar";
  { std::ofstream out(file, std::ios::binary); out.write(reinterpret_cast<const char*>(tar.data()), static_cast<std::streamsize>(tar.size())); }
  task::ImportMegqcRequest rq;
  rq.dataset = D; rq.subject = "S1"; rq.from = file.string(); rq.recording = "rest"; rq.unit = {"snr=dB"}; rq.created_by = "test";
  const Json r = task::import_megqc(rq).result;
  CHECK_EQ(r["measures"].size(), std::size_t(2));
  CHECK_EQ(r["not_numbers"].size(), std::size_t(1));
  CHECK((measure_of(D, "rest_span", "megqc_snr") == std::vector<double>{12.5}));
  CHECK((measure_of(D, "rest_span", "megqc_n_bad") == std::vector<double>{3}));
  // a metric that is not in the session is refused for --unit; a missing recording is refused
  task::ImportMegqcRequest bad = rq;
  bad.unit = {"nope=dB"};
  CHECK(has(what_of([&] { task::import_megqc(bad); }), "nope"));
  bad.unit.clear();
  bad.recording = "absent";
  CHECK(has(what_of([&] { task::import_megqc(bad); }), "absent"));
  fs::remove_all(root);
  return 0;
}
