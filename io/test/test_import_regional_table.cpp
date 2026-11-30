// `import regional-table` (nxr/io/task/commands.h): a CSV or TSV's rows (subject, region, value columns) as measurements over a parcellation's members, by region name; an unknown region
// is refused and named; --where keeps the rows it holds. Synthetic files only, written in the test.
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
  for (const std::int64_t d : info.shape()) n *= d;   // [rows x members]: one row here
  const auto got = info.read();
  std::vector<double> v(static_cast<std::size_t>(n));
  CHECK_EQ(got.size(), v.size() * sizeof(double));
  std::memcpy(v.data(), got.data(), got.size());
  return v;
}
}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / ("nxr_io_test_import_regional_table_" + std::to_string(::getpid()));
  const std::string D = make_dataset(root);
  write_text(root / "in" / "t.csv", "subject,region,area,thickness\nS1,parietal,20,2.5\nS1,frontal,10,3.5\nS1,occipital,30,1.5\nS2,frontal,99,9\n");
  task::ImportRegionalTableRequest rq;
  rq.dataset = D; rq.from = (root / "in" / "t.csv").string(); rq.parcellation = "parcels"; rq.subject_column = "subject"; rq.region_column = "region";
  rq.subject = "S1"; rq.value = {"area:mm2:region_size", "thickness:mm:region_thickness"}; rq.created_by = "test";
  const Json r = task::import_regional_table(rq).result;
  CHECK_EQ(r["subjects"].size(), std::size_t(1));
  // member order is the entries' order: frontal, parietal, occipital
  CHECK((measure_of(D, "parcels", "region_size") == std::vector<double>{10, 20, 30}));
  CHECK((measure_of(D, "parcels", "region_thickness") == std::vector<double>{3.5, 2.5, 1.5}));

  // a region the parcellation lacks is refused, named
  write_text(root / "in" / "bad.csv", "subject,region,area\nS1,frontal,1\nS1,temporal,2\n");
  task::ImportRegionalTableRequest bad = rq;
  bad.from = (root / "in" / "bad.csv").string();
  bad.value = {"area:mm2:region_size"};
  bad.replace = true;
  CHECK(has(what_of([&] { task::import_regional_table(bad); }), "temporal"));

  // a TSV with --where: only the rows of the session asked for
  write_text(root / "in" / "w.tsv", "subject\tregion\tsession\tarea\nS1\tfrontal\tA\t1\nS1\tparietal\tA\t2\nS1\toccipital\tA\t3\nS1\tfrontal\tB\t7\nS1\tparietal\tB\t8\nS1\toccipital\tB\t9\n");
  task::ImportRegionalTableRequest w = rq;
  w.from = (root / "in" / "w.tsv").string();
  w.value = {"area:mm2:area_b"};
  w.where = {"session=B"};
  task::import_regional_table(w);
  CHECK((measure_of(D, "parcels", "area_b") == std::vector<double>{7, 8, 9}));
  // without --where the same file has two rows of a region: refused
  w.where.clear();
  w.value = {"area:mm2:area_all"};
  CHECK(has(what_of([&] { task::import_regional_table(w); }), "two rows"));

  // --all-subjects: the subject the dataset holds is imported, the other is reported, and one job is recorded for the subject
  task::ImportRegionalTableRequest all = rq;
  all.subject.reset();
  all.all_subjects = true;
  all.value = {"area:mm2:area_all"};
  all.where.clear();
  const Json ra = task::import_regional_table(all).result;
  CHECK_EQ(ra["subjects"].size(), std::size_t(1));
  CHECK_EQ(ra["not_in_dataset"].size(), std::size_t(1));
  fs::remove_all(root);
  return 0;
}
