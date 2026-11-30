// `import subject-table` (nxr/io/task/commands.h): a table of one row a subject into the dataset's template: the subjects appended to its subjects manifold and stored as a group (a
// set, each subject its own member in the table's order), a numeric column a measure over the group (one value a subject), a categorical column a partition of the subjects (a member
// a value); a subject the dataset does not hold is reported, not stored. Synthetic files only, written in the test.
#include <unistd.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>

#include "check.h"
#include "nxr/io/array_reader.h"
#include "nxr/io/selection_store.h"
#include "nxr/io/subject_package.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/task/handle.h"
#include "nxr/io/task/task.h"

using namespace nxr::io;
namespace fs = std::filesystem;

namespace {
std::string what_of(const std::function<void()>& f) {
  try { f(); } catch (const std::exception& e) { return e.what(); }
  return "";
}
bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }
void write_text(const fs::path& f, const std::string& t) { std::ofstream(f, std::ios::binary) << t; }

// the values of a measure over a selection of the template, as stored: one array [members]
std::vector<double> measure_of(const std::string& D, const std::string& selection, const std::string& measure) {
  SubjectPackage p = SubjectPackage::open(fs::path(D) / ("atlas" + std::string(kPackageSuffix)));
  const auto row = p.db().one("SELECT m.array_path AS ap FROM selection_measurement m JOIN selection s ON s.id = m.selection_id WHERE s.name = ? AND m.measure = ?", {Value(selection), Value(measure)});
  CHECK(row.has_value());
  const auto info = ArrayReader::open(p.store(), text(*row, "ap"));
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
  const fs::path root = fs::temp_directory_path() / ("nxr_io_test_import_subject_table_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root / "in");
  const std::string D = (root / "study").string();
  {
    task::CreateDatasetRequest cd;
    cd.dataset = D; cd.name = "study"; cd.created_by = "test";
    task::create_dataset(cd);
  }
  for (const auto& [name, kind] : std::vector<std::pair<std::string, std::string>>{{"atlas", "template"}, {"S1", "subject"}, {"S2", "subject"}, {"S3", "subject"}}) {
    task::CreateSubjectRequest cs;
    cs.dataset = D; cs.name = name; cs.kind = kind; cs.created_by = "test";
    task::create_subject(cs);
  }
  // a table in another order than the catalogue's, with a subject the dataset does not hold
  write_text(root / "in" / "participants.csv", "participant,age,diagnosis\nS3,71.5,control\nS1,64,patient\nSX,80,patient\nS2,58.25,control\n");
  task::ImportSubjectTableRequest rq;
  rq.dataset = D; rq.from = (root / "in" / "participants.csv").string(); rq.group = "cohort"; rq.subject_column = "participant";
  rq.value = {"age:year"}; rq.partition = {"diagnosis"}; rq.created_by = "test";
  const Json r = task::import_subject_table(rq).result;
  CHECK_EQ(r["subjects"].size(), std::size_t(3));
  CHECK_EQ(r["not_in_dataset"].size(), std::size_t(1));
  CHECK_EQ(r["not_in_dataset"][0].get<std::string>(), std::string("SX"));

  // the values over the group, by subject: the group's members in the table's order, a value each
  {
    task::Lease lease = task::open_writing(D, std::string("atlas"));
    SubjectWriter sub = SubjectWriter::open(*lease, "atlas");
    const task::Subject t = task::Subject::of(sub);
    const auto members = t.group_members("cohort");
    CHECK(members.has_value());
    CHECK((*members == std::vector<std::string>{"S3", "S1", "S2"}));
    const std::vector<double> age = measure_of(D, "cohort", "age");
    std::map<std::string, double> by_subject;
    for (std::size_t k = 0; k < members->size(); ++k) by_subject[(*members)[k]] = age.at(k);
    CHECK_EQ(by_subject.at("S1"), 64.0);
    CHECK_EQ(by_subject.at("S2"), 58.25);
    CHECK_EQ(by_subject.at("S3"), 71.5);
    // the partition: a member a value (its dictionary), the subjects by value
    const auto part = t.by_id_or_name(task::Cls::selection, "cohort diagnosis");
    CHECK(part.has_value());
    const selection::ElementMembers em = t.element_members(part->id);
    const std::vector<std::string> names = t.element_names(*part->manifold_id);
    std::map<std::string, std::vector<std::string>> by_value;
    const std::vector<std::int64_t> labels = em.element_labels();
    for (std::size_t e = 0; e < labels.size(); ++e) if (labels[e] >= 0) by_value[em.name_of(labels[e])].push_back(names[e]);
    CHECK_EQ(by_value.size(), std::size_t(2));
    CHECK((by_value.at("control") == std::vector<std::string>{"S3", "S2"}));
    CHECK((by_value.at("patient") == std::vector<std::string>{"S1"}));
  }

  // again: the same group and partition are kept; the measure is replaced only with --replace
  CHECK(!what_of([&] { task::ImportSubjectTableRequest a = rq; a.replace = true; task::import_subject_table(a); }).size());
  // a group name already holding other subjects is refused
  write_text(root / "in" / "two.csv", "participant,age\nS1,64\nS2,58\n");
  task::ImportSubjectTableRequest other = rq;
  other.from = (root / "in" / "two.csv").string(); other.partition.clear();
  CHECK(has(what_of([&] { task::import_subject_table(other); }), "already holds a selection named 'cohort'"));
  // a subject named twice is refused
  write_text(root / "in" / "twice.csv", "participant,age\nS1,64\nS1,65\n");
  other.from = (root / "in" / "twice.csv").string(); other.group = "g2";
  CHECK(has(what_of([&] { task::import_subject_table(other); }), "two rows"));
  // a column that is not a number is refused, named
  write_text(root / "in" / "text.csv", "participant,age\nS1,old\n");
  other.from = (root / "in" / "text.csv").string(); other.group = "g3";
  CHECK(has(what_of([&] { task::import_subject_table(other); }), "not a number"));
  fs::remove_all(root);
  return 0;
}
