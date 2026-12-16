// What a stored volume carries, so that a reader composes voxel -> any head frame from attributes alone (no guess, whatever format it came from):
//   * a transition's numbers are in its TARGET coordinate system's unit, over voxel indices counted from 0 (the lattice's own system);
//   * every head system states its axes' directions (`coordinate_system.axes`: SCS is ALS, the RAS frames RAS; a voxel system has none).
// Brainstorm counts voxels from 1 (its MRI millimetres are voxel * Voxsize with the first voxel's centre at (1, 1, 1)); the stored array from 0.
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>

extern "C" {
#include "matio.h"
}
#include "check.h"
#include "nxr/bst/mri.h"
#include "nxr/io/array_reader.h"
#include "nxr/io/array_writer.h"
#include "nxr/io/catalogue.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/migrate_frame.h"
#include "nxr/io/subject_package.h"

using namespace nxr::io;
namespace fs = std::filesystem;

namespace {
matvar_t* numeric(const char* name, const std::vector<double>& row_major, size_t rows, size_t cols) {
  std::vector<double> col(row_major.size());
  for (size_t r = 0; r < rows; ++r) for (size_t c = 0; c < cols; ++c) col[c * rows + r] = row_major[r * cols + c];
  size_t d[2] = {rows, cols};
  return Mat_VarCreate(name, MAT_C_DOUBLE, MAT_T_DOUBLE, 2, d, col.data(), 0);
}
void write(mat_t* m, matvar_t* v) { Mat_VarWrite(m, v, MAT_COMPRESSION_NONE); Mat_VarFree(v); }

// a 4 x 5 x 6 image of 2 x 1 x 1 mm voxels; SCS turns the MRI axes by 90 degrees about z (x_scs = y_mri, y_scs = -x_mri), T = (-20, 30, -2) mm
void write_subjectimage(const fs::path& p) {
  fs::create_directories(p.parent_path());
  std::vector<std::uint8_t> cube(4 * 5 * 6, 7);
  size_t d[3] = {4, 5, 6};
  mat_t* m = Mat_CreateVer(p.string().c_str(), nullptr, MAT_FT_MAT5);
  write(m, Mat_VarCreate("Cube", MAT_C_UINT8, MAT_T_UINT8, 3, d, cube.data(), 0));
  write(m, numeric("Voxsize", {2, 1, 1}, 1, 3));
  size_t cd[2] = {1, 3};
  write(m, Mat_VarCreate("Comment", MAT_C_CHAR, MAT_T_UINT8, 2, cd, const_cast<char*>("MRI"), 0));
  const char* fn[] = {"R", "T", "NAS", "LPA", "RPA"};
  size_t one[2] = {1, 1};
  matvar_t* sc = Mat_VarCreateStruct("SCS", 2, one, fn, 5);
  Mat_VarSetStructFieldByName(sc, "R", 0, numeric(nullptr, {0, 1, 0, -1, 0, 0, 0, 0, 1}, 3, 3));
  Mat_VarSetStructFieldByName(sc, "T", 0, numeric(nullptr, {-20, 30, -2}, 3, 1));
  // landmarks in MRI millimetres: NAS at scs (+10, 0, 0), LPA (0, +10, 0), RPA (0, -10, 0)
  Mat_VarSetStructFieldByName(sc, "NAS", 0, numeric(nullptr, {30, 30, 2}, 1, 3));
  Mat_VarSetStructFieldByName(sc, "LPA", 0, numeric(nullptr, {20, 20, 2}, 1, 3));
  Mat_VarSetStructFieldByName(sc, "RPA", 0, numeric(nullptr, {40, 20, 2}, 1, 3));
  write(m, sc);
  const char* nf[] = {"R", "T"};
  matvar_t* nc = Mat_VarCreateStruct("NCS", 2, one, nf, 2);
  Mat_VarSetStructFieldByName(nc, "R", 0, numeric(nullptr, {1, 0, 0, 0, 1, 0, 0, 0, 1}, 3, 3));
  Mat_VarSetStructFieldByName(nc, "T", 0, numeric(nullptr, {-100, -120, -80}, 3, 1));
  write(m, nc);
  Mat_Close(m);
}

std::vector<double> numbers(const SubjectPackage& p, const std::string& path, std::vector<std::int64_t> shape) {
  std::size_t n = 1;
  for (auto s : shape) n *= static_cast<std::size_t>(s);
  const auto raw = ArrayReader::open(p.store(), path).read(std::vector<std::int64_t>(shape.size(), 0), shape);
  std::vector<double> v(n);
  if (raw.size() == n * 4) { std::vector<float> f(n); std::memcpy(f.data(), raw.data(), raw.size()); v.assign(f.begin(), f.end()); }
  else { CHECK_EQ(raw.size(), n * 8); std::memcpy(v.data(), raw.data(), raw.size()); }
  return v;
}
// M [3 x 4] applied to a voxel index
std::array<double, 3> apply(const std::vector<double>& M, std::array<double, 3> i) {
  std::array<double, 3> out{};
  for (int r = 0; r < 3; ++r) out[r] = M[r * 4] * i[0] + M[r * 4 + 1] * i[1] + M[r * 4 + 2] * i[2] + M[r * 4 + 3];
  return out;
}
bool near(std::array<double, 3> a, std::array<double, 3> b, double tol) { return std::fabs(a[0] - b[0]) < tol && std::fabs(a[1] - b[1]) < tol && std::fabs(a[2] - b[2]) < tol; }
std::optional<std::string> system_column(const SubjectPackage& p, const std::string& name, const char* column) {
  const auto r = p.db().one(std::string("SELECT ") + column + " FROM coordinate_system WHERE name = ?", {V(name)});
  CHECK(r.has_value());
  return r ? opt_text(*r, column) : std::nullopt;
}
}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / ("nxr_io_test_volume_conventions_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  write_subjectimage(root / "anat" / "S" / "subjectimage_T1.mat");
  const fs::path pkg = root / "S.nxr.zarr";
  {
    CreatePackageOptions po;
    po.home_dataset = "demo";
    DatasetWriter w = create_package(pkg, "S", po);
    SubjectWriter sub = SubjectWriter::open(w, "S");
    sub.compose([&] { nxr::bst::import_subjectimages(sub, root / "anat" / "S", std::nullopt, {}); });
  }
  const SubjectPackage p = SubjectPackage::open(pkg);
  const auto scs = p.db().one("SELECT path FROM operator WHERE name = 'T1_scs'");
  const auto ncs = p.db().one("SELECT path FROM operator WHERE name = 'T1_ncs'");
  CHECK(scs.has_value() && ncs.has_value());
  if (!scs || !ncs) return nxrtest::finish("volume_conventions");

  // the stored voxel (i, j, k) is Brainstorm's (i + 1, j + 1, k + 1): MRI mm = ((i + 1) * 2, j + 1, k + 1); SCS mm = R mri + T; T1_scs in metres
  const auto M = numbers(p, text(*scs, "path"), {3, 4});
  auto scs_m = [](std::array<double, 3> i) {
    const double x = (i[0] + 1) * 2, y = i[1] + 1, z = i[2] + 1;
    return std::array<double, 3>{(y - 20) / 1000, (-x + 30) / 1000, (z - 2) / 1000};
  };
  CHECK(near(apply(M, {0, 0, 0}), scs_m({0, 0, 0}), 1e-9));
  CHECK(near(apply(M, {3, 4, 5}), scs_m({3, 4, 5}), 1e-9));
  // NCS stays millimetres (its system's unit), counted from 0 too
  const auto N = numbers(p, text(*ncs, "path"), {3, 4});
  CHECK(near(apply(N, {0, 0, 0}), {2 - 100, 1 - 120, 1 - 80}, 1e-9));
  CHECK(near(apply(N, {3, 4, 5}), {8 - 100, 5 - 120, 6 - 80}, 1e-9));

  // every system states its unit and, for a frame of the head, its axes' directions
  CHECK_EQ(system_column(p, "scs", "unit").value_or(""), std::string("m"));
  CHECK_EQ(system_column(p, "scs", "axes").value_or(""), std::string("ALS"));
  CHECK_EQ(system_column(p, "ncs", "unit").value_or(""), std::string("mm"));
  CHECK_EQ(system_column(p, "ncs", "axes").value_or(""), std::string("RAS"));
  CHECK(!system_column(p, "voxel:T1_volume", "axes").has_value());

  // THE OPERATOR STATES ITS ENDS: read as an object, the transition's target system carries its unit and axes, also in a dataset whose database
  // predates the axes column (the axes known by the system's name)
  {
    const std::string ds = (root / "demo").string();
    task::create_dataset({.dataset = ds, .created_by = "test"});
    task::create_subject({.dataset = ds, .name = "S", .created_by = "test"});
    {
      DatasetWriter w = open_subject_package(ds, "S");
      SubjectWriter sub = SubjectWriter::open(w, "S");
      sub.compose([&] { nxr::bst::import_subjectimages(sub, root / "anat" / "S", std::nullopt, {}); });
      sub.update([&] { sub.db().execute("ALTER TABLE coordinate_system DROP COLUMN axes"); });
    }
    const auto op = classes::Dataset::open(ds)->subject("S")->operator_("T1_scs");
    const auto to = std::get<Json>(op->relation("to_coordinate_system"));
    CHECK_EQ(to.value("unit", std::string()), std::string("m"));
    CHECK_EQ(to.value("axes", std::string()), std::string("ALS"));
  }

  // A PACKAGE IMPORTED BEFORE (Brainstorm's voxels from 1, T1_scs in millimetres): `migrate transitions` makes it what the importer writes now
  const fs::path old = root / "old.nxr.zarr";
  fs::copy(pkg, old, fs::copy_options::recursive);
  {
    DatasetWriter w = open_package_writer(old);
    SubjectWriter sub = SubjectWriter::open(w, "S");
    for (const char* name : {"T1_scs", "T1_ncs"}) {
      const Row r = *sub.db().one("SELECT id, path, producer_json FROM operator WHERE name = ?", {V(std::string(name))});
      const bool scs_frame = std::string(name) == "T1_scs";
      std::vector<double> m = numbers(SubjectPackage::open(old), text(r, "path"), {3, 4});
      for (int row = 0; row < 3; ++row) {   // the old numbers: millimetres, one voxel short
        if (scs_frame) for (int c = 0; c < 4; ++c) m[row * 4 + c] *= 1000;
        m[row * 4 + 3] -= m[row * 4] + m[row * 4 + 1] + m[row * 4 + 2];
      }
      erase_chunks(sub.store(), text(r, "path"));
      populate_array(sub.store(), text(r, "path"), view(m, {3, 4}));
      const std::string frame = scs_frame ? "scs" : "ncs";
      sub.update([&] { sub.db().execute("UPDATE operator SET producer_json = ? WHERE id = ?", {V(Json{{"convention", frame + "_mm = R @ (voxel * voxsize) + T"}}.dump()), V(text(r, "id"))}); });
    }
  }
  const Json plan = migrate_transitions_at(old.string(), std::nullopt, std::nullopt, TransitionRepair{"test", true});
  CHECK_EQ(plan["transitions"].size(), std::size_t(2));
  CHECK(apply(numbers(SubjectPackage::open(old), text(*scs, "path"), {3, 4}), {0, 0, 0})[0] != scs_m({0, 0, 0})[0]);   // a dry run changes nothing
  const Json done = migrate_transitions_at(old.string(), std::nullopt, std::nullopt, TransitionRepair{"test", false});
  CHECK_EQ(done["transitions"].size(), std::size_t(2));
  {
    const SubjectPackage o = SubjectPackage::open(old);
    CHECK(near(apply(numbers(o, text(*scs, "path"), {3, 4}), {3, 4, 5}), scs_m({3, 4, 5}), 1e-9));
    CHECK(near(apply(numbers(o, text(*ncs, "path"), {3, 4}), {3, 4, 5}), {8 - 100, 5 - 120, 6 - 80}, 1e-9));
    CHECK(o.verify().ok);
  }
  CHECK_EQ(migrate_transitions_at(old.string(), std::nullopt, std::nullopt, TransitionRepair{"test", false})["transitions"].size(), std::size_t(0));   // once
  return nxrtest::finish("volume_conventions");
}
