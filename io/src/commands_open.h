// The commands' shared openers (io/src only; nxr/io/task/commands.h): how every command opens the dataset it names, and its notes.
#pragma once
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "nxr/io/catalogue.h"
#include "nxr/io/errors.h"
#include "nxr/io/npy.h"
#include "nxr/io/task/task.h"
#include "pieces.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/writer.h"

namespace nxr::io::task::commands_detail {

namespace fs = std::filesystem;


inline void note(const Progress& progress, const std::string& text) {
  if (progress) progress(Json{{"stage", "note"}, {"note", text}});
}

inline TemplateSearch search_of(const std::vector<std::string>& templates) {
  TemplateSearch s;
  for (const auto& p : templates) s.command_paths.push_back(p);
  return s;
}

// the recorded source of a file: relative to the root the caller names (default: the file's folder), never an absolute path
inline std::string source_of(const std::string& file, const std::optional<std::string>& source_root, const fs::path& default_root) {
  const fs::path root = source_root ? fs::path(*source_root) : default_root;
  return fs::relative(fs::absolute(file), fs::absolute(root.empty() ? fs::path(".") : root)).generic_string();
}

// a file an importer reads: refused (not_found) when there is none
inline void require_file(const std::string& file) {
  if (!fs::exists(file)) throw Error(code::not_found, "no such file: " + file);
}

// THE DATASET A COMMAND WORKS ON: a catalogue's subject package (found through the catalogue), or a one-database dataset (store formats 50-52), as every command opens it.
inline DatasetWriter open_dataset(const std::string& folder, const std::optional<std::string>& subject, const OpenOptions& o,
                           const Progress& progress) {
  if (o.lock) pieces::discard_orphans(folder);   // a writable open recovers: the unfinished writes in pieces of a handle whose process is gone are rolled back with the rows pending
  if (is_catalogue_dataset(folder)) {
    if (!subject) throw Refused(folder + " is a catalogue of subject packages: name the subject to work on with --subject", true);
    return open_subject_package(folder, *subject, o);
  }
  if (fs::is_regular_file(fs::path(folder) / "dataset.sqlite"))
    note(progress, folder + " is a one-database dataset; `nxr-neuro split dataset` makes it a catalogue of subject packages (the default form).");
  return open_writer(folder, o);
}

// The commands that make or change a one-database dataset itself refuse a catalogue, naming what to use.
inline DatasetWriter open_one_database(const std::string& folder, const std::string& what, const OpenOptions& o = {}) {
  if (o.lock) pieces::discard_orphans(folder);
  if (is_catalogue_dataset(folder))
    throw Refused(what + " works on a one-database dataset; " + folder + " is a catalogue of subject packages (`list subjects`, `show subject` and the `compute` verbs open its packages)", true);
  return open_writer(folder, o);
}

// ---- A NEW MEMBER OF A CATALOGUE (`create subject`, and the importers that make a subject, the template or the group) ----

// where a member's package is made: in the dataset's folder, the subject's name + `.nxr.zarr`
inline fs::path member_package_path(const Catalogue& cat, const std::string& name) { return cat.folder() / (name + kPackageSuffix); }
// the package made for a new member, carrying the dataset as its home (its name, id and hint row) and the subject row `subject` describes; not registered yet
inline DatasetWriter create_member_package(const Catalogue& cat, const std::string& name, const SubjectOptions& subject, const std::string& built_by) {
  CreatePackageOptions po = cat.package_options();
  po.subject = subject;
  po.built_by = built_by;
  return create_package(member_package_path(cat, name), name, po);
}
// the member's package registered in the catalogue; a refusal is the command's error, naming the reason. The package was made by this command: a shared vocabulary
// whose codes follow the order its import met the names (the channel types) is renumbered by name to the dataset's (recorded in the package), never refused for that
inline void register_member(const std::string& dataset, const fs::path& package, const std::string& name, const std::string& registered_by) {
  RegisterOptions ro;
  ro.registered_by = registered_by;
  ro.renumber_vocabulary = true;
  const auto res = register_packages(dataset, {package}, ro);
  if (res.empty() || res[0].outcome == "refused") throw Error(code::invalid_argument, name + ": " + (res.empty() ? std::string("not registered") : res[0].reason));
}

// ---- ARRAYS A COMMAND TAKES (ArrayInput): a .npy file, or an array in memory; the same checks and the same stored precision either way ----

namespace detail_array {
template <class S, class T>
std::vector<T> convert_from(const std::vector<std::uint8_t>& bytes) {
  std::vector<T> out(bytes.size() / sizeof(S));
  for (std::size_t i = 0; i < out.size(); ++i) {
    S x;
    std::memcpy(&x, bytes.data() + i * sizeof(S), sizeof(S));
    out[i] = static_cast<T>(x);
  }
  return out;
}
inline std::size_t itemsize_of(const std::string& dtype) {
  if (dtype == "float64" || dtype == "int64" || dtype == "uint64") return 8;
  if (dtype == "float32" || dtype == "int32" || dtype == "uint32") return 4;
  if (dtype == "int16" || dtype == "uint16") return 2;
  if (dtype == "int8" || dtype == "uint8" || dtype == "bool") return 1;
  throw Refused("an array of dtype " + dtype + " is not read (float32, float64, int8 to int64, uint8 to uint64, bool)");
}
}  // namespace detail_array

/** the shape of an array input (a .npy file's header, or the in-memory array's, checked against its bytes) */
inline std::vector<std::int64_t> array_shape(const ArrayInput& a) {
  if (!a.in_memory) return NpyFile::open(a.path).shape();
  std::int64_t n = 1;
  for (const auto d : a.shape) {
    if (d < 0) throw Refused(a.label() + ": a negative size in its shape");
    n *= d;
  }
  if (static_cast<std::size_t>(n) * detail_array::itemsize_of(a.dtype) != a.bytes.size())
    throw Refused(a.label() + ": " + std::to_string(a.bytes.size()) + " bytes are not " + std::to_string(n) + " values of " + a.dtype);
  return a.shape;
}
/** the store's name of an array input's dtype (float32, float64, int32, uint8, bool, ...) */
inline std::string array_dtype(const ArrayInput& a) { return a.in_memory ? a.dtype : npy_dtype_name(NpyFile::open(a.path).descr()); }
/** the whole array converted to T, in C order */
template <class T>
std::vector<T> array_all(const ArrayInput& a) {
  if (!a.in_memory) return NpyFile::open(a.path).all<T>();
  (void)array_shape(a);
  const std::string& d = a.dtype;
  if (d == "float32") return detail_array::convert_from<float, T>(a.bytes);
  if (d == "float64") return detail_array::convert_from<double, T>(a.bytes);
  if (d == "int8") return detail_array::convert_from<std::int8_t, T>(a.bytes);
  if (d == "int16") return detail_array::convert_from<std::int16_t, T>(a.bytes);
  if (d == "int32") return detail_array::convert_from<std::int32_t, T>(a.bytes);
  if (d == "int64") return detail_array::convert_from<std::int64_t, T>(a.bytes);
  if (d == "uint8" || d == "bool") return detail_array::convert_from<std::uint8_t, T>(a.bytes);
  if (d == "uint16") return detail_array::convert_from<std::uint16_t, T>(a.bytes);
  if (d == "uint32") return detail_array::convert_from<std::uint32_t, T>(a.bytes);
  if (d == "uint64") return detail_array::convert_from<std::uint64_t, T>(a.bytes);
  throw Refused(a.label() + ": an array of dtype " + d + " is not read");
}

inline OpenOptions reader() {
  OpenOptions o;
  o.lock = false;
  return o;
}

}  // namespace nxr::io::task::commands_detail

namespace nxr::io::task {
/** the count of each class of node a dataset holds (summed over its subjects; `show dataset`): {manifolds, fields, selections, operators, statistics, dictionaries, spaces, acquisitions, jobs}; a package of a
 *  catalogue that cannot be opened is named in `unavailable` */
Json class_counts(const std::string& dataset, const Progress& progress, Json* unavailable);
}  // namespace nxr::io::task
