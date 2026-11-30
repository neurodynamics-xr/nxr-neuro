// WHICH STORE PATHS THE ROWS NAME (register D164) — what keeps a delete from taking an array another row still needs. The Studio's
// `backend/src/db/named-paths.ts`: a path is "named" when any remaining row's column holds it; two paths conflict when they are equal or one is
// inside the other, compared as the file system compares names (here: ASCII case-folded; node names are `safe_name`d, so NFC never differs).
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "nxr/io/database.h"

namespace nxr::io {

// every store path a row of the subject names -> the first row naming it ("<table> <id>"), in the order found.
std::vector<std::pair<std::string, std::string>> named_paths(const Database& db, const std::string& subject_id);
// every (path, row) naming of the subject, EVERY row that names a path (not only the first): what a delete checks row by row
struct Naming {
  std::string path;              // as named_paths gives it (slashes trimmed)
  std::string table, id, raw;    // the naming row ("selection measurement of" names a measurement row by its selection id and raw array path)
};
std::vector<Naming> namings(const Database& db, const std::string& subject_id);
// whether a naming's row still names its path: ONE indexed lookup (the row by id; a geometry's or topology's while a manifold stands on it;
// a measurement row by its selection and array path)
bool still_names(const Database& db, const Naming& n);
bool overlaps(const std::string& a, const std::string& b);
// a path as overlaps() compares it (ASCII case-folded)
std::string fold_path(const std::string& p);
std::optional<std::pair<std::string, std::string>> named_overlapping(const std::vector<std::pair<std::string, std::string>>& named,
                                                                     const std::string& path);
// THE PATHS AS ROWS (path_ref, a subject package's; kept by triggers): whether the subject's rows can be asked through it
bool has_path_refs(const Database& db);
// the naming ("<table> <id>") of a path equal to, inside or holding `path`, by indexed lookups on path_ref (the path itself and each folder above it,
// then one range for what is inside it); none when nothing names it
std::optional<std::string> ref_overlapping(const Database& db, const std::string& subject_id, const std::string& path);
// run `del` and give the paths it left unnamed: the namings it removed (caught by a temporary trigger on path_ref) that nothing remaining overlaps
std::vector<std::string> freed_paths(const Database& db, const std::string& subject_id, const std::function<void()>& del);
// whether a deleted node's location (`<dataset>/<subject>/<path>`) is named, or overlapped, by a row that remains.
bool named_by_remaining(const Database& db, const std::optional<std::string>& dataset, const std::string& location);

}  // namespace nxr::io
