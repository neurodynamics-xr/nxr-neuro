// nxr-io — THE LAYOUT: where a node lives in a subject's store (`nxr.subject@6.0`, register D157). A FIELD'S FOLDER IS THE MANIFOLD IT IS DEFINED ON.
//
//     sensor · time · frequency · eigenvalue · source · mri · fibre     a manifold's folder
//     line                                                              any other line: a phase (radians, a cycle), a parameter's values (bins, deciles, planted values)
//     subject                                                           the template's `subjects` (points with no geometry, one element a subject) and the groups on it
//     a product                                                         its factors' folders joined by `-`, in axis order (sensor-time, source-source)
//
// Only the manifold's row decides (its type, its role, its operator, its factors), never a path. nxr.io.layout.
#pragma once
#include <cstddef>
#include <optional>
#include <string>

#include "nxr/io/database.h"

namespace nxr::io {

// the folder of a manifold (and of the fields and selections on it), from its row
std::string folder_of(const Database& db, const std::string& manifold_id);
// a line's role (SPEC §6, derived from its coordinate system): "time" · "spectral" · "eigen" · "phase" · "parameter" (any other) · "" (not a line)
std::string line_role(const Database& db, const std::string& manifold_id);
// the store path of a node named `name` that lives with manifold `manifold_id`
std::string node_path(const Database& db, const std::string& manifold_id, const std::string& name);
// the folder of a manifold about to be written (its row not there yet); `role`: time · spectral · eigen (lines)
std::string folder_for(const std::string& type, const std::string& name = "", const std::optional<std::string>& role = std::nullopt,
                       const std::optional<std::string>& op = std::nullopt);
// THE FOLDER NAME OF A NODE (issue #315): a file system takes at most kNodeFolderNameLimit (255) bytes a path component. A name (or each component of a
// path) that fits is returned unchanged, so every store written before keeps opening and finds its nodes at the paths they were written at; a longer one
// becomes kNodeFolderNameShortened bytes: its first bytes, readable, then `~` and the first 16 hex digits of its SHA-256, so it is stable and two long
// names that share their beginning stay apart. The shortened name leaves room for the suffixes a stored path takes on (`_statistics`, `_atlas`, `_pairs`
// ...). Every path a node is written at or looked up by goes through it; the node's row keeps its full name, so finding it by name is unchanged.
inline constexpr std::size_t kNodeFolderNameLimit = 255;
inline constexpr std::size_t kNodeFolderNameShortened = 200;
std::string node_folder_name(const std::string& name_or_path);
// a name as a node name (the one rule for every node): runs of anything but letters, digits, `_ . -` become `_`; the ends lose `_ . -`; a name with nothing left is
// refused; a long one shortened as node_folder_name does
std::string safe_name(const std::string& s);
// the node of an atlas's arrays: in the folder of the Selection's manifold, named `<name>_atlas`
std::string atlas_node(const Database& db, const std::string& manifold_id, const std::string& name);

}  // namespace nxr::io
