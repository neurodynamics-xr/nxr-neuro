// SUPERSEDED COPIES. A replacing write (or a node delete) moves the old arrays aside into `_replaced-<date>[-n]/<node>` under the root it writes (a subject package, or a
// one-database dataset's folder). A copy is SUPERSEDED when a live node of the same path is stored again; only such a copy is ever dropped (a removed node's copy is its only one).
// A unit that replaces drops its own copies at commit, once the new node reads; the environment variable NXR_KEEP_REPLACED (the command's `--keep-replaced`) keeps them.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace nxr::io {

class SubjectWriter;

struct ReplacedCopy {
  std::string aside;          // relative to the root: `_replaced-<date>[-n]/<node>`
  std::string node;           // the live node's path relative to the root
  std::uint64_t bytes = 0;
  bool superseded = false;    // a node is stored at `node` again
};

ReplacedCopy replaced_copy(const std::filesystem::path& root, const std::string& aside);
// Every copy under `root`'s `_replaced-*` folders (`within`: only nodes under that path), in path order.
std::vector<ReplacedCopy> list_replaced(const std::filesystem::path& root, const std::string& within = "");
// Remove each superseded copy whose live node's arrays all read (`sub`, when given: its package's `key_digest` records the check, and loses the copy's rows); returns the copies removed.
std::vector<ReplacedCopy> drop_replaced(const std::filesystem::path& root, const std::vector<ReplacedCopy>& copies, SubjectWriter* sub);
bool keep_replaced();   // NXR_KEEP_REPLACED is set and not "0"

}  // namespace nxr::io
