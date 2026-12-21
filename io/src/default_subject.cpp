// nxr-io — the dataset's default subject (see default_subject.h).
#include "nxr/io/default_subject.h"

#include <algorithm>
#include <array>
#include <tuple>
#include <map>
#include <set>

#include "nxr/convert/templates.h"
#include "nxr/io/surface.h"

namespace nxr::io {

namespace fs = std::filesystem;

std::vector<std::int64_t> separate_coincident(std::vector<double>& p, const std::vector<std::int32_t>& f) {
  const std::size_t n = p.size() / 3;
  std::map<std::array<double, 3>, std::size_t> first;
  std::vector<std::int64_t> dup;
  for (std::size_t v = 0; v < n; ++v) {
    const std::array<double, 3> key = {p[3 * v], p[3 * v + 1], p[3 * v + 2]};
    if (!first.emplace(key, v).second) dup.push_back(static_cast<std::int64_t>(v));
  }
  const std::vector<double> orig = p;
  for (const std::int64_t v : dup) {
    std::set<std::int32_t> nb;
    for (std::size_t i = 0; i < f.size() / 3; ++i)
      if (f[3 * i] == v || f[3 * i + 1] == v || f[3 * i + 2] == v)
        for (int k = 0; k < 3; ++k) nb.insert(f[3 * i + static_cast<std::size_t>(k)]);
    std::array<double, 3> c = {0, 0, 0};
    std::size_t m = 0;
    for (const std::int32_t u : nb) {
      const auto U = static_cast<std::size_t>(u), Vv = static_cast<std::size_t>(v);
      if (u == v || (orig[3 * U] == orig[3 * Vv] && orig[3 * U + 1] == orig[3 * Vv + 1] && orig[3 * U + 2] == orig[3 * Vv + 2])) continue;
      for (int k = 0; k < 3; ++k) c[static_cast<std::size_t>(k)] += orig[3 * U + static_cast<std::size_t>(k)];
      ++m;
    }
    if (m) for (int k = 0; k < 3; ++k) p[3 * static_cast<std::size_t>(v) + static_cast<std::size_t>(k)] = c[static_cast<std::size_t>(k)] / static_cast<double>(m);
  }
  return dup;
}

Json create_default_subject(DatasetWriter& ds, const DefaultSubjectOptions& opt, const std::string& created_by) {
  const fs::path fs0 = opt.templates / opt.default_resolution;
  if (!fs::is_directory(fs0 / "surf"))
    throw Error(code::not_found, (fs0 / "surf").string() + ": no " + opt.default_resolution + " folder (surf/) — --templates is a FreeSurfer subjects folder");
  if (ds.subject(kDefaultSubject)) throw Error(code::already_exists, text(ds.row(), "name") + ": already has a " + std::string(kDefaultSubject));
  SubjectOptions so;
  so.kind = "template";
  so.folder = std::string(kDefaultSubject) + ".nxr.zarr";
  so.source_format = "freesurfer";
  so.source_path = fs0.string();
  so.created_by = created_by;
  SubjectWriter sub = SubjectWriter::create(ds, kDefaultSubject, so);

  // ONE READER: the converter's (nxr::convert::write_freesurfer_surfaces), with the default subject's choices: pial (the primary), white and inflated, the annotations
  // aparc and aparc.a2009s when their files are there, and the Structures family
  convert::FreeSurferSource src;
  src.folder = fs0;
  src.label = opt.default_resolution;
  src.surfaces = {"pial", "white", "inflated"};
  src.annotations = {"aparc", "aparc.a2009s"};
  src.structures = true;
  src.skip_missing_annotations = true;
  Json written;
  sub.compose([&] {
    written = convert::write_freesurfer_surfaces(sub, src, [&fs0](const std::string& relative) {
      const fs::path p = fs0 / relative;
      if (!fs::is_regular_file(p)) throw Error(code::not_found, p.string() + ": not found");
      return p;
    });
  });
  const Json& surfaces = written["surfaces"];
  return Json{{"subject", kDefaultSubject}, {"id", sub.id()}, {"store", sub.folder().string()}, {"resolution", opt.default_resolution}, {"surfaces", surfaces}};
}

}  // namespace nxr::io
