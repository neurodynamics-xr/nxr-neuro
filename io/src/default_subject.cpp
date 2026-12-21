// nxr-io — the dataset's default subject (see default_subject.h).
#include "nxr/io/default_subject.h"

#include <algorithm>
#include <array>
#include <tuple>
#include <map>
#include <set>

#include "nxr/convert/templates.h"
#include "nxr/io/surface.h"

#include "nxr/geometry/mesh_checks.h"

namespace nxr::io {

namespace fs = std::filesystem;

std::vector<std::int64_t> separate_coincident(std::vector<double>& p, const std::vector<std::int32_t>& f) {
  return nxr::geometry::separate_coincident_vertices(p, f);   // compute's (geometry/mesh_checks.h, library L-M46)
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
