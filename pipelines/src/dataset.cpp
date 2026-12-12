// nxr-pipelines — a dataset made together with its default subject (see dataset.h).
#include "nxr/pipelines/dataset.h"
#include "nxr/pipelines/runner.h"

#include "nxr/pipelines/eigen.h"
#include "nxr/pipelines/frames.h"
#include "nxr/pipelines/run_shipped.h"

namespace nxr::pipelines {
using namespace nxr::io;

Json create_dataset_with_template(const std::filesystem::path& datastore, const std::string& name, const DatasetWithTemplateOptions& opt, const std::string& created_by,
                                  const std::function<void(const Json&)>& progress) {
  if (opt.modes && *opt.modes < 1) throw Error(code::invalid_argument, "modes is a whole number of at least 1");
  CreateOptions co = opt.dataset;
  co.created_by = created_by;
  DatasetWriter ds = create_dataset(datastore, name, co);
  Json out = Json{{"dataset", text(ds.row(), "name")}, {"id", ds.id()}, {"database", (ds.folder() / kDatasetFile).string()}};
  try {
    out["default_subject"] = create_default_subject(ds, opt.subject, created_by);
    OpenSubjectOptions oo;
    oo.created_by = created_by;
    SubjectWriter dsub = SubjectWriter::open(ds, kDefaultSubject, oo);
    // the canonical frames (north / west, from the registered sphere) and the anatomical frame from the template's SCS axes (its surfaces are SCS, as every
    // subject's: create_default_subject turns FreeSurfer's RAS); the template every subject's frame is carried from
    {
      expression::RunOptions ro;
      const auto runs = expression::run(ds, dsub, expression::load("surface_frames"), Json{{"surface", "cortex_pial"}, {"convention", "scs"}}, ro, false, progress);
      out["default_subject"]["frames"] = runs.empty() ? Json() : runs.front();
    }
    // the group tree: the default subject's grid (`select_dyadic_surface`, rule group) with the atlas definitions, its finest tile and its default frame density stated as quantities
    {
      const auto runs = run_shipped(ds, dsub, "select_dyadic_surface",
                                    Json{{"surface", "cortex_pial"}, {"rule", "group"}, {"resolution", opt.subject.default_resolution}, {"finest", opt.atlas_finest}, {"atlas_finest", opt.atlas_finest}, {"frame_rate", opt.frame_rate}},
                                    false, progress);
      out["default_subject"]["group_tree"] = runs.empty() ? Json() : runs.front();
    }
    // the Levi-Civita connection between neighbouring tiles is a measurement (`reduce`, measure levi_civita) over the product of a level with itself, one per stated scale, of the pial's canonical
    // frames. The maker that makes that product from a grid's level (a `make` with factors resolved to a level of the stored grid) is not built: the maker takes stored selections by input, and a level
    // is no selection of its own (consolidation spec 6.2). Until it is, each scale is reported as not measured, never dropped silently.
    {
      Json lc = Json::array();
      for (const std::string& scale : opt.lc_scales)
        lc.push_back(Json{{"scale", scale}, {"measured", false}, {"reason", "the product of a grid's level with itself has no maker yet (grid.product takes stored selections, not a level of a grid)"}});
      out["default_subject"]["levi_civita"] = lc;
    }
    out["default_subject"]["modes"] = nullptr;
    if (opt.modes) {
      EigenSolveOptions eo;
      eo.modes = *opt.modes;
      eo.surface = "cortex_pial";
      out["default_subject"]["modes"] = eigen_solve(ds, dsub, eo, progress).info;
    }
  } catch (...) {
    ds.close();
    delete_dataset(datastore, name);
    throw;
  }
  write_catalog(datastore);                     // its subject count
  ds.close();
  return out;
}

}  // namespace nxr::pipelines
