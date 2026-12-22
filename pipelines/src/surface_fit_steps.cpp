// nxr-pipelines — THE STEPS OF THE GENERATIVE SURFACE FIT AS REGISTERED NODES: what the definition `anatomy/surface_fit` is made of. Each is a node the SESSION runs (session/src/pipeline.cpp
// realises it through the library row of the same operation on the generic route, compute/src/geometry/surface_operation_implementations.cpp); the runner of a recording has no use for them, so `run` says so. A node's outputs are its make's
// roles, in order.
//
//   geometry.surface_fit            image, white_0, pial_0[, white_1, pial_1][, weights][, transition] -> white_0, white_1, pial_0, pial_1, record and its numbers    L-C07
//   geometry.surface_regrow         white, pial -> pial                                                                                                L-M36
//   geometry.surface_noncrossing    white, pial -> white, pial, record, white_crossing_after, pial_crossing_after, white_pial_crossing_after             L-M29
//   geometry.surface_facing_gaps   surface -> gap                                                                                                     L-ME22
//   geometry.surface_crossings     surface[, partner] -> self, partner, record, self_count, partner_count                                             L-M29
#include "nxr/pipelines/registry.h"

#include <algorithm>

namespace nxr::pipelines::expression {

using nxr::io::Json;

namespace {

struct Node {
  const char* name;
  std::vector<std::string> inputs, optional, outputs, manifolds;   // manifolds: the outputs that are manifolds (the rest are fields)
  Json parameters;
  const char* description;
};

StepSpec step_of(const Node& n) {
  StepSpec s;
  s.name = n.name;
  s.kind = "setup";
  s.inputs = n.inputs;
  s.optional = n.optional;
  s.outputs = n.outputs;
  s.parameters = n.parameters;
  s.matches = "nxr::geometry::surface_fit, surface_measures, surface_repair (compute); the library row run as a step (compute/src/geometry/surface_operation_implementations.cpp)";
  s.description = n.description;
  s.traits = nxr::expression::node_traits(nxr::expression::TimeBehaviour::pointwise, nxr::expression::Precision::float64, nxr::expression::OutputPrecision::float64,
                                          "surfaces and a volume's voxels in double: precision follows the stored objects");
  const std::vector<std::string> outputs = n.outputs, manifolds = n.manifolds;
  s.plan = [outputs, manifolds](const Values&, const Json&, const PlanContext&) {
    Values out;
    for (const auto& o : outputs) {
      Value v;
      v.cls = std::find(manifolds.begin(), manifolds.end(), o) != manifolds.end() ? "manifold" : "field";
      out[o] = v;
    }
    return out;
  };
  s.run = [name = std::string(n.name)](const std::any&, const Arrays&, ExecContext&) -> Arrays {
    throw std::invalid_argument(name + ": a node the session runs on a subject's volume and surfaces (nxr::session::run_pipeline); the recording runner has no use for it");
  };
  return s;
}

Json nulls(const std::vector<const char*>& keys) {
  Json p = Json::object();
  for (const char* k : keys) p[k] = nullptr;
  return p;
}

}  // namespace

void add_surface_fit_steps(std::vector<StepSpec>& r) {
  const std::vector<std::string> fit_outputs = {"white_0", "white_1", "pial_0", "pial_1", "record", "level_outside", "level_grey_step", "level_white_step", "normalisation", "iterations_run",
                                                "iterations_rejected", "energy_first", "energy_last", "seconds", "weighted_voxels", "kappa"};
  const std::vector<Node> nodes = {
      {"geometry.surface_fit", {"image", "white_0", "pial_0", "white_1", "pial_1", "weights", "transition"}, {"white_1", "pial_1", "weights", "transition"}, fit_outputs, {"white_0", "white_1", "pial_0", "pial_1", "record"},
       nulls({"oversampling", "width", "support", "quadrature", "point_spread", "voxel_box", "weights_margin", "mask_from_pial", "pial_mask_margin", "statistics_in_weights", "crop_margin", "crop_multiple", "intensity_quantile", "band_mask", "band_blur", "band_low",
              "band_high", "medial_thickness", "medial_blur", "medial_level", "bias_degree", "alternations", "ridge", "huber", "iterations", "energy_tolerance", "smoothing_times", "smoothing_iterations",
              "cotangent_cap", "step_cap", "damping", "rejection", "contrast_floor", "tangential", "bend", "white_inside_pial", "minimum_thickness", "fit_white", "fit_pial", "surface_unit"}),
       "white and pial surfaces placed in a volume by the forward model of their interiors and its shape derivative, alternated with tissue levels and a smooth bias"},
      {"geometry.surface_regrow", {"white", "pial"}, {}, {"pial"}, {"pial"}, nulls({"strategy", "offset", "surface_unit"}),
       "the pial re-grown as the white offset along its normals (white_first_regrow), or kept (joint)"},
      {"geometry.surface_noncrossing", {"white", "pial"}, {}, {"white", "pial", "record", "white_crossing_after", "pial_crossing_after", "white_pial_crossing_after"}, {"white", "pial", "record"},
       nulls({"method", "gap", "max_rounds", "smoothing_times", "smoothing_rings", "gap_within_surface", "band", "resolution", "surface_unit"}), "a white and pial pair kept from crossing: repaired (L-M29's repair) or left as they are (none)"},
      {"geometry.surface_facing_gaps", {"surface"}, {}, {"gap"}, {}, nulls({"reach", "facing_cosine", "clearance", "geodesic_minimum", "geodesic_factor", "surface_unit"}),
       "the distance from each vertex to the facing bank across a narrow gap"},
      {"geometry.surface_crossings", {"surface", "partner"}, {"partner"}, {"self", "partner", "record", "self_count", "partner_count"}, {"record"}, nulls({"surface_unit"}),
       "the faces of a surface that cross a face of their own surface, and those that cross a partner surface"},
  };
  for (const auto& n : nodes) r.push_back(step_of(n));
}

}  // namespace nxr::pipelines::expression
