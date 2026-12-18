// nxr-pipelines — THE STEPS OF A RECONSTRUCTION FROM A MODEL PACKAGE AS REGISTERED NODES, each a node the SESSION runs (session/src/pipeline.cpp realises it over the operation it is);
// the runner of a recording has no use for them, so `run` says so.
//
//   geometry.register_affine           moving, template, brain -> transition, record, loss, start_pitch, start_rise, cut_fraction   L-M28   a volume registered affinely to a template volume
//   geometry.sample_at_points          field, target -> sampled                                                                      L-M25   a volume's field read trilinear at points, a surface's vertices or another lattice
//   operators.run_stored_composition   composition, moving, transition -> output_0, output_1                                         L-C05   a stored composition (a model package's field) run by the core
#include "nxr/pipelines/registry.h"

namespace nxr::pipelines::expression {

using nxr::io::Json;

namespace {

struct Node {
  const char* name;
  std::vector<std::string> inputs, outputs;
  Json parameters;
  const char* description;
};

StepSpec step_of(const Node& n) {
  StepSpec s;
  s.name = n.name;
  s.kind = "setup";
  s.inputs = n.inputs;
  s.outputs = n.outputs;
  s.parameters = n.parameters;
  s.matches = "nxr::geometry::registerAffine, sampleMillimetres (compute); the session's make and engine (session/src/pipeline.cpp)";
  s.description = n.description;
  s.traits = nxr::expression::node_traits(nxr::expression::TimeBehaviour::pointwise, nxr::expression::Precision::float64, nxr::expression::OutputPrecision::float64,
                                          "arrays of a volume's voxels: precision follows the stored field");
  const std::vector<std::string> outputs = n.outputs;
  s.plan = [outputs](const Values&, const Json&, const PlanContext&) {
    Values out;
    for (const auto& o : outputs) {
      Value v;
      v.cls = "field";
      out[o] = v;
    }
    return out;
  };
  s.run = [name = std::string(n.name)](const std::any&, const Arrays&, ExecContext&) -> Arrays {
    throw std::invalid_argument(name + ": a node the session runs on a subject (nxr::session::run_pipeline); the recording runner has no use for it");
  };
  return s;
}

}  // namespace

void add_stored_steps(std::vector<StepSpec>& r) {
  const std::vector<Node> nodes = {
      {"geometry.register_affine", {"moving", "template", "brain"}, {"transition", "record", "loss", "start_pitch", "start_rise", "cut_fraction"},
       Json{{"levels", nullptr}, {"iterations", nullptr}, {"learning_rate", nullptr}, {"foreground", nullptr}, {"start_pitches", nullptr}, {"start_rises", nullptr}, {"head_level", nullptr}, {"max_cut", nullptr}},
       "a volume registered affinely to a template volume: the transition from the template's millimetres to the volume's, and the record of the loss, the start kept and the cut share (L-M28)"},
      {"geometry.sample_at_points", {"field", "target"}, {"sampled"}, Json{{"outside", nullptr}, {"coordinates", nullptr}},
       "a field on a volume read trilinear at the vertices of a points manifold or a surface (`coordinates` mm, voxel or normalised; `outside` clamp or zero), L-M25"},
      {"operators.run_stored_composition", {"composition", "moving", "transition"}, {"output_0", "output_1"}, Json{{"moving_input", nullptr}},
       "a stored composition (the definition kept as a model package's field) run by the core on the field `moving` (the run's input named `moving_input`) and the registration's transition: its held outputs in order, L-C05"},
  };
  for (const auto& n : nodes) r.push_back(step_of(n));
}

}  // namespace nxr::pipelines::expression
