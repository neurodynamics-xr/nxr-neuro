// nxr-pipelines — THE STEPS OF A VOLUME'S SPECTRAL READS AS REGISTERED NODES: what the definition `sheet_detection` is made of. Each is a node the SESSION runs (session/src/pipeline.cpp realises
// it by the face's name of the same operation's library row, through the session's generic route); the runner of a recording has no use for them, so `run` says so. A node's outputs are its operation's roles, in order.
//
//   geometry.lattice_fourier_forward   field -> frequencies, spectrum, radius                         L-B01   the half spectrum of a field on a volume and its frequency radius
//   geometry.lattice_fourier_read      spectrum, volume -> lattice, values                            L-B01   the field read at a finer lattice (the spectrum zero padded): `read_shape`
//   geometry.lattice_clip              field -> clipped                                              L-P02   min(field, level)
//   geometry.lattice_bank_monogenic    spectrum, volume -> even, odd_0..2, levels, noise_gain        L-F02   a bank's band and its three Riesz parts, a level a member
//   geometry.lattice_bank_hessian      spectrum, volume -> h_00, h_11, h_22, h_01, h_02, h_12, ...   L-F02   a bank's Riesz transform twice (a Hessian's six components)
//   geometry.lattice_bank_band         spectrum, volume -> band, levels, noise_gain                  L-F02   a bank's band alone
//   geometry.lattice_symmetric_eigen   h_00 ... h_12 -> largest, middle, smallest, direction_0..2    L-P12
//   geometry.lattice_argmax_levels     score -> best, level, index                                   L-P13
//   geometry.lattice_monogenic         even, odd_0..2 -> amplitude, phase, orientation_0..2         L-T02
//   geometry.lattice_sheet_position    even, odd_0..2, noise_volume -> congruency, score, position, normal_0..2    L-S13
//   geometry.lattice_sheet_width       position, normal_0..2, largest, lowpass -> width              L-ME20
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

Value planned_field(const char* cls) {
  Value v;
  v.cls = cls;
  return v;
}

StepSpec step_of(const Node& n) {
  StepSpec s;
  s.name = n.name;
  s.kind = "setup";
  s.inputs = n.inputs;
  s.outputs = n.outputs;
  s.parameters = n.parameters;
  s.matches = "nxr::geometry::lattice_spectrum, lattice_pointwise, lattice_sheets (compute); the library's lattice implementations (compute/src/geometry/operation_implementations.cpp)";
  s.description = n.description;
  s.traits = nxr::expression::node_traits(nxr::expression::TimeBehaviour::pointwise, nxr::expression::Precision::float64, nxr::expression::OutputPrecision::float64,
                                          "arrays of a volume's voxels in double: precision follows the stored field");
  const std::vector<std::string> outputs = n.outputs;
  s.plan = [outputs](const Values&, const Json&, const PlanContext&) {
    Values out;
    for (const auto& o : outputs) out[o] = planned_field("field");
    return out;
  };
  s.run = [name = std::string(n.name)](const std::any&, const Arrays&, ExecContext&) -> Arrays {
    throw std::invalid_argument(name + ": a node the session runs on a subject's volume (nxr::session::run_pipeline); the recording runner has no use for it");
  };
  return s;
}

const std::vector<std::string> kHessian = {"h_00", "h_11", "h_22", "h_01", "h_02", "h_12"};
std::vector<std::string> joined(std::vector<std::string> a, const std::vector<std::string>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

}  // namespace

void add_lattice_steps(std::vector<StepSpec>& r) {
  const Json members = Json{{"members", nullptr}};
  const std::vector<Node> nodes = {
      {"geometry.lattice_fourier_forward", {"field"}, {"frequencies", "spectrum", "radius"}, Json::object(), "the half spectrum of a field on a volume and its frequency radius |k|"},
      {"geometry.lattice_fourier_read", {"spectrum", "volume"}, {"lattice", "values"}, Json{{"read_shape", nullptr}}, "the field a half spectrum holds read at a finer lattice of `read_shape` points (the spectrum zero padded: band-limited interpolation)"},
      {"geometry.lattice_clip", {"field"}, {"clipped"}, Json{{"level", nullptr}}, "min(field, level), L-P02"},
      {"geometry.lattice_bank_monogenic", {"spectrum", "volume"}, joined({"even", "odd_0", "odd_1", "odd_2"}, {"levels", "noise_gain"}), members, "a bank's band and its three Riesz parts i k_a / |k|, a level a member (the monogenic signal's even and odd parts)"},
      {"geometry.lattice_bank_hessian", {"spectrum", "volume"}, joined(kHessian, {"levels", "noise_gain"}), members, "a bank's Riesz transform twice, -k_a k_b / |k|^2 times the band: a Hessian's six components when the band is lambda exp(-lambda s^2 / 2)"},
      {"geometry.lattice_bank_band", {"spectrum", "volume"}, {"band", "levels", "noise_gain"}, members, "a bank's band alone, a level a member"},
      {"geometry.lattice_symmetric_eigen", kHessian, {"largest", "middle", "smallest", "direction_0", "direction_1", "direction_2"}, Json::object(), "the eigenvalues of a symmetric 3 x 3 field, descending, and the unit eigenvector of the largest"},
      {"geometry.lattice_argmax_levels", {"score"}, {"best", "level", "index"}, Json{{"level_values", nullptr}, {"logarithmic", nullptr}}, "the best level of a bank at every voxel, refined between levels by a parabola"},
      {"geometry.lattice_monogenic", {"even", "odd_0", "odd_1", "odd_2"}, {"amplitude", "phase", "orientation_0", "orientation_1", "orientation_2"}, Json::object(), "the monogenic signal of a bank's read: amplitude, phase, orientation"},
      {"geometry.lattice_sheet_position", {"even", "odd_0", "odd_1", "odd_2", "noise_volume"}, {"congruency", "score", "position", "normal_0", "normal_1", "normal_2"},
       Json{{"members", nullptr}, {"noise_sigma", nullptr}, {"noise_multiple", nullptr}, {"regularisation", nullptr}, {"energy_tie_break", nullptr}, {"structure_sigma", nullptr}, {"suppression_step", nullptr}, {"congruency_threshold", nullptr}},
       "where a dark sheet lies: the phase congruency of the monogenic reads, its ridge across the sheet along the normal of the smoothed structure tensor"},
      {"geometry.lattice_sheet_width", {"position", "normal_0", "normal_1", "normal_2", "largest", "lowpass"}, {"width"},
       Json{{"reference_sigma", nullptr}, {"blur_sigma", nullptr}, {"outside_ratio", nullptr}, {"probe_distance", nullptr}, {"minimum_contrast", nullptr}, {"lookup_points", nullptr}},
       "the width of a dark sheet at its position from its mass at one fixed scale (the Hessian's largest eigenvalue over the contrast)"},
  };
  for (const auto& n : nodes) r.push_back(step_of(n));
}

}  // namespace nxr::pipelines::expression
