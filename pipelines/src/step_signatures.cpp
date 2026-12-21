// THE STEPS' SIGNATURES (step_signature.h): the shipped table read once, the old and retired names, and `refuse`. Nothing here names a step's implementation, so a
// program that reads definitions links this file and not the registry.
#include "nxr/pipelines/step_signature.h"

#include <algorithm>

#include "nxr/io/errors.h"

namespace nxr::pipelines::expression {
using nxr::io::Json;

void refuse(const std::string& message) { throw nxr::io::Error(nxr::io::code::invalid_argument, message); }

// THE MAP OF OLD NAMES is a DOCUMENT (pipelines/renamed_nodes.tsv: old, new, date), compiled in as data by CMake (gen/renamed_nodes.inc: {old, new} rows). It is read only for
// stored records and definitions written before a rename (`recorded_step`, `current_step_name`); `step` refuses an old name.
const std::map<std::string, std::string>& renamed_steps() {
  static const std::map<std::string, std::string> m = {
#include "gen/renamed_nodes.inc"
  };
  return m;
}

// A RETIRED STEP NAME is refused with the name of what replaces it (spec 2026-11-17-consolidation.md, sections 1, 2 and 9.2): no aliases are kept.
const std::map<std::string, std::string>& retired_steps() {
  static const std::map<std::string, std::string> m = {
      {"tile_grid", "grid.dyadic_surface (rule subject or group)"}, {"group_tile_grid", "grid.dyadic_surface (rule transfer)"},
      {"frame_tiling", "grid.time_grid (rule frames)"}, {"constantq", "grid.time_grid (rule constant_q)"},
      {"pyramid.bands", "grid.bands (rule frequency)"}, {"pyramid.spatial_bands", "grid.bands (rule levels)"}, {"joint.cells", "grid.product"},
      {"measure.band_amplitude", "selection.reduce (preset sensor_band_amplitude of the definition measure)"},
      {"detect_spans", "selection.events.spans (rule detect)"}, {"fit_gate", "selection.events.spans (rule keep_where)"}, {"burst_stages", "selection.events.spans (rule stages)"},
      {"cell_extent", "selection.events.regions"}, {"extent_measure", "selection.reduce_members (a merge of the events' cells)"}, {"patches", "selection.events.patches"}, {"cores", "selection.events.cores"}, {"tracks", "selection.events.tracks"},
      {"measure", "selection.reduce"}, {"partition_measures", "selection.reduce"}, {"window_measures", "selection.reduce"}, {"measure_events", "selection.reduce_members"}, {"tile_max", "selection.roll_up (along the space factor, merge max)"},
      {"reduce_cells", "selection.roll_up (along the space factor, merge max)"}, {"summarize_measurements", "statistics.summarize"},
      {"magnitude", "spectral.field_form (form magnitude)"}, {"power", "spectral.field_form (form power)"}, {"phase_current", "spectral.field_form (form phase_current)"},
      {"pyramid.band_sums", "selection.reduce over grid.product (layout joint)"}, {"pyramid.frame_samples", "selection.reduce over grid.product (layout joint)"},
      {"core_histogram", "statistics.estimate (method histogram)"}, {"relative_histogram", "statistics.estimate (method histogram)"}, {"baseline", "statistics.estimate (method sample)"},
      {"power_series", "selection.reduce (preset surrogate_lagfree_envelope of the definition measure; statistics.lagfree reads it by name)"},
      // renamed to the toolbox words (one word per thing across the C++ function, the node and the bindings; the test names_across_layers reads this table)
      {"fft.spectrum", "spectral.rfft"},
      {"filter.apply", "spectral.filter"},
      {"flow.activation", "optimisation.optical_flow_activation"},
      {"flow.hodge_modes", "optimisation.optical_flow_modes"},
      {"flow.max_amplitude", "optimisation.optical_flow_max_amplitude"},
      {"flow.series", "optimisation.optical_flow_series"},
      {"flow.velocity", "optimisation.optical_flow_velocity"},
      {"hodge.speed_spectrum", "spectral.speed_spectrum"},
      {"hodge.weights", "spectral.hodge_weights"},
      {"positions.transition", "geometry.positions_transition"},
      {"quadrature.source_pairs", "spectral.source_planes"},
      {"rotary.pair", "operators.linear_map"}, {"signal.pair_series", "operators.linear_map"},
      {"statistic.pca", "statistics.pca"},
      {"surface.glue", "geometry.glue"},
      {"surrogate.lagfree", "statistics.lagfree"},
      {"surrogate.lagfree_mixing", "statistics.lagfree_mixing"},
      {"surrogate.lagfree_pairs", "statistics.lagfree_pairs"},
      {"timebank.member_analytic", "spectral.member_analytic_stored"},
      {"welch.complex_psd", "spectral.psd"},
      {"welch.cross_spectrum", "spectral.xpsd"},
      {"welch.mode_cross_spectra", "spectral.mode_cross_spectra"},
      {"welch.psd", "spectral.psd"},
      {"welch.source_band_power", "spectral.source_band_power"},
      {"welch.source_bins", "spectral.source_bins"},
      {"welch.source_tensor", "spectral.source_tensor"},
      // the nodes that had no toolbox prefix (decided 2026-11-18: the toolbox where the maths lives)
      {"analytic", "spectral.analytic"},
      {"band_filter", "spectral.band_filter"},
      {"envelope", "spectral.envelope"},
      {"gradient_power", "spectral.gradient_power"},
      {"frames", "spectral.analytic_frames"}, {"signal.frames", "spectral.analytic_frames"},
      {"form", "spectral.form"},
      {"field.form", "spectral.field_form"},
      {"apply_kernel", "operators.apply_kernel"},
      {"eeg_montage_1005", "meeg.eeg_montage_1005"},
      {"pointspread", "meeg.pointspread"},
      {"carry_ends", "geometry.carry_ends"},
      {"connection_weights", "geometry.connection_weights"},
      {"end_connectome", "geometry.end_connectome"},
      {"end_gate", "geometry.end_gate"},
      {"fiber_ends", "geometry.fiber_ends"},
      {"largest_component", "geometry.largest_component"},
      {"nearest_vertex", "geometry.nearest_vertex"},
      {"partition_counts", "geometry.partition_counts"},
      {"prune_below", "geometry.prune_below"},
      {"registration_match", "geometry.registration_match"},
      {"smooth_memberships", "geometry.smooth_memberships"},
      {"at_level", "grid.at_level"},
      {"patch_summaries", "selection.patch_summaries"},
      {"risefall", "selection.risefall"},
      {"run_repeat", "selection.run_repeat"},
      {"scale", "grid.scale"},
      {"scale_selection", "grid.scale_selection"},
      {"tile_crossings", "selection.tile_crossings"},
      {"cellquadrature", "selection.cellquadrature"},
      {"estimate", "statistics.estimate"},
      {"reduce", "selection.reduce"},
      {"reduce.members", "selection.reduce_members"},
      {"roll_up", "selection.roll_up"},
      {"summarize", "statistics.summarize"},
      {"relative", "selection.relative"},
      {"collect", "selection.collect"},
      {"hodge_dirac", "geometry.hodge_dirac_eigensolve"},
      {"surface_frames", "geometry.surface_frames"}};
  return m;
}

std::string current_step_name(const std::string& name) {
  const auto it = renamed_steps().find(name);
  return it == renamed_steps().end() ? name : it->second;
}

std::function<const StepSignature*(const std::string&)>& external_signatures() {
  static thread_local std::function<const StepSignature*(const std::string&)> f;
  return f;
}

std::vector<std::string> StepSignature::outputs_for(const Json& with) const {
  if (outputs_by.is_object()) {
    const std::string parameter = outputs_by.at("parameter").get<std::string>();
    if (with.is_object() && with.contains(parameter) && with[parameter].is_string()) {
      const std::string part = with[parameter].get<std::string>();
      if (outputs_by.at("parts").contains(part)) return outputs_by.at("parts").at(part).get<std::vector<std::string>>();
    }
  }
  return outputs;
}

std::string signature_line(const StepSignature& s) {
  Json j{{"name", s.name}, {"kind", s.kind}, {"inputs", s.inputs}, {"optional", s.optional}, {"outputs", s.outputs}, {"many", s.many}, {"parameters", s.parameters}};
  if (!s.outputs_by.is_null()) j["outputs_by"] = s.outputs_by;
  return j.dump();
}

const std::map<std::string, StepSignature>& step_signatures() {
  static const std::map<std::string, StepSignature> table = [] {
    static const char* const lines[] = {
#include "gen/step_signatures.inc"
        nullptr};
    std::map<std::string, StepSignature> m;
    for (const char* const* line = lines; *line; ++line) {
      const Json j = Json::parse(*line);
      StepSignature s;
      s.name = j.at("name").get<std::string>();
      s.kind = j.at("kind").get<std::string>();
      s.inputs = j.at("inputs").get<std::vector<std::string>>();
      s.optional = j.at("optional").get<std::vector<std::string>>();
      s.outputs = j.at("outputs").get<std::vector<std::string>>();
      s.many = j.at("many").get<std::vector<std::string>>();
      s.parameters = j.at("parameters");
      if (j.contains("outputs_by")) s.outputs_by = j.at("outputs_by");
      m.emplace(s.name, std::move(s));
    }
    return m;
  }();
  return table;
}

const StepSignature& step_signature(const std::string& name) {
  if (const auto it = renamed_steps().find(name); it != renamed_steps().end())
    refuse("the step '" + name + "' was renamed: use " + it->second + " (pipelines/renamed_nodes.tsv; old names are read only from stored records and definitions written before the rename)");
  const auto& table = step_signatures();
  if (const auto it = table.find(name); it != table.end()) return it->second;
  if (const auto it = retired_steps().find(name); it != retired_steps().end()) refuse("the step '" + name + "' is retired: use " + it->second);
  if (const auto& external = external_signatures())
    if (const StepSignature* s = external(name)) return *s;
  std::string list;
  for (const auto& [n, s] : table) list += (list.empty() ? "" : ", ") + n;
  refuse("no pipeline step '" + name + "' (registered: " + list + "; a node another program implements is declared by its signature to `compile`)");
}

const StepSignature& recorded_step_signature(const std::string& name) { return step_signature(current_step_name(name)); }

}  // namespace nxr::pipelines::expression
