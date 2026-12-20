// Every shipped definition LOADS (parses, resolves its steps and ports, passes the definition checker): each file is loaded on its own and every failure is printed, not only the first. Synthetic only: no dataset.
#include <cstdio>
#include <filesystem>
#include <map>
#include <set>
#include <string>

#include "nxr/expression/node.h"
#include "nxr/pipelines/definition.h"
#include "nxr/pipelines/registry.h"

namespace fs = std::filesystem;

int main() {
  int failures = 0, loaded = 0;
  std::map<std::string, std::set<std::string>> families;               // the method folders as found on disk: definitions/<family>/*.yaml
  for (const auto& e : fs::recursive_directory_iterator(NXR_TEST_DEFINITIONS_DIR)) {
    if (e.path().extension() != ".yaml") continue;
    const std::string folder = fs::relative(e.path().parent_path(), NXR_TEST_DEFINITIONS_DIR).string();
    if (folder == "pending") continue;                                  // drafts, not shipped
    if (folder != ".") families[folder].insert(e.path().stem().string());
    const std::string name = e.path().stem().string();
    try {
      (void)nxr::pipelines::expression::load(name);
      ++loaded;
    } catch (const std::exception& ex) {
      std::printf("  %s: %s\n", name.c_str(), ex.what());
      ++failures;
    }
  }
  // source_flow given stored chunk spectra (--spectra): it reads them as connectome_flow does, streams no recording and stores no spectrum again (storage plan G8)
  try {
    namespace np = nxr::pipelines::expression;
    const np::Definition d0 = np::load("source_flow");
    nxr::expression::Json params = nxr::expression::Json::object();
    for (const auto& [k, v] : d0.parameters.items()) params[k] = v.is_object() && v.contains("default") ? v["default"] : v;
    params["spectra"] = "rest_helmet_chunk_spectra";
    params["columns"] = "sensor_coordinates";
    const np::Definition d = np::expand(d0, params);
    const bool reads = d.inputs.contains("spectra") && d.inputs["spectra"].contains("statistic");
    const bool streams = !d.do_.empty();                                     // over the recording (its span) is not streaming it
    bool after_reads = false;
    for (const auto& u : d.after) if (u.step == "spectral.cortical_flow" && u.ins.contains("spectra") && u.ins["spectra"] == "spectra") after_reads = true;
    if (!reads || streams || d.outputs.contains("spectra") || !after_reads) {
      std::printf("  source_flow --spectra: reads the stored spectra %d, streams the recording %d, stores spectra %d, the flow reads them %d\n", reads, streams, d.outputs.contains("spectra") ? 1 : 0, after_reads);
      ++failures;
    }
    params["spectra"] = nullptr;
    const np::Definition r = np::expand(d0, params);
    // without --spectra: the recording's stored chunk FFT is read (made once by `rfft` over the whole recording, full resolution), its region (the run's chunks, the bins of
    // frequency_span) read, never streamed here; the run stores its own spectra
    const bool fft_input = r.inputs.contains("channel_spectra") && r.inputs["channel_spectra"].contains("made_by") && r.inputs["channel_spectra"]["made_by"].value("pipeline", std::string()) == "rfft" &&
                           r.inputs["channel_spectra"]["made_by"].value("span", std::string()) == "recording" && r.inputs["channel_spectra"].contains("region");
    if (!r.do_.empty() || !r.outputs.contains("spectra") || r.inputs.contains("spectra") || !fft_input) {
      std::printf("  source_flow without --spectra: streams %d, stores spectra %d, reads its region of the stored FFT %d\n", r.do_.empty() ? 0 : 1, r.outputs.contains("spectra") ? 1 : 0, fft_input ? 1 : 0);
      ++failures;
    }
    // the mode operators are stored (storage plan G9): option B's, per hemisphere, from the channels to each hemisphere's eigen line, derived from the kernel
    params["columns"] = "channels";
    const np::Definition b = np::expand(d0, params);
    for (const char* o : {"left_operator", "right_operator"})
      if (!b.outputs.contains(o) || b.outputs[o].value("kind", std::string()) != "operator" || b.outputs[o].value("derived_from", std::string()) != "kernel") { std::printf("  source_flow: %s is not stored\n", o); ++failures; }
    // each hemisphere's measurements name the manifold their rows lie on, with no suffix on the measures (issue #264)
    if (b.outputs["left_whole_vertices"].value("rows", std::string()) != "left.to" || b.outputs["right_whole_modes"].value("rows", std::string()) != "right.from") { std::printf("  source_flow: the rows' manifold is not named\n"); ++failures; }
    for (const auto& u : b.after) if (u.with.contains("measure_suffix")) { std::printf("  source_flow: %s still suffixes its measures\n", u.step.c_str()); ++failures; }
    if (b.outputs.contains("glued_operator")) { std::printf("  source_flow per hemisphere stores a glued operator\n"); ++failures; }
    // the time cells are STORED over a stored time grid's products (G7): the whole field's over grid x atoms, the bands' over grid x atoms x bands, rows on the cortex
    if (b.outputs["left_whole_edge_cells"].value("over", std::string()) != "time_atoms" || b.outputs["right_vertex_cells"].value("over", std::string()) != "time_atom_bands" ||
        b.outputs["left_edge_cells"].value("rows", std::string()) != "left.to" || !b.inputs.contains("time_grid")) { std::printf("  source_flow: the time cells are not stored over the time grid's products\n"); ++failures; }
    // the sensor and connectome flows take the stored grid and store their cells; connectome_flow's fixed segments are gone
    const np::Definition sf = np::load("sensor_flow"), cf = np::load("connectome_flow");
    if (sf.outputs["edge_cells"].value("over", std::string()) != "time_atom_bands" || !sf.inputs.contains("time_grid")) { std::printf("  sensor_flow: its time cells are not stored\n"); ++failures; }
    if (cf.outputs["pair_cells"].value("over", std::string()) != "time_atoms" || cf.parameters.contains("segment_seconds") || cf.parameters.contains("cells")) { std::printf("  connectome_flow: its time cells are not stored, or a fixed segment is left\n"); ++failures; }
  } catch (const std::exception& ex) {
    std::printf("  source_flow --spectra: %s\n", ex.what());
    ++failures;
  }
  // the member's analytic signal has ONE reader (issue #326): member_activation (the amplitude scale's chain, preset flow_max_amplitude) reads the stored chunk FFT through the node
  // optical_flow_modes uses; no definition transforms the recording's samples for it, and the sample-transforming node is gone
  try {
    namespace np = nxr::pipelines::expression;
    auto member_nodes = [](const np::Definition& d) {
      std::set<std::string> got;
      for (const auto& u : d.do_) if (u.step.rfind("spectral.member_analytic", 0) == 0) got.insert(u.step);
      return got;
    };
    const np::Definition ma = np::load("member_activation"), fm = np::load("optical_flow_modes");
    const bool fft_input = ma.inputs.contains("spectra") && ma.inputs["spectra"].contains("made_by") && ma.inputs["spectra"]["made_by"].value("pipeline", std::string()) == "rfft" && ma.inputs["spectra"].contains("region");
    const std::set<std::string> one = {"spectral.member_analytic_stored"};
    if (!fft_input || member_nodes(ma) != one || member_nodes(fm) != one || nxr::expression::registry().find("spectral.member_analytic")) {
      std::printf("  member_activation: reads the stored FFT %d, its reader is optical_flow_modes' %d, the sample-transforming node is registered %d\n", fft_input ? 1 : 0,
                  member_nodes(ma) == member_nodes(fm) ? 1 : 0, nxr::expression::registry().find("spectral.member_analytic") ? 1 : 0);
      ++failures;
    }
  } catch (const std::exception& ex) {
    std::printf("  member_activation: %s\n", ex.what());
    ++failures;
  }
  // THE METHODS: the shipped families are the method folders, and each holds exactly its folder's definitions
  {
    const auto shipped = nxr::pipelines::expression::methods();
    const std::set<std::string> want = {"bursts", "flow", "opticalflow", "meeg", "anatomy"};
    std::set<std::string> got;
    for (const auto& [family, names] : shipped) {
      got.insert(family);
      if (std::set<std::string>(names.begin(), names.end()) != families[family]) { std::printf("  the family %s does not ship its folder's definitions\n", family.c_str()); ++failures; }
    }
    if (got != want) { std::printf("  the method families are not flow, opticalflow, bursts, meeg, anatomy\n"); ++failures; }
  }
  std::printf("  %d definitions load, %d do not\n", loaded, failures);
  std::printf("%s test_definitions_load\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
