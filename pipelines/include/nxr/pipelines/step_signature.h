// nxr-pipelines — THE STEPS' SIGNATURES, apart from their code: each registered step's name, kind, ports and parameters, as a definition reads them. Shipped as a
// table (pipelines/step_signatures.jsonl, one step a line, compiled in as data) so that reading or checking a definition never links the steps' implementations
// (a program that runs steps through its own makes, the browser's session among them, carries only the table). test_step_signatures holds the table equal to the
// registry; regenerate it with that test (NXR_WRITE_STEP_SIGNATURES=1) when a step's signature changes.
#pragma once
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "nxr/io/json_text.h"

namespace nxr::pipelines::expression {

struct StepSignature {
  std::string name, kind;                                  // kind: setup · chunk · accumulate · after · array (registry.h, StepSpec)
  std::vector<std::string> inputs, optional, outputs, many;
  nxr::io::Json parameters = nxr::io::Json::object();      // name → default (null: the definition must set it)
  nxr::io::Json outputs_by;                                // a parameter that chooses a part, each part making its own outputs (registry.h, StepSpec::outputs_by); null: none
  /** the outputs a use makes given its `with`: the chosen part's, else every output */
  std::vector<std::string> outputs_for(const nxr::io::Json& with) const;
};

/** a step's signature by its current name: a renamed or retired name, or an unknown one, is refused with what replaces it (as `step`) */
const StepSignature& step_signature(const std::string& name);
/** a step's signature by the name a stored record or an older definition wrote (an old name read under its new one) */
const StepSignature& recorded_step_signature(const std::string& name);
/** every shipped signature, by name */
const std::map<std::string, StepSignature>& step_signatures();
/** the shipped table's line for a signature (the form test_step_signatures compares and writes) */
std::string signature_line(const StepSignature& s);
/** the map of old names (renamed_nodes.tsv) and the retired names, each with what replaces it */
const std::map<std::string, std::string>& renamed_steps();
const std::map<std::string, std::string>& retired_steps();
std::string current_step_name(const std::string& name);
/** steps another program declares (registry.h, ExternalNodes) answer here too: the registry sets this while such a scope is in force */
std::function<const StepSignature*(const std::string&)>& external_signatures();
[[noreturn]] void refuse(const std::string& message);

}  // namespace nxr::pipelines::expression
