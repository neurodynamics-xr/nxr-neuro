// The registered steps as the executor's nodes (include/nxr/pipelines/step_nodes.h). A node here is a thin shell: its functions are the step's own, called with the
// description of the inputs a step plans on and the runner's `Bound`. The executor calls these shells through ITS dispatch point; no step is called from anywhere else.
#include "nxr/pipelines/step_nodes.h"
#include "nxr/expression/type_json.h"
#include "nxr/geometry/intrinsic_surface.h"
#include "nxr/pipelines/welch_steps.h"
#include "nxr/pipelines/meeg_steps.h"
#include "nxr/pipelines/partition_steps.h"

#include <cmath>
#include <variant>

#include "nxr/core/quantity.h"

#include "nxr/io/errors.h"

namespace nxr::pipelines::expression {

namespace {

namespace ng = nxr::expression;

Values values_of(const ng::Types& in) {
  Values v;
  for (const auto& [port, t] : in) v[port] = value_of(t);
  return v;
}

// a step's functions as the node's: the same call, the step's own
// a step's `band` given as a QUANTITY ("8-16 Hz", a definition's parameter) is the [lo, hi] pair in Hz the steps read
Json band_normalized(const Json& params) {
  if (!params.is_object() || !params.contains("band") || !params["band"].is_string()) return params;
  Json p = params;
  try {
    const nxr::core::Quantity q = nxr::core::parse(params["band"].get<std::string>());
    if (q.unit == "Hz" || q.chart == "log10") p["band"] = q.chart == "log10" ? Json::array({std::pow(10.0, q.lo), std::pow(10.0, q.hi)}) : Json::array({q.lo, q.hi});
  } catch (const std::invalid_argument&) {}                                 // left as given: the step refuses it with its own message
  return p;
}

ng::NodeSpec node_of(const StepSpec& st, const std::shared_ptr<Binding>& binding) {
  ng::NodeSpec n;
  n.name = st.name;
  n.kind = st.kind == "chunk" ? ng::Kind::chunk : st.kind == "accumulate" ? ng::Kind::accumulate : ng::Kind::array;   // setup and after run once, on arrays
  for (const auto& p : st.inputs) n.inputs.push_back({p, "", std::find(st.optional.begin(), st.optional.end(), p) != st.optional.end()});
  for (const auto& p : st.outputs) n.outputs.push_back({p, "", false});
  n.outputs_for = st.outputs_for;
  for (const auto& [k, v] : st.parameters.items()) n.parameters.push_back({k, v, "", "", {}, v.is_null()});   // a null default is "not given": the step reads it
  n.traits = st.traits;
  n.matches = st.matches;
  n.description = st.description;
  const StepSpec* s = &st;

  n.plan = [s, binding](const ng::Types& in, const Json& params_in) {
    const Json params = band_normalized(params_in);
    const Values ins = values_of(in);
    Values made;
    try {
      made = s->plan(ins, params, PlanContext{*binding->bound});
    } catch (const nxr::io::Error& e) {
      ng::refuse(e.what());
    }
    // TWO GENERIC CHECKS (spec docs/specs/2026-11-17-surrogates.md, sections 5 and 6), on the descriptions alone:
    //   a recording declared `read: shape` carries no sample: only a step that reads its shape only may take it;
    //   a value that AWAITS a linear operator (an unmixed surrogate: `awaits_operator`) may reach only linear steps that stay in the loop, until a step consumes the operator (its
    //   `pre_operator`, which clears the mark): a non-linear value or a reduction (a measurement, a statistic) made from it is refused.
    bool awaits = false;
    for (const auto& [port, v] : ins) {
      if (v.facts.value("read", std::string("samples")) == "shape" && !s->reads_shape_only)
        ng::refuse(s->name + ": its input `" + port + "` is the recording's SHAPE only (`read: shape` in the definition: no sample is read); this step reads samples. Only a step that reads no sample (a surrogate generator) takes it");
      if (v.facts.contains("awaits_operator")) awaits = true;
    }
    if (awaits)
      for (const auto& [port, v] : made)
        if (v.facts.contains("awaits_operator") && (v.facts.value("nonlinear", false) || v.cls != "field" || !v.chunked))
          ng::refuse(s->name + ": its output `" + port + "` is made from a value that awaits its linear operator (" + v.facts["awaits_operator"].dump() + ": an unmixed surrogate); a non-linear step or a reduction may read it only after the operator "
                     "is applied (give it to the first linear map as `pre_operator`, e.g. apply_kernel's)");
    ng::Planned out;
    for (const auto& [port, v] : made) out.out[port] = port_of(v);
    // the overlap a chunk step needs is known from its prepared state (the taps designed, the frame tiling read); prepared here on the records alone, as the plan reads nothing stored.
    // An ACCUMULATING step may declare one too (the executor hands it the block with the loop's overlap, as it does a Welch segment family's): its own columns are folded, the overlap only read
    if ((s->kind == "chunk" || s->kind == "accumulate") && s->overlap) {
      if (s->overlap_at_plan) out.overlap = s->overlap_at_plan(ins, params);
      else {
        ExecContext ec{*binding->bound, nullptr, {}};
        out.overlap = s->overlap(s->prepare ? s->prepare(ins, params, ec) : std::any{});
      }
    }
    return out;
  };
  n.prepare = [s, binding](const ng::Types& in, const ng::Arrays& constants, const Json& params_in, ng::Shared& shared) {
    const Json params = band_normalized(params_in);
    const Values ins = values_of(in);
    ng::Arrays made;                                                // what an earlier node made (a found input is a placeholder: the step reads it through the binding)
    for (const auto& [port, a] : constants) if (!a.meta.value("placeholder", false)) made[port] = a;
    ExecContext ec{*binding->bound, binding->say, {}};
    ec.made = &made;
    ec.shared.swap(shared);                                         // the run's shared constants (the Studio's "uploaded once"): the first step to ask builds them
    std::any state;
    try {
      if (s->prepare) state = s->prepare(ins, params, ec);
    } catch (...) { ec.shared.swap(shared); throw; }
    ec.shared.swap(shared);
    return state;
  };
  if (s->kind == "chunk") {
    n.chunk = [s](const std::any& state, const Blocks& in, std::int64_t keep, const Place& at) { return s->chunk_at ? s->chunk_at(state, in, keep, at) : s->chunk(state, in, keep); };
    if (s->frame_place) n.frame_place = [s](const std::any& state, const Place& samples) { return s->frame_place(state, samples); };
    if (s->made_at_prepare) n.made_at_prepare = [s](const std::any& state) { return s->made_at_prepare(state); };
  } else if (s->kind == "accumulate") {
    n.start = [s](const std::any& state) { return s->start(state); };
    n.step = [s](const std::any& state, std::any acc, const Blocks& in, std::int64_t, const Place& at) {
      s->fold(state, acc, in, at);
      return std::make_pair(Blocks{}, std::move(acc));
    };
    n.finish = [s](const std::any& state, std::any acc) { return s->finish(state, acc); };
  } else {
    n.run = [s, binding](const std::any& state, const ng::Arrays& in) {
      ng::Arrays ins;                                                // what an earlier step made: a found input is a description, never an array
      for (const auto& [port, a] : in) if (!a.meta.value("placeholder", false)) ins[port] = a;
      ExecContext ec{*binding->bound, binding->say, {}};
      return s->run(state, ins, ec);
    };
  }
  n.record = [s](const std::any& state) { return s->record && state.has_value() ? s->record(state) : Json::object(); };
  return n;
}

}  // namespace

ng::Registry node_registry(const std::shared_ptr<Binding>& binding) {
  ng::Registry r;
  register_welch_nodes();
  register_meeg_nodes();
  register_partition_nodes();
  for (const auto& st : registry()) if (!st.native) r.add(node_of(st, binding));
  for (const auto& name : nxr::expression::registry().names()) r.add(nxr::expression::registry().at(name));   // the native nodes (grouped names): pure, run as they are
  if (const ExternalNodes* x = ExternalNodes::current())                        // the nodes a caller declared by signature (compile only): checked as the others, never run
    for (const auto& n : x->nodes()) r.add(n);
  return r;
}

}  // namespace nxr::pipelines::expression
