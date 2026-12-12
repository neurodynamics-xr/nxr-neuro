// nxr-pipelines — the Welch nodes (welch.psd, operators.linear_map, spectral.psd of a complex series) registered in nxr::expression::registry(); idempotent. See src/welch_steps.cpp.
#pragma once

namespace nxr::pipelines::expression {

/** registers the spectra's nodes (grouped names) in nxr::expression::registry() when they are not there yet; called before the registry of steps is first read */
void register_welch_nodes();

}  // namespace nxr::pipelines::expression
