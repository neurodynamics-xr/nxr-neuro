// nxr-pipelines — the mode analysis node (spectral.mode_analysis) registered in nxr::expression::registry(); idempotent.
// See src/spectral_steps.cpp.
#pragma once

namespace nxr::pipelines::expression {

/** registers the spectral-coefficient nodes when they are not there yet; called by `register_partition_nodes` with the other grouped nodes */
void register_spectral_nodes();

}  // namespace nxr::pipelines::expression
