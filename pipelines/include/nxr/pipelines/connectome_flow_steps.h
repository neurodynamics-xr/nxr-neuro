// nxr-pipelines — the flow through the fibre network and its connectome eigenmodes as graph nodes (connectome_flow_steps.cpp; spec docs/specs/2026-11-24-connectome-flow.md)
#pragma once

namespace nxr::pipelines::expression {

/** registers geometry.fiber_lengths, geometry.tile_pairs, geometry.graph_hodge_dirac_eigensolve, spectral.tile_operator, spectral.tile_flow, spectral.tile_time_cells and
 *  spectral.network_flow when they are not there yet; called by `register_partition_nodes` with the other grouped nodes */
void register_connectome_flow_nodes();

}  // namespace nxr::pipelines::expression
