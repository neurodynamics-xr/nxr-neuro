// nxr-pipelines — the operator algebra as graph nodes (operator_steps.cpp): operators.compose
#pragma once

namespace nxr::pipelines::expression {

/** registers operators.compose when it is not there yet; called by `register_partition_nodes` with the other grouped nodes */
void register_operator_nodes();

}  // namespace nxr::pipelines::expression
