#pragma once

namespace nxr::pipelines::expression {

/** registers the identification nodes of brain fingerprinting (`statistics.featureTable`, `statistics.identification`, `statistics.identificationCurve`) in nxr::expression::registry() when they are not
 *  there yet; called with the other native nodes */
void register_identification_nodes();

}  // namespace nxr::pipelines::expression
