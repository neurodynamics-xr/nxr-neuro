#pragma once

namespace nxr::pipelines::expression {

/** registers the per-subject feature nodes of MEG fingerprinting (`spectral.hilbert`, `statistics.cov`, `statistics.correlation`, `statistics.spectralFeature`, `statistics.connectomeFeature`) in
 *  nxr::expression::registry() when they are not there yet; called with the other native nodes */
void register_fingerprint_feature_nodes();

}  // namespace nxr::pipelines::expression
