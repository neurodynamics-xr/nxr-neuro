// nxr::operators — THE RESOLUTION OF A LINEAR ESTIMATE: for data made by a linear map G (sources -> measurements) and read back by a linear map K (measurements -> sources), the
// resolution matrix R = K G says what the estimate makes of each source. Its COLUMN j is the POINT SPREAD of source j (what a unit source at j becomes in the estimate); its ROW i is the
// CROSS-TALK into estimate i (how much every source leaks into it). Pure: arrays in, arrays out; R is never formed whole, only the columns or rows asked (cost K x G's columns asked).
#pragma once
#include <Eigen/Dense>
#include <vector>

namespace nxr::operators {

/** the point spreads of the sources `columns` (indices of G's columns): R[:, columns] = K G[:, columns], [K's rows x columns.size()]. std::invalid_argument when K's columns are not
 *  G's rows, or an index is outside G's columns. */
Eigen::MatrixXd pointSpread(const Eigen::MatrixXd& K, const Eigen::MatrixXd& G, const std::vector<Eigen::Index>& columns);

/** the cross-talk into the estimates `rows` (indices of K's rows): R[rows, :] = K[rows, :] G, [rows.size() x G's columns]. The same refusals. */
Eigen::MatrixXd crossTalk(const Eigen::MatrixXd& K, const Eigen::MatrixXd& G, const std::vector<Eigen::Index>& rows);

}  // namespace nxr::operators
