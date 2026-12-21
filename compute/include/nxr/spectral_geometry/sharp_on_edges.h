#pragma once
// nxr::spectral — THE SHARP (L-R02) ON THE NAMED EDGES OF A SURFACE, as an array function: the formula of sharpOperator (intrinsic_forms.h), on the surface's own edges.
#include <cstdint>
#include <vector>

namespace nxr::spectral {

/** THE SHARP (L-R02) of a 1-form on the NAMED edges of a surface: `flow` [E] along each edge (tail to tip), `edges` [E x 2]; the vector at each vertex [n x 3]:
 *  x_v = A_v^-1 sum_e t_e (w_e / L_e) over the edges at v, in the tangent plane of the area-weighted vertex normal, A_v = sum_e t_e t_e^T. */
std::vector<double> sharpOnNamedEdges(const double* positions, int vertexCount, const std::int32_t* faces, int faceCount, const std::int32_t* edges, std::int64_t edgeCount,
                                      const double* flow);

}  // namespace nxr::spectral
