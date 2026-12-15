// nxr-io — what a manifold's grid stores (writer.h writes it; task.h's Unit::grid and commands.h's add_grid add it to a manifold stored before it)
#pragma once
#include <cstdint>
#include <vector>

#include "nxr/io/json_text.h"

namespace nxr::io {

/** A MANIFOLD'S GRID (a surface's or a graph manifold's tree; a line's or a lattice's is closed form, from its rows, and never stored) is stored ON THE
 *  MANIFOLD: its arrays beside the positions and cells in the manifold's node, `<path>/grid_codes` [n] int32 (each vertex's finest tree code) and
 *  `<path>/grid_order` [n] int32 (the vertices in grid order: position k holds vertex order[k]); its record in the manifold's producer record as `grid`:
 *  {method, version, depth, slots, pieces [[first position, positions] ...], occupied [the occupied grid cells of each level 0 .. depth], measure,
 *  lambda_max (a graph manifold's), codes, order (the two arrays' store paths)}. */
struct ManifoldGrid {
  std::vector<std::int32_t> codes, order;
  Json record;   // {method, version, depth, slots, pieces, occupied, measure[, lambda_max]}: the paths are added when it is written
};
}  // namespace nxr::io
