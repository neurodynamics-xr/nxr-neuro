// nxr::geometry::homology: see nxr/geometry/homology.h.
#include "nxr/geometry/homology.h"
#include "nxr/core/disjoint_sets.h"

#include <algorithm>
#include <cstdlib>
#include <iterator>
#include <numeric>
#include <set>
#include <utility>
#include <stdexcept>

namespace nxr::geometry::homology {

namespace {

using Pieces = nxr::core::DisjointSets;   // a union-find over 0..n-1

void check_boundary(const BoundaryMap& d) {
  if (d.indptr.empty() || d.indptr.front() != 0 || d.indptr.back() != static_cast<std::int64_t>(d.indices.size()))
    throw std::invalid_argument("homology: a boundary map's indptr does not span its indices");
  for (std::size_t c = 0; c + 1 < d.indptr.size(); ++c) {
    if (d.indptr[c] > d.indptr[c + 1]) throw std::invalid_argument("homology: a boundary map's indptr decreases");
    for (std::int64_t k = d.indptr[c]; k < d.indptr[c + 1]; ++k) {
      const std::int32_t r = d.indices[static_cast<std::size_t>(k)];
      if (r < 0 || r >= d.rows) throw std::invalid_argument("homology: a boundary map has a row out of range");
      if (k > d.indptr[c] && d.indices[static_cast<std::size_t>(k - 1)] >= r) throw std::invalid_argument("homology: a boundary map's column is not ascending");
    }
  }
}

// the rank of d, skipping the columns marked in `skip` (null: none); `pivot_rows` (null: not wanted) is set to 1 at each row that is a pivot
std::int64_t reduce(const BoundaryMap& d, const std::vector<char>* skip, std::vector<char>* pivot_rows) {
  const std::int64_t columns = d.columns();
  std::vector<std::int32_t> pivot_column(static_cast<std::size_t>(d.rows), -1);
  std::vector<std::vector<std::int32_t>> reduced(static_cast<std::size_t>(columns));   // the reduced columns that are pivots only
  std::int64_t rank = 0;
  std::vector<std::int32_t> column, merged;
  for (std::int64_t c = 0; c < columns; ++c) {
    if (skip && (*skip)[static_cast<std::size_t>(c)]) continue;
    column.assign(d.indices.begin() + d.indptr[static_cast<std::size_t>(c)], d.indices.begin() + d.indptr[static_cast<std::size_t>(c) + 1]);
    while (!column.empty()) {
      const std::int32_t low = column.back();
      const std::int32_t owner = pivot_column[static_cast<std::size_t>(low)];
      if (owner < 0) {
        pivot_column[static_cast<std::size_t>(low)] = static_cast<std::int32_t>(c);
        reduced[static_cast<std::size_t>(c)] = column;
        if (pivot_rows) (*pivot_rows)[static_cast<std::size_t>(low)] = 1;
        ++rank;
        break;
      }
      const auto& other = reduced[static_cast<std::size_t>(owner)];
      merged.clear();
      std::set_symmetric_difference(column.begin(), column.end(), other.begin(), other.end(), std::back_inserter(merged));   // addition over GF(2)
      column.swap(merged);
    }
  }
  return rank;
}

}  // namespace

std::int64_t rankOverTwo(const BoundaryMap& boundary) {
  check_boundary(boundary);
  return reduce(boundary, nullptr, nullptr);
}

Betti bettiFromBoundaries(const std::vector<std::int64_t>& counts, const std::vector<BoundaryMap>& boundaries) {
  if (counts.empty()) return {};
  const std::size_t rank = counts.size() - 1;
  if (boundaries.size() != rank) throw std::invalid_argument("homology: a complex of rank r has r boundary maps");
  for (std::size_t k = 1; k <= rank; ++k) {
    const BoundaryMap& d = boundaries[k - 1];
    check_boundary(d);
    if (d.columns() != counts[k] || d.rows != counts[k - 1]) throw std::invalid_argument("homology: a boundary map does not fit the cell counts");
  }
  // ranks from the top, each rank's pivot rows clearing the columns of the map below
  std::vector<std::int64_t> ranks(rank + 2, 0);   // ranks[k] = rank of d_k; d_0 and d_(r+1) are zero
  std::vector<char> clear;                        // the k-cells whose column in d_k is already known to reduce to zero
  for (std::size_t k = rank; k >= 1; --k) {
    const BoundaryMap& d = boundaries[k - 1];
    std::vector<char> pivots(static_cast<std::size_t>(d.rows), 0);
    ranks[k] = reduce(d, clear.empty() ? nullptr : &clear, &pivots);
    clear = std::move(pivots);
  }
  Betti betti(rank + 1);
  for (std::size_t k = 0; k <= rank; ++k) betti[k] = counts[k] - ranks[k] - ranks[k + 1];
  return betti;
}

std::vector<BoundaryMap> simplicialBoundaries(const std::vector<std::int32_t>& simplices, int dimension, std::int64_t nVertices, std::vector<std::int64_t>& counts) {
  if (dimension < 1 || dimension > 3) throw std::invalid_argument("homology: simplices of dimension 1 to 3");
  const std::size_t width = static_cast<std::size_t>(dimension) + 1;
  if (simplices.size() % width != 0) throw std::invalid_argument("homology: the simplices are not a whole number of rows");
  using Cell = std::array<std::int32_t, 4>;   // sorted vertices, the unused entries -1
  const auto sorted_cells = [](std::vector<Cell> cells) {
    std::sort(cells.begin(), cells.end());
    cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
    return cells;
  };
  std::vector<Cell> top(simplices.size() / width);
  for (std::size_t s = 0; s < top.size(); ++s) {
    Cell c{-1, -1, -1, -1};
    for (std::size_t v = 0; v < width; ++v) {
      c[v] = simplices[s * width + v];
      if (c[v] < 0 || c[v] >= nVertices) throw std::invalid_argument("homology: a simplex has a vertex out of range");
    }
    std::sort(c.begin(), c.begin() + static_cast<std::ptrdiff_t>(width));
    for (std::size_t v = 1; v < width; ++v)
      if (c[v] == c[v - 1]) throw std::invalid_argument("homology: a simplex repeats a vertex");
    top[s] = c;
  }
  std::vector<std::vector<Cell>> cells(static_cast<std::size_t>(dimension) + 1);   // cells[k]: the k-simplices, sorted
  cells[static_cast<std::size_t>(dimension)] = sorted_cells(std::move(top));
  for (int k = dimension; k >= 2; --k) {   // the (k-1)-faces of the k-simplices
    std::vector<Cell> faces;
    for (const Cell& c : cells[static_cast<std::size_t>(k)])
      for (int drop = 0; drop <= k; ++drop) {
        Cell f{-1, -1, -1, -1};
        int w = 0;
        for (int v = 0; v <= k; ++v)
          if (v != drop) f[static_cast<std::size_t>(w++)] = c[static_cast<std::size_t>(v)];
        faces.push_back(f);
      }
    cells[static_cast<std::size_t>(k - 1)] = sorted_cells(std::move(faces));
  }
  counts.assign(static_cast<std::size_t>(dimension) + 1, 0);
  counts[0] = nVertices;
  for (int k = 1; k <= dimension; ++k) counts[static_cast<std::size_t>(k)] = static_cast<std::int64_t>(cells[static_cast<std::size_t>(k)].size());
  std::vector<BoundaryMap> out(static_cast<std::size_t>(dimension));
  for (int k = 1; k <= dimension; ++k) {
    BoundaryMap& d = out[static_cast<std::size_t>(k) - 1];
    d.rows = counts[static_cast<std::size_t>(k) - 1];
    d.indptr.assign(1, 0);
    for (const Cell& c : cells[static_cast<std::size_t>(k)]) {
      std::vector<std::int32_t> rows;
      for (int drop = 0; drop <= k; ++drop) {
        if (k == 1) {
          rows.push_back(c[static_cast<std::size_t>(1 - drop)]);
          continue;
        }
        Cell f{-1, -1, -1, -1};
        int w = 0;
        for (int v = 0; v <= k; ++v)
          if (v != drop) f[static_cast<std::size_t>(w++)] = c[static_cast<std::size_t>(v)];
        const auto& below = cells[static_cast<std::size_t>(k) - 1];
        rows.push_back(static_cast<std::int32_t>(std::lower_bound(below.begin(), below.end(), f) - below.begin()));
      }
      std::sort(rows.begin(), rows.end());
      d.indices.insert(d.indices.end(), rows.begin(), rows.end());
      d.indptr.push_back(static_cast<std::int64_t>(d.indices.size()));
    }
  }
  return out;
}

Betti bettiOfPoints(std::int64_t n) {
  if (n < 0) throw std::invalid_argument("homology: a negative count of points");
  return {n};
}
Betti bettiOfPath() { return {1, 0}; }
Betti bettiOfCircle() { return {1, 1}; }

Betti bettiOfGraph(std::int64_t nVertices, const std::vector<std::int32_t>& edges) {
  if (nVertices < 0 || edges.size() % 2 != 0) throw std::invalid_argument("homology: a graph's edges are pairs of vertices");
  Pieces pieces(nVertices);
  for (std::size_t e = 0; e + 1 < edges.size(); e += 2) {
    if (edges[e] < 0 || edges[e] >= nVertices || edges[e + 1] < 0 || edges[e + 1] >= nVertices) throw std::invalid_argument("homology: an edge has a vertex out of range");
    pieces.join(edges[e], edges[e + 1]);
  }
  std::int64_t components = 0;
  for (std::int64_t v = 0; v < nVertices; ++v) components += pieces.find(v) == v;
  return {components, static_cast<std::int64_t>(edges.size() / 2) - nVertices + components};
}

std::vector<std::int32_t> verticesInNoFace(const std::vector<std::int32_t>& faces, std::int64_t nVertices) {
  if (nVertices < 0) throw std::invalid_argument("homology: the vertex count is not negative");
  std::vector<std::uint8_t> used(static_cast<std::size_t>(nVertices), 0);
  for (const std::int32_t v : faces) {
    if (v < 0 || v >= nVertices) throw std::invalid_argument("homology: a face has a vertex out of range");
    used[static_cast<std::size_t>(v)] = 1;
  }
  std::vector<std::int32_t> none;
  for (std::int64_t v = 0; v < nVertices; ++v)
    if (!used[static_cast<std::size_t>(v)]) none.push_back(static_cast<std::int32_t>(v));
  return none;
}

Homology bettiOfTriangleMesh(const std::vector<std::int32_t>& faces, std::int64_t nVertices) {
  if (faces.size() % 3 != 0 || nVertices < 0) throw std::invalid_argument("homology: faces are rows of three vertices");
  const std::int64_t nFaces = static_cast<std::int64_t>(faces.size() / 3);
  // every face's three edges as one key (smaller vertex, larger vertex), sorted: an edge is a run, its degree the run's length
  struct EdgeUse { std::uint64_t key; std::int32_t face; };
  std::vector<EdgeUse> uses;
  uses.reserve(faces.size());
  for (std::int64_t f = 0; f < nFaces; ++f) {
    const std::int32_t* t = &faces[static_cast<std::size_t>(3 * f)];
    for (int v = 0; v < 3; ++v) {
      if (t[v] < 0 || t[v] >= nVertices) throw std::invalid_argument("homology: a face has a vertex out of range");
      if (t[v] == t[(v + 1) % 3]) throw std::invalid_argument("homology: a face repeats a vertex");
      const std::uint64_t a = static_cast<std::uint64_t>(std::min(t[v], t[(v + 1) % 3])), b = static_cast<std::uint64_t>(std::max(t[v], t[(v + 1) % 3]));
      uses.push_back({(a << 32) | b, static_cast<std::int32_t>(f)});
    }
  }
  std::sort(uses.begin(), uses.end(), [](const EdgeUse& x, const EdgeUse& y) { return x.key < y.key; });
  bool pinched = false;   // an edge in more than two faces
  std::int64_t nEdges = 0;
  for (std::size_t i = 0; i < uses.size();) {
    std::size_t j = i;
    while (j < uses.size() && uses[j].key == uses[i].key) ++j;
    pinched = pinched || j - i > 2;
    ++nEdges;
    i = j;
  }
  if (pinched) {
    std::vector<std::int64_t> counts;
    const auto boundaries = simplicialBoundaries(faces, 2, nVertices, counts);
    return {bettiFromBoundaries(counts, boundaries), "general"};
  }
  Pieces vertices(nVertices), sheets(nFaces);   // vertices joined by a face; faces joined across an edge
  for (std::int64_t f = 0; f < nFaces; ++f) {
    vertices.join(faces[static_cast<std::size_t>(3 * f)], faces[static_cast<std::size_t>(3 * f + 1)]);
    vertices.join(faces[static_cast<std::size_t>(3 * f)], faces[static_cast<std::size_t>(3 * f + 2)]);
  }
  std::vector<char> open(static_cast<std::size_t>(nFaces), 0);   // a sheet's root: it has an edge in one face only (set on the face, read at the root)
  for (std::size_t i = 0; i < uses.size();) {
    if (i + 1 < uses.size() && uses[i + 1].key == uses[i].key) {
      sheets.join(uses[i].face, uses[i + 1].face);
      i += 2;
    } else {
      open[static_cast<std::size_t>(uses[i].face)] = 1;
      ++i;
    }
  }
  std::vector<char> sheet_open(static_cast<std::size_t>(nFaces), 0);
  for (std::int64_t f = 0; f < nFaces; ++f)
    if (open[static_cast<std::size_t>(f)]) sheet_open[static_cast<std::size_t>(sheets.find(f))] = 1;
  std::int64_t b0 = 0, b2 = 0;
  for (std::int64_t v = 0; v < nVertices; ++v) b0 += vertices.find(v) == v;
  for (std::int64_t f = 0; f < nFaces; ++f) b2 += sheets.find(f) == f && !sheet_open[static_cast<std::size_t>(f)];
  const std::int64_t chi = nVertices - nEdges + nFaces;
  return {{b0, b0 + b2 - chi, b2}, "triangle mesh"};
}

Betti bettiOfNamedEdgeSurface(std::int64_t nVertices, const std::vector<std::int32_t>& edges, const std::vector<std::int64_t>& facePointer,
                              const std::vector<std::int32_t>& faceEdges) {
  if (nVertices < 0 || edges.size() % 2 != 0) throw std::invalid_argument("homology: a surface's edges are pairs of vertices");
  const std::int64_t nEdges = static_cast<std::int64_t>(edges.size() / 2);
  if (facePointer.empty() || facePointer.front() != 0 || facePointer.back() != static_cast<std::int64_t>(faceEdges.size()))
    throw std::invalid_argument("homology: the faces' edge pointer does not fit their edges");
  const std::int64_t nFaces = static_cast<std::int64_t>(facePointer.size()) - 1;
  BoundaryMap d1, d2;
  d1.rows = nVertices;
  d1.indptr.assign(1, 0);
  for (std::int64_t e = 0; e < nEdges; ++e) {
    const std::int32_t a = edges[static_cast<std::size_t>(2 * e)], b = edges[static_cast<std::size_t>(2 * e + 1)];
    if (a < 0 || a >= nVertices || b < 0 || b >= nVertices) throw std::invalid_argument("homology: an edge has a vertex out of range");
    if (a != b) {   // a loop's boundary is twice its vertex: zero over GF(2)
      d1.indices.push_back(std::min(a, b));
      d1.indices.push_back(std::max(a, b));
    }
    d1.indptr.push_back(static_cast<std::int64_t>(d1.indices.size()));
  }
  d2.rows = nEdges;
  d2.indptr.assign(1, 0);
  std::vector<std::int32_t> meets(static_cast<std::size_t>(nVertices), 0);   // how many times a face's edges meet each vertex (parity), reset by the face's own vertices
  for (std::int64_t f = 0; f < nFaces; ++f) {
    if (facePointer[static_cast<std::size_t>(f + 1)] < facePointer[static_cast<std::size_t>(f)]) throw std::invalid_argument("homology: the faces' edge pointer is not ascending");
    std::vector<std::int32_t> column(faceEdges.begin() + facePointer[static_cast<std::size_t>(f)], faceEdges.begin() + facePointer[static_cast<std::size_t>(f + 1)]);
    std::sort(column.begin(), column.end());
    std::vector<std::int32_t> once;   // GF(2): an edge named twice cancels
    for (std::size_t k = 0; k < column.size();) {
      std::size_t j = k;
      while (j < column.size() && column[j] == column[k]) ++j;
      if (column[k] < 0 || column[k] >= nEdges) throw std::invalid_argument("homology: a face names an edge out of range");
      if ((j - k) % 2 == 1) once.push_back(column[k]);
      k = j;
    }
    for (const std::int32_t e : once)
      for (int end = 0; end < 2; ++end) meets[static_cast<std::size_t>(edges[static_cast<std::size_t>(2 * e + end)])] ^= 1;
    for (const std::int32_t e : once)
      for (int end = 0; end < 2; ++end) {
        auto& m = meets[static_cast<std::size_t>(edges[static_cast<std::size_t>(2 * e + end)])];
        if (m) throw std::invalid_argument("homology: the edges of face " + std::to_string(f) + " are not a cycle, so they are no boundary");
      }
    d2.indices.insert(d2.indices.end(), once.begin(), once.end());
    d2.indptr.push_back(static_cast<std::int64_t>(d2.indices.size()));
  }
  return bettiFromBoundaries({nVertices, nEdges, nFaces}, {d1, d2});
}

Betti bettiOfVoxelMask(const std::vector<std::uint8_t>& mask, std::array<std::int64_t, 3> counts) {
  const std::int64_t nx = counts[0], ny = counts[1], nz = counts[2];
  if (nx < 0 || ny < 0 || nz < 0 || static_cast<std::int64_t>(mask.size()) != nx * ny * nz) throw std::invalid_argument("homology: the mask is not counts[0] x counts[1] x counts[2]");
  const auto at = [&](std::int64_t i, std::int64_t j, std::int64_t k) -> bool {
    return i >= 0 && i < nx && j >= 0 && j < ny && k >= 0 && k < nz && mask[static_cast<std::size_t>((i * ny + j) * nz + k)] != 0;
  };
  // the Euler characteristic of the closed cubes: a cell of the complex is counted once, from the first (raster order) voxel in the block of voxels that hold it
  std::int64_t chi = 0;
  for (std::int64_t i = 0; i < nx; ++i)
    for (std::int64_t j = 0; j < ny; ++j)
      for (std::int64_t k = 0; k < nz; ++k) {
        if (!at(i, j, k)) continue;
        for (int sa = -1; sa <= 1; ++sa)
          for (int sb = -1; sb <= 1; ++sb)
            for (int sc = -1; sc <= 1; ++sc) {
              // the cell: sign 0 spans the axis, -1 / +1 its low / high end; the voxels holding it are at offset 0 or the sign along each axis it ends on
              const int s[3] = {sa, sb, sc};
              bool first = true;
              for (int pick = 1; pick < 8 && first; ++pick) {   // pick's bit a: take the sign's offset along axis a (only where the sign is not 0); pick 0 is this voxel
                int o[3] = {0, 0, 0};
                bool valid = true;
                for (int a = 0; a < 3; ++a)
                  if (pick >> a & 1) {
                    if (s[a] == 0) valid = false;
                    o[a] = s[a];
                  }
                if (!valid) continue;
                const bool earlier = o[0] != 0 ? o[0] < 0 : o[1] != 0 ? o[1] < 0 : o[2] < 0;   // lexicographic order of (i, j, k)
                if (earlier && at(i + o[0], j + o[1], k + o[2])) first = false;
              }
              if (!first) continue;
              const int dimension = (sa == 0) + (sb == 0) + (sc == 0);
              chi += dimension % 2 == 0 ? 1 : -1;
            }
      }
  // pieces: 0 not visited; the set's by flood fill over 26 neighbours, the complement's over 6 (the outside is empty and joins every complement voxel on the lattice's border)
  std::vector<std::uint8_t> seen(mask.size(), 0);
  std::vector<std::int64_t> stack;
  const auto flood = [&](std::int64_t start, bool wanted, bool wide) -> bool {   // fills the piece; whether it touches the border
    bool border = false;
    stack.assign(1, start);
    seen[static_cast<std::size_t>(start)] = 1;
    while (!stack.empty()) {
      const std::int64_t at_index = stack.back();
      stack.pop_back();
      const std::int64_t k = at_index % nz, j = (at_index / nz) % ny, i = at_index / (nz * ny);
      if (i == 0 || j == 0 || k == 0 || i == nx - 1 || j == ny - 1 || k == nz - 1) border = true;
      for (int di = -1; di <= 1; ++di)
        for (int dj = -1; dj <= 1; ++dj)
          for (int dk = -1; dk <= 1; ++dk) {
            if (di == 0 && dj == 0 && dk == 0) continue;
            if (!wide && std::abs(di) + std::abs(dj) + std::abs(dk) != 1) continue;
            const std::int64_t a = i + di, b = j + dj, c = k + dk;
            if (a < 0 || a >= nx || b < 0 || b >= ny || c < 0 || c >= nz) continue;
            const std::int64_t n = (a * ny + b) * nz + c;
            if (seen[static_cast<std::size_t>(n)] || (mask[static_cast<std::size_t>(n)] != 0) != wanted) continue;
            seen[static_cast<std::size_t>(n)] = 1;
            stack.push_back(n);
          }
    }
    return border;
  };
  std::int64_t b0 = 0, b2 = 0;
  for (std::size_t n = 0; n < mask.size(); ++n) {
    if (seen[n]) continue;
    if (mask[n] != 0) {
      flood(static_cast<std::int64_t>(n), true, true);
      ++b0;
    } else if (!flood(static_cast<std::int64_t>(n), false, false)) {
      ++b2;
    }
  }
  return {b0, b0 + b2 - chi, b2};
}

Betti bettiOfTopology(const TopologyArrays& t, const std::string& who) {
  const std::string kind = t.kind;
  try {
    if (kind == "points") return bettiOfPoints(t.nVertices);
    if (kind == "line") return t.nVertices >= 1 ? bettiOfPath() : Betti{0, 0};
    if (kind == "volume" && t.regularLattice) return {t.nVertices > 0 ? 1 : 0, 0, 0, 0};   // a lattice of paths: one piece, no cycle, no cavity
    if (kind == "surface") {
      std::optional<std::vector<std::int32_t>> edges = t.edges;
      if (edges && !t.boundary && !t.intrinsic) {   // an ordinary triangulation: its stored edges must be exactly the distinct vertex pairs of the faces, in lexicographic order
        if (t.faces && edges->size() % 2 == 0) {
          const std::vector<std::int32_t>& f = *t.faces;
          const std::vector<std::int32_t>& e = *edges;
          std::set<std::pair<std::int32_t, std::int32_t>> pairs;
          for (std::size_t c = 0; c + 2 < f.size(); c += 3)
            for (int k = 0; k < 3; ++k) {
              const auto a = f[c + k], b = f[c + (k + 1) % 3];
              pairs.insert({std::min(a, b), std::max(a, b)});
            }
          bool same = pairs.size() * 2 == e.size();
          std::size_t at = 0;
          for (auto it = pairs.begin(); same && it != pairs.end(); ++it, at += 2) same = e[at] == it->first && e[at + 1] == it->second;
          if (!same) throw std::invalid_argument(who + " names edges that are not its faces' own and is not stated intrinsic (its attribute `intrinsic` is false): state it an intrinsic triangulation, or drop its edges");
          edges.reset();
        }
      }
      if (!t.intrinsic && edges) edges.reset();   // not intrinsic: its faces name its edges (a boundary given is then refused below)
      if (t.boundary && !edges) throw std::invalid_argument(who + " has no named edges: its edges are those of its faces, so no boundary operator is given");
      if (edges && !t.boundary)
        throw std::invalid_argument(who + " names its edges (an intrinsic triangulation: two may join one pair of vertices, so its faces cannot say which): give `boundary`, its operator of cells 1 to 2");
      if (edges) {
        const TopologyArrays::Boundary& b = *t.boundary;
        const std::int64_t nE = static_cast<std::int64_t>(edges->size() / 2), nF = t.faceCount;
        if (b.columns != nE || b.rows != nF || static_cast<std::int64_t>(b.pointer.size()) != nF + 1)
          throw std::invalid_argument(who + ": `boundary` is not a sparse operator of cells 1 (" + std::to_string(nE) + ") to cells 2 (" + std::to_string(nF) + ")");
        return bettiOfNamedEdgeSurface(t.nVertices, *edges, b.pointer, b.indices);
      }
      if (!t.faces) throw std::invalid_argument(who + " (a surface) has no faces");
      return bettiOfTriangleMesh(*t.faces, t.nVertices).betti;
    }
    if (t.boundary) throw std::invalid_argument(who + " (" + kind + ") takes no boundary operator");
    if (kind == "volume") {   // a volume cell complex of tetrahedra (topology simplicial; the lattice is above)
      if (!t.volumes) throw std::invalid_argument(who + " (a tetrahedral mesh) has no volumes");
      std::vector<std::int64_t> counts;
      const auto boundaries = simplicialBoundaries(*t.volumes, 3, t.nVertices, counts);
      return bettiFromBoundaries(counts, boundaries);
    }
    if (kind == "graph") {
      if (!t.edges) throw std::invalid_argument(who + " (a graph) has no edges");
      return bettiOfGraph(t.nVertices, *t.edges);
    }
  } catch (const std::invalid_argument& e) {
    const std::string why = e.what();
    throw std::invalid_argument(why.rfind("homology:", 0) == 0 && why.find(who) == std::string::npos ? who + ": " + why.substr(10) : why);   // arrays that are no simplicial complex
  }
  throw std::invalid_argument(who + " is of kind " + kind + ", whose homology is not found here (surfaces, tetrahedral meshes, graphs, points, lines, volumes and their products are)");
}

void appendMaskAbove(const double* values, std::int64_t count, double threshold, std::vector<std::uint8_t>& mask) {
  for (std::int64_t k = 0; k < count; ++k) mask.push_back(values[k] > threshold);   // a value that is not a number is never above it
}

std::int64_t eulerCharacteristicOf(const Betti& betti) {
  std::int64_t chi = 0;
  for (std::size_t k = 0; k < betti.size(); ++k) chi += k % 2 == 0 ? betti[k] : -betti[k];
  return chi;
}

}  // namespace nxr::geometry::homology
