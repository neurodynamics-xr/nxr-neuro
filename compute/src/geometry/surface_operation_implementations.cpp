// nxr::geometry — the white and pial surfaces' implementations run as steps (lane route-inputs; nxr/geometry/operation_implementations.h): the surface
// fit's own functions (surface_fit.h, surface_repair.h, surface_measures.h) between the arrays their signatures declare. They work in millimetres: a surface's
// positions are read in its coordinate system's unit (`<role>_frame_unit`), or in `surface_unit` when its system states none, and given back in it.
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
#include "nxr/core/quantity.h"
#include "nxr/geometry/operation_implementations.h"
#include "nxr/geometry/surface_fit.h"
#include "nxr/geometry/surface_measures.h"
#include "nxr/geometry/surface_repair.h"

namespace nxr::geometry {

namespace {

namespace ops = nxr::operators;
namespace sm = surface_measures;

// a surface read by its role, its positions in millimetres
struct SurfaceInMillimetres {
  std::vector<double> positions;    // [n x 3] mm
  std::vector<std::int32_t> faces;  // [m x 3]
  double millimetres_per_unit = 1;  // of the positions as read (and as given back)
  bool single = false;              // read as float32: given back as float32
};

// the length unit of a surface's positions: its coordinate system's, stated; `surface_unit` only when it states none, refused when the two disagree
SurfaceInMillimetres surfaceOf(const ops::OperationArrays& reads, const ops::OperationParameters& parameters, const std::string& role, const std::string& operation) {
  const std::string stated = ops::hasParameter(parameters, role + "_frame_unit") ? ops::textOf(parameters, role + "_frame_unit") : std::string();
  const std::string given = ops::hasParameter(parameters, "surface_unit") ? ops::textOf(parameters, "surface_unit") : std::string();
  if (!stated.empty() && !given.empty() && stated != given)
    throw std::invalid_argument(operation + ": the surface '" + role + "' states its unit '" + stated + "', and `surface_unit` gives '" + given + "'");
  const std::string unit = stated.empty() ? given : stated;
  if (unit.empty()) throw std::invalid_argument(operation + ": the surface '" + role + "' states no length unit in its coordinate system: give `surface_unit` (m, cm, mm or um)");
  SurfaceInMillimetres s;
  try {
    s.millimetres_per_unit = nxr::core::unit_factor(unit, "mm");
  } catch (const std::invalid_argument&) {
    throw std::invalid_argument(operation + ": the surface '" + role + "' is in '" + unit + "', not a length (m, cm, mm or um)");
  }
  const ops::OperationArray& positions = reads.at(role + "/positions");
  if (positions.shape.size() != 2 || positions.shape[1] != 3) throw std::invalid_argument(operation + ": the surface '" + role + "' has no positions [n x 3]");
  s.single = positions.dtype == "float32";
  s.positions = ops::realsOf(positions, role + "'s positions");
  for (double& x : s.positions) x *= s.millimetres_per_unit;
  for (const auto i : ops::integersOf(reads.at(role + "/faces"), role + "'s faces")) s.faces.push_back(static_cast<std::int32_t>(i));
  return s;
}

void requireOneTopology(const SurfaceInMillimetres& white, const SurfaceInMillimetres& pial, const std::string& operation) {
  if (white.faces != pial.faces || white.positions.size() != pial.positions.size()) throw std::invalid_argument(operation + ": the white and the pial are not of one topology");
}

// positions in millimetres given back in the unit `like` was read in, and in its precision
ops::OperationArray positionsLike(const SurfaceInMillimetres& like, std::vector<double> millimetres) {
  for (double& x : millimetres) x /= like.millimetres_per_unit;
  const auto n = static_cast<std::int64_t>(millimetres.size() / 3);
  if (like.single) return ops::OperationArray::of(std::vector<float>(millimetres.begin(), millimetres.end()), {n, 3});
  return ops::OperationArray::of(std::move(millimetres), {n, 3});
}

ops::OperationArray one(double value) { return ops::OperationArray::of(std::vector<double>{value}, {1}); }
ops::OperationArray recordPoint() { return ops::OperationArray::of(std::vector<double>{0, 0, 0}, {1, 3}); }

std::int64_t countOf(const std::vector<std::uint8_t>& marks) { return std::count_if(marks.begin(), marks.end(), [](std::uint8_t m) { return m != 0; }); }

// L-M36: the pial re-grown from the white, `offset` millimetres along the white's vertex normals (white_first_regrow), or kept as it is (joint)
ops::OperationArrays regrowPial(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "regrowPial";
  const std::string strategy = ops::textOf(parameters, "strategy");
  if (strategy != "white_first_regrow" && strategy != "joint") throw std::invalid_argument(op + ": `strategy` is one of white_first_regrow, joint, not " + strategy);
  const SurfaceInMillimetres white = surfaceOf(reads, parameters, "white", op), pial = surfaceOf(reads, parameters, "pial", op);
  requireOneTopology(white, pial, op);
  std::vector<double> out = strategy == "joint" ? pial.positions : surface_fit::offsetAlongNormals(white.positions, white.faces, ops::numberOf(parameters, "offset"));
  ops::OperationArrays given;
  given["pial/positions"] = positionsLike(pial, std::move(out));
  return given;
}

// L-M29: the white and the pial kept from crossing (repair: the white untangled, the pair moved apart by `gap` millimetres under the barrier), or measured as they
// are (none); the faces still crossing after it, a record
ops::OperationArrays keepFromCrossing(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "keepFromCrossing";
  const std::string method = ops::textOf(parameters, "method");
  if (method != "repair" && method != "none") throw std::invalid_argument(op + ": `method` is one of repair, none, not " + method);
  const SurfaceInMillimetres white = surfaceOf(reads, parameters, "white", op), pial = surfaceOf(reads, parameters, "pial", op);
  requireOneTopology(white, pial, op);
  std::vector<double> w = white.positions, q = pial.positions;
  double white_after = 0, pial_after = 0, between_after = -1;   // between: not measured without the repair
  if (method == "repair") {
    surface_repair::Smoothing smoothing;
    smoothing.times = ops::numbersOf(parameters, "smoothing_times");
    smoothing.rings = static_cast<std::int64_t>(ops::numberOf(parameters, "smoothing_rings"));
    surface_repair::RepairFlow flow;
    flow.gapWithinSurface = ops::flagOf(parameters, "gap_within_surface");
    flow.band = ops::numberOf(parameters, "band");
    flow.resolution = ops::numberOf(parameters, "resolution");
    surface_repair::RepairedPair repaired =
        surface_repair::repairWhitePial(w, q, white.faces, ops::numberOf(parameters, "gap"), static_cast<std::int64_t>(ops::numberOf(parameters, "max_rounds")), smoothing, flow);
    w = std::move(repaired.white);
    q = std::move(repaired.pial);
    white_after = static_cast<double>(repaired.whiteCrossingAfter);
    pial_after = static_cast<double>(repaired.pialCrossingAfter);
    between_after = static_cast<double>(repaired.betweenCrossingAfter);
  } else {
    white_after = static_cast<double>(countOf(sm::selfIntersections(w, white.faces)));
    pial_after = static_cast<double>(countOf(sm::selfIntersections(q, white.faces)));
  }
  ops::OperationArrays given;
  given["white/positions"] = positionsLike(white, std::move(w));
  given["pial/positions"] = positionsLike(pial, std::move(q));
  given["record/positions"] = recordPoint();
  given["white_crossing_after/values"] = one(white_after);
  given["pial_crossing_after/values"] = one(pial_after);
  given["white_pial_crossing_after/values"] = one(between_after);
  return given;
}

// L-ME22: each vertex's least distance (mm) to a face of the sheet across a narrow facing gap
ops::OperationArrays facingGapOfSurface(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const SurfaceInMillimetres s = surfaceOf(reads, parameters, "surface", "facingGapOfSurface");
  sm::FacingGapOptions o;
  o.reach = ops::numberOf(parameters, "reach");
  o.facing_cosine = ops::numberOf(parameters, "facing_cosine");
  o.clearance = ops::numberOf(parameters, "clearance");
  o.geodesic_minimum = ops::numberOf(parameters, "geodesic_minimum");
  o.geodesic_factor = ops::numberOf(parameters, "geodesic_factor");
  std::vector<double> normals, areas;
  surface_fit::normalsAndAreas(s.positions, s.faces, normals, areas);
  sm::FacingGaps gaps = sm::facingGaps(s.positions, s.faces, normals, o);
  const auto n = static_cast<std::int64_t>(gaps.distance.size());
  ops::OperationArrays given;
  given["gap/values"] = ops::OperationArray::of(std::move(gaps.distance), {n});
  return given;
}

// L-M29: the faces crossing their own surface (1, else 0) and, with a partner, the faces crossing a face of the partner and none of their own; the counts, a record
ops::OperationArrays crossingFaces(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "crossingFaces";
  const SurfaceInMillimetres s = surfaceOf(reads, parameters, "surface", op);
  const auto own = sm::selfIntersections(s.positions, s.faces);
  const auto faces = static_cast<std::int64_t>(own.size());
  ops::OperationArrays given;
  given["self/values"] = ops::OperationArray::of(std::vector<double>(own.begin(), own.end()), {faces});
  given["record/positions"] = recordPoint();
  given["self_count/values"] = one(static_cast<double>(countOf(own)));
  if (reads.count("partner/positions")) {   // both surfaces as one mesh
    const SurfaceInMillimetres t = surfaceOf(reads, parameters, "partner", op);
    std::vector<double> both = s.positions;
    both.insert(both.end(), t.positions.begin(), t.positions.end());
    std::vector<std::int32_t> all = s.faces;
    const auto offset = static_cast<std::int32_t>(s.positions.size() / 3);
    for (const auto f : t.faces) all.push_back(f + offset);
    const auto any = sm::selfIntersections(both, all);
    std::vector<double> partner(static_cast<std::size_t>(faces));
    std::int64_t count = 0;
    for (std::size_t f = 0; f < partner.size(); ++f) {
      partner[f] = any[f] && !own[f] ? 1 : 0;
      count += partner[f] != 0;
    }
    given["partner_crossing/values"] = ops::OperationArray::of(std::move(partner), {faces});
    given["partner_count/values"] = one(static_cast<double>(count));
  }
  return given;
}

// L-M14 (a restriction to a block of rows): a surface placed from a positions field [N x 3] whose manifold holds several meshes' vertices one block after
// another: the rows of the block the package states for the mesh (`positions_vertex_blocks`, by the mesh's name `mesh_name`), on the mesh's own faces; in the
// field's unit (`positions_unit`, m or mm) and precision. Refused, with the reason, when the package states no block for the mesh, the block does not fit.
ops::OperationArrays rowsOfMeshBlock(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "rowsOfMeshBlock";
  const ops::OperationArray& positions = reads.at("positions/values");
  if (positions.shape.size() != 2 || positions.shape[1] != 3) throw std::invalid_argument(op + ": `positions` holds [vertices x 3] values");
  if (!ops::hasParameter(parameters, "positions_frame") || ops::textOf(parameters, "positions_frame").empty())
    throw std::invalid_argument(op + ": the manifold of `positions` states no coordinate system: the frame of the placed surface is not known");
  if (!ops::hasParameter(parameters, "positions_unit")) throw std::invalid_argument(op + ": `positions` states no unit");
  const std::string unit = ops::textOf(parameters, "positions_unit");
  if (unit != "m" && unit != "mm") throw std::invalid_argument(op + ": `positions` is in '" + unit + "' where a surface's positions are in m or mm");
  if (positions.dtype != "float64" && positions.dtype != "float32") throw std::invalid_argument(op + ": `positions` holds values of dtype " + positions.dtype + " where float32 or float64 are read");
  const std::string mesh = ops::textOf(parameters, "mesh_name");
  if (!ops::hasParameter(parameters, "positions_vertex_blocks")) throw std::invalid_argument(op + ": the package states no vertex blocks for the manifold of `positions`");
  const ops::OperationRecords& blocks = ops::recordsOf(parameters, "positions_vertex_blocks");
  const auto block = std::find_if(blocks.begin(), blocks.end(), [&](const auto& b) { return std::get<std::string>(b.at("mesh")) == mesh; });
  if (block == blocks.end()) throw std::invalid_argument(op + ": the package states no block of the manifold of `positions` for the mesh '" + mesh + "'");
  const auto first = static_cast<std::int64_t>(std::get<double>(block->at("first"))), count = static_cast<std::int64_t>(std::get<double>(block->at("count")));
  const auto mesh_vertices = static_cast<std::int64_t>(ops::numbersOf(parameters, "mesh_cells").at(0));
  if (count != mesh_vertices) throw std::invalid_argument(op + ": the block of '" + mesh + "' counts " + std::to_string(count) + " rows, the mesh has " + std::to_string(mesh_vertices) + " vertices");
  if (first < 0 || first + count > positions.shape[0])
    throw std::invalid_argument(op + ": the block of '" + mesh + "' (rows " + std::to_string(first) + " to " + std::to_string(first + count - 1) + ") lies outside `positions`' " + std::to_string(positions.shape[0]) + " rows");
  ops::OperationArrays given;
  if (positions.dtype == "float32") {
    const auto* data = static_cast<const float*>(positions.data) + 3 * first;
    given["surface/positions"] = ops::OperationArray::of(std::vector<float>(data, data + 3 * count), {count, 3});
  } else {
    const auto* data = static_cast<const double*>(positions.data) + 3 * first;
    given["surface/positions"] = ops::OperationArray::of(std::vector<double>(data, data + 3 * count), {count, 3});
  }
  return given;
}

}  // namespace

void bindSurfaceImplementations() {
  static std::once_flag once;
  std::call_once(once, [] {
    const auto bind = [](const char* id, const char* function, std::function<ops::OperationArrays(const ops::OperationArrays&, const ops::OperationParameters&)> call) {
      auto callable = std::make_shared<ops::ArrayCallable>();
      callable->call = std::move(call);
      ops::bindOperationCallable(id, "C++", function, std::move(callable));
    };
    bind("L-M36", "regrowPial", regrowPial);
    bind("L-M29", "keepFromCrossing", keepFromCrossing);
    bind("L-ME22", "facingGapOfSurface", facingGapOfSurface);
    bind("L-M29", "crossingFaces", crossingFaces);
    bind("L-M14", "rowsOfMeshBlock", rowsOfMeshBlock);
  });
}

}  // namespace nxr::geometry
