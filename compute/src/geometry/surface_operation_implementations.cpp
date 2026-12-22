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
#include "nxr/geometry/homology.h"   // lane route-inputs-2: the fitted surfaces' Betti numbers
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

// lane route-inputs-2: L-C07, THE GENERATIVE SURFACE FIT (surface_fit::fit): each hemisphere's white and pial (the lists `whites` and `pials`, entry k one
// topology) placed in the image's lattice by the forward model of its intensities, in millimetres; given back in each start surface's unit, with its Betti
// numbers, and a record of the levels (in the image's unit), the normalisation, the iterations run and rejected, the first and last energy, the seconds, the
// weighted voxels and kappa. The image volume sits in the surfaces' frame by its voxel-to-mm, or by the TRANSITION read (its attributes stated by the route:
// it starts from the image's volume, by id or by the system "voxel:<volume name>", and ends in the surfaces' system, whose length unit it states).
ops::OperationArrays fitSurfaces(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "surface_fit";
  const auto text = [&](const std::string& name) { return ops::hasParameter(parameters, name) ? ops::textOf(parameters, name) : std::string(); };
  if (!ops::hasParameter(parameters, "image_shape")) throw std::invalid_argument(op + ": `image` lies on no volume (a lattice)");
  const auto& shape = ops::numbersOf(parameters, "image_shape");
  const auto& voxel_to_mm = ops::numbersOf(parameters, "image_voxel_to_mm");
  if (shape.size() != 3 || voxel_to_mm.size() != 16) throw std::invalid_argument(op + ": the image's volume states no shape of three axes and no voxel-to-mm transform");
  surface_fit::Volume volume;
  for (std::size_t a = 0; a < 3; ++a) volume.counts[a] = static_cast<std::int64_t>(shape[a]);
  std::copy(voxel_to_mm.begin(), voxel_to_mm.end(), volume.voxel_to_length.begin());
  volume.values = ops::realsOf(reads.at("image/values"), "image's values");
  const auto voxels = static_cast<std::size_t>(volume.counts[0] * volume.counts[1] * volume.counts[2]);
  if (volume.values.size() != voxels) throw std::invalid_argument(op + ": `image` holds " + std::to_string(volume.values.size()) + " values, not one a voxel of its volume (one channel)");
  std::vector<double> weights;
  if (reads.count("weights/values")) {
    weights = ops::realsOf(reads.at("weights/values"), "weights' values");
    if (weights.size() != voxels) throw std::invalid_argument(op + ": `weights` hold " + std::to_string(weights.size()) + " values, not one a voxel of the image's volume");
  }
  const auto count = static_cast<std::size_t>(ops::numberOf(parameters, "whites_count"));
  std::vector<SurfaceInMillimetres> whites, pials;
  std::vector<surface_fit::Pair> pairs;
  for (std::size_t i = 0; i < count; ++i) {
    whites.push_back(surfaceOf(reads, parameters, "whites_" + std::to_string(i), op));
    pials.push_back(surfaceOf(reads, parameters, "pials_" + std::to_string(i), op));
    requireOneTopology(whites.back(), pials.back(), op);
    pairs.push_back({whites.back().positions, pials.back().positions, whites.back().faces});
  }
  if (reads.count("transition/values")) {   // the volume placed in the surfaces' frame by the transition, in millimetres
    if (text("transition_kind") != "transition") throw std::invalid_argument(op + ": `transition` is an operator of kind transition (a volume's voxel indices to a coordinate system)");
    const bool from_volume = (!text("transition_from_manifold").empty() && text("transition_from_manifold") == text("image_manifold")) ||
                             text("transition_from_frame") == "voxel:" + text("image_manifold_name");
    if (!from_volume) throw std::invalid_argument(op + ": the transition does not start from the voxels of the image's volume '" + text("image_manifold_name") + "'");
    double millimetres = 0;
    try {
      millimetres = nxr::core::unit_factor(text("transition_to_frame_unit"), "mm");
    } catch (const std::invalid_argument&) {
      throw std::invalid_argument(op + ": the transition ends in a system that states no length unit ('" + text("transition_to_frame_unit") + "')");
    }
    const std::string to = text("transition_to_frame");
    for (std::size_t i = 0; i < count; ++i)
      for (const std::string role : {"whites_" + std::to_string(i), "pials_" + std::to_string(i)})
        if (!to.empty() && !text(role + "_frame").empty() && text(role + "_frame") != to)
          throw std::invalid_argument(op + ": the transition ends in '" + to + "', the surface '" + role + "' is in '" + text(role + "_frame") + "'");
    const std::vector<double> values = ops::realsOf(reads.at("transition/values"), "transition's values");
    if (values.size() != 12 && values.size() != 16) throw std::invalid_argument(op + ": the transition is not an affine [3 x 4] or [4 x 4]");
    volume.voxel_to_length.fill(0);
    for (std::size_t k = 0; k < 12; ++k) volume.voxel_to_length[k] = values[k] * millimetres;
    volume.voxel_to_length[15] = 1;
  }
  surface_fit::Options o;
  o.oversampling = ops::numberOf(parameters, "oversampling");
  o.width = ops::numberOf(parameters, "width");
  o.support = static_cast<int>(ops::numberOf(parameters, "support"));
  o.quadrature = static_cast<int>(ops::numberOf(parameters, "quadrature"));
  o.point_spread = ops::numberOf(parameters, "point_spread");
  o.voxel_box = ops::flagOf(parameters, "voxel_box");
  o.weights_margin = ops::numberOf(parameters, "weights_margin");
  o.mask_from_pial = ops::flagOf(parameters, "mask_from_pial");
  o.pial_mask_margin = ops::numberOf(parameters, "pial_mask_margin");
  o.statistics_in_weights = ops::flagOf(parameters, "statistics_in_weights");
  o.crop_margin = ops::numberOf(parameters, "crop_margin");
  o.crop_multiple = static_cast<int>(ops::numberOf(parameters, "crop_multiple"));
  o.intensity_quantile = ops::numberOf(parameters, "intensity_quantile");
  o.band_mask = ops::flagOf(parameters, "band_mask");
  o.band_blur = ops::numberOf(parameters, "band_blur");
  o.band_low = ops::numberOf(parameters, "band_low");
  o.band_high = ops::numberOf(parameters, "band_high");
  o.medial_thickness = ops::numberOf(parameters, "medial_thickness");
  o.medial_blur = ops::numberOf(parameters, "medial_blur");
  o.medial_level = ops::numberOf(parameters, "medial_level");
  o.bias_degree = static_cast<int>(ops::numberOf(parameters, "bias_degree"));
  o.alternations = static_cast<int>(ops::numberOf(parameters, "alternations"));
  o.ridge = ops::numberOf(parameters, "ridge");
  o.huber = ops::numberOf(parameters, "huber");
  o.iterations = static_cast<int>(ops::numberOf(parameters, "iterations"));
  o.energy_tolerance = ops::numberOf(parameters, "energy_tolerance");
  if (!(o.energy_tolerance >= 0)) throw std::invalid_argument(op + ": `energy_tolerance` is 0 (off) or more");
  o.smoothing_times = ops::numbersOf(parameters, "smoothing_times");
  for (const double t : o.smoothing_times)
    if (!(t >= 0)) throw std::invalid_argument(op + ": `smoothing_times` are numbers at least 0, mm^2");
  o.smoothing_iterations = static_cast<int>(ops::numberOf(parameters, "smoothing_iterations"));
  o.cotangent_cap = ops::numberOf(parameters, "cotangent_cap");
  o.step_cap = ops::numberOf(parameters, "step_cap");
  o.damping = ops::numberOf(parameters, "damping");
  o.rejection = ops::numberOf(parameters, "rejection");
  o.contrast_floor = ops::numberOf(parameters, "contrast_floor");
  o.tangential = ops::numberOf(parameters, "tangential");
  o.bend = ops::numberOf(parameters, "bend");
  o.white_inside_pial = ops::flagOf(parameters, "white_inside_pial");
  o.minimum_thickness = ops::numberOf(parameters, "minimum_thickness");
  o.fit_white = ops::flagOf(parameters, "fit_white");
  o.fit_pial = ops::flagOf(parameters, "fit_pial");
  surface_fit::Result result = surface_fit::fit(volume, pairs, weights, o);
  ops::OperationArrays given;
  const auto betti = [](const std::vector<std::int32_t>& faces, std::size_t vertices) {
    const homology::Betti b = homology::bettiOfTriangleMesh(faces, static_cast<std::int64_t>(vertices)).betti;
    return ops::OperationArray::of(std::vector<std::int64_t>(b), {static_cast<std::int64_t>(b.size())});
  };
  for (std::size_t i = 0; i < count; ++i) {
    const std::string k = std::to_string(i);
    given["white_" + k + "/betti"] = betti(whites[i].faces, whites[i].positions.size() / 3);
    given["pial_" + k + "/betti"] = betti(pials[i].faces, pials[i].positions.size() / 3);
    given["white_" + k + "/positions"] = positionsLike(whites[i], std::move(result.pairs[i].white));
    given["pial_" + k + "/positions"] = positionsLike(pials[i], std::move(result.pairs[i].pial));
  }
  double rejected = 0;
  for (const auto& iteration : result.log) rejected += iteration.rejected ? 1 : 0;
  given["record/positions"] = recordPoint();
  given["level_outside/values"] = one(result.levels[0] * result.normalisation);
  given["level_grey_step/values"] = one(result.levels[1] * result.normalisation);
  given["level_white_step/values"] = one(result.levels[2] * result.normalisation);
  given["normalisation/values"] = one(result.normalisation);
  given["iterations_run/values"] = one(static_cast<double>(result.log.size()));
  given["iterations_rejected/values"] = one(rejected);
  given["energy_first/values"] = one(result.log.empty() ? 0.0 : result.log.front().energy);
  given["energy_last/values"] = one(result.log.empty() ? 0.0 : result.log.back().energy);
  given["seconds/values"] = one(result.log.empty() ? 0.0 : result.log.back().seconds);
  given["weighted_voxels/values"] = one(static_cast<double>(result.weighted_voxels));
  given["kappa/values"] = one(result.kappa);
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
    bind("L-C07", "fitSurfaces", fitSurfaces);   // lane route-inputs-2
  });
}

}  // namespace nxr::geometry
