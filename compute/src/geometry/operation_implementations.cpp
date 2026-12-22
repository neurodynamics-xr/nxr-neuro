// nxr::geometry — the geometry toolbox's implementations run as steps (nxr/geometry/operation_implementations.h). Each wraps the toolbox's own function
// (cell_domains.h, homology.h, mesh_checks.h, lattice_spectrum.h) between the arrays its signature declares; nothing here is a second implementation of them.
#include "nxr/geometry/operation_implementations.h"

#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "nxr/core/operation.h"
#include "nxr/geometry/cell_domains.h"
#include "nxr/geometry/homology.h"
#include "nxr/geometry/lattice_fill.h"
#include "nxr/geometry/lattice_pointwise.h"
#include "nxr/geometry/lattice_sheets.h"
#include "nxr/geometry/lattice_spectrum.h"
#include "nxr/geometry/lattice.h"
#include "nxr/geometry/lattice_tetrahedra.h"
#include "nxr/geometry/mesh_checks.h"
#include "nxr/geometry/point_set_mesh.h"
#include "nxr/geometry/point_transform.h"
#include "nxr/geometry/space_time_views.h"
#include "nxr/optimisation/sphere_fit.h"
#include "nxr/signal/shapes.h"

namespace nxr::geometry {

namespace {

namespace ops = nxr::operators;
namespace ls = lattice_spectrum;

// THE SURFACE OF A PARAMETRIC MANIFOLD as its implementations give it: the domain's cells, the positions by the three formulas (positions_by_formulas), the
// Betti numbers of its cells (homology.h, the triangle mesh's fast path) and, on the sphere, its round sphere when it is one (mesh_checks.h). Cost: one pass a
// formula over the vertices, one over the faces for the homology and the sphere.
ops::OperationArrays parametricSurface(domain::TriangulatedDomain cells, const ops::OperationParameters& parameters, const std::string& domain_name) {
  std::vector<double> positions = domain::positions_by_formulas(cells, ops::textsOf(parameters, "positions"), domain_name);
  const auto vertices = cells.n_points(), faces = cells.n_faces();
  ops::OperationArrays out;
  out["surface/betti"] = ops::OperationArray::of(homology::bettiOfTriangleMesh(cells.faces, vertices).betti, {3});
  if (domain_name == "icosahedral")
    if (const auto sphere = round_sphere(positions, cells.faces)) out["surface/sphere"] = ops::OperationArray::of(std::vector<double>(sphere->begin(), sphere->end()), {4});
  out["surface/positions"] = ops::OperationArray::of(std::move(positions), {vertices, 3});
  out["surface/faces"] = ops::OperationArray::of(std::move(cells.faces), {faces, 3});
  return out;
}

// L-M27: the cells of the icosahedral subdivision, each vertex placed at the three formulas of its point (x y z) on the unit sphere.
ops::OperationArrays icosahedralSubdivision(const ops::OperationArrays&, const ops::OperationParameters& parameters) {
  const double subdivisions = ops::numberOf(parameters, "subdivisions");
  if (subdivisions < 0 || subdivisions > domain::kMaxIcosahedralSubdivisions)
    throw std::invalid_argument("icosahedral_subdivision: the icosahedral domain's subdivisions is a whole number from 0 to " + std::to_string(domain::kMaxIcosahedralSubdivisions));
  return parametricSurface(domain::icosahedral_subdivision(static_cast<int>(subdivisions)), parameters, "icosahedral");
}

// L-M26: the cells of the triangulated lattice, each vertex placed at the three formulas of its coordinates u v.
ops::OperationArrays triangulatedLattice(const ops::OperationArrays&, const ops::OperationParameters& parameters) {
  const auto& vertices = ops::numbersOf(parameters, "vertices");
  const auto& origin = ops::numbersOf(parameters, "origin");
  const auto& spacing = ops::numbersOf(parameters, "spacing");
  const auto& periodic = ops::numbersOf(parameters, "periodic");
  for (const double n : vertices)
    if (n != std::floor(n) || std::abs(n) > 1e9) throw std::invalid_argument("triangulated_lattice: the lattice's `vertices` is [vertices along u, vertices along v], two whole numbers");
  return parametricSurface(domain::triangulated_lattice(static_cast<std::int64_t>(vertices[0]), static_cast<std::int64_t>(vertices[1]), origin[0], origin[1], spacing[0], spacing[1],
                                                        periodic[0] != 0, periodic[1] != 0),
                           parameters, "lattice");
}

// a lattice's counts and spacing, as the dispatch states a read lattice's attributes (`<role>_shape`, `<role>_spacing`)
void latticeOf(const ops::OperationParameters& parameters, const std::string& role, ls::Counts& counts, ls::Spacing& spacing) {
  const auto& shape = ops::numbersOf(parameters, role + "_shape");
  const auto& steps = ops::numbersOf(parameters, role + "_spacing");
  if (shape.size() != 3 || steps.size() != 3) throw std::invalid_argument("lattice Fourier transform: '" + role + "' lies on no lattice of three axes");
  for (std::size_t a = 0; a < 3; ++a) {
    counts[a] = static_cast<std::int64_t>(shape[a]);
    spacing[a] = steps[a];
  }
}

namespace lp = lattice_pointwise;
namespace lsh = lattice_sheets;

[[noreturn]] void refuse(const std::string& operation, const std::string& why) { throw std::invalid_argument(operation + ": " + why); }

// the values of an array as doubles: a real or an integer dtype
std::vector<double> valuesOf(const ops::OperationArray& a, const std::string& what) {
  if (a.dtype == "int32" || a.dtype == "int64") {
    const auto v = ops::integersOf(a, what);
    return std::vector<double>(v.begin(), v.end());
  }
  return ops::realsOf(a, what);
}

// the values of a complex array (complex128 or complex64)
std::vector<ls::cd> complexesOf(const ops::OperationArray& a, const std::string& what) {
  const auto n = static_cast<std::size_t>(a.size());
  if (a.dtype == "complex128") {
    const auto* v = static_cast<const ls::cd*>(a.data);
    return std::vector<ls::cd>(v, v + n);
  }
  if (a.dtype == "complex64") {
    const auto* v = static_cast<const std::complex<float>*>(a.data);
    return std::vector<ls::cd>(v, v + n);
  }
  throw std::invalid_argument(what + " holds " + a.dtype + " values, not complex ones");
}

// the bank members of a records parameter: {shape, parameters, multiplier}, each stated
std::vector<ls::BankMember> bankMembersOf(const ops::OperationRecords& records, const std::string& operation) {
  if (records.empty()) refuse(operation, "`members` is a list of at least one {shape, parameters, multiplier}");
  std::vector<ls::BankMember> out;
  for (const auto& record : records) {
    ls::BankMember member;
    const auto shape = record.find("shape");
    if (shape == record.end() || !std::holds_alternative<std::string>(shape->second)) refuse(operation, "a member names its `shape` (a shape of the gain library)");
    member.shape = std::get<std::string>(shape->second);
    if (const auto p = record.find("parameters"); p != record.end()) {
      if (!std::holds_alternative<std::map<std::string, double>>(p->second)) refuse(operation, "a member's `parameters` are named numbers");
      member.parameters = std::get<std::map<std::string, double>>(p->second);
    }
    const auto multiplier = record.find("multiplier");
    if (multiplier == record.end() || !std::holds_alternative<double>(multiplier->second)) refuse(operation, "a member states its `multiplier` (it has no default; 1 for none)");
    member.multiplier = std::get<double>(multiplier->second);
    try {
      (void)nxr::spectral::shapes::shape(member.shape);
    } catch (const std::invalid_argument& e) {
      refuse(operation, e.what());
    }
    out.push_back(std::move(member));
  }
  return out;
}

// a read's counts and spacing as the dispatch states a read lattice's attributes (`<role>_shape`, `<role>_spacing`), in the operation's words
void latticeAt(const ops::OperationParameters& parameters, const std::string& role, const std::string& operation, ls::Counts& counts, ls::Spacing& spacing) {
  if (!ops::hasParameter(parameters, role + "_shape")) refuse(operation, "`" + role + "` lies on no lattice (a volume manifold)");
  latticeOf(parameters, role, counts, spacing);
}

// [voxels x levels] values as the array a field of levels reads: [voxels] for one level
ops::OperationArray levelArray(std::vector<double> values, std::int64_t voxels, std::int64_t levels) {
  return levels == 1 ? ops::OperationArray::of(std::move(values), {voxels}) : ops::OperationArray::of(std::move(values), {voxels, levels});
}

// L-B01 forward: one real channel on a lattice -> its half spectrum (numpy rfftn, unscaled) on the lattice's frequencies (each bin's signed frequency along
// the three axes, cycles per length unit) and the frequency radius |k| of each bin. Cost: one FFT of the lattice.
ops::OperationArrays latticeForward(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  ls::Counts counts{};
  ls::Spacing spacing{};
  latticeAt(parameters, "x", "lattice_fourier", counts, spacing);
  const auto values = ops::realsOf(reads.at("x/values"), "the field");
  if (static_cast<std::int64_t>(values.size()) != ls::voxels(counts))
    refuse("lattice_fourier", "`field` has " + std::to_string(values.size()) + " values, one real channel on the " + std::to_string(ls::voxels(counts)) + " voxels is read");
  std::vector<ls::cd> spectrum = ls::forward(values, counts);
  const std::int64_t bins = ls::bins(counts);
  ops::OperationArrays out;
  out["frequencies/positions"] = ops::OperationArray::of(ls::frequencyPositions(counts, spacing), {bins, 3});
  out["radius/values"] = ops::OperationArray::of(ls::frequencyRadius(counts, spacing), {bins});
  out["spectrum/values"] = ops::OperationArray::of(std::move(spectrum), {bins});
  return out;
}

// the counts of the lattice a finer read is on: `read_shape` when the step states it, the volume's own otherwise; refused when fewer than the volume's
ls::Counts readCounts(const ops::OperationParameters& parameters, const ls::Counts& counts, const std::string& operation) {
  ls::Counts read = counts;
  if (!ops::hasParameter(parameters, "read_shape")) return read;
  const auto& n = ops::numbersOf(parameters, "read_shape");
  for (std::size_t k = 0; k < 3; ++k) {
    if (n[k] < 1 || n[k] != std::floor(n[k])) refuse(operation, "`read_shape` holds whole numbers of at least 1");
    read[k] = static_cast<std::int64_t>(n[k]);
  }
  return read;
}

// the transform of the finer lattice: the same first point, the step the source's times its count over the read count along each axis
void givesFinerLattice(const ops::OperationParameters& parameters, const ls::Counts& counts, const ls::Counts& read, ops::OperationArrays& out) {
  std::vector<double> transform = ops::numbersOf(parameters, "volume_voxel_to_mm");
  for (std::size_t c = 0; c < 3; ++c)
    for (std::size_t r = 0; r < 3; ++r) transform[4 * r + c] *= static_cast<double>(counts[c]) / static_cast<double>(read[c]);
  out["lattice/voxel_to_mm"] = ops::OperationArray::of(std::move(transform), {16});
}

// L-B01 inverse: the half spectrum of a lattice -> its real values on the lattice (numpy irfftn), or on a finer lattice of `read_shape` points (the spectrum
// padded with zeros: band-limited interpolation). Cost: one inverse FFT of the read lattice.
ops::OperationArrays latticeInverse(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  ls::Counts counts{};
  ls::Spacing spacing{};
  latticeAt(parameters, "volume", "lattice_fourier", counts, spacing);
  const ops::OperationArray& spectrum = reads.at("spectrum/values");
  if (spectrum.size() != ls::bins(counts))
    refuse("lattice_fourier", "`spectrum` has " + std::to_string(spectrum.size()) + " bins, the half spectrum of the " + std::to_string(counts[0]) + " x " + std::to_string(counts[1]) + " x " + std::to_string(counts[2]) +
                                  " lattice has " + std::to_string(ls::bins(counts)));
  const ls::Counts read = readCounts(parameters, counts, "lattice_fourier");
  std::vector<ls::cd> bins = complexesOf(spectrum, "the spectrum");
  std::vector<double> values = ls::inverse(read == counts ? bins : ls::embed(bins, counts, read), read);
  ops::OperationArrays out;
  const auto voxels = static_cast<std::int64_t>(values.size());
  out["values/values"] = ops::OperationArray::of(std::move(values), {voxels});
  if (ops::hasParameter(parameters, "read_shape")) givesFinerLattice(parameters, counts, read, out);
  return out;
}

// the roles of a bank's read of one Riesz order: the band; the even part and the three odd; the six components of the Riesz transform twice
std::vector<std::string> componentRoles(int order) {
  if (order == 0) return {"band"};
  if (order == 1) return {"even", "odd_0", "odd_1", "odd_2"};
  return {"h_00", "h_11", "h_22", "h_01", "h_02", "h_12"};
}

// L-F02 on a lattice's frequency radius: a bank of the shared gain library read at the lattice's points (or a finer lattice's), a level a member, and its
// white-noise gain a level (lattice_spectrum.h, readBank and bandGain). Cost: one inverse FFT a member and component.
ops::OperationArrays readBankOnLattice(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "lattice_bank";
  ls::Counts counts{};
  ls::Spacing spacing{};
  latticeAt(parameters, "volume", op, counts, spacing);
  const ops::OperationArray& spectrum = reads.at("spectrum/values");
  if (spectrum.size() != ls::bins(counts)) refuse(op, "`spectrum` is not the half spectrum of the volume's lattice (" + std::to_string(spectrum.size()) + " bins, " + std::to_string(ls::bins(counts)) + " expected)");
  const double order_stated = ops::numberOf(parameters, "riesz_order");
  if (order_stated < 0 || order_stated > 2) refuse(op, "`riesz_order` is 0, 1 or 2, not " + std::to_string(static_cast<long long>(order_stated)));
  const int order = static_cast<int>(order_stated);
  const ls::Counts read = readCounts(parameters, counts, op);
  ls::BankReading reading;
  try {
    reading = ls::readBank(complexesOf(spectrum, "the spectrum"), counts, spacing, read, bankMembersOf(ops::recordsOf(parameters, "members"), op), order);
  } catch (const std::invalid_argument& e) {
    refuse(op, e.what());
  }
  const std::int64_t voxels = ls::voxels(read), levels = reading.levels;
  ops::OperationArrays out;
  const auto roles = componentRoles(order);
  for (std::size_t c = 0; c < roles.size(); ++c) out[roles[c] + "/values"] = levelArray(std::move(reading.values[c]), voxels, levels);
  std::vector<double> positions(static_cast<std::size_t>(3 * levels), 0.0);
  for (std::int64_t l = 0; l < levels; ++l) positions[static_cast<std::size_t>(3 * l)] = static_cast<double>(l);
  out["levels/positions"] = ops::OperationArray::of(std::move(positions), {levels, 3});
  out["noise_gain/values"] = ops::OperationArray::of(std::move(reading.band_gain), {levels});
  if (ops::hasParameter(parameters, "read_shape")) givesFinerLattice(parameters, counts, read, out);
  return out;
}

// L-F02 on a lattice's spectrum: the spectrum times the product of factors (lattice_spectrum.h, applyGain), each {kind: shape | riesz | derivative |
// inverse_laplacian | box | power | stored}; a stored factor's `gain` is the index of the read list `gains` (a field of one value a bin). Cost: O(bins) a factor.
ops::OperationArrays applyGainOnLattice(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "lattice_gain";
  ls::Counts counts{};
  ls::Spacing spacing{};
  latticeAt(parameters, "volume", op, counts, spacing);
  const ops::OperationArray& spectrum = reads.at("spectrum/values");
  if (spectrum.size() != ls::bins(counts)) refuse(op, "`spectrum` is not the half spectrum of the volume's lattice (" + std::to_string(spectrum.size()) + " bins, " + std::to_string(ls::bins(counts)) + " expected)");
  const ops::OperationRecords& records = ops::recordsOf(parameters, "factors");
  if (records.empty()) refuse(op, "`factors` is a list of at least one {kind, ...}");
  const auto number = [&](const std::map<std::string, ops::OperationEntry>& record, const char* key, const std::string& kind, const char* meaning) {
    const auto it = record.find(key);
    if (it == record.end() || !std::holds_alternative<double>(it->second)) refuse(op, "a " + kind + " factor states its `" + key + "`" + meaning);
    return std::get<double>(it->second);
  };
  std::vector<ls::GainFactor> factors;
  for (const auto& record : records) {
    const auto kind = record.find("kind");
    if (kind == record.end() || !std::holds_alternative<std::string>(kind->second)) refuse(op, "a factor names its `kind`: shape, riesz, derivative, inverse_laplacian, box, power or stored");
    ls::GainFactor g;
    g.kind = std::get<std::string>(kind->second);
    if (g.kind == "shape") {
      g.member = bankMembersOf({record}, op)[0];
    } else if (g.kind == "riesz" || g.kind == "derivative") {
      g.axis = static_cast<int>(number(record, "axis", g.kind, " (0, 1 or 2)"));
    } else if (g.kind == "box") {
      const auto w = record.find("width");
      if (w == record.end() || !std::holds_alternative<std::vector<double>>(w->second) || std::get<std::vector<double>>(w->second).size() != 3)
        refuse(op, "`width` is a list of numbers (no default): the box's widths along the three axes, in the lattice's length unit");
      for (std::size_t k = 0; k < 3; ++k) g.width[k] = std::get<std::vector<double>>(w->second)[k];
    } else if (g.kind == "power") {
      g.exponent = number(record, "exponent", g.kind, ": the power of |k|");
    } else if (g.kind == "stored") {
      const auto index = static_cast<std::int64_t>(number(record, "gain", g.kind, ": the field of one value a bin"));
      const std::string key = "gains_" + std::to_string(index) + "/values";
      if (!reads.count(key)) refuse(op, "a stored factor's gain is no field the step reads");
      const ops::OperationArray& stored = reads.at(key);
      if (stored.dtype.rfind("complex", 0) == 0) g.gain = complexesOf(stored, "a stored gain");
      else
        for (const double r : valuesOf(stored, "a stored gain")) g.gain.emplace_back(r, 0);
    } else if (g.kind != "inverse_laplacian") {
      refuse(op, "no factor '" + g.kind + "' (shape, riesz, derivative, inverse_laplacian, box, power, stored)");
    }
    factors.push_back(std::move(g));
  }
  std::vector<ls::cd> out;
  try {
    out = ls::applyGain(complexesOf(spectrum, "the spectrum"), counts, spacing, factors);
  } catch (const std::invalid_argument& e) {
    refuse(op, e.what());
  }
  const auto n = static_cast<std::int64_t>(out.size());
  ops::OperationArrays gives;
  gives["spectrum/values"] = ops::OperationArray::of(std::move(out), {n});
  return gives;
}

// the six fields of a symmetric 3 x 3 field, or the levels of one field, as [voxels x levels]: the voxels of the lattice `role` lies on, its channels the levels
struct LevelShape {
  std::int64_t voxels = 0, levels = 0;
};
LevelShape levelsOf(const ops::OperationParameters& parameters, const std::string& role, const std::string& operation) {
  ls::Counts counts{};
  ls::Spacing spacing{};
  latticeAt(parameters, role, operation, counts, spacing);
  LevelShape shape;
  shape.voxels = ls::voxels(counts);
  shape.levels = static_cast<std::int64_t>(ops::numberOf(parameters, role + "_channels"));
  return shape;
}
std::vector<double> levelValues(const ops::OperationArrays& reads, const std::string& role, const LevelShape& shape, const std::string& operation) {
  const ops::OperationArray& a = reads.at(role + "/values");
  if (a.size() != shape.voxels * shape.levels)
    refuse(operation, "`" + role + "` holds " + std::to_string(a.size()) + " values, the first input " + std::to_string(shape.voxels) + " voxels of " + std::to_string(shape.levels) + " levels");
  return valuesOf(a, "`" + role + "`");
}

// L-P12: the eigenvalues (descending) and the unit eigenvector of the largest of a symmetric 3 x 3 field at every voxel and level (lattice_pointwise.h)
ops::OperationArrays symmetricEigenOfLevels(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "lattice_symmetric_eigen";
  const LevelShape shape = levelsOf(parameters, "h_00", op);
  std::array<std::vector<double>, 6> h;
  const char* roles[6] = {"h_00", "h_11", "h_22", "h_01", "h_02", "h_12"};
  for (std::size_t c = 0; c < 6; ++c) h[c] = levelValues(reads, roles[c], shape, op);
  const auto e = lp::symmetricEigen(h, shape.voxels * shape.levels);
  ops::OperationArrays out;
  out["largest/values"] = levelArray(e.largest, shape.voxels, shape.levels);
  out["middle/values"] = levelArray(e.middle, shape.voxels, shape.levels);
  out["smallest/values"] = levelArray(e.smallest, shape.voxels, shape.levels);
  for (std::size_t k = 0; k < 3; ++k) {
    std::vector<double> direction(e.largest.size());
    for (std::size_t i = 0; i < direction.size(); ++i) direction[i] = e.direction[3 * i + k];
    out["direction_" + std::to_string(k) + "/values"] = levelArray(std::move(direction), shape.voxels, shape.levels);
  }
  return out;
}

// L-P13: the best level of a bank at every voxel, refined by a parabola between levels (lattice_pointwise.h, argmaxLevels)
ops::OperationArrays argmaxOverLevels(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "lattice_argmax_levels";
  const LevelShape shape = levelsOf(parameters, "score", op);
  const std::vector<double> score = levelValues(reads, "score", shape, op);
  const std::vector<double>& values = ops::numbersOf(parameters, "level_values");
  if (static_cast<std::int64_t>(values.size()) != shape.levels) refuse(op, "`level_values` has " + std::to_string(values.size()) + " values, the score has " + std::to_string(shape.levels) + " levels");
  lp::LevelArgmax r;
  try {
    r = lp::argmaxLevels(score, shape.voxels, values, ops::flagOf(parameters, "logarithmic"));
  } catch (const std::invalid_argument& e) {
    refuse(op, e.what());
  }
  ops::OperationArrays out;
  out["best/values"] = ops::OperationArray::of(std::move(r.best), {shape.voxels});
  out["level/values"] = ops::OperationArray::of(std::move(r.level), {shape.voxels});
  out["index/values"] = ops::OperationArray::of(std::move(r.index), {shape.voxels});
  return out;
}

// L-T02: the monogenic signal of a bank's order-1 read: amplitude, phase and orientation at every voxel and level (lattice_pointwise.h, monogenic)
ops::OperationArrays monogenicOfRieszReads(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "lattice_monogenic";
  const LevelShape shape = levelsOf(parameters, "even", op);
  const std::vector<double> even = levelValues(reads, "even", shape, op);
  std::array<std::vector<double>, 3> odd;
  for (std::size_t d = 0; d < 3; ++d) odd[d] = levelValues(reads, "odd_" + std::to_string(d), shape, op);
  const auto m = lp::monogenic(even, odd, shape.voxels, shape.levels);
  ops::OperationArrays out;
  out["amplitude/values"] = levelArray(m.amplitude, shape.voxels, shape.levels);
  out["phase/values"] = levelArray(m.phase, shape.voxels, shape.levels);
  for (std::size_t d = 0; d < 3; ++d) out["orientation_" + std::to_string(d) + "/values"] = levelArray(m.orientation[d], shape.voxels, shape.levels);
  return out;
}

// L-P02: min(field, level) at every value (lattice_sheets.h, clip)
ops::OperationArrays clipAbove(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "lattice_clip";
  const LevelShape shape = levelsOf(parameters, "field", op);
  ops::OperationArrays out;
  out["clipped/values"] = levelArray(lsh::clip(levelValues(reads, "field", shape, op), ops::numberOf(parameters, "level")), shape.voxels, shape.levels);
  return out;
}

// L-S13: where a thin dark sheet lies: the ridge of the phase congruency of a bank's monogenic reads across the sheet, along the normal of the smoothed structure
// tensor (lattice_sheets.h, sheetPosition); the white-noise gain of each member is read on the SOURCE lattice `noise_volume`, whatever lattice the bank was read on.
ops::OperationArrays sheetPositionOfRieszReads(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "sheet_position";
  const LevelShape shape = levelsOf(parameters, "even", op);
  ls::Counts read_counts{}, source_counts{};
  ls::Spacing read_spacing{}, source_spacing{};
  latticeAt(parameters, "even", op, read_counts, read_spacing);
  latticeAt(parameters, "noise_volume", op, source_counts, source_spacing);
  const std::vector<double> even = levelValues(reads, "even", shape, op);
  std::array<std::vector<double>, 3> odd;
  for (std::size_t d = 0; d < 3; ++d) odd[d] = levelValues(reads, "odd_" + std::to_string(d), shape, op);
  const std::vector<ls::BankMember> members = bankMembersOf(ops::recordsOf(parameters, "members"), op);
  if (static_cast<std::int64_t>(members.size()) != shape.levels) refuse(op, "`members` has " + std::to_string(members.size()) + " members, the reads have " + std::to_string(shape.levels) + " levels");
  std::vector<double> gains;
  for (const auto& m : members) gains.push_back(ls::bandGain(m, source_counts, source_spacing));
  lsh::SheetPositionOptions options;
  options.noise_sigma = ops::numberOf(parameters, "noise_sigma");
  options.noise_multiple = ops::numberOf(parameters, "noise_multiple");
  options.regularisation = ops::numberOf(parameters, "regularisation");
  options.energy_tie_break = ops::numberOf(parameters, "energy_tie_break");
  options.structure_sigma = ops::numberOf(parameters, "structure_sigma");
  options.suppression_step = ops::numberOf(parameters, "suppression_step");
  options.congruency_threshold = ops::numberOf(parameters, "congruency_threshold");
  lsh::SheetPosition r;
  try {
    r = lsh::sheetPosition(even, odd, gains, shape.levels, read_counts, read_spacing, options);
  } catch (const std::invalid_argument& e) {
    refuse(op, e.what());
  }
  ops::OperationArrays out;
  out["congruency/values"] = ops::OperationArray::of(std::move(r.congruency), {shape.voxels});
  out["score/values"] = ops::OperationArray::of(std::move(r.score), {shape.voxels});
  out["position/values"] = ops::OperationArray::of(std::move(r.position), {shape.voxels});
  for (std::size_t d = 0; d < 3; ++d) out["normal_" + std::to_string(d) + "/values"] = ops::OperationArray::of(std::move(r.normal[d]), {shape.voxels});
  return out;
}

// L-ME20: the width of a sheet at its position from its mass at one fixed scale (lattice_sheets.h, sheetWidth)
ops::OperationArrays sheetWidthAtPosition(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "sheet_width";
  const LevelShape shape = levelsOf(parameters, "position", op);
  if (shape.levels != 1) refuse(op, "every input is one value a voxel");
  ls::Counts counts{};
  ls::Spacing spacing{};
  latticeAt(parameters, "position", op, counts, spacing);
  const std::vector<double> position = levelValues(reads, "position", shape, op);
  std::array<std::vector<double>, 3> normal;
  for (std::size_t d = 0; d < 3; ++d) normal[d] = levelValues(reads, "normal_" + std::to_string(d), shape, op);
  const std::vector<double> largest = levelValues(reads, "largest", shape, op), lowpass = levelValues(reads, "lowpass", shape, op);
  lsh::SheetWidthOptions options;
  options.reference_sigma = ops::numberOf(parameters, "reference_sigma");
  options.blur_sigma = ops::numberOf(parameters, "blur_sigma");
  options.outside_ratio = ops::numberOf(parameters, "outside_ratio");
  options.probe_distance = ops::numberOf(parameters, "probe_distance");
  options.minimum_contrast = ops::numberOf(parameters, "minimum_contrast");
  options.lookup_points = static_cast<std::int64_t>(ops::numberOf(parameters, "lookup_points"));
  std::vector<std::int32_t> flags(position.size());
  for (std::size_t v = 0; v < position.size(); ++v) flags[v] = position[v] > 0.5 ? 1 : 0;
  std::vector<double> width;
  try {
    width = lsh::sheetWidth(flags, normal, largest, lowpass, counts, spacing, options);
  } catch (const std::invalid_argument& e) {
    refuse(op, e.what());
  }
  ops::OperationArrays out;
  out["width/values"] = ops::OperationArray::of(std::move(width), {shape.voxels});
  return out;
}


// an axis-aligned lattice's origin and spacing from a read volume's attributes (its voxel-to-mm: the spacing on the diagonal, the origin in the last column)
void axisAlignedOf(const ops::OperationParameters& parameters, const std::string& role, const std::string& operation, ls::Counts& counts, lattice_fill::Triple& origin, lattice_fill::Triple& spacing) {
  if (!ops::hasParameter(parameters, role + "_shape") || !ops::hasParameter(parameters, role + "_voxel_to_mm")) refuse(operation, "`" + role + "` lies on no lattice (a volume manifold)");
  const std::vector<double>& shape = ops::numbersOf(parameters, role + "_shape");
  const std::vector<double>& transform = ops::numbersOf(parameters, role + "_voxel_to_mm");
  if (shape.size() != 3 || transform.size() != 16) refuse(operation, "`" + role + "` is a lattice of three axes with its voxel-to-mm transform");
  for (int a = 0; a < 3; ++a) {
    for (int c = 0; c < 3; ++c)
      if (a != c && transform[static_cast<std::size_t>(4 * a + c)] != 0) refuse(operation, "the volume '" + role + "' is not axis-aligned (its voxel-to-mm has off-diagonal terms)");
    if (!(transform[static_cast<std::size_t>(5 * a)] > 0)) refuse(operation, "the volume's voxel-to-mm has a diagonal term not above 0");
    counts[static_cast<std::size_t>(a)] = static_cast<std::int64_t>(shape[static_cast<std::size_t>(a)]);
    spacing[static_cast<std::size_t>(a)] = transform[static_cast<std::size_t>(5 * a)];
    origin[static_cast<std::size_t>(a)] = transform[static_cast<std::size_t>(4 * a + 3)];
  }
}

// the closed surfaces the list `surfaces` holds, as the fill's meshes
std::vector<lattice_fill::Mesh> surfacesRead(const ops::OperationArrays& reads, const ops::OperationParameters& parameters, const std::string& operation) {
  const auto n = static_cast<std::int64_t>(ops::numberOf(parameters, "surfaces_count"));
  std::vector<lattice_fill::Mesh> meshes(static_cast<std::size_t>(n));
  for (std::int64_t k = 0; k < n; ++k) {
    const std::string role = "surfaces_" + std::to_string(k);
    if (!reads.count(role + "/positions") || !reads.count(role + "/faces")) refuse(operation, "`surfaces` are surfaces of triangles (positions and faces)");
    meshes[static_cast<std::size_t>(k)].positions = ops::realsOf(reads.at(role + "/positions"), "a surface's positions");
    const auto faces = ops::integersOf(reads.at(role + "/faces"), "a surface's faces");
    meshes[static_cast<std::size_t>(k)].faces.assign(faces.begin(), faces.end());
  }
  return meshes;
}

// L-M35: each cube's fraction inside each closed surface of a list, by supersampled scanlines (lattice_fill.h, insideFractions): a field on the volume's 3-cells a surface.
// Cost: one scan of the sub-points a surface.
ops::OperationArrays insideFractionsOnLattice(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "lattice_fill";
  ls::Counts counts{};
  lattice_fill::Triple origin{}, spacing{};
  axisAlignedOf(parameters, "volume", op, counts, origin, spacing);
  const double s = ops::numberOf(parameters, "supersampling");
  if (s < 1 || s != std::floor(s)) refuse(op, "`supersampling` is a whole number of at least 1");
  const std::vector<lattice_fill::Mesh> meshes = surfacesRead(reads, parameters, op);
  ops::OperationArrays out;
  const std::int64_t cubes = (counts[0] - 1) * (counts[1] - 1) * (counts[2] - 1);
  for (std::size_t k = 0; k < meshes.size(); ++k) {
    try {
      out["inside_" + std::to_string(k) + "/values"] = ops::OperationArray::of(lattice_fill::insideFractions(counts, origin, spacing, meshes[k].positions, meshes[k].faces, static_cast<int>(s)), {cubes});
    } catch (const std::invalid_argument& e) {
      refuse(op, e.what());
    }
  }
  return out;
}

// L-M45: the conforming tetrahedral mesh cut from a lattice at nested closed surfaces (lattice_tetrahedra.h, cutLattice): the mesh, the region each tetrahedron lies in and
// its dihedral angles (least, greatest), degrees; the counts of the cut as its answer. Cost: the cut of the lattice's cubes.
ops::OperationArrays cutLatticeToTetrahedra(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "lattice_tetrahedra";
  ls::Counts counts{};
  lattice_fill::Triple origin{}, spacing{};
  axisAlignedOf(parameters, "volume", op, counts, origin, spacing);
  const double snap = ops::numberOf(parameters, "snap");
  if (!(snap >= 0 && snap < 0.5)) refuse(op, "`snap` is a fraction of the spacing in [0, 0.5)");
  const std::string& outside = ops::textOf(parameters, "outside");
  if (outside != "keep" && outside != "drop") refuse(op, "`outside` is one of keep, drop, not " + outside);
  const std::vector<lattice_fill::Mesh> meshes = surfacesRead(reads, parameters, op);
  if (ops::hasParameter(parameters, "region_names") && ops::textsOf(parameters, "region_names").size() != meshes.size() + 1)
    refuse(op, "`region_names` names each region, inside the first surface first and the outside last (" + std::to_string(meshes.size() + 1) + " names)");
  lattice_tetrahedra::CutMesh cut;
  try {
    cut = lattice_tetrahedra::cutLattice(counts, origin, spacing, meshes, snap, outside == "keep");
  } catch (const std::invalid_argument& e) {
    refuse(op, e.what());
  }
  const auto angles = lattice_tetrahedra::dihedralAngles(cut.positions, cut.tetrahedra);
  const auto n = static_cast<std::int64_t>(cut.positions.size() / 3), m = static_cast<std::int64_t>(cut.tetrahedra.size() / 4);
  std::vector<double> quality(2 * static_cast<std::size_t>(m));
  for (std::size_t t = 0; t < static_cast<std::size_t>(m); ++t) {
    quality[2 * t] = angles.least[t];
    quality[2 * t + 1] = angles.greatest[t];
  }
  ops::OperationArrays out;
  out["mesh/positions"] = ops::OperationArray::of(std::move(cut.positions), {n, 3});
  out["mesh/volumes"] = ops::OperationArray::of(std::move(cut.tetrahedra), {m, 4});
  out["tissue/values"] = ops::OperationArray::of(std::move(cut.region), {m});
  out["quality/values"] = ops::OperationArray::of(std::move(quality), {m, 2});
  out["answer/cut"] = ops::OperationArray::of(
      std::vector<double>{static_cast<double>(cut.snapped), static_cast<double>(cut.snaps_refused), static_cast<double>(cut.cut_vertices), static_cast<double>(cut.cut_tetrahedra)}, {4});
  return out;
}

// L-M23 sphereThroughPoints: THE SPHERE THE POINTS LIE ON (optimisation/sphere_fit.h, fitSphere): `points` [n x 3], at least 4; the cost geometric (the distances
// to the sphere) or algebraic (closed form). Gives no object: its answer is the radius, the centre and the root mean square distance of the points to the sphere,
// in the points' unit. Cost: O(n) a cost evaluation.
ops::OperationArrays sphereThroughPoints(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "sphere through points: ";
  const std::string& cost = ops::textOf(parameters, "cost");
  if (cost != "geometric" && cost != "algebraic") throw std::invalid_argument(op + "`cost` is \"geometric\" (the distances to the sphere) or \"algebraic\" (closed form), not \"" + cost + "\"");
  const std::vector<double> p = ops::realsOf(reads.at("points/positions"), "the points' positions");
  if (p.size() % 3 != 0) throw std::invalid_argument(op + "positions are [n x 3]");
  const auto n = static_cast<Eigen::Index>(p.size() / 3);
  if (n < 4) throw std::invalid_argument(op + "the points are " + std::to_string(n) + ": a sphere is fitted to at least 4");
  const Eigen::MatrixXd x = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>>(p.data(), n, 3);
  optimisation::SphereFitOptions options;
  options.cost = cost == "algebraic" ? optimisation::SphereCost::Algebraic : optimisation::SphereCost::Geometric;
  const optimisation::Sphere sphere = optimisation::fitSphere(x, Eigen::VectorXd(), options);
  const double rms = std::sqrt(((x.rowwise() - sphere.centre.transpose()).rowwise().norm().array() - sphere.radius).square().mean());
  ops::OperationArrays out;
  out["answer/radius"] = ops::OperationArray::of(std::vector<double>{sphere.radius}, {1});
  out["answer/centre"] = ops::OperationArray::of(std::vector<double>{sphere.centre[0], sphere.centre[1], sphere.centre[2]}, {3});
  out["answer/rms_distance"] = ops::OperationArray::of(std::vector<double>{rms}, {1});
  return out;
}

// the faces of a surface as the int32 array the geometry functions read
std::vector<std::int32_t> faceIndices(const ops::OperationArray& faces, const std::string& what) {
  std::vector<std::int32_t> out;
  for (const auto i : ops::integersOf(faces, what)) out.push_back(static_cast<std::int32_t>(i));
  return out;
}

// L-DR01 restrictToGeodesicPath (with L-M14's read at the path's points): the field on the product of a surface and a line, restricted to the geodesic path
// between two vertices, and the speed of the pattern along it (space_time_views.h). `field/values` [n x T] the surface fastest, real or complex; `surface` the
// field's first factor, `line_cells`, `line_spacing` its second. Gives the path's points [N x 3], their arc length [N], the restricted field [N x T] (the path
// points fastest) and a record of one point with the speed. Cost: one read of the field (n T values), O(N T) for the restriction and the speed.
ops::OperationArrays restrictToPath(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "restrict_to_path: ";
  const std::vector<double> positions = ops::realsOf(reads.at("surface/positions"), "the surface's positions");
  const std::vector<std::int32_t> faces = faceIndices(reads.at("surface/faces"), "the surface's faces");
  const auto vertices = static_cast<std::int64_t>(positions.size() / 3);
  const auto& line_cells = ops::numbersOf(parameters, "line_cells");
  const double line_spacing = ops::numberOf(parameters, "line_spacing");
  if (line_cells.empty() || !(line_cells[0] >= 1))
    throw std::invalid_argument(op + "`field` lies on a product of a surface and a line (the line's count of points and its spacing are stated)");
  const auto count = static_cast<std::int64_t>(line_cells[0]);
  const ops::OperationArray& values = reads.at("field/values");
  if (values.size() != vertices * count)
    throw std::invalid_argument(op + "`field` holds " + std::to_string(values.size()) + " values; [" + std::to_string(vertices) + " x " + std::to_string(count) + "] are read, the surface fastest");
  const bool complex = values.dtype == "complex128" || values.dtype == "complex64";
  std::vector<std::complex<double>> converted;   // a complex128 field is read in place
  const std::complex<double>* read_values = static_cast<const std::complex<double>*>(values.data);
  if (values.dtype != "complex128") {
    converted.resize(static_cast<std::size_t>(values.size()));
    if (values.dtype == "complex64") {
      const auto* narrow = static_cast<const std::complex<float>*>(values.data);
      for (std::size_t k = 0; k < converted.size(); ++k) converted[k] = std::complex<double>(narrow[k]);
    } else {
      const std::vector<double> real = ops::realsOf(values, "the field");
      for (std::size_t k = 0; k < converted.size(); ++k) converted[k] = real[k];
    }
    read_values = converted.data();
  }
  const PathRestriction path = restrictToGeodesicPath(positions.data(), static_cast<int>(vertices), faces.data(), static_cast<int>(faces.size() / 3), static_cast<std::int64_t>(ops::numberOf(parameters, "from")),
                                                      static_cast<std::int64_t>(ops::numberOf(parameters, "to")), ops::numberOf(parameters, "spacing"), read_values, complex, count, line_spacing,
                                                      ops::textOf(parameters, "part"));
  const auto points = static_cast<std::int64_t>(path.arclength.size());
  ops::OperationArrays out;
  out["path/positions"] = ops::OperationArray::of(std::vector<double>(path.positions), {points, 3});
  out["arclength/values"] = ops::OperationArray::of(std::vector<double>(path.arclength), {points});
  out["restricted/values"] = ops::OperationArray::of(std::vector<double>(path.shown), {points * count});
  out["record/positions"] = ops::OperationArray::of(std::vector<double>{0, 0, 0}, {1, 3});
  out["speed/values"] = ops::OperationArray::of(std::vector<double>{path.speed}, {1});
  return out;
}

// L-M21 logMapChart: the local chart of a surface about a vertex, (r cos theta, r sin theta) of each vertex's geodesic polar coordinates [n x 2] (space_time_views.h)
ops::OperationArrays logMapAbout(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::vector<double> positions = ops::realsOf(reads.at("surface/positions"), "the surface's positions");
  const std::vector<std::int32_t> faces = faceIndices(reads.at("surface/faces"), "the surface's faces");
  const std::string& mesh = ops::textOf(parameters, "mesh");
  if (mesh != "intrinsic" && mesh != "embedded") throw std::invalid_argument("log_map: `mesh` is intrinsic or embedded (it has no default)");
  const auto vertices = static_cast<std::int64_t>(positions.size() / 3);
  ops::OperationArrays out;
  out["chart/values"] = ops::OperationArray::of(logMapChart(positions.data(), static_cast<int>(vertices), faces.data(), static_cast<int>(faces.size() / 3),
                                                               static_cast<std::int64_t>(ops::numberOf(parameters, "centre")), mesh == "intrinsic"),
                                                  {vertices, 2});
  return out;
}

// L-M23 carryByTransition (positions) with L-M25 (a field on a lattice): what lies in a transition's FROM volume carried into its TO volume. `transition/values` one
// affine [3 x 4] (to millimetres = A from millimetres + t). Each surface of the list `surfaces`: its vertices through the affine (transformPoints), the faces kept.
// The field `source` on the from lattice: read at every voxel of the to lattice through one composed affine (to voxel, to millimetres, the inverse of the affine,
// from voxel) with `interpolation` ("nearest" or "trilinear": no default) and `fill` (0) outside the from lattice; with `level` the values at or above it are 1, the
// others 0. The lattices' counts and transforms are the reads' attributes (`source_shape`, `source_voxel_to_mm`, `to_shape`, `to_voxel_to_mm`). Cost: one pass over the
// vertices; one read of the field at each voxel of the to lattice.
ops::OperationArrays carryByTransition(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "carry_by_transition: ";
  const std::vector<double> affine = ops::realsOf(reads.at("transition/values"), "the transition");
  if (affine.size() != 12) throw std::invalid_argument(op + "`transition` holds " + std::to_string(affine.size()) + " values, not one affine [3 x 4]");
  const auto surfaces = static_cast<std::int64_t>(ops::numberOf(parameters, "surfaces_count"));
  const bool carries_field = reads.count("source/values") != 0;
  if (surfaces == 0 && !carries_field) throw std::invalid_argument(op + "nothing to carry: give `surfaces`, `field` or both");
  if (!carries_field)
    for (const char* key : {"interpolation", "level", "fill"})
      if (ops::hasParameter(parameters, key)) throw std::invalid_argument(op + "`" + key + "` reads a field: give `field`, or leave `" + key + "` out");
  ops::OperationArrays out;
  const std::string from_frame = ops::hasParameter(parameters, "from_frame") ? ops::textOf(parameters, "from_frame") : std::string();
  for (std::int64_t k = 0; k < surfaces; ++k) {   // L-M23: each vertex through the affine, the faces kept
    const std::string role = "surfaces_" + std::to_string(k);
    const std::string own = ops::hasParameter(parameters, role + "_frame") ? ops::textOf(parameters, role + "_frame") : std::string();
    if (!own.empty() && !from_frame.empty() && own != from_frame)
      throw std::invalid_argument(op + "`" + role + "` lies in " + own + ", not in the transition's from system " + from_frame);
    std::vector<double> carried = transformPoints(ops::realsOf(reads.at(role + "/positions"), "the surface's positions"), affine, 3);
    const auto vertices = static_cast<std::int64_t>(carried.size() / 3);
    out["surface_" + std::to_string(k) + "/positions"] = ops::OperationArray::of(std::move(carried), {vertices, 3});
  }
  if (!carries_field) return out;
  if (!ops::hasParameter(parameters, "interpolation") || (ops::textOf(parameters, "interpolation") != "nearest" && ops::textOf(parameters, "interpolation") != "trilinear"))
    throw std::invalid_argument(op + "`interpolation` is \"nearest\" or \"trilinear\" (it has no default)");
  const double fill = ops::hasParameter(parameters, "fill") ? ops::numberOf(parameters, "fill") : 0.0;
  if (!std::isfinite(fill)) throw std::invalid_argument(op + "`fill` is a finite value");
  const bool leveled = ops::hasParameter(parameters, "level");
  const double level = leveled ? ops::numberOf(parameters, "level") : 0.0;
  if (leveled && !std::isfinite(level)) throw std::invalid_argument(op + "`level` is a finite value");
  const auto counts_of = [&](const std::string& role) {
    const auto& shape = ops::numbersOf(parameters, role + "_shape");
    if (shape.size() != 3) throw std::invalid_argument(op + "the volume '" + role + "' states no shape");
    return std::array<std::int64_t, 3>{static_cast<std::int64_t>(shape[0]), static_cast<std::int64_t>(shape[1]), static_cast<std::int64_t>(shape[2])};
  };
  const auto transform_of = [&](const std::string& role) {
    const auto& flat = ops::numbersOf(parameters, role + "_voxel_to_mm");
    if (flat.size() != 16) throw std::invalid_argument(op + "the volume '" + role + "' states no voxel_to_mm");
    Eigen::Matrix4d m;
    for (int r = 0; r < 4; ++r)
      for (int c = 0; c < 4; ++c) m(r, c) = flat[static_cast<std::size_t>(4 * r + c)];
    return m;
  };
  const auto source_counts = counts_of("source"), target_counts = counts_of("to");
  Eigen::Matrix4d to_mm = Eigen::Matrix4d::Identity();
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 4; ++c) to_mm(r, c) = affine[static_cast<std::size_t>(4 * r + c)];
  const Eigen::Matrix4d composed = transform_of("source").inverse() * to_mm.inverse() * transform_of("to");
  std::array<double, 16> target_to_source{};
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) target_to_source[static_cast<std::size_t>(4 * r + c)] = composed(r, c);
  const bool nearest = ops::textOf(parameters, "interpolation") == "nearest";
  std::vector<double> values = lattice::resample(ops::realsOf(reads.at("source/values"), "the field"), source_counts, target_counts, target_to_source,
                                                 nearest ? lattice::Interpolation::nearest : lattice::Interpolation::trilinear, lattice::Outside::fill, fill);
  if (leveled)   // at or above the level: 1, else 0 (a mask)
    for (double& x : values) x = x >= level ? 1.0 : 0.0;
  const auto cells = static_cast<std::int64_t>(values.size());
  out["field/values"] = ops::OperationArray::of(std::move(values), {cells});
  return out;
}

// wire-geometry. L-M07 pointSetMesh: the triangles of a point set on a cap, every point a vertex (point_set_mesh.h): the points projected about the pole, the planar
// Delaunay, the long triangles cut, pinches and holes repaired, each triangle turned outward or left as triangulated. Refused when a point is in no triangle. Gives the
// faces, and the mesh's topology and what the repair did as an answer.
ops::OperationArrays meshOfPointSet(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "point_set_mesh";
  const auto& points = reads.at("points/positions");
  if (points.shape.size() != 2 || points.shape[1] != 3) refuse(op, "the points are not [n x 3]");
  pointset::PointSetMeshOptions options;
  options.cut = ops::numberOf(parameters, "cut");
  if (!(options.cut > 0)) refuse(op, "cut is a positive multiple of the median edge");
  const auto& pole = ops::numbersOf(parameters, "pole");
  if (pole.size() != 3) refuse(op, "pole is a direction [x, y, z]");
  for (std::size_t k = 0; k < 3; ++k) options.pole[k] = pole[k];
  const std::string& orientation = ops::textOf(parameters, "orientation");
  if (orientation != "outward" && orientation != "as_triangulated") refuse(op, "orientation is outward or as_triangulated, not '" + orientation + "'");
  options.orientation = orientation == "outward" ? pointset::Orientation::outward : pointset::Orientation::as_triangulated;
  options.repair_passes = static_cast<int>(ops::numberOf(parameters, "repair_passes"));
  if (options.repair_passes < 1) refuse(op, "repair_passes is a whole number of at least 1");
  pointset::PointSetMesh mesh;
  try {
    mesh = pointset::pointSetMesh(ops::realsOf(points, "`points`"), options);
  } catch (const std::invalid_argument& e) {
    refuse(op, e.what());
  }
  if (!mesh.points_without_face.empty())
    refuse(op, std::to_string(mesh.points_without_face.size()) + " point(s) are in no triangle (the first: " + std::to_string(mesh.points_without_face.front()) + "): a larger cut, or another pole, keeps them");
  const auto triangles = static_cast<std::int64_t>(mesh.faces.size() / 3);
  ops::OperationArrays out;
  out["surface/faces"] = ops::OperationArray::of(std::move(mesh.faces), {triangles, 3});
  const auto number = [&](const char* name, double value) { out[std::string("answer/") + name] = ops::OperationArray::of(std::vector<double>{value}, {1}); };
  number("median_edge", mesh.median_edge);
  number("delaunay_triangles", static_cast<double>(mesh.delaunay_triangles));
  number("cut_triangles", static_cast<double>(mesh.cut_triangles));
  number("pinches_closed", static_cast<double>(mesh.pinches_closed));
  number("fans_dropped", static_cast<double>(mesh.fans_dropped));
  number("hole_triangles", static_cast<double>(mesh.hole_triangles));
  number("edges", static_cast<double>(mesh.edges));
  number("boundary_loops", static_cast<double>(mesh.boundary_loops));
  number("euler_characteristic", static_cast<double>(mesh.euler_characteristic));
  return out;
}

void bindOne(const char* id, const char* function, ops::OperationArrays (*call)(const ops::OperationArrays&, const ops::OperationParameters&)) {
  auto callable = std::make_shared<ops::ArrayCallable>();
  callable->call = call;
  ops::bindOperationCallable(id, "C++", function, std::move(callable));
}

}  // namespace

void bindGeometryImplementations() {
  static std::once_flag once;
  std::call_once(once, [] {
    bindOne("L-M26", "triangulated_lattice", triangulatedLattice);
    bindOne("L-M27", "icosahedral_subdivision", icosahedralSubdivision);
    bindOne("L-B01", "forward", latticeForward);
    bindOne("L-B01", "inverse", latticeInverse);
    bindOne("L-F02", "readBankOnLattice", readBankOnLattice);
    bindOne("L-F02", "applyGainOnLattice", applyGainOnLattice);
    bindOne("L-P12", "symmetricEigenOfLevels", symmetricEigenOfLevels);
    bindOne("L-P13", "argmaxOverLevels", argmaxOverLevels);
    bindOne("L-T02", "monogenicOfRieszReads", monogenicOfRieszReads);
    bindOne("L-P02", "clipAbove", clipAbove);
    bindOne("L-S13", "sheetPositionOfRieszReads", sheetPositionOfRieszReads);
    bindOne("L-ME20", "sheetWidthAtPosition", sheetWidthAtPosition);
    bindOne("L-M35", "insideFractionsOnLattice", insideFractionsOnLattice);
    bindOne("L-M45", "cutLatticeToTetrahedra", cutLatticeToTetrahedra);
    bindOne("L-M23", "sphereThroughPoints", sphereThroughPoints);
    bindOne("L-DR01", "restrictToGeodesicPath", restrictToPath);
    bindOne("L-M21", "logMapChart", logMapAbout);
    bindOne("L-M23", "carryByTransition", carryByTransition);
    bindOne("L-M07", "pointSetMesh", meshOfPointSet);
  });
}

}  // namespace nxr::geometry
