// nxr::grid — the grids and selections toolbox's implementations run as steps (nxr/grids/operation_implementations.h).
#include "nxr/grids/operation_implementations.h"

#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
#include "nxr/grids/combine.h"
#include "nxr/grids/congruence_norms.h"
#include "nxr/grids/levels.h"
#include "nxr/grids/roll_up.h"
#include "nxr/statistics/sign_flip.h"
#include "nxr/linear_algebra/algebra.h"
#include "nxr/linear_algebra/crossspectral_decomposition.h"
#include "nxr/signal/crossspectral.h"
#include "nxr/grids/measures.h"
#include "nxr/grids/reduce.h"

namespace nxr::grid {

namespace {

namespace ops = nxr::operators;

[[noreturn]] void refuse(const std::string& operation, const std::string& why) { throw std::invalid_argument(operation + ": " + why); }

// the codes of a labelling as doubles: an integer or a real array
std::vector<double> codesOf(const ops::OperationArray& a) {
  if (a.dtype == "int32" || a.dtype == "int64") {
    const auto v = ops::integersOf(a, "`labelling`");
    return std::vector<double>(v.begin(), v.end());
  }
  return ops::realsOf(a, "`labelling`");
}

// L-M15: a value for each cell from the code of the part it lies in (grids/levels.h, expandByCode): cell c takes values[codes[c]]; NaN for code -1. Cost: O(cells).
ops::OperationArrays expandByLabelling(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "expand_labelling";
  const std::vector<double> codes = codesOf(reads.at("labelling/values"));
  const std::vector<double>& values = ops::numbersOf(parameters, "values");
  if (values.empty()) refuse(op, "`values` is a list of numbers (no default): one value a code of the labelling, code 0 first");
  ops::OperationArrays out;
  try {
    std::vector<double> expanded = expandByCode(codes, values);
    const auto n = static_cast<std::int64_t>(expanded.size());
    out["values/values"] = ops::OperationArray::of(std::move(expanded), {n});
  } catch (const std::invalid_argument& e) {
    refuse(op, e.what());
  }
  return out;
}

// L-S06 intersection_of (lane grid-loop: a step reads and gives selections): the cells two picks of the same manifold share, a pick of its cells
ops::OperationArrays intersectionOfPicks(const ops::OperationArrays& reads, const ops::OperationParameters&) {
  const auto pick = [&](const char* role) {
    nxr::selection::Selection s;
    s.type = nxr::selection::Type::indices;
    for (const auto c : ops::integersOf(reads.at(std::string(role) + "/values"), std::string("the cells of `") + role + "`")) s.indices.push_back(static_cast<std::int32_t>(c));
    return s;
  };
  const nxr::selection::Selection both = intersection_of(pick("a"), pick("b"));
  std::vector<std::int64_t> cells(both.indices.begin(), both.indices.end());
  const auto n = static_cast<std::int64_t>(cells.size());
  ops::OperationArrays out;
  out["intersection/values"] = ops::OperationArray::of(std::move(cells), {n});
  return out;
}

// lane route-products. L-M14 a volume's slice: its objects are io's, made from the volume's attributes alone (the slice manifold, its two lines, the restriction a
// function form): nothing to compute, no array given
ops::OperationArrays sliceOfVolume(const ops::OperationArrays&, const ops::OperationParameters&) { return {}; }

// lane route-products-2. L-ME06 quadraturePlanesOfBands: THE QUADRATURE PLANES OF A MAP'S BANDS (the functions of nxr/signal/crossspectral.h, linear_algebra's
// hermitianFactor, skewFactor and planes, quadratureEnergy): a band's cross-spectrum S on M x M (the first factor fastest: S(i, j) at i + M j) factored once,
// S = L L^H, then F = K L [rows x rank]: the map's cross-spectrum is never formed. Per band: the quadrature fraction, the rank, the energy of each cell of the map
// (its `orientations` rows summed), the strongest pairs with their sigma, share, rotary sense and power, and the cumulative share. Gives [bands x ...] in C order
// (the product's first factor fastest), NaN in a band's empty slots. Cost a band: O(M^3 + rows M rank).
ops::OperationArrays quadraturePlanesOfBands(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "source_planes";
  const auto& spectrum = reads.at("spectrum/values");
  const auto& kernel_values = reads.at("kernel/values");
  const std::vector<double> kernel_numbers = ops::realsOf(kernel_values, "`kernel`'s values");
  if (kernel_values.shape.size() != 2) refuse(op, "`kernel` is a dense matrix [rows x the spectrum's first factor's cells]");
  const std::int64_t rows = kernel_values.shape[0], sensors = kernel_values.shape[1];
  const auto cells = static_cast<std::int64_t>(std::llround(ops::numbersOf(parameters, "kernel_to_cells").at(0)));
  if (cells < 1 || rows % cells != 0 || (rows / cells != 1 && rows / cells != 3)) refuse(op, "`kernel` has 1 or 3 rows a cell of its `to` (" + std::to_string(rows) + " rows, " + std::to_string(cells) + " cells)");
  const std::int64_t orientations = rows / cells;
  if (spectrum.dtype != "complex128" || spectrum.size() % (sensors * sensors) != 0 || spectrum.size() == 0)
    refuse(op, "`spectrum` is complex on M x M x bands, M = " + std::to_string(sensors) + " the kernel's columns");
  const std::int64_t bands = spectrum.size() / (sensors * sensors);
  const auto pair_count = static_cast<std::int64_t>(std::llround(ops::numberOf(parameters, "pairs")));
  if (pair_count < 1) refuse(op, "at least one pair (`pairs`)");
  const auto* values = static_cast<const std::complex<double>*>(spectrum.data);
  using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const Eigen::MatrixXcd kernel = Eigen::Map<const RowMajor>(kernel_numbers.data(), rows, sensors).cast<std::complex<double>>();
  const double missing = std::numeric_limits<double>::quiet_NaN();
  const std::int64_t pattern_channels = 2 * orientations;
  std::vector<double> energy(static_cast<std::size_t>(bands * cells), 0.0), fraction(static_cast<std::size_t>(bands)), rank(static_cast<std::size_t>(bands)),
      cumulative(static_cast<std::size_t>(bands)), patterns(static_cast<std::size_t>(bands * pair_count * cells * pattern_channels), missing),
      measures(static_cast<std::size_t>(bands * pair_count * 5), missing);
  std::int64_t found = 0;
  for (std::int64_t b = 0; b < bands; ++b) {
    Eigen::MatrixXcd band(sensors, sensors);
    for (std::int64_t j = 0; j < sensors; ++j)
      for (std::int64_t i = 0; i < sensors; ++i) band(i, j) = values[(b * sensors + j) * sensors + i];
    const Eigen::MatrixXcd factor = nxr::core::hermitianFactor(band);
    rank[static_cast<std::size_t>(b)] = static_cast<double>(factor.cols());
    const Eigen::MatrixXcd mapped = kernel * factor;
    fraction[static_cast<std::size_t>(b)] = nxr::spectral::quadratureFractionFromFactor(mapped);
    const Eigen::VectorXd row_energy = nxr::selection::quadratureEnergy(mapped, mapped);
    for (std::int64_t c = 0; c < cells; ++c)
      for (std::int64_t o = 0; o < orientations; ++o) energy[static_cast<std::size_t>(b * cells + c)] += row_energy(orientations * c + o);
    const nxr::core::QuadratureFactor skew = nxr::core::skewFactor(mapped);
    const auto pairs = nxr::spectral::planes(skew, static_cast<int>(pair_count));
    found += static_cast<std::int64_t>(pairs.size());
    for (std::size_t k = 0; k < pairs.size(); ++k) {
      const auto& pair = pairs[k];
      const auto rotary = nxr::spectral::rotaryPower(mapped, pair.p, pair.q);
      const std::size_t slot = static_cast<std::size_t>(b * pair_count) + k;
      const double pair_measures[5] = {pair.sigma, nxr::spectral::lagged_share(skew, {pair}), static_cast<double>(rotary.sense), rotary.positive, rotary.negative};
      for (int m = 0; m < 5; ++m) measures[slot * 5 + static_cast<std::size_t>(m)] = pair_measures[m];
      for (std::int64_t c = 0; c < cells; ++c)
        for (std::int64_t o = 0; o < orientations; ++o) {
          const std::size_t at = (slot * static_cast<std::size_t>(cells) + static_cast<std::size_t>(c)) * static_cast<std::size_t>(pattern_channels) + static_cast<std::size_t>(o);
          patterns[at] = pair.p(orientations * c + o);
          patterns[at + static_cast<std::size_t>(orientations)] = pair.q(orientations * c + o);
        }
    }
    cumulative[static_cast<std::size_t>(b)] = nxr::spectral::lagged_share(skew, pairs);
  }
  if (found == 0) refuse(op, "the cross-spectrum has no quadrature pair in any band (no imaginary part beyond rounding): nothing travels or turns in it");
  ops::OperationArrays out;
  out["energy/values"] = ops::OperationArray::of(std::move(energy), {bands * cells});
  out["fraction/values"] = ops::OperationArray::of(std::move(fraction), {bands});
  out["rank/values"] = ops::OperationArray::of(std::move(rank), {bands});
  out["cumulative_share/values"] = ops::OperationArray::of(std::move(cumulative), {bands});
  out["pairs/values"] = ops::OperationArray::of(std::move(patterns), {bands * pair_count * cells, pattern_channels});
  out["pair_measures/values"] = ops::OperationArray::of(std::move(measures), {bands * pair_count, 5});
  return out;
}

// lane route-products-2. L-ME26 signFlipOfCells: THE SIGN-FLIP CONSISTENCY OF STORED TIME CELLS (nxr/statistics/sign_flip.h): `cells` [groups x tiles x elements x
// channels] (C order: the product elements x tiles x groups, the channels innermost); each group's tiles rolled up to its own cells (coarser_groups of the tiling
// counted from tile 0; whole cells on the line only), the stated channels taken, the signs drawn in the groups' order from one generator, then the test.
// Cost a group: O(cells x elements x channels x patterns).
ops::OperationArrays signFlipOfCells(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "sign_flip_consistency";
  const std::vector<double>& counts = ops::numbersOf(parameters, "cells_factor_cells");
  const std::vector<double>& spacing = ops::numbersOf(parameters, "cells_factor_spacing");
  const std::vector<double>& origin = ops::numbersOf(parameters, "cells_factor_origin");
  if (counts.size() != 3 || !(spacing.at(1) > 0)) refuse(op, "`cells` lies on elements x tiles x groups, its second factor a line of tiles");
  const auto elements = static_cast<std::int64_t>(counts[0]), held = static_cast<std::int64_t>(counts[1]), groups = static_cast<std::int64_t>(counts[2]);
  const double offset = origin.at(1) / spacing[1];
  if (std::abs(offset - std::round(offset)) > 1e-9 || offset < 0) refuse(op, "the tiles' line starts a whole number of tiles from 0 (its origin over its spacing), not " + std::to_string(offset));
  const auto first = static_cast<std::int64_t>(std::llround(offset));
  const std::vector<double> values = ops::realsOf(reads.at("cells/values"), "`cells`");
  const std::int64_t channel_count = static_cast<std::int64_t>(values.size()) / std::max<std::int64_t>(1, groups * held * elements);
  if (channel_count * groups * held * elements != static_cast<std::int64_t>(values.size())) refuse(op, "`cells`' values are not [groups x tiles x elements x channels]");
  const std::vector<std::int64_t> levels = ops::integersOf(reads.at("cell_levels/values"), "`cell_levels`");
  std::vector<std::int64_t> picked;
  for (const double c : ops::numbersOf(parameters, "channels")) {
    if (c < 0 || c >= static_cast<double>(channel_count) || c != std::floor(c)) refuse(op, "a channel tested is a whole number below " + std::to_string(channel_count));
    picked.push_back(static_cast<std::int64_t>(c));
  }
  const auto components = static_cast<int>(picked.size());
  if (components != 1 && components != 3) refuse(op, "`channels` names one channel (a component) or three (a vector's x y z)");
  const auto patterns = static_cast<std::int64_t>(std::llround(ops::numberOf(parameters, "patterns"))), seed = static_cast<std::int64_t>(std::llround(ops::numberOf(parameters, "seed"))),
             per_flip = static_cast<std::int64_t>(std::llround(ops::numberOf(parameters, "cells_per_flip")));
  if (patterns < 1 || per_flip < 1 || seed < 0) refuse(op, "patterns and cells_per_flip are at least 1, the seed at least 0");
  selection::Selection grid;   // the tiles from tile 0 as a closed-form tiling: a group's own cells are its roll-up
  grid.type = selection::Type::set;
  grid.family = selection::Family::grid;
  grid.tiling = selection::Tiling{0.0, 1.0, 1.0, first + held};
  statistics::NumpyGenerator generator(static_cast<std::uint64_t>(seed));
  std::vector<double> consistency(static_cast<std::size_t>(groups * elements * 3)), summary(static_cast<std::size_t>(groups * 7));
  for (std::int64_t g = 0; g < groups; ++g) {
    const std::int64_t level = levels.at(static_cast<std::size_t>(g));
    if (level < 0) refuse(op, "a group's cell level is at least 0");
    const selection::Elements cells = selection::coarser_groups(grid, 0, static_cast<int>(level));
    std::vector<std::int64_t> whole;   // its cells wholly on the line
    for (std::int64_t c = 0; c < cells.members(); ++c)
      if ((c << level) >= first && ((c + 1) << level) <= first + held) whole.push_back(c);
    if (whole.size() < 2) refuse(op, "group " + std::to_string(g) + " has fewer than two whole cells of its own level on the line");
    Eigen::MatrixXd rolled = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(whole.size()), elements * components);
    for (std::size_t i = 0; i < whole.size(); ++i)
      for (std::int64_t e = cells.offsets[static_cast<std::size_t>(whole[i])]; e < cells.offsets[static_cast<std::size_t>(whole[i]) + 1]; ++e) {
        const std::int64_t tile = cells.elements[static_cast<std::size_t>(e)] - first;
        for (std::int64_t element = 0; element < elements; ++element)
          for (int k = 0; k < components; ++k)
            rolled(static_cast<Eigen::Index>(i), element * components + k) += values[static_cast<std::size_t>(((g * held + tile) * elements + element) * channel_count + picked[static_cast<std::size_t>(k)])];
      }
    const auto signs = statistics::drawSigns(generator, patterns, static_cast<std::int64_t>(whole.size()), per_flip);
    statistics::SignFlipConsistency test;
    try {
      test = statistics::signFlipConsistency(rolled, components, patterns, signs, per_flip);
    } catch (const std::invalid_argument& e) {
      refuse(op, e.what());
    }
    for (std::int64_t element = 0; element < elements; ++element) {
      const std::size_t at = static_cast<std::size_t>((g * elements + element) * 3);
      consistency[at] = test.consistency(element);
      consistency[at + 1] = test.p(element);
      consistency[at + 2] = test.familywiseP(element);
    }
    const double row[7] = {test.threshold, test.median, test.medianNull95, test.medianP, test.neighbourCorrelation, static_cast<double>(test.cells), static_cast<double>(test.groups)};
    for (int k = 0; k < 7; ++k) summary[static_cast<std::size_t>(g * 7 + k)] = row[k];
  }
  ops::OperationArrays out;
  out["consistency/values"] = ops::OperationArray::of(std::move(consistency), {groups * elements, 3});
  out["summary/values"] = ops::OperationArray::of(std::move(summary), {groups, 7});
  return out;
}


// lane loop-wiring-2. L-ME01 A FIELD REDUCED OVER THE PIECES OF A PARTITION OF ITS LINE (each piece's own cells one member), one batch: x/values [pieces x
// (overlap + width + overlap) x values a cell] (the session's layout); every row (the values a cell: channels) keeps its value a member. The ONE reduction
// (selection::reduce over a rule of one member, the piece's own cells; the ingredients in double), the measure read from them (selection::value; a derived
// measure from its stored ones, Registry::derive). Gives measure/values [pieces x 1 x rows]: a member a piece, kept along the members' line.
ops::OperationArrays reduceOverPieces(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  namespace sel = nxr::selection;
  const std::string measure = ops::textOf(parameters, "measure");
  const sel::Registry& registry = sel::Registry::standard();
  (void)registry.at(measure);   // an unknown measure refused with the valid ones
  const bool derived = registry.derived(measure);
  const std::vector<double> values = ops::realsOf(reads.at("x/values"), "the field `x` (a complex field is reduced by its form first)");
  const std::vector<std::int64_t> own = ops::integersOf(reads.at("pieces/own"), "pieces/own");
  const std::int64_t width = static_cast<std::int64_t>(ops::numberOf(parameters, "pieces_width")), overlap = static_cast<std::int64_t>(ops::numberOf(parameters, "pieces_overlap"));
  const std::int64_t pieces = static_cast<std::int64_t>(own.size()), span = overlap + width + overlap;
  const std::int64_t rows = pieces ? static_cast<std::int64_t>(values.size()) / (pieces * span) : 0;
  sel::Request request;
  request.measures = {measure};
  request.per_row = true;
  const bool hold = measure == "median" || measure == "mad";
  std::vector<double> out(static_cast<std::size_t>(pieces * rows), std::numeric_limits<double>::quiet_NaN());
  std::vector<double> block;
  for (std::int64_t j = 0; j < pieces; ++j) {
    if (own[j] < 1) continue;
    block.assign(static_cast<std::size_t>(rows * own[j]), 0.0);   // [rows x own], a row's samples contiguous
    for (std::int64_t t = 0; t < own[j]; ++t)
      for (std::int64_t r = 0; r < rows; ++r) block[static_cast<std::size_t>(r * own[j] + t)] = values[static_cast<std::size_t>((j * span + overlap + t) * rows + r)];
    sel::Ingredients ingredients(rows, 1, 1, hold);
    sel::reduce(ingredients, block.data(), rows, own[j], 0, sel::Rule{0, own[j], own[j], 1, own[j]}, request);
    for (std::int64_t r = 0; r < rows; ++r)
      out[static_cast<std::size_t>(j * rows + r)] =
          derived ? registry.derive(measure, [&](const std::string& stored) { return sel::value(ingredients, r, 0, stored, registry); }) : sel::value(ingredients, r, 0, measure, registry);
  }
  ops::OperationArrays result;
  result["measure/values"] = ops::OperationArray::of(std::move(out), {pieces, 1, rows});
  return result;
}
}  // namespace

void bindGridImplementations() {
  static std::once_flag once;
  std::call_once(once, [] {
    auto callable = std::make_shared<ops::ArrayCallable>();
    callable->call = expandByLabelling;
    ops::bindOperationCallable("L-M15", "C++", "expandByLabelling", std::move(callable));
    auto intersection = std::make_shared<ops::ArrayCallable>();   // lane grid-loop
    intersection->call = intersectionOfPicks;
    ops::bindOperationCallable("L-S06", "C++", "intersection_of", std::move(intersection));
    auto slice = std::make_shared<ops::ArrayCallable>();   // lane route-products
    slice->call = sliceOfVolume;
    ops::bindOperationCallable("L-M14", "C++", "sliceOfVolume", std::move(slice));
    auto planes = std::make_shared<ops::ArrayCallable>();   // lane route-products-2
    planes->call = quadraturePlanesOfBands;
    ops::bindOperationCallable("L-ME06", "C++", "quadraturePlanesOfBands", std::move(planes));
    auto sign_flip = std::make_shared<ops::ArrayCallable>();   // lane route-products-2
    sign_flip->call = signFlipOfCells;
    ops::bindOperationCallable("L-ME26", "C++", "signFlipOfCells", std::move(sign_flip));
    auto reduce = std::make_shared<ops::ArrayCallable>();   // lane loop-wiring-2
    reduce->call = reduceOverPieces;
    ops::bindOperationCallable("L-ME01", "C++", "reduceOverPieces", std::move(reduce));
  });
}

}  // namespace nxr::grid
