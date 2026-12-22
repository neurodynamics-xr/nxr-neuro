// nxr::grid — the grids and selections toolbox's implementations run as steps (nxr/grids/operation_implementations.h).
#include "nxr/grids/operation_implementations.h"

#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
#include "nxr/grids/combine.h"
#include "nxr/grids/levels.h"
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
    auto reduce = std::make_shared<ops::ArrayCallable>();   // lane loop-wiring-2
    reduce->call = reduceOverPieces;
    ops::bindOperationCallable("L-ME01", "C++", "reduceOverPieces", std::move(reduce));
  });
}

}  // namespace nxr::grid
