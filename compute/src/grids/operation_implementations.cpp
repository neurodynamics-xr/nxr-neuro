// nxr::grid — the grids and selections toolbox's implementations run as steps (nxr/grids/operation_implementations.h).
#include "nxr/grids/operation_implementations.h"

#include <cmath>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
#include "nxr/grids/combine.h"
#include "nxr/grids/levels.h"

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
  });
}

}  // namespace nxr::grid
