// nxr::grid — the grids and selections toolbox's implementations run as steps (nxr/grids/operation_implementations.h).
#include "nxr/grids/operation_implementations.h"

#include <cmath>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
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

}  // namespace

void bindGridImplementations() {
  static std::once_flag once;
  std::call_once(once, [] {
    auto callable = std::make_shared<ops::ArrayCallable>();
    callable->call = expandByLabelling;
    ops::bindOperationCallable("L-M15", "C++", "expandByLabelling", std::move(callable));
  });
}

}  // namespace nxr::grid
