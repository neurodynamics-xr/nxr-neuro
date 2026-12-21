// nxr::spectral — the signal processing toolbox's implementations run as steps (nxr/signal/operation_implementations.h): the gain library's own shapes
// (shapes.h) between the arrays their signatures declare.
#include "nxr/signal/operation_implementations.h"

#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
#include "nxr/signal/shapes.h"

namespace nxr::spectral {

namespace {

namespace ops = nxr::operators;

// L-M13 gain: g(x_k) at every point k of the line, as a diagonal CSR operator (a real gain: a shape whose gain has an imaginary part is refused here, a
// complex operator being another layout). Cost: one evaluation a point.
ops::OperationArrays gain(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::vector<double> coordinates = ops::realsOf(reads.at("coordinates/values"), "the coordinates");
  const std::string& shape = ops::textOf(parameters, "shape");
  const auto& named = ops::namedOf(parameters, "parameters");
  const shapes::Parameters stated(named.begin(), named.end());
  const Eigen::VectorXcd gains = shapes::gain(shape, Eigen::Map<const Eigen::VectorXd>(coordinates.data(), static_cast<Eigen::Index>(coordinates.size())), stated);
  const auto n = static_cast<std::int64_t>(coordinates.size());
  std::vector<double> data(static_cast<std::size_t>(n));
  std::vector<std::int64_t> indices(static_cast<std::size_t>(n)), indptr(static_cast<std::size_t>(n + 1));
  for (std::int64_t k = 0; k < n; ++k) {
    if (gains(k).imag() != 0) throw std::invalid_argument("gain: the shape '" + shape + "' has a complex gain; this implementation gives a real operator");
    data[static_cast<std::size_t>(k)] = gains(k).real();
    indices[static_cast<std::size_t>(k)] = k;
    indptr[static_cast<std::size_t>(k)] = k;
  }
  indptr[static_cast<std::size_t>(n)] = n;
  ops::OperationArrays out;
  out["gain/data"] = ops::OperationArray::of(std::move(data), {n});
  out["gain/indices"] = ops::OperationArray::of(std::move(indices), {n});
  out["gain/indptr"] = ops::OperationArray::of(std::move(indptr), {n + 1});
  return out;
}

}  // namespace

void bindSignalImplementations() {
  static std::once_flag once;
  std::call_once(once, [] {
    auto callable = std::make_shared<ops::ArrayCallable>();
    callable->call = gain;
    ops::bindOperationCallable("L-M13", "C++", "gain", std::move(callable));
  });
}

}  // namespace nxr::spectral
