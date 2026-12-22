// THE C++ ENGINE (nxr/session/describe.h `execute`): a description run on the CPU. The session planned it (check_fits, describe); this plans how to run it and
// executes. Values are [cells x channels], channels fastest, held in the PRECISION OF THE INPUT FIELDS (float32 when they are float32, double when any is
// float64); outputs are handed back in the type the description states for each (its data_type: the run's precision).
//
// HOW IT RUNS (the same rules the TSL engine's plan follows; costs are bytes moved and serial chains, not operations):
//  - THE PLAN (before anything runs, from the document alone):
//    1. A SUM OF CHANNEL MAPS is one matrix product over the stacked inputs. A channel_map whose added field is made by another channel_map without the
//       rectifier, or by an add of two fields, each read only there and not held, takes that step in: y = [x_1 | ... | x_k] [W_1 ; ... ; W_k]^T + sum of the
//       biases + the remaining added fields, then the rectifier (the TSL plan's STACK, which also takes in adds of two fields).
//       GATHER: an added field made by a neighbour_sum that only the sum reads is summed in the sum's epilogue from the neighbour sum's input (its rows at
//       each cell's neighbours), never made. A graph convolution (one channel map a part of its input, the neighbours' sum, the root's parts, the inverse
//       degree, the shift, the rectifier) runs as two steps: the rel parts' product; the root parts' product with the neighbours' sum and the pointwise steps in
//       its epilogue.
//    A value joins a step only when it has one reader, is not held, and the step reads nothing made after its place.
//    2. POINTWISE STEPS ARE EPILOGUES. An add, multiply, maximum or threshold whose running value only it reads (and is not held) is applied in the epilogue of
//       the step that makes that value, if its other operand is made earlier: its field is never written and read again.
//  - THE KERNELS: one per form, parameterised by shape, never compiled per step. Dense maps (channel_map, dense over channels, convolution) are matrix products
//    (Eigen) over blocks of cells on the process's threads (nxr::core::processThreads), each block's epilogue applied while it is in cache; the convolution reads
//    its taps into a block (im2col) or, transposed, gathers each tap's contributing voxels; the neighbours' sum is one sparse product over all channels; reads
//    at points find each point's corners once for all its channels.
//  - MEMORY: each field lives from the step that makes it to the last step that reads it, unless held; a freed buffer is reused by the next field that fits.
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "nxr/core/parallel.h"
#include "nxr/geometry/lattice.h"
#include "nxr/geometry/surface_barrier.h"
#include "nxr/grids/roll_up.h"
#include "nxr/signal/graphtransforms.h"
#include "nxr/io/classes/classes.h"
#include "nxr/linear_algebra/expression.h"
#include "nxr/session/describe.h"
#include "dispatch.h"

namespace nxr::session {

namespace cl = nxr::io::classes;
using io::Json;

namespace {

using Index = std::int64_t;

const std::set<std::string>& realised() {
  static const std::set<std::string> forms = {"expression", "threshold", "laplacian", "add", "multiply", "maximum", "dense", "sparse", "neighbour_sum", "restriction", "convolution", "sample_at_points", "channel_map", "reduce", "barrier_flow", "chebyshev", "low_rank"};
  return forms;
}
const std::set<std::string>& pointwise_forms() {
  static const std::set<std::string> forms = {"add", "multiply", "maximum", "threshold"};
  return forms;
}

// an array's values in the type T (float, double or an integer type for index tables)
template <typename T>
std::vector<T> converted(const cl::ArraySource& a) {
  const auto bytes = a.read();
  const std::string dt = a.dtype();
  const std::size_t n = static_cast<std::size_t>(a.size());
  std::vector<T> out(n);
  auto from = [&](auto zero) {
    using S = decltype(zero);
    if constexpr (std::is_same_v<S, T>) {
      std::memcpy(out.data(), bytes.data(), n * sizeof(T));
    } else {
      for (std::size_t k = 0; k < n; ++k) {
        S v;
        std::memcpy(&v, bytes.data() + k * sizeof(S), sizeof(S));
        out[k] = static_cast<T>(v);
      }
    }
  };
  if (dt == "float64") from(double{});
  else if (dt == "float32") from(float{});
  else if (dt == "int32") from(std::int32_t{});
  else if (dt == "int64") from(std::int64_t{});
  else if (dt == "uint8") from(std::uint8_t{});
  else throw std::invalid_argument("the C++ engine reads float64, float32, int32, int64 or uint8 arrays, not " + dt);
  return out;
}

int engine_threads() {
  static const int threads = nxr::core::processThreads();
  return threads;
}

// f(begin, end) over [0, n) in blocks of `block` cells, the blocks shared among the threads (each a contiguous run of blocks)
template <typename F>
void for_blocks(Index n, Index block, const F& f) {
  if (n <= 0) return;
  block = std::max<Index>(1, block);
  const Index pieces = (n + block - 1) / block;
  nxr::core::forRanges(pieces, engine_threads(), [&](Index first, Index last) {
    for (Index p = first; p < last; ++p) f(p * block, std::min(n, (p + 1) * block));
  });
}
// a block of about `bytes` of the widest row
Index block_of(Index row_values, std::size_t value_bytes, std::size_t bytes = std::size_t(1) << 18) {
  return std::clamp<Index>(static_cast<Index>(bytes / (std::max<Index>(1, row_values) * value_bytes)), 16, 4096);
}

std::string bidegree_key(const Json& bidegree) {   // a bidegree's ranks joined by ',' (the cell key: "3,1")
  std::string key;
  for (const auto& r : bidegree) key += (key.empty() ? "" : ",") + std::to_string(r.get<int>());
  return key;
}
std::vector<int> bidegree_of_field(const Json& field) {
  std::vector<int> b;
  if (field.contains("bidegree") && field["bidegree"].is_array())
    for (const auto& r : field["bidegree"]) b.push_back(r.get<int>());
  return b;
}
std::int64_t cells_of(const Json& manifold, int rank = 0, const Json& bidegree = Json()) {
  if (bidegree.is_array() && !bidegree.empty())   // a product's cells of one bidegree: the manifold's count of them (check_fits: recorded)
    return manifold.at("bidegrees").at(bidegree_key(bidegree)).get<std::int64_t>();
  if (manifold.at("kind") == "lattice") {
    std::int64_t n = 1;
    for (const auto& d : manifold.at("shape")) n *= d.get<std::int64_t>();
    return n;
  }
  if (rank == 0) return manifold.at("count").get<std::int64_t>();
  return manifold.at("cells").at(static_cast<std::size_t>(rank)).get<std::int64_t>();   // checked by check_fits: recorded
}
// a field's count of cells: its manifold's cells of the field's rank, or of each of its stacked ranks together
std::int64_t cells_of_field(const Json& field) {
  if (field.contains("ranks")) {
    std::int64_t n = 0;
    for (const auto& r : field["ranks"]) n += cells_of(field.at("manifold"), r.get<int>());
    return n;
  }
  return cells_of(field.at("manifold"), field.value("rank", 0), field.value("bidegree", Json()));
}

// a variable of an expression that names a field its step reads (an input that is no array of the document's positions), not a coordinate
bool is_field_variable(const Json& inputs, const std::string& variable) { return variable != "positions" && inputs.contains(variable); }

// the coordinates an expression reads, as columns [cells] by name (description.cpp coordinates_of says what each manifold offers); `needed` the names it
// reads. A product's cell is a cell of each factor, the first factor fastest: a factor's column is repeated by it, only for the names read.
std::map<std::string, std::vector<double>> coordinate_columns(const Json& c, std::int64_t cells, const std::vector<double>* positions, const std::set<std::string>& needed) {
  std::map<std::string, std::vector<double>> cols;
  const std::size_t n = static_cast<std::size_t>(cells);
  if (c.at("kind") == "product") {
    std::int64_t stride = 1;   // the cells of the factors before this one
    for (const auto& factor : c.at("factors")) {
      const std::int64_t count = factor.at("count").get<std::int64_t>();
      std::set<std::string> read;
      for (const auto& name : factor.at("names"))
        if (needed.count(name.get<std::string>())) read.insert(name.get<std::string>());
      if (!read.empty()) {
        for (auto& [name, own] : coordinate_columns(factor, count, positions, read)) {
          if (!read.count(name)) continue;
          auto& column = cols[name];
          column.resize(n);
          for (std::size_t l = 0; l < n; ++l) column[l] = own[(static_cast<std::int64_t>(l) / stride) % count];
        }
      }
      stride *= count;
    }
    return cols;
  }
  if (c.at("kind") == "line") {
    auto& t = cols[c["names"][0].get<std::string>()];
    t.resize(n);
    const double o = c["origin"].get<double>(), h = c["spacing"].get<double>();
    for (std::size_t k = 0; k < n; ++k) t[k] = o + h * static_cast<double>(k);
  } else if (c.at("kind") == "lattice") {
    const std::int64_t D = c["shape"][0], H = c["shape"][1], W = c["shape"][2];
    const Json& m = c["voxel_to_mm"];
    double a[3][4];
    for (int r = 0; r < 3; ++r)
      for (int q = 0; q < 4; ++q) a[r][q] = m[r][q].get<double>();
    std::vector<std::vector<double>*> idx;
    for (int k = 0; k < 3; ++k) idx.push_back(&cols[c["names"][k].get<std::string>()]);
    auto &x = cols["x"], &y = cols["y"], &z = cols["z"];
    for (auto* v : idx) v->resize(n);
    x.resize(n), y.resize(n), z.resize(n);
    std::size_t l = 0;
    for (std::int64_t i = 0; i < D; ++i)
      for (std::int64_t j = 0; j < H; ++j)
        for (std::int64_t k = 0; k < W; ++k, ++l) {
          const double v[3] = {double(i), double(j), double(k)};
          for (int e = 0; e < 3; ++e) (*idx[e])[l] = v[e];
          x[l] = a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2] + a[0][3];
          y[l] = a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2] + a[1][3];
          z[l] = a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2] + a[2][3];
        }
  } else {   // positions [n x 3]
    auto &x = cols["x"], &y = cols["y"], &z = cols["z"];
    x.resize(n), y.resize(n), z.resize(n);
    for (std::size_t k = 0; k < n; ++k) x[k] = (*positions)[3 * k], y[k] = (*positions)[3 * k + 1], z[k] = (*positions)[3 * k + 2];
  }
  return cols;
}

// the grid graph's Laplacian L = D - A on a line [n] or a lattice [D, H, W] (C order), per channel
template <typename T>
void grid_laplacian(const Json& manifold, const T* x, std::int64_t channels, T* out) {
  std::vector<std::int64_t> shape;
  if (manifold.at("kind") == "lattice")
    for (const auto& d : manifold.at("shape")) shape.push_back(d.get<std::int64_t>());
  else
    shape.push_back(manifold.at("count").get<std::int64_t>());
  std::vector<std::int64_t> stride(shape.size(), 1);
  for (std::size_t a = shape.size() - 1; a > 0; --a) stride[a - 1] = stride[a] * shape[a];
  const std::int64_t cells = stride[0] * shape[0];
  for_blocks(cells, 4096, [&](Index c0, Index c1) {
    for (std::int64_t l = c0; l < c1; ++l) {
      T* to = out + l * channels;
      std::fill(to, to + channels, T(0));
      std::int64_t rest = l;
      for (std::size_t a = 0; a < shape.size(); ++a) {
        const std::int64_t at = rest / stride[a];
        rest %= stride[a];
        for (const int step : {-1, 1}) {
          if (at + step < 0 || at + step >= shape[a]) continue;
          const std::int64_t nb = l + step * stride[a];
          for (std::int64_t ch = 0; ch < channels; ++ch) to[ch] += x[l * channels + ch] - x[nb * channels + ch];
        }
      }
    }
  });
}

// A POINTWISE STEP (add, multiply, maximum, threshold) on cells [c0, c1): to = op(from, other), run as a step of its own or in the epilogue of the step that
// makes `from` (then from == to). `running_is_x`: which of the form's x, y the running value is (maximum's order decides which a NaN gives).
enum class Over { elements, channels, cells, constant, value };   // value: the one value of a one-cell, one-channel field, for every element
template <typename T>
struct Pointwise {
  std::string form;
  bool running_is_x = true;
  Over over = Over::constant;
  const T* other = nullptr;
  T constant = 0;
  double low = 0, high = 0;   // threshold: an interval [low, high), or a set of codes
  bool by_codes = false;
  std::vector<double> codes;

  template <typename Op>
  void each(const T* from, T* to, Index c0, Index c1, Index channels, const Op& op) const {
    const bool x_first = running_is_x;
    const auto f = [&](T running, T o) { return x_first ? op(running, o) : op(o, running); };
    switch (over) {
      case Over::constant:
        for (Index k = c0 * channels; k < c1 * channels; ++k) to[k] = f(from[k], constant);
        break;
      case Over::elements:
        for (Index k = c0 * channels; k < c1 * channels; ++k) to[k] = f(from[k], other[k]);
        break;
      case Over::value:
        for (Index k = c0 * channels; k < c1 * channels; ++k) to[k] = f(from[k], other[0]);
        break;
      case Over::channels:
        for (Index c = c0; c < c1; ++c)
          for (Index h = 0; h < channels; ++h) to[c * channels + h] = f(from[c * channels + h], other[h]);
        break;
      case Over::cells:
        for (Index c = c0; c < c1; ++c)
          for (Index h = 0; h < channels; ++h) to[c * channels + h] = f(from[c * channels + h], other[c]);
        break;
    }
  }
  void apply(const T* from, T* to, Index c0, Index c1, Index channels) const {
    if (form == "add") each(from, to, c0, c1, channels, [](T a, T b) { return a + b; });
    else if (form == "multiply") each(from, to, c0, c1, channels, [](T a, T b) { return a * b; });
    else if (form == "maximum") each(from, to, c0, c1, channels, [](T a, T b) { return std::max(a, b); });
    else   // threshold: s(c) = 1[f(c) in A]
      for (Index k = c0 * channels; k < c1 * channels; ++k) {
        const double v = static_cast<double>(from[k]);
        to[k] = by_codes ? T(std::binary_search(codes.begin(), codes.end(), v)) : T(v >= low && v < high);
      }
  }
};
template <typename T>
void apply_all(const std::vector<Pointwise<T>>& epilogue, T* y, Index c0, Index c1, Index channels) {
  for (const auto& e : epilogue) e.apply(y, y, c0, c1, channels);
}

// a neighbour sum read in an epilogue: the rows of `x` at each cell's neighbours (its table [cells x neighbours], -1 none), added to the cell's row
template <typename T>
struct Gather {
  const T* x = nullptr;
  const std::int32_t* table = nullptr;
  Index neighbours = 0;
};

// the bias, the added fields (stored, or neighbour sums gathered here) and the rectifier of a dense step, then its pointwise epilogue, on cells [c0, c1)
// while they are in cache
template <typename T>
void dense_epilogue(T* y, Index c0, Index c1, Index channels, const T* bias, const std::vector<const T*>& added, bool relu, const std::vector<Pointwise<T>>& epilogue,
                    const std::vector<Gather<T>>& gathers = {}) {
  if (bias || !added.empty() || relu || !gathers.empty())
    for (Index c = c0; c < c1; ++c) {
      T* row = y + c * channels;
      if (bias)
        for (Index h = 0; h < channels; ++h) row[h] += bias[h];
      for (const T* a : added)
        for (Index h = 0; h < channels; ++h) row[h] += a[c * channels + h];
      for (const auto& g : gathers)
        for (Index k = 0; k < g.neighbours; ++k) {
          const Index nb = g.table[c * g.neighbours + k];
          if (nb < 0) continue;
          const T* from = g.x + nb * channels;
          for (Index h = 0; h < channels; ++h) row[h] += from[h];
        }
      if (relu)
        for (Index h = 0; h < channels; ++h) row[h] = row[h] < 0 ? T(0) : row[h];
    }
  apply_all(epilogue, y, c0, c1, channels);
}

template <typename T>
using RowMajor = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// A MAP ON THE CHANNELS OF STACKED INPUTS (L-O02; the form channel_map, and a sum of channel maps planned as one): at every cell
// y = [x_1 | ... | x_k] W^T + bias + the added fields, then the rectifier, as ONE matrix product a block of cells. W [out, sum of the inputs' channels]
// (row-major: the parts' weights side by side).
template <typename T>
void map_channels(const std::vector<const T*>& inputs, const std::vector<Index>& in_channels, Index cells, const std::vector<T>& weights, Index out_channels,
                  const T* bias, const std::vector<const T*>& added, bool relu, const std::vector<Pointwise<T>>& epilogue, T* y,
                  const std::vector<Gather<T>>& gathers = {}) {
  Index depth = 0;
  for (const Index c : in_channels) depth += c;
  const Eigen::Map<const RowMajor<T>> w(weights.data(), out_channels, depth);
  const Index block = block_of(std::max(depth, out_channels), sizeof(T));
  nxr::core::forRanges((cells + block - 1) / block, engine_threads(), [&](Index first, Index last) {
    std::vector<T> stacked(inputs.size() > 1 ? static_cast<std::size_t>(block * depth) : 0);
    for (Index p = first; p < last; ++p) {
      const Index c0 = p * block, c1 = std::min(cells, (p + 1) * block), n = c1 - c0;
      const T* x = inputs[0] + c0 * depth;
      if (inputs.size() > 1) {   // the block's rows of every part, side by side
        Index offset = 0;
        for (std::size_t i = 0; i < inputs.size(); ++i) {
          const Index m = in_channels[i];
          for (Index r = 0; r < n; ++r) std::memcpy(&stacked[static_cast<std::size_t>(r * depth + offset)], inputs[i] + (c0 + r) * m, static_cast<std::size_t>(m) * sizeof(T));
          offset += m;
        }
        x = stacked.data();
      }
      Eigen::Map<RowMajor<T>> out(y + c0 * out_channels, n, out_channels);
      out.noalias() = Eigen::Map<const RowMajor<T>>(x, n, depth) * w.transpose();
      dense_epilogue(y, c0, c1, out_channels, bias, added, relu, epilogue, gathers);
    }
  });
}

// A CONVOLUTION (L-F02 on a lattice), cross-correlation as torch's conv3d (weights [out, in, k, k, k]) and conv_transpose3d (weights [in, out, k, k, k]).
// Values are [voxels x channels], channels fastest; the lattice's last axis is fastest. A block of output voxels at a time: forward, every voxel's taps read
// into a row (im2col, a zero for a tap outside) and one matrix product with the taps' weights [taps x in, out]; transposed, for each tap the voxels of the
// block it reaches gathered and multiplied by that tap's [in, out] weights (only the contributing taps: no products of zeros). Then the epilogue (bias, the
// added field, the rectifier, the pointwise steps) on the block.
template <typename T>
void convolve(const T* x, const std::array<Index, 3>& in_shape, Index in_channels, const std::vector<T>& weights, Index out_channels,
              const std::array<Index, 3>& out_shape, Index kernel, Index stride, Index pad, bool transpose, const T* bias, const T* added, bool relu,
              const std::vector<Pointwise<T>>& epilogue, T* y) {
  const Index taps = kernel * kernel * kernel;
  std::vector<T> by_tap(static_cast<std::size_t>(taps * in_channels * out_channels));   // [tap][in][out]
  for (Index a = 0; a < out_channels; ++a)
    for (Index b = 0; b < in_channels; ++b)
      for (Index t = 0; t < taps; ++t)
        by_tap[static_cast<std::size_t>((t * in_channels + b) * out_channels + a)] = weights[static_cast<std::size_t>(transpose ? (b * out_channels + a) * taps + t : (a * in_channels + b) * taps + t)];
  const Index depth = taps * in_channels;
  const Index voxels = out_shape[0] * out_shape[1] * out_shape[2];
  const Index plane = out_shape[1] * out_shape[2];
  const Index block = block_of(std::max(transpose ? in_channels : depth, out_channels), sizeof(T));
  const std::vector<const T*> added_fields = added ? std::vector<const T*>{added} : std::vector<const T*>{};
  const Eigen::Map<const RowMajor<T>> all_taps(by_tap.data(), depth, out_channels);
  nxr::core::forRanges((voxels + block - 1) / block, engine_threads(), [&](Index first, Index last) {
    std::vector<T> rows(static_cast<std::size_t>(block * (transpose ? in_channels : depth)));
    std::vector<T> product(transpose ? static_cast<std::size_t>(block * out_channels) : 0);
    std::vector<Index> reached(transpose ? static_cast<std::size_t>(block) : 0);
    for (Index p = first; p < last; ++p) {
      const Index v0 = p * block, v1 = std::min(voxels, (p + 1) * block), n = v1 - v0;
      Eigen::Map<RowMajor<T>> out(y + v0 * out_channels, n, out_channels);
      if (!transpose) {
        for (Index r = 0; r < n; ++r) {
          const Index v = v0 + r, i = v / plane, j = (v / out_shape[2]) % out_shape[1], k = v % out_shape[2];
          T* row = &rows[static_cast<std::size_t>(r * depth)];
          for (Index a = 0, t = 0; a < kernel; ++a) {
            const Index ii = i * stride - pad + a;
            for (Index b = 0; b < kernel; ++b) {
              const Index jj = j * stride - pad + b;
              for (Index c = 0; c < kernel; ++c, ++t) {
                const Index kk = k * stride - pad + c;
                T* to = row + t * in_channels;
                if (ii < 0 || ii >= in_shape[0] || jj < 0 || jj >= in_shape[1] || kk < 0 || kk >= in_shape[2]) std::fill(to, to + in_channels, T(0));
                else std::memcpy(to, x + ((ii * in_shape[1] + jj) * in_shape[2] + kk) * in_channels, static_cast<std::size_t>(in_channels) * sizeof(T));
              }
            }
          }
        }
        out.noalias() = Eigen::Map<const RowMajor<T>>(rows.data(), n, depth) * all_taps;
      } else {   // output index o along an axis reads input (o + pad - a) / stride when it divides and lies inside
        out.setZero();
        const auto source = [&](Index o, Index a, Index count) -> Index {
          const Index s = o + pad - a;
          if (s < 0 || s % stride != 0 || s / stride >= count) return -1;
          return s / stride;
        };
        for (Index a = 0, t = 0; a < kernel; ++a)
          for (Index b = 0; b < kernel; ++b)
            for (Index c = 0; c < kernel; ++c, ++t) {
              Index m = 0;
              for (Index r = 0; r < n; ++r) {
                const Index v = v0 + r, i = v / plane, j = (v / out_shape[2]) % out_shape[1], k = v % out_shape[2];
                const Index ii = source(i, a, in_shape[0]), jj = source(j, b, in_shape[1]), kk = source(k, c, in_shape[2]);
                if (ii < 0 || jj < 0 || kk < 0) continue;
                std::memcpy(&rows[static_cast<std::size_t>(m * in_channels)], x + ((ii * in_shape[1] + jj) * in_shape[2] + kk) * in_channels, static_cast<std::size_t>(in_channels) * sizeof(T));
                reached[static_cast<std::size_t>(m++)] = r;
              }
              if (m == 0) continue;
              Eigen::Map<RowMajor<T>> made(product.data(), m, out_channels);
              made.noalias() = Eigen::Map<const RowMajor<T>>(rows.data(), m, in_channels) *
                               Eigen::Map<const RowMajor<T>>(&by_tap[static_cast<std::size_t>(t * in_channels * out_channels)], in_channels, out_channels);
              for (Index q = 0; q < m; ++q) out.row(reached[static_cast<std::size_t>(q)]) += made.row(q);
            }
      }
      dense_epilogue(y, v0, v1, out_channels, bias, added_fields, relu, epilogue);
    }
  });
}

// A REDUCTION OVER ALL THE CELLS (L-ME01; the form reduce): one value a channel, the minimum or the maximum, by the measures registry's merge rules through
// nxr::selection::roll_values with one group holding every cell (a NaN among the cells gives NaN, as the roll-up says). values [cells x channels].
template <typename T>
std::vector<double> reduce_cells(const T* x, std::int64_t cells, std::int64_t channels, const std::string& rule) {
  nxr::selection::Elements all;
  all.size = cells;
  all.offsets = {0, cells};
  all.elements.resize(static_cast<std::size_t>(cells));
  for (std::int64_t c = 0; c < cells; ++c) all.elements[static_cast<std::size_t>(c)] = c;
  Eigen::MatrixXd rows(channels, cells);   // a row a channel, a column a cell
  for (std::int64_t c = 0; c < cells; ++c)
    for (std::int64_t ch = 0; ch < channels; ++ch) rows(ch, c) = static_cast<double>(x[static_cast<std::size_t>(c * channels + ch)]);
  const Eigen::MatrixXd out = nxr::selection::roll_values(nxr::selection::Registry::standard(), rule == "maximum" ? "max" : "min", rows, nullptr, all);
  return std::vector<double>(out.data(), out.data() + out.size());
}

// THE PLAN: which document operators run as one step. `parts` (a sum of channel maps): the channel_map operators whose products are stacked, the step's
// own last; `added`: the fields its epilogue adds (the absorbed adds' other operands, the first part's added field); `epilogue`: the pointwise operators
// applied to its running value, with the role the value takes in each.
struct Planned {
  std::size_t op = 0;
  std::vector<std::size_t> parts;
  std::vector<std::string> added;
  std::vector<std::size_t> absorbed;   // operators taken into the sum (channel maps, adds, gathered neighbour sums), not run on their own
  std::vector<std::size_t> gathered;   // neighbour sums whose output only the sum adds: summed in its epilogue from their input, never made
  std::vector<std::pair<std::size_t, bool>> epilogue;
  std::string output;
};

std::vector<Planned> plan_steps(const Json& ops, const std::map<std::string, Json>& field_doc, const std::set<std::string>& held) {
  const std::size_t count = ops.size();
  std::map<std::string, std::vector<std::size_t>> readers;
  std::map<std::string, std::size_t> made_at;
  for (std::size_t i = 0; i < count; ++i) {
    made_at[ops[i].at("output").get<std::string>()] = i;
    for (const auto& [role, ref] : ops[i].at("inputs").items())
      if (ref.is_string() && field_doc.count(ref.get<std::string>())) readers[ref.get<std::string>()].push_back(i);
  }
  const auto only_reader = [&](const std::string& id) {
    const auto r = readers.find(id);
    return !held.count(id) && r != readers.end() && r->second.size() == 1;
  };
  const auto same_shape = [&](const std::string& a, const std::string& b) {
    const Json &fa = field_doc.at(a), &fb = field_doc.at(b);
    return cells_of_field(fa) == cells_of_field(fb) && fa.at("channels") == fb.at("channels");
  };
  const auto is_field = [&](const Json& in, const char* role) { return in.contains(role) && in[role].is_string() && field_doc.count(in[role].get<std::string>()); };
  std::vector<bool> taken(count, false);
  std::map<std::size_t, Planned> sums;   // by the last channel map of each sum
  // 1. SUMS OF CHANNEL MAPS, from the last map back through its added field
  for (std::size_t i = count; i-- > 0;) {
    const Json& op = ops[i];
    if (taken[i] || op.at("form") != "channel_map") continue;
    Planned s;
    s.op = i;
    s.parts.push_back(i);
    const std::string out = op.at("output");
    std::vector<std::string> pending;
    if (is_field(op.at("inputs"), "add")) pending.push_back(op["inputs"]["add"]);
    while (!pending.empty()) {
      const std::string f = pending.back();
      pending.pop_back();
      const auto made = made_at.find(f);
      bool absorbed = false;
      if (made != made_at.end() && made->second < i && !taken[made->second] && only_reader(f) && same_shape(f, out)) {
        const std::size_t j = made->second;
        const Json& p = ops[j];
        const Json& in = p.at("inputs");
        if (p.at("form") == "channel_map" && !p.at("params").value("relu", false)) {
          s.parts.push_back(j);
          s.absorbed.push_back(j);
          taken[j] = true;
          if (is_field(in, "add")) pending.push_back(in["add"]);
          absorbed = true;
        } else if (p.at("form") == "add" && is_field(in, "x") && is_field(in, "y") && !p.at("params").contains("c") && same_shape(in["x"], out) && same_shape(in["y"], out) &&
                   in["x"] != in["y"]) {
          s.absorbed.push_back(j);
          taken[j] = true;
          pending.push_back(in["x"]);
          pending.push_back(in["y"]);
          absorbed = true;
        }
      }
      if (!absorbed) s.added.push_back(f);
    }
    // GATHER: an added field made by a neighbour sum that only this sum reads is summed in its epilogue from the neighbour sum's input
    for (auto it = s.added.begin(); it != s.added.end();) {
      const auto made = made_at.find(*it);
      if (made != made_at.end() && made->second < i && !taken[made->second] && ops[made->second].at("form") == "neighbour_sum" && only_reader(*it) &&
          same_shape(*it, out) && is_field(ops[made->second].at("inputs"), "x")) {
        s.absorbed.push_back(made->second);
        s.gathered.push_back(made->second);
        taken[made->second] = true;
        it = s.added.erase(it);
      } else {
        ++it;
      }
    }
    if (s.parts.size() > 1 || !s.absorbed.empty()) {
      std::reverse(s.parts.begin(), s.parts.end());   // the parts in the document's order (the step's own last)
      sums[i] = std::move(s);
    }
  }
  // 2. POINTWISE EPILOGUES, as the TSL plan: a pointwise step whose running value only it reads (not held) joins the step that makes that value, if its
  //    other operand is made earlier
  std::vector<Planned> steps;
  for (std::size_t i = 0; i < count; ++i) {
    if (taken[i]) continue;
    Planned st;
    if (auto it = sums.find(i); it != sums.end()) st = it->second;
    st.op = i;
    st.output = ops[i].at("output").get<std::string>();
    for (;;) {
      if (!only_reader(st.output)) break;
      const std::size_t r = readers.at(st.output)[0];
      if (taken[r]) break;
      const Json& m = ops[r];
      if (!pointwise_forms().count(m.at("form").get<std::string>())) break;
      const Json& in = m.at("inputs");
      const bool running_is_x = in.contains("x") && in["x"] == st.output;
      const char* other_role = running_is_x ? "y" : "x";
      if (in.contains(other_role) && in[other_role].is_string()) {
        const std::string other = in[other_role];
        if (field_doc.count(other)) {
          const auto made = made_at.find(other);
          if (made != made_at.end() && made->second >= i) break;
          if (other == st.output) break;
        }
      }
      if (!field_doc.count(m.at("output").get<std::string>()) || !same_shape(m.at("output"), st.output)) break;
      st.epilogue.push_back({r, running_is_x});
      st.output = m.at("output").get<std::string>();
      taken[r] = true;
    }
    steps.push_back(std::move(st));
  }
  return steps;
}

// THE RUN, with values of type T
template <typename T>
std::map<std::string, std::shared_ptr<cl::Instance>> run(const Composition& composition, const Description& d, Json* record) {
  // the manifolds by id, for the outputs' objects
  std::map<std::string, std::shared_ptr<cl::Manifold>> manifolds;
  for (const auto& f : composition.fields)
    if (f) manifolds[std::get<std::shared_ptr<cl::Manifold>>(f->relation("manifold"))->id()] = std::get<std::shared_ptr<cl::Manifold>>(f->relation("manifold"));
  for (const auto& s : composition.steps)
    for (const char* end : {"from_manifold", "to_manifold"}) {
      const cl::Related r = s.op->relation(end);
      if (const auto* m = std::get_if<std::shared_ptr<cl::Manifold>>(&r); m && *m) manifolds[(*m)->id()] = *m;
    }
  const Json& doc = d.document;
  const Json& ops = doc.at("operators");

  std::map<std::string, Json> field_doc;
  for (const auto& f : doc.at("fields")) field_doc[f.at("id").get<std::string>()] = f;
  const Json checked = check_fits(composition);   // every made field's attributes (cells, channels), by id
  for (const auto& f : checked) field_doc[f.at("id").get<std::string>()] = f;
  std::set<std::string> held_ids;
  for (const auto& h : doc.at("held")) held_ids.insert(h.get<std::string>());

  const std::vector<Planned> plan = plan_steps(ops, field_doc, held_ids);

  // THE VALUES: fields by id; arrays by id in T (weights, biases), in double (positions) and as indices (tables); freed buffers kept for reuse
  std::map<std::string, std::vector<T>> values, arrays;
  std::map<std::string, std::vector<double>> arrays_double;
  std::map<std::string, std::vector<std::int32_t>> arrays_index;
  std::vector<std::vector<T>> spare;
  const auto field_values = [&](const std::string& id) -> std::vector<T>& {
    auto it = values.find(id);
    if (it == values.end()) it = values.emplace(id, converted<T>(*d.arrays.at(id))).first;
    return it->second;
  };
  const auto array_values = [&](const std::string& id) -> const std::vector<T>& {
    auto it = arrays.find(id);
    if (it == arrays.end()) it = arrays.emplace(id, converted<T>(*d.arrays.at(id))).first;
    return it->second;
  };
  const auto array_doubles = [&](const std::string& id) -> const std::vector<double>& {
    auto it = arrays_double.find(id);
    if (it == arrays_double.end()) it = arrays_double.emplace(id, converted<double>(*d.arrays.at(id))).first;
    return it->second;
  };
  const auto array_indices = [&](const std::string& id) -> const std::vector<std::int32_t>& {
    auto it = arrays_index.find(id);
    if (it == arrays_index.end()) it = arrays_index.emplace(id, converted<std::int32_t>(*d.arrays.at(id))).first;
    return it->second;
  };
  const auto acquire = [&](std::size_t n) {   // a buffer of n values, uninitialised: the smallest freed one that holds n, else a new one
    std::size_t best = spare.size();
    for (std::size_t k = 0; k < spare.size(); ++k)
      if (spare[k].capacity() >= n && (best == spare.size() || spare[k].capacity() < spare[best].capacity())) best = k;
    std::vector<T> out;
    if (best < spare.size()) {
      out = std::move(spare[best]);
      spare.erase(spare.begin() + static_cast<std::ptrdiff_t>(best));
    }
    out.resize(n);
    return out;
  };
  const std::size_t keep_spare = 4;
  const auto release = [&](const std::string& id) {
    auto it = values.find(id);
    if (it == values.end()) return;
    spare.push_back(std::move(it->second));
    values.erase(it);
    if (spare.size() > keep_spare) {   // the smallest goes
      auto smallest = std::min_element(spare.begin(), spare.end(), [](const auto& a, const auto& b) { return a.capacity() < b.capacity(); });
      spare.erase(smallest);
    }
  };

  // EACH FIELD LIVES FROM THE STEP THAT MAKES (or first reads) IT TO THE LAST PLANNED STEP THAT READS IT, unless held
  std::map<std::string, std::size_t> last_read;
  const auto ops_of = [&](const Planned& st) {
    std::vector<std::size_t> all{st.op};
    all.insert(all.end(), st.absorbed.begin(), st.absorbed.end());
    for (const auto& e : st.epilogue) all.push_back(e.first);
    return all;
  };
  for (std::size_t k = 0; k < plan.size(); ++k)
    for (const std::size_t o : ops_of(plan[k]))
      for (const auto& [role, ref] : ops[o].at("inputs").items())
        if (ref.is_string()) last_read[ref.get<std::string>()] = k;
  const auto live_bytes = [&]() {
    std::size_t n = 0, other = 0;
    for (const auto& [id, v] : values) n += v.capacity();
    for (const auto& v : spare) n += v.capacity();
    for (const auto& [id, v] : arrays) n += v.size();
    for (const auto& [id, v] : arrays_double) other += v.size() * sizeof(double);
    for (const auto& [id, v] : arrays_index) other += v.size() * sizeof(std::int32_t);
    return n * sizeof(T) + other;
  };
  std::set<std::string> binary, labelled;
  Json barrier_records = Json::array();   // what each barrier flow measured (its steps, reached, timings), for the record
  std::size_t peak = 0;
  Json steps = Json::array();
  const auto started = std::chrono::steady_clock::now();

  for (std::size_t step_index = 0; step_index < plan.size(); ++step_index) {
    const Planned& st = plan[step_index];
    const auto step_started = std::chrono::steady_clock::now();
    const Json& op = ops[st.op];
    const std::string form = op.at("form"), main_out = op.at("output");
    const Json& in = op.at("inputs");
    const Json& p = op.at("params");
    const Json& out_doc = field_doc.at(main_out);
    const Index cells = cells_of_field(out_doc), channels = out_doc.at("channels");
    const std::size_t size = static_cast<std::size_t>(cells * channels);

    // the epilogue's pointwise steps, their other operands resolved
    std::vector<Pointwise<T>> epilogue;
    const auto pointwise_of = [&](const Json& m, bool running_is_x) {
      Pointwise<T> e;
      e.form = m.at("form");
      e.running_is_x = running_is_x;
      const Json& mi = m.at("inputs");
      const Json& mp = m.at("params");
      if (e.form == "threshold") {
        e.low = mp.contains("low") ? mp["low"].get<double>() : -std::numeric_limits<double>::infinity();
        e.high = mp.contains("high") ? mp["high"].get<double>() : std::numeric_limits<double>::infinity();
        if (mp.contains("codes")) {
          e.by_codes = true;
          for (const auto& c : mp["codes"]) e.codes.push_back(c.get<double>());
          std::sort(e.codes.begin(), e.codes.end());
        }
        binary.insert(m.at("output").get<std::string>());
        return e;
      }
      const char* other_role = running_is_x ? "y" : "x";
      if (!mi.contains(other_role)) {
        e.over = Over::constant;
        e.constant = static_cast<T>(mp.at("c").get<double>());
        return e;
      }
      const std::string other = mi[other_role];
      if (field_doc.count(other)) {   // a field of the cells' shape, or a one-cell field broadcast: its channels over every cell, or its one value over every element (#372)
        const Json& od = field_doc.at(other);
        const Index other_channels = od.at("channels"), other_cells = cells_of_field(od);
        // x's shape element for element; otherwise (one cell) its channels over every cell, or its one value: also when x itself is one cell of several channels
        e.over = other_cells * other_channels == cells * channels ? Over::elements : other_channels == channels ? Over::channels : Over::value;
        e.other = field_values(other).data();
        return e;
      }
      const auto& a = array_values(other);
      const std::size_t len = a.size();
      const std::string over = mp.contains("over") ? mp["over"].get<std::string>()
                               : len == static_cast<std::size_t>(channels) ? "channels"
                               : len == static_cast<std::size_t>(cells)    ? "cells"
                                                                           : "elements";
      e.over = over == "channels" ? Over::channels : over == "cells" ? Over::cells : Over::elements;
      e.other = a.data();
      return e;
    };
    for (const auto& [o, running_is_x] : st.epilogue) epilogue.push_back(pointwise_of(ops[o], running_is_x));

    std::vector<T> y;
    bool epilogue_done = false;   // the forms that apply it block by block say so; the others get it applied over the whole field after
    if (form == "expression") {   // each formula into its component (the components fastest, as every field of channels is laid out)
      if (p.value("frame", std::string("ambient")) == "tangent")
        throw std::invalid_argument("operator '" + op.at("id").get<std::string>() + "': a field in a surface's tangent frame is not realised on the C++ engine yet (it needs the surface's tangent frame)");
      y = acquire(size);
      std::vector<std::string> texts;
      if (p.at("expression").is_string()) texts.push_back(p["expression"].get<std::string>());
      else for (const auto& t : p.at("expression")) texts.push_back(t.get<std::string>());
      std::vector<nxr::operators::Expression> formulas;
      std::set<std::string> needed;
      for (const auto& t : texts) {
        formulas.push_back(nxr::operators::Expression::parse(t));
        for (const auto& v : formulas.back().variables())
          if (!is_field_variable(in, v)) needed.insert(v);
      }
      const std::vector<double>* positions = in.contains("positions") ? &array_doubles(in["positions"].get<std::string>()) : nullptr;
      const auto cols = coordinate_columns(p.at("coordinates"), cells, positions, needed);
      std::map<std::string, std::vector<double>> read;   // a field's values in double, a one-cell field's value repeated at every cell
      std::vector<double> component(static_cast<std::size_t>(cells));
      for (std::size_t k = 0; k < formulas.size(); ++k) {
        std::vector<const double*> columns;
        for (const auto& v : formulas[k].variables()) {
          if (!is_field_variable(in, v)) {
            columns.push_back(cols.at(v).data());
            continue;
          }
          auto& column = read[v];
          if (column.empty()) {
            const std::vector<T>& values_of = field_values(in[v].get<std::string>());   // one channel (check_fits)
            if (static_cast<Index>(values_of.size()) == cells) column.assign(values_of.begin(), values_of.end());
            else column.assign(static_cast<std::size_t>(cells), static_cast<double>(values_of.at(0)));   // the field has one cell: its value at every cell
          }
          columns.push_back(column.data());
        }
        formulas[k].evaluate(columns, static_cast<std::size_t>(cells), component.data());
        for (Index c = 0; c < cells; ++c) y[static_cast<std::size_t>(c * channels) + k] = static_cast<T>(component[static_cast<std::size_t>(c)]);
      }
      if (out_doc.at("value_type") == "integer") labelled.insert(main_out);
    } else {
      const std::string x_id = in.at("x");
      const Index x_channels = field_doc.at(x_id).at("channels");
      if (pointwise_forms().count(form)) {   // a pointwise step of its own: in place over its input when this is the input's last reader
        Pointwise<T> self = pointwise_of(op, true);
        field_values(x_id);   // an input field is converted once, here; then it may be taken over
        const bool in_place = !held_ids.count(x_id) && last_read.at(x_id) == step_index && values.count(x_id) && values[x_id].size() == size &&
                              (self.over != Over::elements || self.other != values[x_id].data());
        if (in_place) {
          y = std::move(values[x_id]);
          values.erase(x_id);
        } else {
          y = acquire(size);
        }
        const T* x = in_place ? y.data() : field_values(x_id).data();
        T* out = y.data();
        for_blocks(cells, block_of(channels, sizeof(T), std::size_t(1) << 16), [&](Index c0, Index c1) {
          self.apply(x, out, c0, c1, channels);
          apply_all(epilogue, out, c0, c1, channels);
        });
        epilogue_done = true;
      } else if (form == "convolution") {
        y = acquire(size);
        const Json& in_shape_doc = field_doc.at(x_id).at("manifold").at("shape");
        const Json& out_shape_doc = out_doc.at("manifold").at("shape");
        const std::array<Index, 3> in_shape{in_shape_doc[0].get<Index>(), in_shape_doc[1].get<Index>(), in_shape_doc[2].get<Index>()};
        const std::array<Index, 3> out_shape{out_shape_doc[0].get<Index>(), out_shape_doc[1].get<Index>(), out_shape_doc[2].get<Index>()};
        const T* bias = in.contains("bias") ? array_values(in["bias"].get<std::string>()).data() : nullptr;
        const T* added = in.contains("add") ? field_values(in["add"].get<std::string>()).data() : nullptr;
        convolve(field_values(x_id).data(), in_shape, x_channels, array_values(in.at("weights").get<std::string>()), channels, out_shape, p.at("kernel").get<Index>(),
                 p.at("stride").get<Index>(), p.at("pad").get<Index>(), p.at("transpose").get<bool>(), bias, added, p.at("relu").get<bool>(), epilogue, y.data());
        epilogue_done = true;
      } else if (form == "sample_at_points") {
        y = acquire(size);
        const Json& in_doc = field_doc.at(x_id).at("manifold").at("shape");
        const std::array<Index, 3> shape{in_doc[0].get<Index>(), in_doc[1].get<Index>(), in_doc[2].get<Index>()};
        const bool clamp = p.at("outside") == "clamp";
        const auto outside = clamp ? nxr::geometry::lattice::Outside::border : nxr::geometry::lattice::Outside::fill;
        const T* volume = field_values(x_id).data();
        // each point as voxel indices of the volume, a block at a time: the to lattice's voxels through the affine map; or the points (a field, or the
        // operator's positions) in millimetres through the inverse of the volume's voxel-to-mm, voxel indices, or torch's normalised grid (x the last axis)
        std::array<double, 16> affine{};
        std::array<Index, 3> target{1, 1, 1};
        Eigen::Matrix4d to_voxel = Eigen::Matrix4d::Identity();
        const T* points_field = nullptr;
        const std::vector<double>* points_array = nullptr;
        std::string coordinates;
        if (out_doc.at("manifold").at("kind") == "lattice") {
          for (std::size_t a = 0; a < 3; ++a) target[a] = out_doc.at("manifold").at("shape")[a].get<Index>();
          for (std::size_t e = 0; e < 16; ++e) affine[e] = p.at("affine").at(e).get<double>();
        } else {
          if (in.contains("points")) points_field = field_values(in["points"].get<std::string>()).data();
          else points_array = &array_doubles(in.at("positions").get<std::string>());
          coordinates = p.at("coordinates");
          if (coordinates == "mm") {
            Eigen::Matrix4d to_mm;
            for (int r = 0; r < 4; ++r)
              for (int c = 0; c < 4; ++c) to_mm(r, c) = p.at("voxel_to_mm").at(static_cast<std::size_t>(r)).at(static_cast<std::size_t>(c)).get<double>();
            to_voxel = to_mm.inverse();
          }
        }
        const bool onto_lattice = out_doc.at("manifold").at("kind") == "lattice";
        const auto point = [&](Index q, int a) { return points_field ? static_cast<double>(points_field[3 * q + a]) : (*points_array)[static_cast<std::size_t>(3 * q + a)]; };
        T* out = y.data();
        for_blocks(cells, 4096, [&](Index q0, Index q1) {
          std::vector<double> voxel(static_cast<std::size_t>(3 * (q1 - q0)));
          for (Index q = q0; q < q1; ++q) {
            double* v = &voxel[static_cast<std::size_t>(3 * (q - q0))];
            if (onto_lattice) {
              const double t[3] = {double(q / (target[1] * target[2])), double((q / target[2]) % target[1]), double(q % target[2])};
              for (int r = 0; r < 3; ++r) v[r] = affine[r * 4] * t[0] + affine[r * 4 + 1] * t[1] + affine[r * 4 + 2] * t[2] + affine[r * 4 + 3];
            } else if (coordinates == "voxel") {
              for (int a = 0; a < 3; ++a) v[a] = point(q, a);
            } else if (coordinates == "normalised") {
              for (int a = 0; a < 3; ++a) v[a] = (point(q, 2 - a) + 1.0) / 2.0 * static_cast<double>(shape[static_cast<std::size_t>(a)] - 1);
            } else {
              const Eigen::Vector4d m = to_voxel * Eigen::Vector4d(point(q, 0), point(q, 1), point(q, 2), 1.0);
              for (int a = 0; a < 3; ++a) v[a] = m[a];
            }
          }
          nxr::geometry::lattice::sampleChannels(volume, shape, x_channels, voxel.data(), q1 - q0, nxr::geometry::lattice::Interpolation::trilinear, outside, 0.0,
                                                  out + q0 * channels);
          apply_all(epilogue, out, q0, q1, channels);
        });
        epilogue_done = true;
      } else if (form == "channel_map" || (form == "dense" && p.at("over") == "channels")) {
        // the parts of the sum (one for a lone map): inputs and weights side by side, the biases summed, the added fields
        y = acquire(size);
        const std::vector<std::size_t> parts = st.parts.empty() ? std::vector<std::size_t>{st.op} : st.parts;
        std::vector<const T*> inputs;
        std::vector<Index> in_channels;
        Index depth = 0;
        for (const std::size_t q : parts) {
          const std::string part_x = ops[q].at("inputs").at("x");
          inputs.push_back(field_values(part_x).data());
          in_channels.push_back(field_doc.at(part_x).at("channels").get<Index>());
          depth += in_channels.back();
        }
        std::vector<T> weights(static_cast<std::size_t>(channels * depth)), bias;
        Index offset = 0;
        for (std::size_t k = 0; k < parts.size(); ++k) {
          const Json& part_in = ops[parts[k]].at("inputs");
          const auto& w = array_values(part_in.at(form == "dense" ? "values" : "weights").get<std::string>());
          for (Index o = 0; o < channels; ++o)
            std::copy(w.begin() + o * in_channels[k], w.begin() + (o + 1) * in_channels[k], weights.begin() + o * depth + offset);
          offset += in_channels[k];
          if (part_in.contains("bias")) {
            const auto& b = array_values(part_in["bias"].get<std::string>());
            if (bias.empty()) bias.assign(b.begin(), b.end());
            else for (Index o = 0; o < channels; ++o) bias[static_cast<std::size_t>(o)] += b[static_cast<std::size_t>(o)];
          }
        }
        std::vector<const T*> added;
        if (!st.parts.empty() || !st.absorbed.empty()) {
          for (const auto& a : st.added) added.push_back(field_values(a).data());
        } else if (in.contains("add")) {
          added.push_back(field_values(in["add"].get<std::string>()).data());
        }
        std::vector<Gather<T>> gathers;
        for (const std::size_t g : st.gathered) {
          const Json& gin = ops[g].at("inputs");
          const auto& table = array_indices(gin.at("table").get<std::string>());
          gathers.push_back(Gather<T>{field_values(gin.at("x").get<std::string>()).data(), table.data(), static_cast<Index>(table.size()) / cells});
        }
        map_channels(inputs, in_channels, cells, weights, channels, bias.empty() ? nullptr : bias.data(), added, form == "channel_map" && p.at("relu").get<bool>(), epilogue,
                     y.data(), gathers);
        epilogue_done = true;
      } else if (form == "neighbour_sum") {   // y = A x, A the 0/1 adjacency in its table [cells x K] (-1: none): one sparse product over all channels
        y = acquire(size);
        const auto& table = array_indices(in.at("table").get<std::string>());
        const Index K = static_cast<Index>(table.size()) / cells;
        const T* x = field_values(x_id).data();
        T* out = y.data();
        for_blocks(cells, 1024, [&](Index c0, Index c1) {
          for (Index c = c0; c < c1; ++c) {
            T* to = out + c * channels;
            std::fill(to, to + channels, T(0));
            for (Index k = 0; k < K; ++k) {
              const Index nb = table[static_cast<std::size_t>(c * K + k)];
              if (nb < 0) continue;
              const T* from = x + nb * channels;
              for (Index h = 0; h < channels; ++h) to[h] += from[h];
            }
          }
          apply_all(epilogue, out, c0, c1, channels);
        });
        epilogue_done = true;
      } else if (form == "barrier_flow") {   // L-M29: flowToward in double (surface_barrier.h), the result held in the output's data_type
        const std::vector<T>& start = field_values(x_id);
        const std::vector<T>& target = field_values(in.at("target").get<std::string>());
        // A RESULT HELD IN FLOAT32 (the description's data_type for a float32 run; the TSL engine's always): a pair the flow brings closer than float32 can tell
        // apart at these coordinates would cross when the positions are rounded to it, so the resolution is raised to 32 float32 spacings at the coordinates'
        // largest magnitude (as the TSL engine does), and recorded. A result held in float64 keeps flowToward's positions as they are: no raise
        const bool held_in_float32 = out_doc.value("data_type", std::string()) == "float32" || std::is_same_v<T, float>;
        double largest = 0;
        for (const T v : start) largest = std::max(largest, std::abs(static_cast<double>(v)));
        for (const T v : target) largest = std::max(largest, std::abs(static_cast<double>(v)));
        const double spacing = !held_in_float32 ? 0.0 : largest > 0 ? std::ldexp(1.0, std::ilogb(static_cast<float>(largest)) - 23) : std::ldexp(1.0, -149);
        nxr::geometry::surface_barrier::Flow flow;
        flow.barrier.separation = p.at("separation").get<double>();
        flow.barrier.share = p.at("share").get<double>();
        flow.barrier.least = p.at("least").get<double>();
        flow.barrier.reach = p.at("reach").get<double>();
        flow.barrier.maxRounds = p.at("max_rounds").get<std::int64_t>();
        flow.barrier.maxIterations = p.at("max_iterations").get<std::int64_t>();
        flow.barrier.band = p.at("band").get<double>();
        flow.barrier.resolution = std::max(p.at("resolution").get<double>(), 32 * spacing);
        if (in.contains("surface")) flow.barrier.surface = array_indices(in["surface"].get<std::string>());
        flow.stepShare = p.at("step_share").get<double>();
        flow.tolerance = p.at("tolerance").get<double>();
        flow.moveTolerance = p.at("move_tolerance").get<double>();
        flow.maxSteps = p.at("max_steps").get<std::int64_t>();
        flow.stallSteps = p.at("stall_steps").get<std::int64_t>();
        const auto flowed = nxr::geometry::surface_barrier::flowToward(std::vector<double>(start.begin(), start.end()), array_indices(in.at("faces").get<std::string>()),
                                                                     std::vector<double>(target.begin(), target.end()), flow);
        y = acquire(size);
        for (std::size_t k = 0; k < size; ++k) y[k] = static_cast<T>(flowed.positions[k]);
        if (record) barrier_records.push_back(Json{{"output", main_out}, {"steps", flowed.steps}, {"reached", flowed.reached}, {"held", flowed.held}, {"settled", flowed.settled},
                                                   {"stalled", flowed.stalled}, {"largest_left", flowed.largestLeft}, {"largest_move", flowed.largestMove}, {"resolution", flow.barrier.resolution},
                                                   {"grid_seconds", flowed.gridSeconds}, {"pair_seconds", flowed.pairSeconds}, {"round_seconds", flowed.roundSeconds}});
      } else if (form == "reduce") {
        const auto r = reduce_cells(field_values(x_id).data(), cells_of_field(field_doc.at(x_id)), x_channels, p.at("rule").get<std::string>());
        y.assign(r.begin(), r.end());
      } else if (form == "chebyshev") {   // L-F02: the one recurrence (graphtransforms::chebyshevSeries) in M^-1 S over every channel at once, in double
        const auto& indptr = array_indices(in.at("indptr").get<std::string>());
        const auto& indices = array_indices(in.at("indices").get<std::string>());
        const auto& data = array_doubles(in.at("data").get<std::string>());
        const auto& mass = array_doubles(in.at("mass").get<std::string>());
        const auto& c = array_doubles(in.at("coefficients").get<std::string>());
        const Eigen::Map<const Eigen::SparseMatrix<double, Eigen::RowMajor, std::int32_t>> stiffness(cells, cells, static_cast<Index>(data.size()), indptr.data(),
                                                                                                     indices.data(), data.data());
        const Eigen::VectorXd inverseMass = Eigen::Map<const Eigen::VectorXd>(mass.data(), cells).cwiseInverse();
        const std::vector<T>& xv = field_values(x_id);
        // the field's values are [cells x channels], channels fastest: a row-major matrix, copied once into double
        const Eigen::MatrixXd x = Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(xv.data(), cells, channels).template cast<double>();
        const Eigen::MatrixXd series = nxr::spectral::graphtransforms::chebyshevSeries(
            [&](const Eigen::MatrixXd& Y) -> Eigen::MatrixXd { return inverseMass.asDiagonal() * (stiffness * Y); },
            Eigen::Map<const Eigen::VectorXd>(c.data(), static_cast<Index>(c.size())), p.at("lower").get<double>(), p.at("upper").get<double>(), x);
        y = acquire(size);
        Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(y.data(), cells, channels) = series.template cast<T>();
      } else if (form == "laplacian") {
        y = acquire(size);
        grid_laplacian(out_doc.at("manifold"), field_values(x_id).data(), channels, y.data());
      } else if (form == "restriction") {   // a gather, no matrix: the voxels whose index along the fixed axis is `index`, the other two axes in the stored order (the later fastest)
        y = acquire(size);
        const std::vector<T>& x = field_values(x_id);
        const Json& lattice = field_doc.at(x_id).at("manifold").at("shape");
        const std::array<Index, 3> count{lattice[0].get<Index>(), lattice[1].get<Index>(), lattice[2].get<Index>()};
        const std::array<Index, 3> stride{count[1] * count[2], count[2], 1};
        const auto fixed = static_cast<std::size_t>(p.at("axis_position").get<int>());
        const std::size_t earlier = fixed == 0 ? 1 : 0, later = fixed == 2 ? 1 : 2;
        const Index base = p.at("index").get<Index>() * stride[fixed];
        for (Index a = 0; a < count[earlier]; ++a)
          for (Index b = 0; b < count[later]; ++b) {
            const Index from = base + a * stride[earlier] + b * stride[later], to = a * count[later] + b;
            for (Index ch = 0; ch < channels; ++ch) y[static_cast<std::size_t>(to * channels + ch)] = x[static_cast<std::size_t>(from * channels + ch)];
          }
      } else {   // dense or sparse over the cells: one row an output cell (y = M x per channel)
        const Index x_cells = cells_of_field(field_doc.at(x_id));
        if (channels != x_channels) throw std::invalid_argument("operator '" + op.at("id").get<std::string>() + "': the C++ engine applies a matrix over the cells with one row an output cell");
        y = acquire(size);
        const T* x = field_values(x_id).data();
        T* out = y.data();
        if (form == "low_rank") {   // left (right x): the rank's coefficients first ([rank x channels], one pass over right), then one pass over left
          const auto& left = array_values(in.at("left").get<std::string>());
          const auto& right = array_values(in.at("right").get<std::string>());
          const Index rank = static_cast<Index>(right.size()) / x_cells;
          const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> coefficients =
              Eigen::Map<const RowMajor<T>>(right.data(), rank, x_cells) * Eigen::Map<const RowMajor<T>>(x, x_cells, channels);
          for_blocks(cells, block_of(rank, sizeof(T)), [&](Index r0, Index r1) {
            Eigen::Map<RowMajor<T>>(out + r0 * channels, r1 - r0, channels).noalias() = Eigen::Map<const RowMajor<T>>(left.data() + r0 * rank, r1 - r0, rank) * coefficients;
          });
        } else if (form == "dense") {
          const auto& m = array_values(in.at("values").get<std::string>());
          for_blocks(cells, block_of(x_cells, sizeof(T)), [&](Index r0, Index r1) {
            Eigen::Map<RowMajor<T>>(out + r0 * channels, r1 - r0, channels).noalias() =
                Eigen::Map<const RowMajor<T>>(m.data() + r0 * x_cells, r1 - r0, x_cells) * Eigen::Map<const RowMajor<T>>(x, x_cells, channels);
          });
        } else {
          const auto& data = array_values(in.at("data").get<std::string>());
          const auto& indices = array_indices(in.at("indices").get<std::string>());
          const auto& indptr = array_indices(in.at("indptr").get<std::string>());
          for_blocks(cells, 1024, [&](Index r0, Index r1) {
            for (Index r = r0; r < r1; ++r) {
              T* to = out + r * channels;
              std::fill(to, to + channels, T(0));
              for (Index e = indptr[static_cast<std::size_t>(r)]; e < indptr[static_cast<std::size_t>(r + 1)]; ++e)
                for (Index ch = 0; ch < channels; ++ch) to[ch] += data[static_cast<std::size_t>(e)] * x[indices[static_cast<std::size_t>(e)] * channels + ch];
            }
          });
        }
      }
    }
    if (!epilogue_done && !epilogue.empty()) {
      T* out = y.data();
      for_blocks(cells, 4096, [&](Index c0, Index c1) { apply_all(epilogue, out, c0, c1, channels); });
    }
    values[st.output] = std::move(y);
    peak = std::max(peak, live_bytes());
    for (const std::size_t o : ops_of(st))   // the fields this step read for the last time
      for (const auto& [role, ref] : ops[o].at("inputs").items()) {
        if (!ref.is_string()) continue;
        const std::string id = ref.get<std::string>();
        if (!held_ids.count(id) && last_read.count(id) && last_read.at(id) == step_index) release(id);
      }
    if (!held_ids.count(st.output) && !last_read.count(st.output)) release(st.output);   // made and read by no step: not kept
    if (record) {
      Json fused = Json::array();
      for (const auto& e : st.epilogue) fused.push_back(ops[e.first].at("form"));
      steps.push_back(Json{{"id", op.at("id")}, {"form", form}, {"output", st.output}, {"cells", cells}, {"channels", channels},
                           {"parts", st.parts.empty() ? 1 : st.parts.size()}, {"absorbed", st.absorbed.size()}, {"gathered", st.gathered.size()}, {"epilogue", fused},
                           {"seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - step_started).count()}});
    }
  }
  if (record)
    *record = Json{{"steps", std::move(steps)}, {"operators", ops.size()}, {"peak_bytes", peak}, {"value_bytes", sizeof(T)}, {"threads", engine_threads()}, {"barrier_flows", barrier_records},
                   {"seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()}};

  std::map<std::string, std::shared_ptr<cl::Instance>> held;
  for (const auto& h : doc.at("held")) {
    const std::string id = h;
    const Json& f = field_doc.at(id);
    const auto on = manifolds.at(f.at("manifold").at("id").get<std::string>());
    auto& v = field_values(id);
    const std::int64_t cells = cells_of_field(f), channels = f.at("channels");
    const std::string name = f.value("name", id);
    const std::vector<int> bidegree = bidegree_of_field(f);   // a product's cells above rank 3 (or of one bidegree): named by it, the rank their sum
    if (binary.count(id)) {   // a threshold's output: the selection of the cells it keeps (any channel's 1)
      std::vector<std::int64_t> kept;
      for (std::int64_t c = 0; c < cells; ++c)
        for (std::int64_t ch = 0; ch < channels; ++ch)
          if (v[static_cast<std::size_t>(c * channels + ch)] != 0) { kept.push_back(c); break; }
      const std::int64_t k = static_cast<std::int64_t>(kept.size());
      held[id] = cl::Selection::cells(on, cl::memory_source(std::move(kept), {k}), bidegree.empty() ? f.value("rank", 0) : 0, name, id, bidegree);
      continue;
    }
    if (labelled.count(id)) {   // an expression declared a labelling: its values are the integer codes (-1: none)
      std::vector<std::int32_t> codes(v.size());
      for (std::size_t k = 0; k < codes.size(); ++k) {
        if (!std::isfinite(static_cast<double>(v[k]))) throw std::invalid_argument("the labelling '" + name + "': its formula gave a value that is no code (" + std::to_string(static_cast<double>(v[k])) + " at cell " + std::to_string(k) + ")");
        codes[k] = static_cast<std::int32_t>(std::lround(static_cast<double>(v[k])));
      }
      held[id] = cl::Field::labelling(on, cl::memory_source(std::move(codes), {cells}), {}, bidegree.empty() ? f.value("rank", 0) : 0, name, id, bidegree);
      continue;
    }
    // HELD IN THE TYPE THE DESCRIPTION STATES (its data_type: the run's precision, precision following the input); float32 only where it says so
    std::vector<std::int64_t> shape{cells};
    if (channels > 1) shape.push_back(channels);
    const auto size = static_cast<std::size_t>(cells * channels);
    const auto held_in = [&](auto zero) {
      using V = decltype(zero);
      std::vector<V> out;
      if constexpr (std::is_same_v<T, V>) out = std::move(v);
      else out.assign(v.begin(), v.end());
      out.resize(size);
      return cl::memory_source(std::move(out), shape);
    };
    const std::string data_type = f.value("data_type", std::string(std::is_same_v<T, float> ? "float32" : "float64"));
    if (data_type != "float32" && data_type != "float64") throw std::invalid_argument("the held field '" + name + "': the C++ engine holds float32 or float64 values, not " + data_type);
    if (f.contains("ranks")) {   // on stacked cells of several ranks (a mixed form), the blocks in the order of its ranks
      held[id] = cl::Field::stacked(on, data_type == "float32" ? held_in(float{}) : held_in(double{}), f["ranks"].get<std::vector<int>>(), name, f.value("value_type", std::string("scalar")),
                                    f.value("unit", std::string()), id);
      continue;
    }
    held[id] = cl::Field::made(on, data_type == "float32" ? held_in(float{}) : held_in(double{}), name, f.value("value_type", std::string("scalar")), f.value("unit", std::string()), id,
                               bidegree.empty() ? f.value("rank", 0) : 0, bidegree);
  }
  return held;
}

}  // namespace

namespace {

// THE C++ ENGINE'S RUN of a description (registered as the engine "C++": the forms it runs are `realised()`)
std::map<std::string, std::shared_ptr<cl::Instance>> run_on_cpu(const Composition& composition, const Description& d, Json* record) {
  // PRECISION FOLLOWS THE INPUT: double when any input field is float64; float when the input fields are float32 (integer fields alone, or none: double)
  bool any_double = false, any_float = false;
  for (const auto& f : composition.fields) {
    if (!f) continue;
    const auto a = d.arrays.find(f->id());
    if (a == d.arrays.end()) continue;
    const std::string dt = a->second->dtype();
    any_double = any_double || dt == "float64";
    any_float = any_float || dt == "float32";
  }
  if (any_float && !any_double) return run<float>(composition, d, record);
  return run<double>(composition, d, record);
}

}  // namespace

std::map<std::string, std::shared_ptr<cl::Instance>> execute(const Composition& composition, Json* record) {
  static const bool registered = [] {   // the C++ engine, the first registered
    // its memory: the host's physical memory, measured (the memory plan of a step over pieces divides it by the bytes a piece needs)
    const auto host_bytes = [] { return static_cast<std::int64_t>(sysconf(_SC_PHYS_PAGES)) * static_cast<std::int64_t>(sysconf(_SC_PAGE_SIZE)); };
    register_engine(Engine{"C++", [](const std::string& form) { return realised().count(form) > 0; }, run_on_cpu, host_bytes});
    return true;
  }();
  (void)registered;
  if (gives_objects(composition)) return dispatch::execute_staged(composition, record);   // steps that give objects of any class: run in order (dispatch.cpp)
  const Description d = describe(composition);
  return engine_for(d.document).run(composition, d, record);
}

}  // namespace nxr::session
