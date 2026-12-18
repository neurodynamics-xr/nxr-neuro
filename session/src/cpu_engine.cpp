// THE C++ ENGINE (nxr/session/describe.h `execute`): a description run on the CPU. The session planned it (check_fits, describe); this only executes, one
// pass over all cells and channels a step. Values are [cells x channels], channels fastest, computed in double and handed back as float32 (the
// description's 4 bytes a value).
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
#include <vector>

#include <Eigen/Dense>

#include "nxr/geometry/lattice.h"
#include "nxr/grids/roll_up.h"
#include "nxr/io/classes/classes.h"
#include "nxr/linear_algebra/expression.h"
#include "nxr/session/describe.h"

namespace nxr::session {

namespace cl = nxr::io::classes;
using io::Json;

namespace {

const std::set<std::string>& realised() {
  static const std::set<std::string> forms = {"expression", "threshold", "laplacian", "add", "multiply", "maximum", "dense", "sparse", "neighbour_sum", "restriction", "convolution", "sample_at_points", "channel_map", "reduce"};
  return forms;
}

std::vector<double> doubles(const cl::ArraySource& a) {
  const auto bytes = a.read();
  const std::string dt = a.dtype();
  const std::size_t n = static_cast<std::size_t>(a.size());
  std::vector<double> out(n);
  auto from = [&](auto zero) {
    using S = decltype(zero);
    for (std::size_t k = 0; k < n; ++k) {
      S v;
      std::memcpy(&v, bytes.data() + k * sizeof(S), sizeof(S));
      out[k] = static_cast<double>(v);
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

std::int64_t cells_of(const Json& manifold, int rank = 0) {
  if (manifold.at("kind") == "lattice") {
    std::int64_t n = 1;
    for (const auto& d : manifold.at("shape")) n *= d.get<std::int64_t>();
    return n;
  }
  if (rank == 0) return manifold.at("count").get<std::int64_t>();
  return manifold.at("cells").at(static_cast<std::size_t>(rank)).get<std::int64_t>();   // checked by check_fits: recorded
}
// a field's count of cells: its manifold's cells of the field's rank
std::int64_t cells_of_field(const Json& field) { return cells_of(field.at("manifold"), field.value("rank", 0)); }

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
    std::vector<std::vector<double>*> idx;
    for (int a = 0; a < 3; ++a) idx.push_back(&cols[c["names"][a].get<std::string>()]);
    auto &x = cols["x"], &y = cols["y"], &z = cols["z"];
    for (auto* v : idx) v->resize(n);
    x.resize(n), y.resize(n), z.resize(n);
    std::size_t l = 0;
    for (std::int64_t i = 0; i < D; ++i)
      for (std::int64_t j = 0; j < H; ++j)
        for (std::int64_t k = 0; k < W; ++k, ++l) {
          const double v[3] = {double(i), double(j), double(k)};
          for (int a = 0; a < 3; ++a) (*idx[a])[l] = v[a];
          x[l] = m[0][0].get<double>() * v[0] + m[0][1].get<double>() * v[1] + m[0][2].get<double>() * v[2] + m[0][3].get<double>();
          y[l] = m[1][0].get<double>() * v[0] + m[1][1].get<double>() * v[1] + m[1][2].get<double>() * v[2] + m[1][3].get<double>();
          z[l] = m[2][0].get<double>() * v[0] + m[2][1].get<double>() * v[1] + m[2][2].get<double>() * v[2] + m[2][3].get<double>();
        }
  } else {   // positions [n x 3]
    auto &x = cols["x"], &y = cols["y"], &z = cols["z"];
    x.resize(n), y.resize(n), z.resize(n);
    for (std::size_t k = 0; k < n; ++k) x[k] = (*positions)[3 * k], y[k] = (*positions)[3 * k + 1], z[k] = (*positions)[3 * k + 2];
  }
  return cols;
}

// the grid graph's Laplacian L = D - A on a line [n] or a lattice [D, H, W] (C order), per channel
std::vector<double> grid_laplacian(const Json& manifold, const std::vector<double>& x, std::int64_t channels) {
  std::vector<std::int64_t> shape;
  if (manifold.at("kind") == "lattice")
    for (const auto& d : manifold.at("shape")) shape.push_back(d.get<std::int64_t>());
  else
    shape.push_back(manifold.at("count").get<std::int64_t>());
  std::vector<std::int64_t> stride(shape.size(), 1);
  for (std::size_t a = shape.size() - 1; a > 0; --a) stride[a - 1] = stride[a] * shape[a];
  const std::int64_t cells = stride[0] * shape[0];
  std::vector<double> out(x.size(), 0.0);
  for (std::int64_t l = 0; l < cells; ++l) {
    std::int64_t rest = l;
    for (std::size_t a = 0; a < shape.size(); ++a) {
      const std::int64_t at = rest / stride[a];
      rest %= stride[a];
      for (const int step : {-1, 1}) {
        if (at + step < 0 || at + step >= shape[a]) continue;
        const std::int64_t nb = l + step * stride[a];
        for (std::int64_t ch = 0; ch < channels; ++ch) out[l * channels + ch] += x[l * channels + ch] - x[nb * channels + ch];
      }
    }
  }
  return out;
}

// s(c) = 1[f(c) in A]: A an interval [low, high) (a missing end is open) or a set of codes
std::vector<double> threshold_values(const std::vector<double>& x, const Json& p) {
  const double lo = p.contains("low") ? p["low"].get<double>() : -std::numeric_limits<double>::infinity();
  const double hi = p.contains("high") ? p["high"].get<double>() : std::numeric_limits<double>::infinity();
  std::set<double> codes;
  if (p.contains("codes"))
    for (const auto& c : p["codes"]) codes.insert(c.get<double>());
  std::vector<double> y(x.size());
  for (std::size_t k = 0; k < y.size(); ++k) y[k] = p.contains("codes") ? double(codes.count(x[k]) > 0) : double(x[k] >= lo && x[k] < hi);
  return y;
}

// A CONVOLUTION (L-F02 on a lattice), cross-correlation as torch's conv3d (weights [out, in, k, k, k]) and conv_transpose3d (weights [in, out, k, k, k]): one
// pass over the output (forward) or the input (transposed), the taps of a voxel read once and reused for every output channel, then the epilogue (bias, the
// added field, the rectifier) in the same pass. Values are [voxels x channels], channels fastest; the lattice's last axis is fastest.
void convolve(const std::vector<double>& x, const std::array<std::int64_t, 3>& in_shape, std::int64_t in_channels, const std::vector<double>& weights,
              std::int64_t out_channels, const std::array<std::int64_t, 3>& out_shape, std::int64_t kernel, std::int64_t stride, std::int64_t pad, bool transpose,
              const std::vector<double>* bias, const std::vector<double>* added, bool relu, std::vector<double>& y) {
  const std::int64_t taps = kernel * kernel * kernel;
  std::vector<double> by_tap(static_cast<std::size_t>(taps * in_channels * out_channels));   // [tap][in][out]: the output channels contiguous
  for (std::int64_t a = 0; a < out_channels; ++a)
    for (std::int64_t b = 0; b < in_channels; ++b)
      for (std::int64_t t = 0; t < taps; ++t)
        by_tap[static_cast<std::size_t>((t * in_channels + b) * out_channels + a)] = weights[static_cast<std::size_t>(transpose ? (b * out_channels + a) * taps + t : (a * in_channels + b) * taps + t)];
  const auto voxel = [](const std::array<std::int64_t, 3>& n, std::int64_t i, std::int64_t j, std::int64_t k) { return (i * n[1] + j) * n[2] + k; };
  if (!transpose) {
    for (std::int64_t i = 0; i < out_shape[0]; ++i)
      for (std::int64_t j = 0; j < out_shape[1]; ++j)
        for (std::int64_t k = 0; k < out_shape[2]; ++k) {
          double* out = &y[static_cast<std::size_t>(voxel(out_shape, i, j, k) * out_channels)];
          for (std::int64_t a = 0; a < kernel; ++a) {
            const std::int64_t ii = i * stride - pad + a;
            if (ii < 0 || ii >= in_shape[0]) continue;
            for (std::int64_t b = 0; b < kernel; ++b) {
              const std::int64_t jj = j * stride - pad + b;
              if (jj < 0 || jj >= in_shape[1]) continue;
              for (std::int64_t c = 0; c < kernel; ++c) {
                const std::int64_t kk = k * stride - pad + c;
                if (kk < 0 || kk >= in_shape[2]) continue;
                const double* from = &x[static_cast<std::size_t>(voxel(in_shape, ii, jj, kk) * in_channels)];
                const double* tap = &by_tap[static_cast<std::size_t>(((a * kernel + b) * kernel + c) * in_channels * out_channels)];
                for (std::int64_t m = 0; m < in_channels; ++m)
                  for (std::int64_t o = 0; o < out_channels; ++o) out[o] += from[m] * tap[m * out_channels + o];
              }
            }
          }
        }
  } else {   // each input voxel adds its taps to the output voxels i stride - pad + tap
    for (std::int64_t i = 0; i < in_shape[0]; ++i)
      for (std::int64_t j = 0; j < in_shape[1]; ++j)
        for (std::int64_t k = 0; k < in_shape[2]; ++k) {
          const double* from = &x[static_cast<std::size_t>(voxel(in_shape, i, j, k) * in_channels)];
          for (std::int64_t a = 0; a < kernel; ++a) {
            const std::int64_t ii = i * stride - pad + a;
            if (ii < 0 || ii >= out_shape[0]) continue;
            for (std::int64_t b = 0; b < kernel; ++b) {
              const std::int64_t jj = j * stride - pad + b;
              if (jj < 0 || jj >= out_shape[1]) continue;
              for (std::int64_t c = 0; c < kernel; ++c) {
                const std::int64_t kk = k * stride - pad + c;
                if (kk < 0 || kk >= out_shape[2]) continue;
                double* out = &y[static_cast<std::size_t>(voxel(out_shape, ii, jj, kk) * out_channels)];
                const double* tap = &by_tap[static_cast<std::size_t>(((a * kernel + b) * kernel + c) * in_channels * out_channels)];
                for (std::int64_t m = 0; m < in_channels; ++m)
                  for (std::int64_t o = 0; o < out_channels; ++o) out[o] += from[m] * tap[m * out_channels + o];
              }
            }
          }
        }
  }
  const std::int64_t voxels = out_shape[0] * out_shape[1] * out_shape[2];   // the epilogue: + bias, + the added field, the rectifier
  for (std::int64_t v = 0; v < voxels; ++v)
    for (std::int64_t o = 0; o < out_channels; ++o) {
      double& value = y[static_cast<std::size_t>(v * out_channels + o)];
      if (bias) value += (*bias)[static_cast<std::size_t>(o)];
      if (added) value += (*added)[static_cast<std::size_t>(v * out_channels + o)];
      if (relu && value < 0) value = 0;
    }
}

// THE READ OF A VOLUME'S VALUES AT POINTS (L-M25), trilinear with corners aligned: nxr::geometry::lattice::sample at voxel indices, which the positions are
// brought to by the stated coordinates (millimetres through the inverse of the volume's voxel-to-mm transform; voxel indices; torch's normalised grid, x along
// the last axis, index (c + 1) / 2 (n - 1)), or lattice::resample at every voxel of another lattice through the affine map. One pass a channel over the points;
// the volume's values of a channel are read once.
std::vector<double> sample_volume(const std::vector<double>& x, const std::array<std::int64_t, 3>& shape, std::int64_t channels, const std::vector<double>* positions,
                                  const Json& p, const std::array<std::int64_t, 3>& target_shape, std::int64_t count) {
  namespace lattice = nxr::geometry::lattice;
  const bool clamp = p.at("outside") == "clamp";
  const lattice::Outside outside = clamp ? lattice::Outside::border : lattice::Outside::fill;
  const std::int64_t voxels = shape[0] * shape[1] * shape[2];
  std::vector<double> out(static_cast<std::size_t>(count * channels));
  std::vector<double> plane(static_cast<std::size_t>(voxels)), voxel;
  if (positions) {   // the positions as voxel indices [count x 3]
    voxel.resize(positions->size());
    const std::string coordinates = p.at("coordinates");
    if (coordinates == "voxel") {
      voxel = *positions;
    } else if (coordinates == "normalised") {
      for (std::int64_t q = 0; q < count; ++q)
        for (int a = 0; a < 3; ++a) {   // the grid's x is the last axis, y the middle, z the first
          const double c = (*positions)[static_cast<std::size_t>(3 * q + (2 - a))];
          voxel[static_cast<std::size_t>(3 * q + a)] = (c + 1.0) / 2.0 * static_cast<double>(shape[static_cast<std::size_t>(a)] - 1);
        }
    } else {
      Eigen::Matrix4d to_mm;
      for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) to_mm(r, c) = p.at("voxel_to_mm").at(static_cast<std::size_t>(r)).at(static_cast<std::size_t>(c)).get<double>();
      const Eigen::Matrix4d to_voxel = to_mm.inverse();
      for (std::int64_t q = 0; q < count; ++q) {
        const Eigen::Vector4d v = to_voxel * Eigen::Vector4d((*positions)[static_cast<std::size_t>(3 * q)], (*positions)[static_cast<std::size_t>(3 * q + 1)],
                                                              (*positions)[static_cast<std::size_t>(3 * q + 2)], 1.0);
        for (int a = 0; a < 3; ++a) voxel[static_cast<std::size_t>(3 * q + a)] = v[a];
      }
    }
  }
  std::array<double, 16> affine{};
  if (!positions)
    for (std::size_t e = 0; e < 16; ++e) affine[e] = p.at("affine").at(e).get<double>();
  for (std::int64_t c = 0; c < channels; ++c) {
    for (std::int64_t v = 0; v < voxels; ++v) plane[static_cast<std::size_t>(v)] = x[static_cast<std::size_t>(v * channels + c)];
    const std::vector<double> read = positions ? lattice::sample(plane, shape, voxel, lattice::Interpolation::trilinear, outside, 0.0)
                                               : lattice::resample(plane, shape, target_shape, affine, lattice::Interpolation::trilinear, outside, 0.0);
    for (std::int64_t q = 0; q < count; ++q) out[static_cast<std::size_t>(q * channels + c)] = read[static_cast<std::size_t>(q)];
  }
  return out;
}

// A MAP ON THE CHANNELS (L-O02; the form channel_map): at every cell y = W x + bias (+ the added field), then the rectifier when stated, in one pass: each cell's
// input channels are read once and every output channel is made from them. weights [out, in] (row-major).
void map_channels(const std::vector<double>& x, std::int64_t cells, std::int64_t in_channels, const std::vector<double>& weights, std::int64_t out_channels,
                  const std::vector<double>* bias, const std::vector<double>* added, bool relu, std::vector<double>& y) {
  for (std::int64_t c = 0; c < cells; ++c) {
    const double* from = &x[static_cast<std::size_t>(c * in_channels)];
    for (std::int64_t o = 0; o < out_channels; ++o) {
      const double* row = &weights[static_cast<std::size_t>(o * in_channels)];
      double value = bias ? (*bias)[static_cast<std::size_t>(o)] : 0.0;
      for (std::int64_t i = 0; i < in_channels; ++i) value += row[i] * from[i];
      if (added) value += (*added)[static_cast<std::size_t>(c * out_channels + o)];
      y[static_cast<std::size_t>(c * out_channels + o)] = relu && value < 0 ? 0.0 : value;
    }
  }
}

// A REDUCTION OVER ALL THE CELLS (L-ME01; the form reduce): one value a channel, the minimum or the maximum, by the measures registry's merge rules through
// nxr::selection::roll_values with one group holding every cell (a NaN among the cells gives NaN, as the roll-up says). values [cells x channels].
std::vector<double> reduce_cells(const std::vector<double>& x, std::int64_t cells, std::int64_t channels, const std::string& rule) {
  nxr::selection::Elements all;
  all.size = cells;
  all.offsets = {0, cells};
  all.elements.resize(static_cast<std::size_t>(cells));
  for (std::int64_t c = 0; c < cells; ++c) all.elements[static_cast<std::size_t>(c)] = c;
  Eigen::MatrixXd rows(channels, cells);   // a row a channel, a column a cell
  for (std::int64_t c = 0; c < cells; ++c)
    for (std::int64_t ch = 0; ch < channels; ++ch) rows(ch, c) = x[static_cast<std::size_t>(c * channels + ch)];
  const Eigen::MatrixXd out = nxr::selection::roll_values(nxr::selection::Registry::standard(), rule == "maximum" ? "max" : "min", rows, nullptr, all);
  return std::vector<double>(out.data(), out.data() + out.size());
}

}  // namespace

std::map<std::string, std::shared_ptr<cl::Instance>> execute(const Composition& composition, Json* record) {
  // the manifolds by id, for the outputs' objects
  std::map<std::string, std::shared_ptr<cl::Manifold>> manifolds;
  for (const auto& f : composition.fields)
    if (f) manifolds[std::get<std::shared_ptr<cl::Manifold>>(f->relation("manifold"))->id()] = std::get<std::shared_ptr<cl::Manifold>>(f->relation("manifold"));
  for (const auto& s : composition.steps)
    for (const char* end : {"from_manifold", "to_manifold"}) {
      const cl::Related r = s.op->relation(end);
      if (const auto* m = std::get_if<std::shared_ptr<cl::Manifold>>(&r); m && *m) manifolds[(*m)->id()] = *m;
    }

  const Description d = describe(composition);
  const Json& doc = d.document;
  for (const auto& op : doc.at("operators"))
    if (!realised().count(op.at("form").get<std::string>()))
      throw std::invalid_argument("operator '" + op.at("id").get<std::string>() + "' (" + op.at("form").get<std::string>() + "): not realised on the C++ engine yet");

  std::map<std::string, Json> field_doc;
  std::map<std::string, std::vector<double>> values;   // by field id, [cells x channels]
  auto field_values = [&](const std::string& id) -> const std::vector<double>& {
    auto it = values.find(id);
    if (it == values.end()) it = values.emplace(id, doubles(*d.arrays.at(id))).first;
    return it->second;
  };
  std::map<std::string, std::vector<double>> array_cache;
  auto array_values = [&](const std::string& id) -> const std::vector<double>& {
    auto it = array_cache.find(id);
    if (it == array_cache.end()) it = array_cache.emplace(id, doubles(*d.arrays.at(id))).first;
    return it->second;
  };
  for (const auto& f : doc.at("fields")) field_doc[f.at("id").get<std::string>()] = f;
  const Json checked = check_fits(composition);   // every made field's attributes (cells, channels), by id
  for (const auto& f : checked) field_doc[f.at("id").get<std::string>()] = f;
  std::set<std::string> binary, labelled;

  // EACH FIELD'S VALUES LIVE FROM THE STEP THAT MAKES (or first reads) THEM TO THE LAST STEP THAT READS THEM, unless held: freed then, so the engine holds
  // what the description's workspace says, not every intermediate of the run
  std::set<std::string> held_ids;
  for (const auto& h : doc.at("held")) held_ids.insert(h.get<std::string>());
  std::map<std::string, std::size_t> last_read;
  {
    std::size_t i = 0;
    for (const auto& op : doc.at("operators")) {
      for (const auto& [role, ref] : op.at("inputs").items())
        if (ref.is_string()) last_read[ref.get<std::string>()] = i;
      ++i;
    }
  }
  const auto live_bytes = [&]() {
    std::size_t n = 0;
    for (const auto& [id, v] : values) n += v.size();
    for (const auto& [id, v] : array_cache) n += v.size();
    return n * sizeof(double);
  };
  std::size_t peak = 0;
  Json steps = Json::array();
  const auto started = std::chrono::steady_clock::now();
  std::size_t step_index = 0;

  for (const auto& op : doc.at("operators")) {
    const auto step_started = std::chrono::steady_clock::now();
    const std::string form = op.at("form"), out_id = op.at("output");
    const Json& in = op.at("inputs");
    const Json& p = op.at("params");
    const Json& out_doc = field_doc.at(out_id);
    const std::int64_t cells = cells_of_field(out_doc), channels = out_doc.at("channels");
    std::vector<double> y(static_cast<std::size_t>(cells * channels), 0.0);

    if (form == "expression") {   // each formula into its component (the components fastest, as every field of channels is laid out)
      if (p.value("frame", std::string("ambient")) == "tangent")
        throw std::invalid_argument("operator '" + op.at("id").get<std::string>() + "': a field in a surface's tangent frame is not realised on the C++ engine yet (it needs the surface's tangent frame)");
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
      const std::vector<double>* positions = in.contains("positions") ? &array_values(in["positions"].get<std::string>()) : nullptr;
      const auto cols = coordinate_columns(p.at("coordinates"), cells, positions, needed);
      std::map<std::string, std::vector<double>> broadcast;   // a one-cell field's value, repeated at every cell
      std::vector<double> component(channels == 1 ? 0 : static_cast<std::size_t>(cells));
      for (std::size_t k = 0; k < formulas.size(); ++k) {
        std::vector<const double*> columns;
        for (const auto& v : formulas[k].variables()) {
          if (!is_field_variable(in, v)) {
            columns.push_back(cols.at(v).data());
            continue;
          }
          const std::vector<double>& values = field_values(in[v].get<std::string>());   // one channel (check_fits)
          if (static_cast<std::int64_t>(values.size()) == cells) {
            columns.push_back(values.data());
          } else {   // the field has one cell: its value at every cell
            auto& repeated = broadcast[v];
            if (repeated.empty()) repeated.assign(static_cast<std::size_t>(cells), values.at(0));
            columns.push_back(repeated.data());
          }
        }
        if (channels == 1) {
          formulas[k].evaluate(columns, static_cast<std::size_t>(cells), y.data());
        } else {
          formulas[k].evaluate(columns, static_cast<std::size_t>(cells), component.data());
          for (std::int64_t c = 0; c < cells; ++c) y[static_cast<std::size_t>(c * channels) + k] = component[static_cast<std::size_t>(c)];
        }
      }
      if (out_doc.at("value_type") == "integer") labelled.insert(out_id);
    } else {
      const std::string x_id = in.at("x");
      const std::vector<double>& x = field_values(x_id);
      const std::int64_t x_channels = field_doc.at(x_id).at("channels");
      if (form == "threshold") {
        y = threshold_values(x, p);
        binary.insert(out_id);
      } else if (form == "convolution") {
        const Json& in_shape_doc = field_doc.at(x_id).at("manifold").at("shape");
        const Json& out_shape_doc = out_doc.at("manifold").at("shape");
        const std::array<std::int64_t, 3> in_shape{in_shape_doc[0].get<std::int64_t>(), in_shape_doc[1].get<std::int64_t>(), in_shape_doc[2].get<std::int64_t>()};
        const std::array<std::int64_t, 3> out_shape{out_shape_doc[0].get<std::int64_t>(), out_shape_doc[1].get<std::int64_t>(), out_shape_doc[2].get<std::int64_t>()};
        const std::vector<double>* bias = in.contains("bias") ? &array_values(in["bias"].get<std::string>()) : nullptr;
        const std::vector<double>* added = in.contains("add") ? &field_values(in["add"].get<std::string>()) : nullptr;
        convolve(x, in_shape, x_channels, array_values(in.at("weights").get<std::string>()), channels, out_shape, p.at("kernel").get<std::int64_t>(),
                 p.at("stride").get<std::int64_t>(), p.at("pad").get<std::int64_t>(), p.at("transpose").get<bool>(), bias, added, p.at("relu").get<bool>(), y);
      } else if (form == "sample_at_points") {
        const Json& in_doc = field_doc.at(x_id).at("manifold").at("shape");
        const std::array<std::int64_t, 3> shape{in_doc[0].get<std::int64_t>(), in_doc[1].get<std::int64_t>(), in_doc[2].get<std::int64_t>()};
        std::array<std::int64_t, 3> target{1, 1, 1};
        const std::vector<double>* positions = nullptr;
        if (out_doc.at("manifold").at("kind") == "lattice") {
          for (std::size_t a = 0; a < 3; ++a) target[a] = out_doc.at("manifold").at("shape")[a].get<std::int64_t>();
        } else {
          positions = in.contains("points") ? &field_values(in["points"].get<std::string>()) : &array_values(in.at("positions").get<std::string>());
        }
        y = sample_volume(x, shape, x_channels, positions, p, target, cells);
      } else if (form == "channel_map") {
        const std::vector<double>* bias = in.contains("bias") ? &array_values(in["bias"].get<std::string>()) : nullptr;
        const std::vector<double>* added = in.contains("add") ? &field_values(in["add"].get<std::string>()) : nullptr;
        map_channels(x, cells, x_channels, array_values(in.at("weights").get<std::string>()), channels, bias, added, p.at("relu").get<bool>(), y);
      } else if (form == "reduce") {
        y = reduce_cells(x, cells_of_field(field_doc.at(x_id)), x_channels, p.at("rule").get<std::string>());
      } else if (form == "laplacian") {
        y = grid_laplacian(out_doc.at("manifold"), x, channels);
      } else if (form == "add" || form == "multiply" || form == "maximum") {
        std::vector<double> other(y.size());
        if (in.contains("y")) {
          const std::string y_id = in["y"];
          if (field_doc.count(y_id)) other = field_values(y_id);
          else {
            const auto& a = array_values(y_id);
            const std::size_t len = a.size();
            const std::string over = p.contains("over") ? p["over"].get<std::string>()
                                     : len == static_cast<std::size_t>(channels) ? "channels"
                                     : len == static_cast<std::size_t>(cells)    ? "cells"
                                                                                 : "elements";
            for (std::int64_t c = 0; c < cells; ++c)
              for (std::int64_t ch = 0; ch < channels; ++ch)
                other[c * channels + ch] = over == "channels" ? a[ch] : over == "cells" ? a[c] : a[c * channels + ch];
          }
        } else {
          std::fill(other.begin(), other.end(), p.at("c").get<double>());
        }
        for (std::size_t k = 0; k < y.size(); ++k)
          y[k] = form == "add" ? x[k] + other[k] : form == "multiply" ? x[k] * other[k] : std::max(x[k], other[k]);
      } else if (form == "restriction") {   // a gather, no matrix: the voxels whose index along the fixed axis is `index`, the other two axes in the stored order (the later fastest)
        const Json& lattice = field_doc.at(x_id).at("manifold").at("shape");
        const std::array<std::int64_t, 3> count{lattice[0].get<std::int64_t>(), lattice[1].get<std::int64_t>(), lattice[2].get<std::int64_t>()};
        const std::array<std::int64_t, 3> stride{count[1] * count[2], count[2], 1};
        const auto fixed = static_cast<std::size_t>(p.at("axis_position").get<int>());
        const std::size_t earlier = fixed == 0 ? 1 : 0, later = fixed == 2 ? 1 : 2;
        const std::int64_t base = p.at("index").get<std::int64_t>() * stride[fixed];
        for (std::int64_t a = 0; a < count[earlier]; ++a)
          for (std::int64_t b = 0; b < count[later]; ++b) {
            const std::int64_t from = base + a * stride[earlier] + b * stride[later], to = a * count[later] + b;
            for (std::int64_t ch = 0; ch < channels; ++ch) y[to * channels + ch] = x[from * channels + ch];
          }
      } else if (form == "neighbour_sum") {
        const std::string t_id = in.at("table");
        const auto& table = array_values(t_id);
        const std::int64_t K = static_cast<std::int64_t>(table.size()) / cells;
        for (std::int64_t c = 0; c < cells; ++c)
          for (std::int64_t k = 0; k < K; ++k) {
            const auto nb = static_cast<std::int64_t>(table[c * K + k]);
            if (nb < 0) continue;
            for (std::int64_t ch = 0; ch < channels; ++ch) y[c * channels + ch] += x[nb * channels + ch];
          }
      } else if (form == "dense" && p.at("over") == "channels") {   // y[c, o] = sum_i W[o, i] x[c, i]
        const auto& w = array_values(in.at("values").get<std::string>());
        for (std::int64_t c = 0; c < cells; ++c)
          for (std::int64_t o = 0; o < channels; ++o) {
            double s = 0;
            for (std::int64_t i = 0; i < x_channels; ++i) s += w[o * x_channels + i] * x[c * x_channels + i];
            y[c * channels + o] = s;
          }
      } else {   // dense or sparse over the cells: one row an output cell (y = M x per channel)
        const std::int64_t x_cells = cells_of_field(field_doc.at(x_id));
        if (channels != x_channels) throw std::invalid_argument("operator '" + op.at("id").get<std::string>() + "': the C++ engine applies a matrix over the cells with one row an output cell");
        if (form == "dense") {
          const auto& m = array_values(in.at("values").get<std::string>());
          for (std::int64_t r = 0; r < cells; ++r)
            for (std::int64_t c = 0; c < x_cells; ++c)
              for (std::int64_t ch = 0; ch < channels; ++ch) y[r * channels + ch] += m[r * x_cells + c] * x[c * channels + ch];
        } else {
          const auto& data = array_values(in.at("data").get<std::string>());
          const auto& indices = array_values(in.at("indices").get<std::string>());
          const auto& indptr = array_values(in.at("indptr").get<std::string>());
          for (std::int64_t r = 0; r < cells; ++r)
            for (auto e = static_cast<std::int64_t>(indptr[r]); e < static_cast<std::int64_t>(indptr[r + 1]); ++e)
              for (std::int64_t ch = 0; ch < channels; ++ch) y[r * channels + ch] += data[e] * x[static_cast<std::int64_t>(indices[e]) * channels + ch];
        }
      }
    }
    values[out_id] = std::move(y);
    peak = std::max(peak, live_bytes());
    for (const auto& [role, ref] : in.items()) {   // the fields this step read for the last time
      if (!ref.is_string()) continue;
      const std::string id = ref.get<std::string>();
      if (!held_ids.count(id) && last_read.at(id) == step_index && values.count(id)) values.erase(id);
    }
    if (!held_ids.count(out_id) && !last_read.count(out_id)) values.erase(out_id);   // made and read by no step: not kept
    if (record)
      steps.push_back(Json{{"id", op.at("id")}, {"form", form}, {"output", out_id}, {"cells", cells}, {"channels", channels},
                           {"seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - step_started).count()}});
    ++step_index;
  }
  if (record)
    *record = Json{{"steps", std::move(steps)}, {"peak_bytes", peak}, {"value_bytes", sizeof(double)},
                   {"seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()}};

  std::map<std::string, std::shared_ptr<cl::Instance>> held;
  for (const auto& h : doc.at("held")) {
    const std::string id = h;
    const Json& f = field_doc.at(id);
    const auto on = manifolds.at(f.at("manifold").at("id").get<std::string>());
    const auto& v = values.at(id);
    const std::int64_t cells = cells_of_field(f), channels = f.at("channels");
    const std::string name = f.value("name", id);
    if (binary.count(id)) {   // a threshold's output: the selection of the cells it keeps (any channel's 1)
      std::vector<std::int64_t> kept;
      for (std::int64_t c = 0; c < cells; ++c)
        for (std::int64_t ch = 0; ch < channels; ++ch)
          if (v[c * channels + ch] != 0) { kept.push_back(c); break; }
      const std::int64_t k = static_cast<std::int64_t>(kept.size());
      held[id] = cl::Selection::cells(on, cl::memory_source(std::move(kept), {k}), f.value("rank", 0), name, id);
      continue;
    }
    if (labelled.count(id)) {   // an expression declared a labelling: its values are the integer codes (-1: none)
      std::vector<std::int32_t> codes(v.size());
      for (std::size_t k = 0; k < codes.size(); ++k) {
        if (!std::isfinite(v[k])) throw std::invalid_argument("the labelling '" + name + "': its formula gave a value that is no code (" + std::to_string(v[k]) + " at cell " + std::to_string(k) + ")");
        codes[k] = static_cast<std::int32_t>(std::lround(v[k]));
      }
      held[id] = cl::Field::labelling(on, cl::memory_source(std::move(codes), {cells}), {}, f.value("rank", 0), name, id);
      continue;
    }
    std::vector<float> f32(v.begin(), v.end());
    std::vector<std::int64_t> shape{cells};
    if (channels > 1) shape.push_back(channels);
    held[id] = cl::Field::made(on, cl::memory_source(std::move(f32), shape), name, f.value("value_type", std::string("scalar")), f.value("unit", std::string()), id, f.value("rank", 0));
  }
  return held;
}

}  // namespace nxr::session
