// nxr-io — the projectors of a channels manifold as stored (Operators of kind `projector`) and how a reference composes them into one operator
// (nxr/io/projectors.h). Moved from the Brainstorm layer: nothing here is Brainstorm's.
#include "nxr/io/projectors.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "nxr/io/array_reader.h"
#include "nxr/io/errors.h"
#include "nxr/io/layout.h"

#include "nxr/linear_algebra/projection.h"

namespace nxr::io {

namespace {
using Mat = std::vector<double>;   // row-major
}  // namespace

std::vector<double> joint_projector(const std::vector<StoredProjector>& projectors, const ProjectorRule& rule, std::vector<std::string>* used) {
  if (projectors.empty()) return {};
  const std::size_t m = projectors.front().m;
  std::vector<std::size_t> ch = rule.channels;
  if (ch.empty()) for (std::size_t i = 0; i < m; ++i) ch.push_back(i);
  const std::size_t n = ch.size();
  for (std::size_t c : ch) if (c >= m) throw nxr::io::Error(code::invalid_argument, "a projector's channel is outside its channels");
  // the selected entries, in the file's order; the SSP vectors stacked as the columns of V [n x k]
  std::vector<const StoredProjector*> sel;
  for (const auto& p : projectors) {
    if (p.m != m) throw nxr::io::Error(code::invalid_argument, "the projectors " + projectors.front().name + " and " + p.name + " are on different channels");
    if (std::find(rule.statuses.begin(), rule.statuses.end(), p.status) != rule.statuses.end()) sel.push_back(&p);
  }
  std::stable_sort(sel.begin(), sel.end(), [](const StoredProjector* a, const StoredProjector* b) { return a->order < b->order; });
  std::vector<std::vector<double>> cols;
  std::vector<int> items;                                            // -1: the joint SSP (at its first entry's place), else the index in `sel` of a matrix projector
  bool ssp_placed = false;
  for (std::size_t i = 0; i < sel.size(); ++i) {
    const StoredProjector& p = *sel[i];
    if (used) used->push_back(p.name);
    if (p.kind != "ica" && !p.vectors.empty()) {
      for (const auto& v : p.vectors) {
        if (v.size() != m) throw nxr::io::Error(code::invalid_argument, p.name + ": a vector does not match its channels");
        std::vector<double> c(n);
        for (std::size_t r = 0; r < n; ++r) c[r] = v[ch[r]];
        cols.push_back(std::move(c));
      }
      if (!ssp_placed) { items.push_back(-1); ssp_placed = true; }
    } else {
      if (p.matrix.size() != m * m) throw nxr::io::Error(code::invalid_argument, p.name + ": its matrix does not match its channels");
      items.push_back(static_cast<int>(i));
    }
  }
  // the SSP operator I - U U^T over the stacked vectors (each rescaled to unit norm when the rule says): compute's (nxr/linear_algebra/projection.h, library L-E11);
  // empty when every vector is zero
  const Mat ssp = nxr::core::complement_projector(cols, n, rule.renormalise, 0.01, rule.zero_tiny ? 1e-15 : 0.0);
  std::vector<Mat> in_order;                                         // the projectors in the file's order (the first applied first), composed by compute
  for (int it : items) {
    if (it < 0) { if (!ssp.empty()) in_order.push_back(ssp); continue; }
    const StoredProjector& q = *sel[static_cast<std::size_t>(it)];
    Mat p(n * n, 0.0);
    for (std::size_t r = 0; r < n; ++r) for (std::size_t c = 0; c < n; ++c) p[r * n + c] = q.matrix[ch[r] * m + ch[c]];
    in_order.push_back(std::move(p));
  }
  Mat out = nxr::core::composed_projectors(in_order, n);
  bool identity = !out.empty();
  for (std::size_t r = 0; r < n && identity; ++r) for (std::size_t c = 0; c < n && identity; ++c) identity = out[r * n + c] == (r == c ? 1.0 : 0.0);
  if (identity) out.clear();
  return out;
}

std::vector<StoredProjector> stored_projectors(const nxr::io::Database& db, const nxr::io::Store& store, const std::string& channels_manifold_id) {
  std::vector<StoredProjector> out;
  for (const auto& r : db.all("SELECT name, path, n_rows, params_json FROM operator WHERE kind = 'projector' AND from_manifold_id = ? AND status = 'complete'", {nxr::io::V(channels_manifold_id)})) {
    StoredProjector p;
    p.name = nxr::io::text(r, "name");
    p.m = static_cast<std::size_t>(nxr::io::integer(r, "n_rows"));
    const Json pj = Json::parse(nxr::io::opt_text(r, "params_json").value_or("{}"), nullptr, false);
    if (pj.is_object()) {
      p.order = pj.value("order", 0);
      p.status = pj.value("status", 0);
      p.kind = pj.value("kind", std::string("ssp"));
      p.method = pj.value("method", std::string());
      if (pj.contains("vectors") && pj["vectors"].is_array()) for (const auto& v : pj["vectors"]) p.vectors.push_back(v.get<std::vector<double>>());
    }
    if (p.vectors.empty() || p.kind == "ica") {
      const nxr::io::ArrayReader ar = nxr::io::ArrayReader::open(store, nxr::io::text(r, "path"));
      const std::vector<std::uint8_t> raw = ar.read();
      p.matrix.resize(p.m * p.m);
      if (ar.dtype() == nxr::io::DType::Float64 && raw.size() == p.matrix.size() * 8) std::memcpy(p.matrix.data(), raw.data(), raw.size());
      else if (ar.dtype() == nxr::io::DType::Float32 && raw.size() == p.matrix.size() * 4) for (std::size_t i = 0; i < p.matrix.size(); ++i) { float f; std::memcpy(&f, raw.data() + 4 * i, 4); p.matrix[i] = f; }
      else throw nxr::io::Error(code::invalid_argument, p.name + ": a projector is a dense [channels x channels] array of floats");
    }
    out.push_back(std::move(p));
  }
  std::stable_sort(out.begin(), out.end(), [](const StoredProjector& a, const StoredProjector& b) { return a.order < b.order; });
  return out;
}

}  // namespace nxr::io
