// THE SERIALISED LINEAR OPERATOR (nxr/session/describe.h), synthetic only: tutorial 25's joint wavelet as one expression, a filter localized at a centre,
//   u = (Φ F_g Φᵀ ⊗ F⁻¹ F_t F) ∘ (e_v ⊗ e_t) applied to a unit value, then restricted to a run of the time line (a time grid cell):
//   1. `filter`: its gains are the band shape's at the space's coordinates (Meyer, the band from its centre and width);
//   2. the document: the form tree, its spaces, every array once by id (a matrix column-major; a filter's coordinates, not its gains), the uniforms (each filter's centre and
//      width, the point's member, the run's start), the result's field id, the tolerance and where it is computed; its keys are the schema's;
//   3. the check before dispatch, on properties only: a field that fits the domain is described, one on another manifold or of another size refused.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

#include "check.h"
#include "nxr/io/classes/classes.h"
#include "nxr/session/describe.h"
#include "nxr/spectral/line/timefilterbank.h"
#include "nxr/spectral/linear_forms.h"

namespace cl = nxr::io::classes;
namespace op = nxr::operators;
namespace sp = nxr::spectral;
using nxr::io::Json;

namespace {
// every required key of $defs[name] present and no key it does not define (nested $defs.linear_node and linear_space too)
bool conforms(const Json& value, const Json& defs, const std::string& name) {
  const Json& d = defs[name];
  for (const auto& k : d["required"]) if (!value.contains(k.get<std::string>())) { std::printf("  %s lacks %s\n", name.c_str(), k.get<std::string>().c_str()); return false; }
  for (auto it = value.begin(); it != value.end(); ++it) if (!d["properties"].contains(it.key())) { std::printf("  %s has no %s\n", name.c_str(), it.key().c_str()); return false; }
  if (name == "linear_node") {
    if (!conforms(value["domain"], defs, "linear_space") || !conforms(value["codomain"], defs, "linear_space")) return false;
    const auto forms = d["properties"]["form"]["enum"];
    if (std::find(forms.begin(), forms.end(), value["form"]) == forms.end()) { std::printf("  form %s not in the schema\n", value["form"].dump().c_str()); return false; }
    for (const auto& c : value["children"]) if (!conforms(c, defs, "linear_node")) return false;
  }
  return true;
}
const Json* find_form(const Json& node, const std::string& form) {
  if (node["form"] == form) return &node;
  for (const auto& c : node["children"]) if (const Json* f = find_form(c, form)) return f;
  return nullptr;
}
}  // namespace

int main() {
  const std::int64_t V = 12, K = 6, N = 32;
  const double rate = 64.0;
  // synthetic modes: K orthonormal columns of a fixed matrix (QR), eigenvalues rising
  Eigen::MatrixXd A(V, K);
  for (std::int64_t i = 0; i < V; ++i)
    for (std::int64_t k = 0; k < K; ++k) A(i, k) = std::sin(0.7 * static_cast<double>(i + 1) * static_cast<double>(k + 1)) + 0.1 * static_cast<double>(i == k);
  const Eigen::MatrixXd syn = Eigen::HouseholderQR<Eigen::MatrixXd>(A).householderQ() * Eigen::MatrixXd::Identity(V, K);
  Eigen::VectorXd lam(K);
  for (std::int64_t k = 0; k < K; ++k) lam[k] = 100.0 * static_cast<double>(k * k);
  Eigen::VectorXd freq(N / 2 + 1);
  for (std::int64_t f = 0; f <= N / 2; ++f) freq[f] = rate * static_cast<double>(f) / static_cast<double>(N);

  // 1. the filter's gains
  op::Space modes{"eigenvalue", "0", op::ValueType::real, std::nullopt, K, nullptr};
  const auto graph_filter = sp::filter(modes, lam, "meyer", 900.0, 2.0, 0.5);
  const Eigen::VectorXcd* g = graph_filter.form().diagonalValues();
  bool gains_ok = g && g->size() == K;
  for (std::int64_t k = 0; gains_ok && k < K; ++k) gains_ok = std::abs((*g)[k].real() - sp::timefilterbank::meyerBand(lam[k], 450.0, 1800.0, 0.5)) < 1e-15 && (*g)[k].imag() == 0;
  CHECK(gains_ok && graph_filter.form().name() == "filter");

  // tutorial 25's joint wavelet: (syn F_g ana) ⊗ (ifft F_t fft), localized by (e_v ⊗ e_t) and read on a run of the time line
  op::Space vertices{"sensors", "0", op::ValueType::real, std::nullopt, V, nullptr}, time{"time", "0", op::ValueType::real, std::nullopt, N, nullptr};
  const auto fourier = sp::fourier(time, "frequency");
  const auto spatial = op::compose({op::dense(syn, modes, vertices), graph_filter, op::dense(Eigen::MatrixXd(syn.transpose()), vertices, modes)});
  const auto temporal = op::compose({*fourier.inverse(), sp::filter(fourier.codomain(), freq, "meyer", 8.0, 1.0, 0.5), fourier});
  op::Space one_vertex = vertices, one_sample = time;
  const auto at_vertex = op::embedding(vertices, {3}, "centre vertex");
  const auto at_sample = op::embedding(time, {10}, "centre sample");
  const auto in_cell = op::restriction(time, {8, 9, 10, 11, 12, 13, 14, 15}, "time cell");
  const auto wavelet = op::compose({op::kronecker(spatial, op::compose(in_cell, temporal)), op::kronecker(at_vertex, at_sample)});
  CHECK(wavelet.domain().size == 1 && wavelet.codomain().size == V * 8);

  // 2. the document
  const auto described = nxr::session::describe(wavelet, {.result_name = "joint wavelet"});
  const Json& d = described.document;
  std::ifstream f(NXR_TYPES_SCHEMA_FILE);
  std::stringstream text;
  text << f.rdbuf();
  const Json defs = Json::parse(text.str())["$defs"];
  CHECK(conforms(d, defs, "linear_description") && conforms(d["operator"], defs, "linear_node"));
  CHECK(d["operator"]["form"] == "composition" && d["result"]["size"] == V * 8 && d["result"]["field"].get<std::string>().size() == 36);
  CHECK(d["precision"] == "float32" && d["tolerance"] == 1e-5 && d["computed_where"] == "webgpu");
  CHECK(d["arrays"].size() == described.arrays.size());
  for (const auto& [id, meta] : d["arrays"].items()) CHECK(described.arrays.at(id)->shape() == meta["shape"].get<std::vector<std::int64_t>>() && described.arrays.at(id)->dtype() == meta["dtype"]);
  const Json* dense = find_form(d["operator"], "dense");
  CHECK(dense && d["arrays"][dense->at("arrays")["matrix"].get<std::string>()]["layout"] == "F");
  const Json* filt = find_form(d["operator"], "filter");
  CHECK(filt && !filt->at("arrays").contains("gains") && d["arrays"][filt->at("arrays")["coordinates"].get<std::string>()]["dtype"] == "float64");   // the executor makes its gains
  const Json& u = d["uniforms"];
  CHECK(u.contains("eigenvalue.centre") && u["eigenvalue.centre"]["value"] == 900.0 && u.contains("frequency.width") && u["frequency.centre"]["value"] == 8.0);
  CHECK(u["centre vertex.start"]["kind"] == "point" && u["centre vertex.start"]["value"] == 3 && u["centre sample.start"]["value"] == 10);
  CHECK(u["time cell.start"]["kind"] == "run" && u["time cell.start"]["count"] == 8 && u["time cell.start"]["full"] == N);
  CHECK(filt->at("uniforms")["centre"] == "eigenvalue.centre");
  const Json* fft = find_form(d["operator"], "fourier");
  CHECK(fft && fft->at("numbers")["n"] == N && fft->at("words")["kind"] == "real" && fft->at("words")["norm"] == "backward");

  // 2b. a selection made from a LABELLING (a code per cell): the codes an array bound once, the chosen code a uniform; the members not sent
  {
    std::vector<std::int64_t> labels(N);
    for (std::int64_t i = 0; i < N; ++i) labels[i] = (i * 7) % 4;   // four interleaved codes, N / 4 cells each
    const auto picked = op::restrictionOfCodes(time, labels, {2}, "stripes");
    std::vector<std::int64_t> want;
    for (std::int64_t i = 0; i < N; ++i) if (labels[i] == 2) want.push_back(i);
    CHECK(picked.codomain().size == N / 4 && picked.form().parts().indices.at("members") == want);
    const auto dc = nxr::session::describe(op::compose(op::embeddingOfCodes(time, labels, {2}, "stripes"), picked), {}).document;
    CHECK(conforms(dc, defs, "linear_description"));
    const Json* r = find_form(dc["operator"], "restriction");
    CHECK(r && r->at("arrays").contains("labels") && !r->at("arrays").contains("members") && !r->at("arrays").contains("codes"));
    CHECK(dc["arrays"][r->at("arrays")["labels"].get<std::string>()]["shape"] == std::vector<std::int64_t>{N});
    CHECK(dc["uniforms"]["stripes.code"]["kind"] == "code" && dc["uniforms"]["stripes.code"]["value"] == 2 && dc["uniforms"]["stripes.code"]["count"] == N / 4 && dc["uniforms"]["stripes.code"]["full"] == N);
    CHECK(r->at("uniforms")["code"] == "stripes.code" && find_form(dc["operator"], "embedding")->at("uniforms")["code"] == "stripes.code" && dc["uniforms"].size() == 1);
    CHECK(dc["arrays"].size() == 1 && find_form(dc["operator"], "embedding")->at("arrays")["labels"] == r->at("arrays")["labels"]);   // the labelling once
    const auto two = nxr::session::describe(op::restrictionOfCodes(time, labels, {1, 3}, "stripes"), {}).document;
    CHECK(two["uniforms"]["stripes.codes"]["kind"] == "codes" && two["uniforms"]["stripes.codes"]["value"] == 10.0 && two["uniforms"]["stripes.codes"]["count"] == N / 2);
    bool none = false;
    try { op::restrictionOfCodes(time, labels, {9}, "stripes"); } catch (const std::invalid_argument&) { none = true; }
    CHECK(none);
  }

  // 3. the check before dispatch, on properties only
  auto sensors = cl::Manifold::points(cl::memory_source(std::vector<double>(V * 3, 0.0), {V, 3}), "sensors");
  auto line = cl::Manifold::line(N, 1.0 / rate, "s", 0.0, "time");
  const auto apply_to = op::kronecker(spatial, temporal);
  auto fits = cl::Field::made(cl::product({sensors, line}), cl::memory_source(std::vector<double>(V * N, 0.0), {V * N}), "coefficients");
  CHECK(nxr::session::describe(apply_to, {.input = fits}).document["input"]["field"] == fits->id());
  bool refused = false;
  auto short_one = cl::Field::made(sensors, cl::memory_source(std::vector<double>(V, 0.0), {V}), "too few");
  try { nxr::session::describe(apply_to, {.input = short_one}); } catch (const std::invalid_argument& e) { refused = std::string(e.what()).find("not on the operator's domain") != std::string::npos; }
  CHECK(refused);
  return nxrtest::finish("test_describe");
}
