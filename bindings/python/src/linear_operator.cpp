// nxr_neuro.LinearOperator and nxr_neuro.Space: the operator type of the compute library (nxr/linear_algebra/linear_operator.h, the transforms' forms in
// nxr/spectral_geometry/linear_forms.h), and a stored Operator's `linear()` (nxr/pipelines/face.h). A face: arrays converted (dense as NumPy, sparse as SciPy), the library
// called, no maths. `A @ B` composes, `A @ x` applies, `A.H` is the adjoint in the spaces' metrics, `A.T` the plain transpose, `A + B`, `c * A`.
#include <nanobind/eigen/dense.h>
#include <nanobind/eigen/sparse.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <complex>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "access.h"
#include "nxr/io/classes/classes.h"
#include "nxr/linear_algebra/linear_operator.h"
#include "nxr/pipelines/face.h"
#include "nxr/session/describe.h"
#include "nxr/session/objects.h"
#include "nxr/spectral_geometry/linear_forms.h"
#include "nxr/spectral_geometry/linear_forms.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace nxrpy {

nxr::bindings::TimeBankSettings time_settings(const nb::dict& d);   // access.cpp

namespace {

namespace ops = nxr::operators;
namespace sig = nxr::spectral;
namespace cl = nxr::io::classes;
using ops::LinearOperator;
using ops::Space;

// None: the identity; a SciPy sparse matrix: a sparse mass; a vector: a diagonal
ops::MetricRef metric_in(const nb::handle& m) {
  if (m.is_none()) return nullptr;
  if (nb::hasattr(m, "tocsc")) return ops::Metric::sparse(nb::cast<ops::Sparse>(m.attr("tocsc")()));
  return ops::Metric::diagonal(nb::cast<Eigen::VectorXd>(nb::module_::import_("numpy").attr("asarray")(m, "dtype"_a = "float64")));
}

// a vector or a [rows x columns] array, real or complex
ops::Block block_in(const nb::handle& x) {
  nb::object a = nb::module_::import_("numpy").attr("asarray")(x, "dtype"_a = "complex128");
  if (nb::cast<int>(a.attr("ndim")) == 1) a = a.attr("reshape")(-1, 1);
  return nb::cast<ops::Block>(a);
}
// real when the space is real; a vector back for a vector in
nb::object block_out(const ops::Block& y, const Space& space, bool vector) {
  nb::object out = space.value == ops::ValueType::real ? nb::cast(Eigen::MatrixXd(y.real())) : nb::cast(Eigen::MatrixXcd(y));
  return vector ? out.attr("ravel")() : out;
}
bool is_vector(const nb::handle& x) { return nb::cast<int>(nb::module_::import_("numpy").attr("ndim")(x)) == 1; }

nb::dict cost_out(const ops::Cost& c) {
  nb::dict d;
  d["operations"] = c.operations;
  d["bytes"] = c.bytes;
  return d;
}

sig::Norm norm_of(const std::string& n) {
  if (n == "backward") return sig::Norm::Backward;
  if (n == "ortho") return sig::Norm::Ortho;
  if (n == "forward") return sig::Norm::Forward;
  throw std::invalid_argument("the norm '" + n + "': backward, ortho or forward");
}
sig::ModeKinds kinds_of(const std::string& k) {
  if (k == "exact") return sig::ModeKinds::exact;
  if (k == "coexact") return sig::ModeKinds::coexact;
  if (k == "all") return sig::ModeKinds::all;
  if (k == "exact_and_constant") return sig::ModeKinds::exact_and_constant;
  throw std::invalid_argument("the mode kinds '" + k + "': exact, coexact, all or exact_and_constant");
}
sig::ModeNormalisation normalisation_of(const std::string& n) {
  if (n == "unit_mass") return sig::ModeNormalisation::unit_mass;
  if (n == "as_stored") return sig::ModeNormalisation::as_stored;
  throw std::invalid_argument("the normalisation '" + n + "': unit_mass or as_stored");
}
std::shared_ptr<const sig::timefilterbank::TimeFilterbank> bank_of(const nb::dict& bank, double sfreq, std::size_t n) {
  return std::make_shared<const sig::timefilterbank::TimeFilterbank>(nxr::bindings::time_bank(time_settings(bank), n, sfreq));
}

}  // namespace

void bind_linear_operator(nb::module_& m) {
  nb::class_<Space>(m, "Space", "What an operator acts on: a manifold, its cells, a value type, optionally a selection's members, and its metric (None: identity; a vector: a diagonal "
                                 "star; a SciPy sparse matrix: a mass).")
      .def(
          "__init__",
          [](Space* s, const std::string& manifold, std::int64_t size, const std::string& cells, const std::string& value, std::optional<std::string> within, nb::handle metric) {
            if (value != "real" && value != "complex") throw std::invalid_argument("the value type '" + value + "': real or complex");
            new (s) Space{manifold, cells, value == "complex" ? ops::ValueType::complex : ops::ValueType::real, std::move(within), size, metric_in(metric)};
          },
          "manifold"_a, "size"_a, "cells"_a = "0", "value"_a = "real", "within"_a = nb::none(), "metric"_a = nb::none())
      .def_ro("manifold", &Space::manifold)
      .def_ro("cells", &Space::cells)
      .def_ro("within", &Space::within)
      .def_ro("size", &Space::size)
      .def_prop_ro("value", [](const Space& s) { return s.value == ops::ValueType::complex ? "complex" : "real"; })
      .def_prop_ro("has_metric", [](const Space& s) { return s.metric != nullptr; })
      .def("same_as", &Space::sameAs, "other"_a)
      .def("__repr__", [](const Space& s) { return "Space(" + s.describe() + ")"; });

  nb::class_<LinearOperator>(m, "LinearOperator",
                             "A linear map between two spaces, applied to every column at once: `A @ x` applies it, `A @ B` composes, `A.H` is its adjoint in the spaces' metrics "
                             "(never stored), `A.T` its plain transpose, `A.inverse()` its declared inverse (or None). Made by the class's constructors.")
      .def_prop_ro("domain", &LinearOperator::domain)
      .def_prop_ro("codomain", &LinearOperator::codomain)
      .def_prop_ro("form", [](const LinearOperator& a) { return a.form().name(); })
      .def_prop_ro("structure", [](const LinearOperator& a) { return ops::structureNames(a.structure()); })
      .def_prop_ro("inverse_kind",
                   [](const LinearOperator& a) -> std::optional<std::string> { return a.inverseKind() ? std::optional<std::string>(ops::inverseKindName(*a.inverseKind())) : std::nullopt; })
      .def_prop_ro("H", &LinearOperator::H)
      .def_prop_ro("T", &LinearOperator::T)
      .def("adjoint", &LinearOperator::H, "The adjoint in the spaces' metrics, as an operator (the same as .H).")
      .def("inverse", &LinearOperator::inverse, "The declared inverse (its kind: inverse_kind), or None.")
      .def("apply",
           [](const LinearOperator& a, nb::handle x) {
             const ops::Block X = block_in(x);
             ops::Block Y;
             {
               nb::gil_scoped_release release;
               Y = a.apply(X);
             }
             return block_out(Y, a.codomain(), is_vector(x));
           },
           "x"_a, "The operator applied to a vector or to every column of a [domain size x columns] array.")
      .def("__matmul__", [](const LinearOperator& a, const LinearOperator& b) { return ops::compose(a, b); }, "other"_a)
      .def("__matmul__", [](const LinearOperator& a, nb::handle x) {
             const ops::Block Y = a.apply(block_in(x));
             return block_out(Y, a.codomain(), is_vector(x));
           }, "x"_a)
      .def("__add__", [](const LinearOperator& a, const LinearOperator& b) { return ops::sum(a, b); })
      .def("__sub__", [](const LinearOperator& a, const LinearOperator& b) { return ops::sum(a, ops::scaled(-1.0, b)); })
      .def("__neg__", [](const LinearOperator& a) { return ops::scaled(-1.0, a); })
      .def("__mul__", [](const LinearOperator& a, std::complex<double> c) { return ops::scaled(c, a); })
      .def("__rmul__", [](const LinearOperator& a, std::complex<double> c) { return ops::scaled(c, a); })
      .def("cost", [](const LinearOperator& a) { return cost_out(a.cost()); }, "A column's arithmetic operations and the bytes alive while it is applied (the memory plan's input).")
      .def("fuse", [](const LinearOperator& a) {
             std::vector<std::string> record;
             LinearOperator f = ops::fuse(a, &record);
             return std::make_pair(f, record);
           },
           "The expression fused by its forms' rules (exact): (the fused operator, one line a rule applied).")
      .def("dot_test", [](const LinearOperator& a, std::int64_t columns, unsigned seed) {
             const ops::DotTest t = ops::dotTest(a, columns, seed);
             nb::dict d;
             d["forward"] = t.forward; d["adjoint"] = t.adjoint; d["error"] = t.error; d["passed"] = t.passed;
             return d;
           },
           "columns"_a = 3, "seed"_a = 7, "<A x, y> against <x, A* y> in the metrics, on random blocks.")
      .def("inverse_check", [](const LinearOperator& a, std::int64_t columns, unsigned seed) {
             const ops::InverseCheck c = ops::inverseCheck(a, columns, seed);
             nb::dict d;
             d["kind"] = ops::inverseKindName(c.kind); d["error"] = c.error; d["passed"] = c.passed;
             return d;
           },
           "columns"_a = 3, "seed"_a = 11)
      .def("structure_check", [](const LinearOperator& a) {
             const ops::StructureCheck c = ops::structureCheck(a);
             nb::dict d;
             d["checked"] = c.checked; d["error"] = c.error; d["passed"] = c.passed;
             return d;
           })
      // the forms
      .def_static("identity", &ops::identity, "space"_a)
      .def_static("dense", [](nb::handle matrix, const Space& domain, const Space& codomain) {
             nb::object a = nb::module_::import_("numpy").attr("asarray")(matrix);
             if (nb::cast<bool>(nb::module_::import_("numpy").attr("iscomplexobj")(a))) return ops::dense(nb::cast<Eigen::MatrixXcd>(a.attr("astype")("complex128")), domain, codomain);
             return ops::dense(nb::cast<Eigen::MatrixXd>(a.attr("astype")("float64")), domain, codomain);
           }, "matrix"_a, "domain"_a, "codomain"_a, "A matrix [codomain size x domain size], real or complex.")
      .def_static("sparse", [](nb::handle matrix, const Space& domain, const Space& codomain) { return ops::sparse(nb::cast<ops::Sparse>(matrix.attr("tocsc")()), domain, codomain); },
                  "matrix"_a, "domain"_a, "codomain"_a)
      .def_static("diagonal", [](const Eigen::VectorXcd& gains, const Space& space) { return ops::diagonal(gains, space); }, "gains"_a, "space"_a)
      .def_static("restriction", &ops::restriction, "space"_a, "members"_a, "selection"_a)
      .def_static("embedding", &ops::embedding, "space"_a, "members"_a, "selection"_a)
      .def_static("restriction_of_codes", &ops::restrictionOfCodes, "space"_a, "labels"_a, "codes"_a, "selection"_a,
                  "the selection given by a labelling (a code per cell) and the codes chosen; described with the codes bound once and the code a uniform")
      .def_static("embedding_of_codes", &ops::embeddingOfCodes, "space"_a, "labels"_a, "codes"_a, "selection"_a)
      .def_static("low_rank", &ops::lowRank, "U"_a, "V"_a, "domain"_a, "codomain"_a, "U Vᴴ: U [codomain x rank], V [domain x rank].")
      .def_static("factored_inverse", [](nb::handle A, const Space& space) { return ops::factoredInverse(nb::cast<ops::Sparse>(A.attr("tocsc")()), space); }, "matrix"_a, "space"_a)
      .def_static("prolongation", [](nb::handle P, const Space& coarse, const Space& fine) { return ops::prolongation(nb::cast<ops::Sparse>(P.attr("tocsc")()), coarse, fine); },
                  "P"_a, "coarse"_a, "fine"_a, "A grid's prolongation [fine x coarse] (the levels' expansion by `mean`), its spaces carrying the cells' stars.")
      .def_static("fourier", [](const Space& time_line, const std::string& frequency_line, const std::string& norm) { return sig::fourier(time_line, frequency_line, norm_of(norm)); },
                  "time_line"_a, "frequency_line"_a, "norm"_a = "backward")
      .def_static("filterbank_analysis", [](const nb::dict& bank, double sfreq, std::size_t n, const Space& spectrum, const std::string& coefficients) {
             return sig::filterbankAnalysis(bank_of(bank, sfreq, n), spectrum, coefficients);
           }, "bank"_a, "sfreq"_a, "n"_a, "spectrum"_a, "coefficients"_a, "A time bank (the settings of signal_timeBank) read from its bins; its left inverse, the dual synthesis, declared.")
      .def_static("filterbank_synthesis", [](const nb::dict& bank, double sfreq, std::size_t n, const Space& spectrum, const std::string& coefficients, bool dual) {
             return sig::filterbankSynthesis(bank_of(bank, sfreq, n), spectrum, coefficients, dual);
           }, "bank"_a, "sfreq"_a, "n"_a, "spectrum"_a, "coefficients"_a, "dual"_a = true)
      .def_static("modes", [](const Eigen::MatrixXd& zero_form_parts, const Eigen::VectorXd& vertex_mass, const std::vector<int>& kind, const Space& surface,
                              const std::string& eigenvalue_line, const std::string& kinds, const std::string& normalisation) {
             auto modes = std::make_shared<const sig::ModeAnalysis>(sig::modeAnalysis(zero_form_parts, vertex_mass, kind, kinds_of(kinds), normalisation_of(normalisation)));
             return std::make_pair(sig::modeAnalysis(modes, surface, eigenvalue_line, normalisation_of(normalisation)),
                                   sig::modeSynthesis(modes, surface, eigenvalue_line, normalisation_of(normalisation)));
           }, "zero_form_parts"_a, "vertex_mass"_a, "kind"_a, "surface"_a, "eigenvalue_line"_a, "kinds"_a = "exact", "normalisation"_a = "unit_mass",
           "(mode analysis, mode synthesis) of one set of modes (signal.modeAnalysis).")
      .def_static("polynomial", [](nb::handle laplacian, nb::handle mass, std::function<double(double)> gain, const Space& space, double lmax, int order) {
             const ops::Sparse M = mass.is_none() ? ops::Sparse() : nb::cast<ops::Sparse>(mass.attr("tocsc")());
             auto cheb = std::make_shared<const sig::graphtransforms::ChebyshevOperator>(nb::cast<ops::Sparse>(laplacian.attr("tocsc")()), M, lmax, order);
             return sig::polynomial(cheb, std::move(gain), space);
           }, "laplacian"_a, "mass"_a, "gain"_a, "space"_a, "lmax"_a = 0.0, "order"_a = 40, "g(M⁻¹L) by its Chebyshev series; the space's metric is M.")
      // the combinators
      .def_static("compose", [](const std::vector<LinearOperator>& chain) { return ops::compose(chain); }, "chain"_a, "A chain, outermost first.")
      .def_static("vertical_stack", &ops::verticalStack, "parts"_a)
      .def_static("horizontal_stack", &ops::horizontalStack, "parts"_a)
      .def_static("block_diagonal", &ops::blockDiagonal, "parts"_a)
      .def_static("kronecker", &ops::kronecker, "first"_a, "second"_a, "first ⊗ second on a product whose first factor varies fastest, applied as First X Secondᵀ.")
      .def_static("filter", [](const Space& space, const Eigen::VectorXd& coordinates, const std::string& shape, double centre, double width, double half_width) {
                    return sig::filter(space, coordinates, shape, centre, width, half_width);
                  }, "space"_a, "coordinates"_a, "shape"_a, "centre"_a, "width"_a, "half_width"_a = 0.5,
                  "A FILTER: the gains of a band shape (meyer, morlet) at the space's coordinates, its band [centre 2^(-width/2), centre 2^(width/2)]; centre and width "
                  "are its parameters, bound as uniforms by another executor.")
      .def("describe", [](const LinearOperator& a, std::shared_ptr<cl::Field> input, const std::string& result_name, const std::string& result_id, double tolerance,
                          const std::string& computed_where, const std::string& precision) {
             nxr::session::DescribeOptions o{input, result_name, result_id, tolerance, precision, computed_where};
             const auto d = nxr::session::describe(a, o);
             nb::module_ np = nb::module_::import_("numpy");
             nb::dict arrays;
             for (const auto& [id, src] : d.arrays) {
               const auto bytes = src->read();
               const std::string dt = src->dtype();
               nb::object flat = np.attr("frombuffer")(nb::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size()), dt).attr("copy")();
               arrays[id.c_str()] = flat.attr("reshape")(nb::cast(src->shape()), "order"_a = d.document["arrays"][id]["layout"].get<std::string>());
             }
             return nb::make_tuple(nb::module_::import_("json").attr("loads")(d.document.dump()), arrays);
           }, "input"_a = nb::none(), "result_name"_a = "result", "result_id"_a = "", "tolerance"_a = 1e-5, "computed_where"_a = "webgpu", "precision"_a = "float32",
           "THE SERIALISED OPERATOR for another executor ($defs.linear_description): (document, {id: array}); `input` the field it will be applied to, checked "
           "against the domain on its properties (nothing read).");

  // Operator.linear(): the stored operator as a LinearOperator
  nb::type<cl::Operator>().attr("linear") = nb::cpp_function(
      [](std::shared_ptr<cl::Operator> self) { return nxr::session::linear(*self); },
      nb::is_method(), "The operator as a LinearOperator: a made one's matrix (dense or sparse), a stored one's values (an analytic fft row as the Fourier form), "
                       "the synthesis or analysis of stored eigenmodes as the mode form; its adjoint computed, never read.");
}

}  // namespace nxrpy
