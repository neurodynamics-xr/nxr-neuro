// nxr::session — THE OPERATIONS ON A FIELD ON A PRODUCT M x M (private to the session's sources): a cross-spectrum as a field on the product of its two factors, held FACTORED
// (its draws; the dense values are formed only for the region a read asks for), and the operators that read it without forming it: the swap of the factors, the pullback to the
// diagonal (the power) and the phase current on the factor's named edges (compute's nxr/exterior_calculus/product_fields.h; library rows L-M40, L-E14, L-M41, L-D12).
// Each is a C++ implementation of its library row, run by the session through the callable bound into that row's entry (operation_callables.h): it takes the objects it is
// given (by id) and the options, and returns the computed objects with the ids the operation's proposal gave them (`arguments.made`, {role: id}). The functions:
// near_diagonal L-M42, product_complex L-M40,
// cross_spectrum_band L-ME04, mode_power L-ME06, standing_patterns L-M04 (cross_spectrum, product_swap, diagonal_pullback, phase_current, product_gain and product_laplacian
// run as steps from compute's exterior calculus toolbox, flow_split from its spectral geometry toolbox).
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "nxr/io/classes/classes.h"
#include "nxr/io/json_text.h"
#include "nxr/exterior_calculus/product_fields.h"

namespace nxr::session::product_operations {

using Json = io::Json;

/** THE FACTORED SOURCE of a field on M x M (or, for one read back from the store whose draws it does not keep, its dense values): values [n n] complex128, the product's cells in the first factor's fastest order (C(x, y) at x + n y), each read of a region summing the draws for that
 *  region alone. Nothing holds the dense field. */
class FactoredSource : public io::classes::ArraySource {
 public:
  explicit FactoredSource(geometry::product::ProductField field);
  std::vector<std::int64_t> shape() const override { return {n_ * m_ * field_.rest}; }
  std::string dtype() const override { return "complex128"; }
  std::vector<std::uint8_t> read(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const override;
  bool in_memory() const override { return false; }
  /** THE FACTORED LAYOUT it is kept as (held factored): `draws` [D x n] (n fastest), `right_draws` [D x m] when not Hermitian, `weights` [D] when not 1 each, `members` [D] (int64,
   *  each draw's member) when it holds several members (a field on M x M x members, the members slowest: cross_spectrum_band's `events`);
   *  empty for dense values (kept as they are) */
  std::vector<std::pair<std::string, std::shared_ptr<const io::classes::ArraySource>>> parts() const override;
  const geometry::product::ProductField& field() const { return field_; }

 private:
  geometry::product::ProductField field_;
  std::int64_t n_, m_;
};

/** THE FACTORED FIELD BEHIND A FACTORED LAYOUT'S VALUES (`values->parts()`: `draws` [T x n] or [T x F x n], `right_draws`, `weights` [T]): one rest cell a bin
 *  (draw t of bin f is column t F + f, its rest cell f, its weight w_t), no dense values read. Null for values that name no parts; std::invalid_argument
 *  with the reason for parts that do not fit */
std::shared_ptr<const geometry::product::ProductField> factored_field_of(const io::classes::ArraySource& values);

/** THE BYTES cross_spectrum_band has read from the draws (and weights) of the spectra it was given, since the program started: a band reads only its bins' draws,
 *  T x (its bins) x n values and the T weights, never the whole part */
std::int64_t cross_spectrum_band_bytes_read();

/** cross_spectrum_band (the sum of the cross-spectrum over a cell, L-ME04) is the one operation here whose library row the operations library does not declare yet (its row exists
 *  only in io/schema/operations.csv, whose ends are prose, not a manifold, rank and value type): it is not bound to a library entry and the session still runs it by name through
 *  these three, until the row is declared */
bool is_unlisted_operation(const std::string& name);
std::vector<std::string> unlisted_operation_names();
std::vector<std::shared_ptr<io::classes::Instance>> unlisted_call(const std::string& name, const std::function<std::shared_ptr<io::classes::Instance>(const std::string& id)>& object, const Json& arguments);

/** bind this file's implementations into the library's entries (operation_callables.h; the session calls it once) */
void bind_implementations();
/** the computed objects' roles, in the order they are computed */
std::vector<std::string> roles_of(const std::string& name, const Json& arguments);
/** the ids the derivation gives the roles; std::invalid_argument with the reason */
Json ids_of(const std::string& name, const Json& arguments);
/** the library row an operation of this file is */
std::string library_row(const std::string& name);

}  // namespace nxr::session::product_operations
