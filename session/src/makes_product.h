// nxr::session — THE MAKES OF A FIELD ON A PRODUCT M x M (private to the session's sources): a cross-spectrum as a field on the product of its two factors, held FACTORED
// (its draws; the dense values are formed only for the region a read asks for), and the operators that read it without forming it: the swap of the factors, the pullback to the
// diagonal (the power) and the phase current on the factor's named edges (compute's nxr/exterior_calculus/product_fields.h; library rows L-M40, L-E14, L-M41, L-D12).
// Each takes the objects it is given (by id) and the options, and returns the MADE objects with the ids the operation's proposal gave them (`arguments.made`, {role: id}),
// as makes.h's do.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "makes.h"
#include "nxr/exterior_calculus/product_fields.h"

namespace nxr::session::makes {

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

/** whether `name` is a product make: cross_spectrum, product_swap, diagonal_pullback, phase_current, near_diagonal, product_gain, product_laplacian, product_complex, cross_spectrum_band, mode_power (the power on a surface's modes, L-ME06) */
bool is_product_make(const std::string& name);
/** every make of this file, by name (the check that the type schema lists them all) */
std::vector<std::string> product_make_names();
/** the made objects' roles, in the order they are made; empty for an operation that is not a product make */
std::vector<std::string> product_roles(const std::string& name, const Json& arguments);
/** the ids the derivation gives the roles; std::invalid_argument with the reason */
Json product_ids(const std::string& name, const Json& arguments);
/** the make: `object` finds an object by id (the session's); std::invalid_argument with the reason */
Made product_make(const std::string& name, const std::function<std::shared_ptr<io::classes::Instance>(const std::string& id)>& object, const Json& arguments);
/** the library row a product make is */
std::string product_library_row(const std::string& name);

}  // namespace nxr::session::makes
