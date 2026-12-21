#include "nxr/formats/geometry.h"

#include <stdexcept>

#include "nxr/formats/errors.h"
#include "nxr/geometry/rigid_frames.h"

// The readers' coordinate geometry is compute's (geometry/rigid_frames.h, library L-M23); this only gives its refusals the formats' error type.
namespace nxr::formats::geom {

namespace {
namespace rg = nxr::geometry::rigid;
template <class F> auto guarded(F f) -> decltype(f()) {
  try {
    return f();
  } catch (const std::invalid_argument& e) {
    throw format_error(e.what());
  }
}
}  // namespace

Point apply(const Matrix4& m, const Point& p) { return rg::apply(m, p); }
Point rotate(const Matrix4& m, const Point& v) { return rg::rotate(m, v); }
Matrix4 multiply(const Matrix4& a, const Matrix4& b) { return rg::multiply(a, b); }
Matrix4 invert(const Matrix4& m) { return guarded([&] { return rg::invert(m); }); }
Matrix4 neuromag_head_from_landmarks(const Point& nas, const Point& lpa, const Point& rpa) { return guarded([&] { return rg::neuromag_head_from_landmarks(nas, lpa, rpa); }); }
Matrix4 scs_from_landmarks(const Point& nas, const Point& lpa, const Point& rpa) { return guarded([&] { return rg::scs_from_landmarks(nas, lpa, rpa); }); }
Matrix4 fit_rigid(const std::vector<Point>& from, const std::vector<Point>& to) { return guarded([&] { return rg::fit_rigid(from, to); }); }

}  // namespace nxr::formats::geom
