// nxr::session — an array source's values, read whole once (array_values.h).
#include "array_values.h"

#include <cstring>
#include <stdexcept>
#include <string>

namespace nxr::session {

namespace cl = io::classes;

// an array source's values widened to double / narrowed to int32 (a mesh's positions and faces; both read whole, once)
std::vector<double> doubles_of(const cl::ArraySource& src) {
  const auto bytes = src.read();
  std::vector<double> out(static_cast<std::size_t>(src.size()));
  const std::string dt = src.dtype();
  for (std::size_t k = 0; k < out.size(); ++k) {
    if (dt == "float64") std::memcpy(&out[k], bytes.data() + 8 * k, 8);
    else if (dt == "float32") { float f; std::memcpy(&f, bytes.data() + 4 * k, 4); out[k] = f; }
    else if (dt == "int32") { std::int32_t v; std::memcpy(&v, bytes.data() + 4 * k, 4); out[k] = v; }
    else if (dt == "int64") { std::int64_t v; std::memcpy(&v, bytes.data() + 8 * k, 8); out[k] = static_cast<double>(v); }
    else if (dt == "uint8") out[k] = bytes[k];
    else throw std::invalid_argument("values of dtype " + dt + " where float32, float64, int32, int64 or uint8 are read");
  }
  return out;
}
std::vector<std::int32_t> ints_of(const cl::ArraySource& src) {
  const auto bytes = src.read();
  std::vector<std::int32_t> out(static_cast<std::size_t>(src.size()));
  const std::string dt = src.dtype();
  for (std::size_t k = 0; k < out.size(); ++k) {
    if (dt == "int32") std::memcpy(&out[k], bytes.data() + 4 * k, 4);
    else if (dt == "int64") { std::int64_t v; std::memcpy(&v, bytes.data() + 8 * k, 8); out[k] = static_cast<std::int32_t>(v); }
    else throw std::invalid_argument("indices of dtype " + dt + " where int32 or int64 are read");
  }
  return out;
}

}  // namespace nxr::session
