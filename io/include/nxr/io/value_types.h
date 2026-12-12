// nxr-io — THE VALUE TYPES a field takes, made or stored (one list: a made field never carries a name its store would refuse).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace nxr::io {

// THE VALUE TYPES a field takes, made or stored (the schema's names): each value's own shape (scalar, integer: none; complex [2], vector2 [2], vector3 [3],
// quaternion [4], matrix3 [3, 3], hermitian3 [3, 3, 2]). Any other name is refused (invalid_argument), whichever path it comes by.
std::vector<std::int64_t> value_element_shape(const std::string& value_type);

}  // namespace nxr::io
