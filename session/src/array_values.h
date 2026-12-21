// nxr::session — AN ARRAY SOURCE'S VALUES, read whole once (private to the session's sources): widened to double (float32, float64, int32, int64, uint8) or
// narrowed to int32 (int32, int64); any other stored type is refused with the reason. The one reader the session's operations and the pipeline use for a
// mesh's positions, faces and a field's values.
#pragma once
#include <cstdint>
#include <vector>

#include "nxr/io/classes/classes.h"

namespace nxr::session {

std::vector<double> doubles_of(const io::classes::ArraySource& src);
std::vector<std::int32_t> ints_of(const io::classes::ArraySource& src);

}  // namespace nxr::session
