// nxr-io — a version-7 UUID (RFC 9562: Unix milliseconds, then random bits), the primary key of every row (D16). Here on its own so that code outside io
// (the session, which makes an object's id when the object is made, long before a row holds it) need not include the database header.
#pragma once
#include <string>

namespace nxr::io {

std::string uuid7();

}  // namespace nxr::io
