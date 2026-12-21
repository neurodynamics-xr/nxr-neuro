#pragma once
// IDENTITY BY DERIVATION (the object store, io/schema/store.sql): an object made by an operator is named by how it was made, an imported one by
// its source. Only small ids and parameters are hashed, never array bytes. Every host computes the same id for the same recipe: the hash is
// SHA-256 of a canonical JSON text (keys sorted, no spaces, a whole number written as an integer, -0 as 0, others in the shortest text that reads
// back to the same double); a NaN or an infinity has no canonical text and is refused.
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "nxr/io/json_text.h"

namespace nxr::io {

// the input objects of a derivation: slot name -> the objects in it, in order (one object for most slots)
using Inputs = std::map<std::string, std::vector<std::string>>;

// the canonical text of a JSON value (Error invalid_argument for a non-finite number)
std::string canonical_json(const Json& value);

// the id of a derivation: the operator applied to `inputs` with `parameters` by `code_version`
std::string derivation_id(const std::string& operator_id, const Inputs& inputs, const Json& parameters, const std::string& code_version);

// the id of the object a derivation makes at its output slot `output`
std::string made_id(const std::string& derivation_id, const std::string& output);

// the id of an imported object: its source file (path relative to what was imported), size, modification time, and the importer and its version
std::string import_id(const std::string& path, std::uint64_t size, std::int64_t mtime_ns, const std::string& importer, const std::string& importer_version);

}  // namespace nxr::io
