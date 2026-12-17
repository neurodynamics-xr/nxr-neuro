// Identity by derivation (nxr/io/identity.h): the same recipe gives the same id; any change of the operator, an input, a slot, a parameter or the code
// version gives a new one; key order and how a whole number is written do not matter; a non-finite parameter is refused; a made object's id names
// its output; an import's id is its source. Synthetic only.
#include <cmath>
#include <limits>

#include "check.h"
#include "nxr/io/errors.h"
#include "nxr/io/identity.h"

using namespace nxr::io;

int main() {
  const Inputs in{{"x", {"field-a"}}, {"metric", {"field-m"}}};
  const Json params = Json::parse(R"({"width": 2.5, "order": 3, "names": ["a", "b"], "nested": {"z": 1, "a": 0.1}})");
  const std::string id = derivation_id("op-1", in, params, "0.5.38");
  CHECK_EQ(id.size(), std::size_t(64));
  CHECK_EQ(id, derivation_id("op-1", in, params, "0.5.38"));
  // key order and whole numbers written as reals do not change it
  CHECK_EQ(id, derivation_id("op-1", Inputs{{"metric", {"field-m"}}, {"x", {"field-a"}}},
                             Json::parse(R"({"nested": {"a": 0.1, "z": 1.0}, "names": ["a", "b"], "order": 3.0, "width": 2.5})"), "0.5.38"));
  // every part of the recipe counts
  CHECK(id != derivation_id("op-2", in, params, "0.5.38"));
  CHECK(id != derivation_id("op-1", Inputs{{"x", {"field-b"}}, {"metric", {"field-m"}}}, params, "0.5.38"));
  CHECK(id != derivation_id("op-1", Inputs{{"y", {"field-a"}}, {"metric", {"field-m"}}}, params, "0.5.38"));
  CHECK(id != derivation_id("op-1", in, Json::parse(R"({"width": 2.25, "order": 3, "names": ["a", "b"], "nested": {"z": 1, "a": 0.1}})"), "0.5.38"));
  CHECK(id != derivation_id("op-1", in, Json::parse(R"({"width": 2.5, "order": 3, "names": ["b", "a"], "nested": {"z": 1, "a": 0.1}})"), "0.5.38"));
  CHECK(id != derivation_id("op-1", in, params, "0.5.39"));
  // a slot of several objects keeps their order
  CHECK(derivation_id("sum", Inputs{{"terms", {"a", "b"}}}, Json::object(), "1") != derivation_id("sum", Inputs{{"terms", {"b", "a"}}}, Json::object(), "1"));
  // non-finite parameters have no canonical text
  bool refused = false;
  try { derivation_id("op-1", in, Json{{"w", std::numeric_limits<double>::quiet_NaN()}}, "1"); } catch (const Error&) { refused = true; }
  CHECK(refused);
  // outputs of one derivation are different objects
  CHECK(made_id(id, "modes") != made_id(id, "eigenvalues"));
  CHECK_EQ(made_id(id, "modes"), made_id(id, "modes"));
  // an import: its source
  const std::string imported = import_id("sub/t1.nii.gz", 1024, 1700000000000000000, "nifti", "1");
  CHECK_EQ(imported, import_id("sub/t1.nii.gz", 1024, 1700000000000000000, "nifti", "1"));
  CHECK(imported != import_id("sub/t1.nii.gz", 1025, 1700000000000000000, "nifti", "1"));
  CHECK(imported != import_id("sub/t1.nii.gz", 1024, 1700000000000000001, "nifti", "1"));
  CHECK(imported != import_id("sub/t1.nii.gz", 1024, 1700000000000000000, "nifti", "2"));
  // the canonical text itself: sorted keys, no spaces, whole numbers as integers
  CHECK_EQ(canonical_json(Json::parse(R"({"b": 1.0, "a": [2.5, {"d": 3, "c": -0.0}]})")), std::string(R"({"a":[2.5,{"c":0,"d":3}],"b":1})"));
  return nxrtest::finish("test_identity");
}
