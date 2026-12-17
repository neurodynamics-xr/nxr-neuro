#include "nxr/io/classes/object_properties.h"

#include <map>
#include <tuple>

#include "nxr/io/errors.h"

namespace nxr::io::classes {
namespace {
bool has_array(const KeptObject& o, const std::string& part) {
  for (const auto& a : o.arrays) if (a.value("part", std::string()) == part) return true;
  return false;
}
Json count(const Json& type, const char* key) { return type.contains(key) && !type[key].is_null() ? type[key] : Json(); }
// the class layer's value types from the coefficient structure (the inverse of the converter's table)
std::string value_type_of(const Json& type) {
  const std::string vs = type.value("value_structure", std::string()), ns = type.value("number_system", std::string());
  const std::int64_t n = type.value("n_components", std::int64_t{1});
  static const std::map<std::tuple<std::string, std::string, std::int64_t>, std::string> table{
      {{"ordered_vector_space", "real", 1}, "scalar"}, {{"ordered_group", "integer", 1}, "integer"}, {{"vector_space", "complex", 1}, "complex"},
      {{"vector_space", "real", 2}, "vector2"},       {{"vector_space", "real", 3}, "vector3"},     {{"group", "real", 4}, "quaternion"},
      {{"vector_space", "real", 9}, "matrix3"},       {{"vector_space", "complex", 9}, "hermitian3"}};
  const auto it = table.find({vs, ns, n});
  return it == table.end() ? std::string() : it->second;
}
}  // namespace

std::string manifold_kind(const KeptObject& m) {
  if (!count(m.type, "n3").is_null()) return "tetrahedral";
  if (!count(m.type, "n2").is_null()) return "surface";
  if (!count(m.type, "n1").is_null()) return has_array(m, "cells_1") ? "graph" : "line";
  return "points";
}

Json properties_of(const KeptObject& o, const Lookup& lookup) {
  Json p{{"id", o.id}, {"class", o.cls}};
  if (o.derivation_id) p["derivation"] = *o.derivation_id;
  if (o.cls == "manifold") {
    p["kind"] = manifold_kind(o);
    p["n_vertices"] = o.type.at("n0");
    p["n_edges"] = count(o.type, "n1");
    p["n_faces"] = count(o.type, "n2");
    p["n_volumes"] = count(o.type, "n3");
    return p;
  }
  if (o.cls == "field") {
    p["value_structure"] = count(o.type, "value_structure");
    p["number_system"] = count(o.type, "number_system");
    p["values_in"] = count(o.type, "values_in");
    p["n_components"] = o.type.value("n_components", std::int64_t{1});
    const std::string vt = value_type_of(o.type);
    p["value_type"] = vt.empty() ? Json() : Json(vt);
    p["unit"] = o.type.value("unit", std::string());
    Json factors = Json::array();
    std::int64_t cell = 0;
    for (const auto& f : o.factors) {
      factors.push_back(f.at("manifold_id"));
      if (const auto m = lookup(f.at("manifold_id").get<std::string>()); m && manifold_kind(*m) != "line") cell = f.value("degree", std::int64_t{0});
    }
    p["factors"] = factors;
    p["cell"] = std::to_string(cell);
    for (const auto& a : o.arrays)
      if (a.value("part", std::string()) == "values") {
        p["data_type"] = a.value("dtype", std::string());
        p["layout"] = a.value("layout", std::string("dense"));
        p["nnz"] = a.contains("nnz") ? a["nnz"] : Json();
      }
    return p;
  }
  throw Error(code::invalid_argument, "properties_of: the " + o.cls + " attributes are the next step (selections and operators)");
}

}  // namespace nxr::io::classes
