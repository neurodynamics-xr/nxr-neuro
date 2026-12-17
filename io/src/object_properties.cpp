#include "nxr/io/classes/object_properties.h"

#include <map>
#include <tuple>

#include "nxr/io/errors.h"
#include "nxr/io/store/orm.h"

namespace nxr::io::classes {
namespace {
template <class T> Json js(const std::optional<T>& v) { return v ? Json(*v) : Json(); }
// schema 56's value type names, kept for today's callers (nxr, charts, describe): a reading of the coefficient structure, not stored
Json value_type_of(const orm::FieldAttributes& f) {
  static const std::map<std::tuple<std::string, std::string, std::int64_t>, std::string> names{
      {{"ordered_vector_space", "real", 1}, "scalar"}, {{"ordered_group", "integer", 1}, "integer"}, {{"vector_space", "complex", 1}, "complex"},
      {{"vector_space", "real", 2}, "vector2"},       {{"vector_space", "real", 3}, "vector3"},     {{"group", "real", 4}, "quaternion"},
      {{"vector_space", "real", 9}, "matrix3"},       {{"vector_space", "complex", 9}, "hermitian3"}};
  const auto it = names.find({f.value_structure.value_or(""), f.number_system.value_or(""), f.n_components.value_or(1)});
  return it == names.end() ? Json() : Json(it->second);
}
}  // namespace

Json properties_of(const Database& db, const std::string& id) {
  const auto o = orm::object_key(db, id);
  if (!o) throw Error(code::not_found, "no object " + id + " in the store");
  Json p{{"id", o->id}, {"class", o->class_}, {"derivation", js(o->derivation_id)}};
  if (o->class_ == "manifold") {
    const auto m = *orm::manifold_attributes_of(db, id);
    p["kind"] = js(m.kind);
    p["rank"] = js(m.rank);
    p["n_vertices"] = js(m.n0);
    p["n_edges"] = js(m.n1);
    p["n_faces"] = js(m.n2);
    p["n_volumes"] = js(m.n3);
    return p;
  }
  if (o->class_ == "field") {
    const auto f = *orm::field_attributes_of(db, id);
    p["value_structure"] = js(f.value_structure);
    p["number_system"] = js(f.number_system);
    p["values_in"] = js(f.values_in);
    p["n_components"] = js(f.n_components);
    p["value_type"] = value_type_of(f);
    p["unit"] = f.unit.value_or("");
    p["domain"] = js(f.domain);
    p["n_factors"] = js(f.n_factors);
    p["degree"] = js(f.degree);
    Json factors = Json::array();
    std::int64_t cell = 0;
    for (const auto& x : orm::factor_key(db, id)) {
      factors.push_back(x.manifold_id);
      if (orm::manifold_attributes_of(db, x.manifold_id).value_or(orm::ManifoldAttributes{}).kind.value_or("line") != "line") cell = x.degree;
    }
    p["factors"] = factors;
    p["cell"] = std::to_string(cell);   // schema 56's `cell`: the degree on the first factor that is not a line
    if (const auto a = orm::array_key(db, id, std::string("values"))) {
      p["data_type"] = js(a->dtype);
      p["layout"] = a->layout;
      p["nnz"] = js(a->nnz);
    }
    return p;
  }
  throw Error(code::invalid_argument, "properties_of: selections and operators come next");
}

}  // namespace nxr::io::classes
