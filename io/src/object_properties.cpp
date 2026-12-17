#include "nxr/io/classes/object_properties.h"

#include "nxr/io/errors.h"
#include "nxr/io/store/orm.h"

namespace nxr::io::classes {
namespace {
// the view columns that hold JSON text (lists and parameters), given back parsed
const char* const kJsonColumns[] = {"factors", "centres", "extents", "values", "names", "shape", "grid_parameters", "linear"};
template <class Row> Json attributes(const std::optional<Row>& row) {
  Json j = row->to_json();
  j.erase("object_id");
  for (const char* k : kJsonColumns)
    if (j.contains(k) && j[k].is_string()) j[k] = Json::parse(j[k].get<std::string>());
  return j;
}
}  // namespace

// AN OBJECT'S ATTRIBUTES (design §8c): its class's view row, as the view names them, with its id, class and derivation
Json properties_of(const Database& db, const std::string& id) {
  const auto o = orm::object_key(db, id);
  if (!o) throw Error(code::not_found, "no object " + id + " in the store");
  Json p;
  if (o->class_ == "manifold") p = attributes(orm::manifold_attributes_of(db, id));
  else if (o->class_ == "field") p = attributes(orm::field_attributes_of(db, id));
  else if (o->class_ == "selection") p = attributes(orm::selection_attributes_of(db, id));
  else if (o->class_ == "operator") p = attributes(orm::operator_attributes_of(db, id));
  else throw Error(code::invalid_argument, "properties_of: no attributes for class " + o->class_);
  p["id"] = o->id;
  p["class"] = o->class_;
  p["derivation"] = o->derivation_id ? Json(*o->derivation_id) : Json();
  return p;
}

}  // namespace nxr::io::classes
