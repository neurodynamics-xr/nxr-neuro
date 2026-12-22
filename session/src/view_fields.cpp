// nxr::session — a surface placed from a positions field (view_fields.h).
#include "view_fields.h"

#include <algorithm>
#include <stdexcept>

#include "nxr/io/classes/made_objects.h"
#include "nxr/io/identity.h"
#include "nxr/io/templates.h"
#include "operation_callables.h"

namespace nxr::session::view_fields {

namespace cl = io::classes;
using Object = ObjectFinder;
using Made = Objects;

namespace {

const char* kMesh = "restrict_to_mesh";

[[noreturn]] void refuse(const std::string& operation, const std::string& why) { throw std::invalid_argument(operation + ": " + why); }

std::string text_of(const Json& a, const char* key, const std::string& operation) {
  if (!a.contains(key) || !a[key].is_string()) refuse(operation, std::string("`") + key + "` is the id of an object");
  return a[key].get<std::string>();
}

std::shared_ptr<cl::Field> field_of(const std::shared_ptr<cl::Instance>& object, const std::string& operation, const char* role) {
  const auto f = std::dynamic_pointer_cast<cl::Field>(object);
  if (!f) refuse(operation, std::string("`") + role + "` is a field");
  return f;
}
std::shared_ptr<cl::Manifold> manifold_under(const std::shared_ptr<cl::Field>& field) {
  const cl::Related related = field->relation("manifold");
  const auto on = std::get_if<std::shared_ptr<cl::Manifold>>(&related);
  return on ? *on : nullptr;
}

Json derived(const std::string& name, const Json& a, const std::vector<const char*>& input_keys, const Json& parameters) {
  io::Inputs inputs;
  for (const char* k : input_keys) inputs[k] = {text_of(a, k, name)};
  const std::string derivation = io::derivation_id(library_row(name), inputs, parameters, name + " 1");
  Json made = Json::object();
  for (const auto& role : roles_of(name, a)) made[role] = io::made_id(derivation, role);
  return made;
}

std::string unit_of(const std::shared_ptr<cl::Node>& n) { const Json u = n->property("unit"); return u.is_string() ? u.get<std::string>() : std::string(); }

}  // namespace

std::string library_row(const std::string& name) {
  if (name == kMesh) return "L-M14";
  throw std::invalid_argument(name + " is no view operation");
}

std::vector<std::string> roles_of(const std::string& name, const Json&) { return name == kMesh ? std::vector<std::string>{"surface"} : std::vector<std::string>{}; }

Json ids_of(const std::string& name, const Json& a) {
  if (name != kMesh) throw std::invalid_argument(name + " is no view operation");
  const Json from_inputs = derived(name, a, {"positions", "mesh"}, Json::object());
  if (a.contains("made") && a["made"].is_object()) {   // a pipeline names the ids itself
    bool every = true;
    for (const auto& [role, id] : from_inputs.items()) every = every && a["made"].contains(role) && a["made"][role].is_string();
    if (every) return a["made"];
  }
  return from_inputs;
}

namespace {

// ── restrict_to_mesh (L-M14, a restriction to a block of rows): A SURFACE PLACED FROM A POSITIONS FIELD. `positions` a field [N x 3] on a manifold that holds the
// vertices of several meshes one block after another (a model's), `mesh` one of those meshes (a surface of the same package). The block is the one the package's
// description states for the positions' manifold under the mesh's name (`vertex_blocks`, io/templates.h); the made surface's positions are the field's rows of that block,
// its faces the mesh's own (the same array, not copied), its frame the positions' manifold's coordinate system and its unit the field's. Refused, with the reason, when the
// package states no block for the mesh, the block does not fit the mesh or the field, the manifold has no coordinate system, or the field has no unit.
Made mesh_fields(const Object& object, const Json& a) {
  const Json ids = ids_of(kMesh, a);
  const auto positions = field_of(object(text_of(a, "positions", kMesh)), kMesh, "positions");
  const auto mesh = std::dynamic_pointer_cast<cl::Manifold>(object(text_of(a, "mesh", kMesh)));
  if (!mesh || mesh->kind() != std::optional<std::string>("surface") || !mesh->array("faces")) refuse(kMesh, "`mesh` is a surface manifold with faces");
  const auto on = manifold_under(positions);
  if (!on) refuse(kMesh, "`positions` (" + positions->name() + ") lies on no manifold");
  const Json frame = on->property("coordinate_system");
  if (!frame.is_object() || !frame.contains("name") || !frame["name"].is_string() || frame["name"].get<std::string>().empty())
    refuse(kMesh, "the manifold of `positions` ('" + on->name() + "') states no coordinate system: the frame of the placed surface is not known");
  const std::string unit = unit_of(positions);
  if (unit.empty()) refuse(kMesh, "`positions` (" + positions->name() + ") states no unit");
  if (unit != "m" && unit != "mm") refuse(kMesh, "`positions` (" + positions->name() + ") is in '" + unit + "' where a surface's positions are in m or mm");
  const auto values = positions->array("values");
  const auto shape = values ? values->shape() : std::vector<std::int64_t>{};
  if (shape.size() != 2 || shape[1] != 3) refuse(kMesh, "`positions` holds [vertices x 3] values");
  const auto subject = on->holder() ? on->holder() : positions->holder();
  if (!subject) refuse(kMesh, "`positions` lies in no subject's package: no package states its vertex blocks");
  io::PackageRecord record;
  record.description = subject->package_description();
  const auto blocks = io::vertex_blocks_of(record, on->name());
  if (blocks.empty()) refuse(kMesh, "the package states no vertex blocks for '" + on->name() + "'");
  const auto block = std::find_if(blocks.begin(), blocks.end(), [&](const io::VertexBlock& b) { return b.mesh == mesh->name(); });
  if (block == blocks.end()) refuse(kMesh, "the package states no block of '" + on->name() + "' for the mesh '" + mesh->name() + "'");
  const std::int64_t mesh_vertices = mesh->property("n_vertices").get<std::int64_t>();
  if (block->count != mesh_vertices) refuse(kMesh, "the block of '" + mesh->name() + "' counts " + std::to_string(block->count) + " rows, the mesh has " + std::to_string(mesh_vertices) + " vertices");
  if (block->first < 0 || block->first + block->count > shape[0])
    refuse(kMesh, "the block of '" + mesh->name() + "' (rows " + std::to_string(block->first) + " to " + std::to_string(block->first + block->count - 1) + ") lies outside `positions`' " + std::to_string(shape[0]) + " rows");
  // the block's rows, one region of the array (its rows are contiguous), kept in the field's precision
  const std::string dtype = values->dtype();
  if (dtype != "float64" && dtype != "float32") refuse(kMesh, "`positions` holds values of dtype " + dtype + " where float32 or float64 are read");
  std::vector<std::uint8_t> rows = values->read({block->first, 0}, {block->first + block->count, 3});
  auto buffer = std::make_shared<std::vector<std::uint8_t>>(std::move(rows));
  const void* data = buffer->data();
  Json cs = frame;
  cs["unit"] = unit;
  Made made;
  made.push_back(cl::Manifold::surface(cl::memory_source(std::shared_ptr<const void>(buffer, data), data, dtype, {block->count, 3}), mesh->array("faces"),
                                       mesh->name() + " placed from " + positions->name(), nullptr, Json(), cs, ids["surface"].get<std::string>()));
  return made;
}

}  // namespace

Made view_call(const std::string& name, const Object& object, const Json& a) {
  if (name == kMesh) return mesh_fields(object, a);
  throw std::invalid_argument(name + " is no view operation");
}

void bind_implementations() {
  const std::string name = kMesh;
  ObjectCallable callable;
  callable.roles = [name](const Json& a) { return roles_of(name, a); };
  callable.ids = [name](const ObjectFinder&, const Json& a) { return ids_of(name, a); };
  callable.call = [name](const Object& object, const Json& a) { return view_call(name, object, a); };
  bind_object_callable(library_row(name), name, std::move(callable));
}

}  // namespace nxr::session::view_fields
