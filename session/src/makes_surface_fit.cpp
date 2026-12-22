// nxr::session — the makes of the generative surface fit (makes_surface_fit.h).
#include "makes_surface_fit.h"
#include "nxr/io/classes/manifold_homology.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "nxr/geometry/surface_fit.h"
#include "nxr/io/classes/made_objects.h"
#include "nxr/io/identity.h"

namespace nxr::session::makes {

namespace cl = io::classes;
namespace sf = geometry::surface_fit;
using Object = std::function<std::shared_ptr<cl::Instance>(const std::string&)>;

namespace {

const char* kFit = "surface_fit";   // its steps (regrow, noncrossing, facing gaps, crossings) run on the generic route: compute/src/geometry/surface_operation_implementations.cpp

[[noreturn]] void refuse(const std::string& operation, const std::string& why) { throw std::invalid_argument(operation + ": " + why); }

std::string id_of(const Json& a, const char* key, const std::string& operation) {
  if (!a.contains(key) || !a[key].is_string()) refuse(operation, std::string("`") + key + "` is the id of an object");
  return a[key].get<std::string>();
}
std::vector<std::string> ids_of(const Json& a, const char* key, const std::string& operation) {
  if (!a.contains(key) || !a[key].is_array() || a[key].empty()) refuse(operation, std::string("`") + key + "` lists the ids of objects");
  std::vector<std::string> out;
  for (const auto& v : a[key]) {
    if (!v.is_string()) refuse(operation, std::string("`") + key + "` lists ids, not " + v.dump());
    out.push_back(v.get<std::string>());
  }
  return out;
}

// THE OPTIONS: each parameter with its default; a given value of another kind is refused. The parameters are stated back whole (the derivation's).
struct Option {
  const char* key;
  Json fallback;
};
Json options_of(const Json& a, const std::string& operation, const std::vector<Option>& table) {
  Json out = Json::object();
  for (const auto& [key, fallback] : table) {
    if (!a.contains(key) || a[key].is_null()) {
      out[key] = fallback;
      continue;
    }
    const Json& v = a[key];
    const bool fits = (fallback.is_boolean() && v.is_boolean()) || (fallback.is_number() && v.is_number()) || (fallback.is_array() && v.is_array()) || (fallback.is_string() && v.is_string());
    if (!fits) refuse(operation, std::string("`") + key + "` is " + (fallback.is_boolean() ? "true or false" : fallback.is_number() ? "a number" : fallback.is_array() ? "a list of numbers" : "a text") + ", not " + v.dump());
    out[key] = v;
  }
  return out;
}
std::string choice_of(const Json& a, const char* key, const std::string& operation, const std::vector<std::string>& allowed) {
  std::string list;
  for (const auto& s : allowed) list += (list.empty() ? "" : ", ") + s;
  if (!a.contains(key) || !a[key].is_string()) refuse(operation, std::string("`") + key + "` is one of " + list + " (it has no default)");
  const std::string v = a[key].get<std::string>();
  if (std::find(allowed.begin(), allowed.end(), v) == allowed.end()) refuse(operation, std::string("`") + key + "` is one of " + list + ", not " + v);
  return v;
}

Json fit_parameters(const Json& a) {
  const sf::Options d;
  Json p = options_of(a, kFit,
                      {{"oversampling", d.oversampling}, {"width", d.width}, {"support", d.support}, {"quadrature", d.quadrature}, {"point_spread", d.point_spread},
                       {"voxel_box", d.voxel_box}, {"weights_margin", d.weights_margin}, {"mask_from_pial", d.mask_from_pial}, {"pial_mask_margin", d.pial_mask_margin}, {"statistics_in_weights", d.statistics_in_weights},
                       {"crop_margin", d.crop_margin}, {"crop_multiple", d.crop_multiple}, {"intensity_quantile", d.intensity_quantile},
                       {"band_mask", d.band_mask}, {"band_blur", d.band_blur}, {"band_low", d.band_low}, {"band_high", d.band_high}, {"medial_thickness", d.medial_thickness},
                       {"medial_blur", d.medial_blur}, {"medial_level", d.medial_level}, {"bias_degree", d.bias_degree}, {"alternations", d.alternations}, {"ridge", d.ridge},
                       {"huber", d.huber}, {"iterations", d.iterations}, {"energy_tolerance", d.energy_tolerance}, {"smoothing_times", d.smoothing_times}, {"smoothing_iterations", d.smoothing_iterations},
                       {"cotangent_cap", d.cotangent_cap}, {"step_cap", d.step_cap}, {"damping", d.damping}, {"rejection", d.rejection}, {"contrast_floor", d.contrast_floor},
                       {"tangential", d.tangential}, {"bend", d.bend}, {"white_inside_pial", d.white_inside_pial}, {"minimum_thickness", d.minimum_thickness},
                       {"fit_white", d.fit_white}, {"fit_pial", d.fit_pial}, {"surface_unit", ""}});
  for (const auto& t : p["smoothing_times"])
    if (!t.is_number() || !(t.get<double>() >= 0)) refuse(kFit, "`smoothing_times` are numbers at least 0, mm^2");
  if (!(p["energy_tolerance"].get<double>() >= 0)) refuse(kFit, "`energy_tolerance` is 0 (off) or more");
  return p;
}
sf::Options fit_options(const Json& p) {
  sf::Options o;
  o.oversampling = p["oversampling"].get<double>();
  o.width = p["width"].get<double>();
  o.support = p["support"].get<int>();
  o.quadrature = p["quadrature"].get<int>();
  o.point_spread = p["point_spread"].get<double>();
  o.voxel_box = p["voxel_box"].get<bool>();
  o.weights_margin = p["weights_margin"].get<double>();
  o.mask_from_pial = p["mask_from_pial"].get<bool>();
  o.pial_mask_margin = p["pial_mask_margin"].get<double>();
  o.statistics_in_weights = p["statistics_in_weights"].get<bool>();
  o.crop_margin = p["crop_margin"].get<double>();
  o.crop_multiple = p["crop_multiple"].get<int>();
  o.intensity_quantile = p["intensity_quantile"].get<double>();
  o.band_mask = p["band_mask"].get<bool>();
  o.band_blur = p["band_blur"].get<double>();
  o.band_low = p["band_low"].get<double>();
  o.band_high = p["band_high"].get<double>();
  o.medial_thickness = p["medial_thickness"].get<double>();
  o.medial_blur = p["medial_blur"].get<double>();
  o.medial_level = p["medial_level"].get<double>();
  o.bias_degree = p["bias_degree"].get<int>();
  o.alternations = p["alternations"].get<int>();
  o.ridge = p["ridge"].get<double>();
  o.huber = p["huber"].get<double>();
  o.iterations = p["iterations"].get<int>();
  o.energy_tolerance = p["energy_tolerance"].get<double>();
  o.smoothing_times = p["smoothing_times"].get<std::vector<double>>();
  o.smoothing_iterations = p["smoothing_iterations"].get<int>();
  o.cotangent_cap = p["cotangent_cap"].get<double>();
  o.step_cap = p["step_cap"].get<double>();
  o.damping = p["damping"].get<double>();
  o.rejection = p["rejection"].get<double>();
  o.contrast_floor = p["contrast_floor"].get<double>();
  o.tangential = p["tangential"].get<double>();
  o.bend = p["bend"].get<double>();
  o.white_inside_pial = p["white_inside_pial"].get<bool>();
  o.minimum_thickness = p["minimum_thickness"].get<double>();
  o.fit_white = p["fit_white"].get<bool>();
  o.fit_pial = p["fit_pial"].get<bool>();
  return o;
}
const std::vector<std::string> kFitNumbers{"level_outside", "level_grey_step", "level_white_step", "normalisation", "iterations_run", "iterations_rejected", "energy_first",
                                           "energy_last", "seconds", "weighted_voxels", "kappa"};

std::vector<std::string> roles_of(const std::string& name, const Json& a) {
  if (name == kFit) {
    if (!a.contains("whites") || !a["whites"].is_array()) return {};
    std::vector<std::string> roles;
    for (std::size_t i = 0; i < a["whites"].size(); ++i) roles.push_back("white_" + std::to_string(i));
    for (std::size_t i = 0; i < a["whites"].size(); ++i) roles.push_back("pial_" + std::to_string(i));
    roles.push_back("record");
    roles.insert(roles.end(), kFitNumbers.begin(), kFitNumbers.end());
    return roles;
  }
  return {};
}

Json derived_ids(const std::string& name, const Json& a) {
  io::Inputs inputs;
  Json parameters;
  if (name == kFit) {
    inputs["image"] = {id_of(a, "image", name)};
    inputs["whites"] = ids_of(a, "whites", name);
    inputs["pials"] = ids_of(a, "pials", name);
    if (inputs["whites"].size() != inputs["pials"].size()) refuse(name, "`whites` and `pials` list one surface each a hemisphere, in the same order");
    if (a.contains("weights") && a["weights"].is_string()) inputs["weights"] = {a["weights"].get<std::string>()};
    if (a.contains("transition") && a["transition"].is_string()) inputs["transition"] = {a["transition"].get<std::string>()};
    parameters = fit_parameters(a);
  } else {
    throw std::invalid_argument(name + " is no surface fit make");
  }
  const std::string derivation = io::derivation_id(surface_fit_library_row(name), inputs, parameters, name + " 1");
  Json made = Json::object();
  for (const auto& role : roles_of(name, a)) made[role] = io::made_id(derivation, role);
  return made;
}

// a surface manifold and its length in millimetres a unit of its positions
struct Surface {
  std::shared_ptr<cl::Manifold> manifold;
  std::vector<double> positions;   // mm
  std::vector<std::int32_t> faces;
  double mm_per_unit = 1;
  std::string unit;                // the unit of the stored positions
};
double millimetres_per(const std::string& unit) {
  if (unit == "m") return 1000.0;
  if (unit == "cm") return 10.0;
  if (unit == "mm") return 1.0;
  if (unit == "um") return 1e-3;
  return 0.0;
}
// the length unit of a surface's positions: its frame's, as stored; `surface_unit` (a parameter) only when the frame states none, and refused when the two disagree
Surface surface_of(const std::shared_ptr<cl::Instance>& object, const std::string& operation, const std::string& role, const Json& parameters) {
  Surface s;
  s.manifold = std::dynamic_pointer_cast<cl::Manifold>(object);
  if (!s.manifold || s.manifold->kind() != std::optional<std::string>("surface") || !s.manifold->array("positions") || !s.manifold->array("faces"))
    refuse(operation, "`" + role + "` is a surface of triangles (positions and faces)");
  const std::string stated = unit_of(s.manifold), given = parameters.value("surface_unit", std::string());
  if (!stated.empty() && !given.empty() && stated != given)
    refuse(operation, "the surface '" + s.manifold->name() + "' states its unit '" + stated + "', and `surface_unit` gives '" + given + "'");
  s.unit = stated.empty() ? given : stated;
  s.mm_per_unit = millimetres_per(s.unit);
  if (s.mm_per_unit == 0)
    refuse(operation, s.unit.empty() ? "the surface '" + s.manifold->name() + "' states no length unit in its coordinate system: give `surface_unit` (m, cm, mm or um)"
                                     : "the surface '" + s.manifold->name() + "' is in '" + s.unit + "', not a length (m, cm, mm or um)");
  s.positions = doubles_of(*s.manifold->array("positions"));
  for (double& x : s.positions) x *= s.mm_per_unit;
  s.faces = ints_of(*s.manifold->array("faces"));
  return s;
}
std::shared_ptr<cl::Manifold> made_surface(const Surface& like, std::vector<double> mm, const std::string& name, const std::string& id) {
  for (double& x : mm) x /= like.mm_per_unit;
  const auto n = static_cast<std::int64_t>(mm.size() / 3), f = static_cast<std::int64_t>(like.faces.size() / 3);
  Json frame = frame_of(like.manifold);   // the input's frame, its unit stated (the one the positions were read in)
  if (frame.is_object()) frame["unit"] = like.unit;
  auto m = cl::Manifold::surface(cl::memory_source(std::move(mm), {n, 3}), cl::memory_source(std::vector<std::int32_t>(like.faces), {f, 3}), name, nullptr, Json(), frame, id);
  io::classes::keep_homology_if_found(m);
  return m;
}

// WHERE THE VOLUME SITS in the surfaces' frame: a transition operator from the volume's voxel indices to a coordinate system ([3 x 4] or [4 x 4], its
// target's unit), in millimetres; without one, the volume's own voxel-to-mm (which must then be the surfaces' frame)
Json related_row(const cl::Related& r) { return std::holds_alternative<Json>(r) ? std::get<Json>(r) : Json(); }
std::array<double, 16> transition_of(const std::shared_ptr<cl::Instance>& object, const VolumeField& volume, const std::vector<Surface>& surfaces) {
  const auto op = std::dynamic_pointer_cast<cl::Operator>(object);
  if (!op || op->row().value("kind", std::string()) != "transition") refuse(kFit, "`transition` is an operator of kind transition (a volume's voxel indices to a coordinate system)");
  const Json from = related_row(op->relation("from_coordinate_system")), to = related_row(op->relation("to_coordinate_system"));
  const auto from_manifold = op->relation("from_manifold");
  const bool from_volume = (std::holds_alternative<std::shared_ptr<cl::Manifold>>(from_manifold) && std::get<std::shared_ptr<cl::Manifold>>(from_manifold) &&
                            std::get<std::shared_ptr<cl::Manifold>>(from_manifold)->id() == volume.lattice->id()) ||
                           (from.is_object() && from.value("name", std::string()) == "voxel:" + volume.lattice->name());
  if (!from_volume) refuse(kFit, "the transition '" + op->name() + "' does not start from the voxels of the image's volume '" + volume.lattice->name() + "'");
  const std::string to_name = to.is_object() ? to.value("name", std::string()) : std::string(), to_unit = to.is_object() && to["unit"].is_string() ? to["unit"].get<std::string>() : std::string();
  const double mm = millimetres_per(to_unit);
  if (mm == 0) refuse(kFit, "the transition '" + op->name() + "' ends in a system that states no length unit ('" + to_unit + "')");
  for (const auto& s : surfaces) {
    const Json frame = frame_of(s.manifold);
    const std::string name = frame.is_object() ? frame.value("name", std::string()) : std::string();
    if (!name.empty() && !to_name.empty() && name != to_name)
      refuse(kFit, "the transition '" + op->name() + "' ends in '" + to_name + "', the surface '" + s.manifold->name() + "' is in '" + name + "'");
  }
  const auto values = doubles_of(*op->array("values"));
  if (values.size() != 12 && values.size() != 16) refuse(kFit, "the transition '" + op->name() + "' is not an affine [3 x 4] or [4 x 4]");
  std::array<double, 16> out{};
  for (std::size_t k = 0; k < 12; ++k) out[k] = values[k] * mm;
  out[15] = 1;
  return out;
}

Made fit_make(const Object& object, const Json& a) {
  const Json p = fit_parameters(a);
  const Json ids = surface_fit_ids(kFit, a);
  const auto image = std::dynamic_pointer_cast<cl::Field>(object(id_of(a, "image", kFit)));
  const VolumeField volume = volume_of_field(image, kFit, "image");
  std::vector<double> weights;
  if (a.contains("weights") && a["weights"].is_string()) {
    const auto w = std::dynamic_pointer_cast<cl::Field>(object(a["weights"].get<std::string>()));
    const VolumeField wf = volume_of_field(w, kFit, "weights");
    if (wf.lattice->id() != volume.lattice->id()) refuse(kFit, "`weights` lie on another volume than the image's");
    weights = wf.volume.values;
  }
  const auto whites = ids_of(a, "whites", kFit), pials = ids_of(a, "pials", kFit);
  if (whites.size() != pials.size()) refuse(kFit, "`whites` and `pials` list one surface each a hemisphere, in the same order");
  std::vector<Surface> white_surfaces, pial_surfaces;
  std::vector<sf::Pair> pairs;
  for (std::size_t i = 0; i < whites.size(); ++i) {
    white_surfaces.push_back(surface_of(object(whites[i]), kFit, "whites", p));
    pial_surfaces.push_back(surface_of(object(pials[i]), kFit, "pials", p));
    if (white_surfaces[i].faces != pial_surfaces[i].faces || white_surfaces[i].positions.size() != pial_surfaces[i].positions.size())
      refuse(kFit, "'" + white_surfaces[i].manifold->name() + "' and '" + pial_surfaces[i].manifold->name() + "' are not of one topology (they share their faces)");
    pairs.push_back({white_surfaces[i].positions, pial_surfaces[i].positions, white_surfaces[i].faces});
  }
  sf::Volume v;
  v.counts = volume.volume.counts;
  v.voxel_to_length = volume.volume.voxel_to_mm;
  if (a.contains("transition") && a["transition"].is_string()) {
    std::vector<Surface> all = white_surfaces;
    all.insert(all.end(), pial_surfaces.begin(), pial_surfaces.end());
    const auto placed = transition_of(object(a["transition"].get<std::string>()), volume, all);
    std::copy(placed.begin(), placed.end(), v.voxel_to_length.begin());
  }
  v.values = volume.volume.values;
  sf::Result r;
  try {
    r = sf::fit(v, pairs, weights, fit_options(p));
  } catch (const std::invalid_argument& e) {
    refuse(kFit, e.what());
  }
  Made made;
  for (std::size_t i = 0; i < whites.size(); ++i)
    made.push_back(made_surface(white_surfaces[i], std::move(r.pairs[i].white), white_surfaces[i].manifold->name() + " fitted", ids["white_" + std::to_string(i)].get<std::string>()));
  for (std::size_t i = 0; i < pials.size(); ++i)
    made.push_back(made_surface(pial_surfaces[i], std::move(r.pairs[i].pial), pial_surfaces[i].manifold->name() + " fitted", ids["pial_" + std::to_string(i)].get<std::string>()));
  double rejected = 0;
  for (const auto& it : r.log) rejected += it.rejected ? 1 : 0;
  const std::string unit = image->property("unit").is_string() ? image->property("unit").get<std::string>() : std::string();
  put_record(made, ids, "surface fit",
             {{"level_outside", r.levels[0] * r.normalisation, unit}, {"level_grey_step", r.levels[1] * r.normalisation, unit}, {"level_white_step", r.levels[2] * r.normalisation, unit},
              {"normalisation", r.normalisation, unit}, {"iterations_run", static_cast<double>(r.log.size()), "1"}, {"iterations_rejected", rejected, "1"},
              {"energy_first", r.log.empty() ? 0.0 : r.log.front().energy, "1"}, {"energy_last", r.log.empty() ? 0.0 : r.log.back().energy, "1"},
              {"seconds", r.log.empty() ? 0.0 : r.log.back().seconds, "s"}, {"weighted_voxels", static_cast<double>(r.weighted_voxels), "1"}, {"kappa", r.kappa, "1/mm^4"}});
  return made;
}

}  // namespace

bool is_surface_fit_make(const std::string& name) { return name == kFit; }

std::vector<std::string> surface_fit_make_names() { return {kFit}; }

std::vector<std::string> surface_fit_roles(const std::string& name, const Json& a) { return roles_of(name, a); }

std::string surface_fit_library_row(const std::string& name) {
  if (name == kFit) return "L-C07";
  throw std::invalid_argument(name + " is no surface fit make");
}

Json surface_fit_ids(const std::string& name, const Json& a) {
  const Json derived_from_inputs = derived_ids(name, a);
  if (a.contains("made") && a["made"].is_object()) {
    bool every = true;
    for (const auto& [role, id] : derived_from_inputs.items()) every = every && a["made"].contains(role) && a["made"][role].is_string();
    if (every) return a["made"];
  }
  return derived_from_inputs;
}

Made surface_fit_make(const std::string& name, const Object& object, const Json& a) {
  if (name == kFit) return fit_make(object, a);
  throw std::invalid_argument(name + " is no surface fit make");
}

}  // namespace nxr::session::makes
