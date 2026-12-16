// nxr-io — `nxr-neuro migrate frame` (migrate_frame.h): positions and vector values turned in place by a fixed rotation; nothing resampled, nothing solved.
#include "nxr/io/migrate_frame.h"

#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <sstream>

#include "nxr/io/array_reader.h"
#include "nxr/io/array_writer.h"
#include "nxr/io/catalogue.h"
#include "nxr/io/coordinate_axes.h"
#include "nxr/io/errors.h"
#include "nxr/io/subject_package.h"

namespace nxr::io {

namespace {

[[noreturn]] void refuse(const std::string& why) { throw Error(code::invalid_argument, "migrate frame: " + why + "; nothing changed"); }

using R3 = std::array<double, 9>;

void check_rotation(const R3& R) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double d = 0;
      for (int k = 0; k < 3; ++k) d += R[i * 3 + k] * R[j * 3 + k];
      if (std::abs(d - (i == j ? 1.0 : 0.0)) > 1e-9) refuse("the matrix is not orthogonal (R Rᵀ != I)");
    }
  const double det = R[0] * (R[4] * R[8] - R[5] * R[7]) - R[1] * (R[3] * R[8] - R[5] * R[6]) + R[2] * (R[3] * R[7] - R[4] * R[6]);
  if (std::abs(det - 1.0) > 1e-9) refuse("the matrix is not a rotation (det " + std::to_string(det) + ", a reflection would flip every frame's handedness)");
}

Json rotation_json(const R3& R) { return Json::array({Json::array({R[0], R[1], R[2]}), Json::array({R[3], R[4], R[5]}), Json::array({R[6], R[7], R[8]})}); }

Json producer_of(const Row& r) {
  const auto p = opt_text(r, "producer_json");
  if (!p) return Json::object();
  Json j = Json::parse(*p, nullptr, false);
  return j.is_object() ? j : Json::object();
}

// an array of the store as doubles (float32 or float64), its shape and its dtype
struct Loaded { std::vector<double> v; Shape shape; DType dtype; };
Loaded load(const Store& store, const std::string& key) {
  ArrayReader r = ArrayReader::open(store, key);
  Loaded out{{}, r.shape(), r.dtype()};
  const std::vector<std::uint8_t> raw = r.read();
  if (out.dtype == DType::Float64) {
    out.v.resize(raw.size() / 8);
    std::memcpy(out.v.data(), raw.data(), raw.size());
  } else if (out.dtype == DType::Float32) {
    std::vector<float> f(raw.size() / 4);
    std::memcpy(f.data(), raw.data(), raw.size());
    out.v.assign(f.begin(), f.end());
  } else {
    refuse(key + ": an array of a type other than float32 / float64");
  }
  return out;
}

// written again in its own layout (its zarr.json kept): the old chunks removed first, the digests follow the store's writes
void store_back(Store& store, const std::string& key, const Loaded& a) {
  erase_chunks(store, key);
  if (a.dtype == DType::Float64) {
    populate_array(store, key, view(a.v, a.shape));
  } else {
    std::vector<float> f(a.v.begin(), a.v.end());
    populate_array(store, key, view(f, a.shape));
  }
}

// v' = R v on every group of three consecutive values `stride` apart: element e's components at base(e) + c * stride
void rotate_vectors(std::vector<double>& v, std::size_t n_groups, std::size_t group, std::size_t stride, const std::vector<std::size_t>& bases, const R3& R) {
  for (std::size_t g = 0; g < n_groups; ++g)
    for (std::size_t b : bases) {
      double* p = v.data() + g * group + b;
      const double x = p[0], y = p[stride], z = p[2 * stride];
      p[0] = R[0] * x + R[1] * y + R[2] * z;
      p[stride] = R[3] * x + R[4] * y + R[5] * z;
      p[2 * stride] = R[6] * x + R[7] * y + R[8] * z;
    }
}

// a stored vector value turned: vector3 [3] / [3, 2]; matrix3 rows [3, 3] / [3, 3, 2]; hermitian3 [3, 3, 2] as R T Rᵀ
void rotate_values(std::vector<double>& v, const std::string& value_type, std::int64_t n_components, const R3& R, const std::string& what) {
  const std::size_t nc = static_cast<std::size_t>(n_components);
  if (nc == 0 || v.size() % nc) refuse(what + ": " + std::to_string(v.size()) + " values are not whole groups of " + std::to_string(nc));
  const std::size_t n = v.size() / nc;
  if (value_type == "vector3" && (nc == 3 || nc == 6)) {
    const std::size_t parts = nc / 3;           // complex: [3, 2], the components 2 apart
    std::vector<std::size_t> bases;
    for (std::size_t p = 0; p < parts; ++p) bases.push_back(p);
    rotate_vectors(v, n, nc, parts, bases, R);
  } else if (value_type == "matrix3" && (nc == 9 || nc == 18)) {
    const std::size_t parts = nc / 9;           // each ROW a vector: row i's components at (i * 3 + c) * parts + part
    std::vector<std::size_t> bases;
    for (std::size_t i = 0; i < 3; ++i) for (std::size_t p = 0; p < parts; ++p) bases.push_back(i * 3 * parts + p);
    rotate_vectors(v, n, nc, parts, bases, R);
  } else if (value_type == "hermitian3" && nc == 18) {
    // T' = R T Rᵀ: the columns turned (each column a vector, components 3 * 2 apart), then the rows (components 2 apart)
    std::vector<std::size_t> cols, rows;
    for (std::size_t j = 0; j < 3; ++j) for (std::size_t p = 0; p < 2; ++p) cols.push_back(j * 2 + p);
    rotate_vectors(v, n, nc, 6, cols, R);
    for (std::size_t i = 0; i < 3; ++i) for (std::size_t p = 0; p < 2; ++p) rows.push_back(i * 6 + p);
    rotate_vectors(v, n, nc, 2, rows, R);
  } else {
    refuse(what + ": a " + value_type + " of " + std::to_string(nc) + " components is not a layout this migration turns");
  }
}

bool is_vector_type(const std::string& t) { return t == "vector3" || t == "matrix3" || t == "hermitian3"; }

}  // namespace

std::array<double, 9> parse_rotation(const std::string& text) {
  if (text == "ras-to-scs") return kRasToScs;
  R3 R{};
  std::stringstream ss(text);
  std::string part;
  int k = 0;
  while (std::getline(ss, part, ',')) {
    if (k >= 9) refuse("--rotation takes nine numbers (row-major), not more");
    try { R[static_cast<std::size_t>(k++)] = std::stod(part); } catch (...) { refuse("--rotation: '" + part + "' is not a number"); }
  }
  if (k != 9) refuse("--rotation takes nine numbers (row-major) or ras-to-scs");
  return R;
}

Json migrate_frame(SubjectWriter& sub, const FrameTurn& turn, const std::function<void(const Json&)>& say) {
  const R3& R = turn.rotation;
  check_rotation(R);
  if (turn.systems.empty() && turn.manifolds.empty()) refuse("name the coordinate systems (--system) or the manifolds (--manifold) to turn");
  for (const auto& s : turn.systems) if (s == turn.to) refuse("--system " + s + " is the target system itself");
  Database& db = sub.db();
  const std::string sid = sub.id();

  // every geometry of the subject with its system, and the manifolds on it
  struct Geo { std::string id, path, cs_name, cs_unit; bool direction = false; std::vector<Row> manifolds; };
  std::map<std::string, Geo> geos;
  for (const Row& g : db.all("SELECT g.id, g.positions_path, g.direction_json, c.name AS cs_name, c.unit AS cs_unit FROM geometry g "
                             "LEFT JOIN coordinate_system c ON c.id = g.coordinate_system_id WHERE g.subject_id = ?", {V(sid)}))
    geos[text(g, "id")] = Geo{text(g, "id"), opt_text(g, "positions_path").value_or(""), opt_text(g, "cs_name").value_or(""), opt_text(g, "cs_unit").value_or(""),
                              opt_text(g, "direction_json").has_value(), {}};
  for (const Row& m : db.all("SELECT id, name, type, geometry_id, producer_json FROM manifold WHERE subject_id = ? AND status = 'complete' AND geometry_id IS NOT NULL", {V(sid)}))
    if (auto it = geos.find(text(m, "geometry_id")); it != geos.end()) it->second.manifolds.push_back(m);

  auto already = [&](const Row& m) {
    const Json p = producer_of(m);
    return p.contains("frame_turn") && p["frame_turn"].value("to", std::string()) == turn.to;
  };
  // the positions arrays to turn: those of the named systems' geometries and of the named manifolds
  std::set<std::string> paths, systems(turn.systems.begin(), turn.systems.end());
  Json skipped = Json::array();
  for (const auto& [id, g] : geos) {
    if (!systems.count(g.cs_name) || g.path.empty()) continue;
    bool done = !g.manifolds.empty();
    for (const Row& m : g.manifolds) done = done && already(m);
    if (done) continue;
    paths.insert(g.path);
  }
  for (const std::string& name : turn.manifolds) {
    const Geo* found = nullptr;
    const Row* row = nullptr;
    for (const auto& [id, g] : geos) for (const Row& m : g.manifolds) if (text(m, "name") == name) { found = &g; row = &m; }
    if (!found) refuse("no manifold " + name + " with a geometry");
    if (found->path.empty()) refuse(name + ": a geometry without stored positions");
    if (already(*row)) { skipped.push_back(Json{{"manifold", name}, {"why", "already turned to " + turn.to}}); continue; }
    paths.insert(found->path);
    systems.insert(found->cs_name);
  }
  // every geometry reading a turned array turns with it; one of a system not turned would be moved silently: refused
  std::set<std::string> turned_geos, turned_manifolds;
  for (const auto& [id, g] : geos) {
    if (!paths.count(g.path)) continue;
    if (!systems.count(g.cs_name)) refuse(g.path + " is shared with a geometry in " + (g.cs_name.empty() ? std::string("no system") : g.cs_name) + ", which is not turned");
    if (g.direction) refuse("the geometry " + id + " holds a direction, not positions");
    turned_geos.insert(id);
    for (const Row& m : g.manifolds) turned_manifolds.insert(text(m, "id"));
  }
  // the target system, and the units: a turn never changes them
  const std::string to_id = turn.dry_run ? std::string() : sub.cs(turn.to);
  std::string to_unit = turn.to == "scs" ? "m" : "";
  if (!to_id.empty()) if (const auto c = db.one("SELECT unit FROM coordinate_system WHERE id = ?", {V(to_id)})) to_unit = opt_text(*c, "unit").value_or("");
  for (const std::string& id : turned_geos) {
    const Geo& g = geos[id];
    if (!g.cs_unit.empty() && !to_unit.empty() && g.cs_unit != to_unit) refuse(g.cs_name + " is in " + g.cs_unit + ", " + turn.to + " in " + to_unit + ": a turn does not change units");
  }
  // the products with a turned factor: their vector values turn too
  std::set<std::string> carriers = turned_manifolds;
  for (const Row& p : db.all("SELECT m.id, d.manifold_id FROM manifold m JOIN geometry_dimension d ON d.geometry_id = m.geometry_id WHERE m.subject_id = ? AND m.type = 'product'", {V(sid)}))
    if (turned_manifolds.count(text(p, "manifold_id"))) carriers.insert(text(p, "id"));
  // the vector fields and statistics on them
  std::vector<Row> fields, stats;
  for (const Row& f : db.all("SELECT id, name, path, value_type, n_components, layout, manifold_id, producer_json FROM field WHERE subject_id = ? AND status = 'complete'", {V(sid)}))
    if (is_vector_type(text(f, "value_type")) && carriers.count(text(f, "manifold_id"))) {
      if (text(f, "layout") != "dense") refuse(text(f, "name") + ": a sparse vector field");
      if (!opt_text(f, "path")) refuse(text(f, "name") + ": a vector field with no stored array");
      if (db.one("SELECT 1 AS x FROM selection_measurement WHERE of_field_id = ? LIMIT 1", {V(text(f, "id"))}))
        refuse(text(f, "name") + " has measurements over it, which a turn would leave in the old frame");
      fields.push_back(f);
    }
  for (const Row& s : db.all("SELECT id, name, path, value_type, n_components, axes_json, producer_json FROM statistic WHERE subject_id = ? AND status = 'complete'", {V(sid)})) {
    if (!is_vector_type(text(s, "value_type"))) continue;
    const Json axes = Json::parse(opt_text(s, "axes_json").value_or("[]"), nullptr, false);
    bool on = false;
    if (axes.is_array()) for (const auto& a : axes) if (a.is_object() && a.contains("manifold_id") && a["manifold_id"].is_string() && carriers.count(a["manifold_id"].get<std::string>())) on = true;
    if (!on) continue;
    if (!opt_text(s, "path")) refuse(text(s, "name") + ": a vector statistic with no stored array");
    stats.push_back(s);
  }

  Json report = Json{{"rotation", rotation_json(R)}, {"to", turn.to}, {"dry_run", turn.dry_run}, {"skipped", skipped}};
  Json jp = Json::array(), jm = Json::array(), jf = Json::array(), js = Json::array();
  for (const auto& p : paths) jp.push_back(p);
  for (const auto& [id, g] : geos) if (turned_geos.count(id)) for (const Row& m : g.manifolds) jm.push_back(Json{{"name", text(m, "name")}, {"from", g.cs_name}});
  for (const Row& f : fields) jf.push_back(Json{{"name", text(f, "name")}, {"value_type", text(f, "value_type")}});
  for (const Row& s : stats) js.push_back(Json{{"name", text(s, "name")}, {"value_type", text(s, "value_type")}});
  report["positions"] = jp; report["manifolds"] = jm; report["fields"] = jf; report["statistics"] = js;
  if (turn.dry_run || paths.empty()) {
    if (paths.empty()) report["status"] = "nothing to turn";
    return report;
  }

  // the arrays: each positions array once, then the vector values
  Store& store = sub.store();
  for (const std::string& p : paths) {
    Loaded a = load(store, p);
    if (a.shape.empty() || a.shape.back() != 3) refuse(p + ": positions are not [n x 3]");
    rotate_vectors(a.v, a.v.size() / 3, 3, 1, {0}, R);
    store_back(store, p, a);
    if (say) say(Json{{"stage", "positions"}, {"path", p}, {"points", a.v.size() / 3}});
  }
  auto turn_values = [&](const Row& r) {
    const std::string p = *opt_text(r, "path");
    Loaded a = load(store, p);
    rotate_values(a.v, text(r, "value_type"), integer(r, "n_components"), R, text(r, "name"));
    store_back(store, p, a);
    if (say) say(Json{{"stage", "values"}, {"name", text(r, "name")}, {"value_type", text(r, "value_type")}});
  };
  for (const Row& f : fields) turn_values(f);
  for (const Row& s : stats) turn_values(s);

  // the rows: the geometries in the target system, the turn recorded on every item it changed
  const std::string now = now_utc();
  Json record{{"from", Json::array()}, {"to", turn.to}, {"rotation", rotation_json(R)}, {"rule", "p' = R p; matrix3 rows turned; hermitian3 R T Rᵀ"},
              {"date", now}, {"by", turn.by}};
  for (const auto& s : systems) record["from"].push_back(s);
  if (!turn.description.empty()) record["description"] = turn.description;
  sub.update([&] {
    for (const std::string& id : turned_geos) db.execute("UPDATE geometry SET coordinate_system_id = ? WHERE id = ?", {V(to_id), V(id)});
    auto stamp = [&](const char* table, const Row& r) {
      Json p = producer_of(r);
      p["frame_turn"] = record;
      db.execute(std::string("UPDATE ") + table + " SET producer_json = ?, modified_utc = ?, modified_by = ? WHERE id = ?", {V(jdump(p)), V(now), V(turn.by), V(text(r, "id"))});
    };
    for (const auto& [id, g] : geos) if (turned_geos.count(id)) for (const Row& m : g.manifolds) stamp("manifold", m);
    for (const Row& f : fields) stamp("field", f);
    for (const Row& s : stats) stamp("statistic", s);
  });
  report["status"] = "turned";
  return report;
}

Json migrate_frame_at(const std::optional<std::string>& package, const std::optional<std::string>& dataset, const std::optional<std::string>& subject,
                      const FrameTurn& turn, const std::function<void(const Json&)>& say) {
  if (package && dataset) refuse("name a package or a dataset, not both");
  if (package) {
    DatasetWriter w = open_package_writer(*package);
    const auto row = w.db().one("SELECT name FROM subject");
    if (!row) refuse(*package + " holds no subject");
    SubjectWriter sub = SubjectWriter::open(w, text(*row, "name"));
    return migrate_frame(sub, turn, say);
  }
  if (!dataset || !subject) refuse("name a package, or a dataset and a subject");
  DatasetWriter w = is_catalogue_dataset(*dataset) ? open_subject_package(*dataset, *subject) : open_writer(*dataset);
  SubjectWriter sub = SubjectWriter::open(w, *subject);
  return migrate_frame(sub, turn, say);
}

namespace {
double metres_of(const std::string& unit) {
  if (unit == "m") return 1.0;
  if (unit == "mm") return 1e-3;
  if (unit == "cm") return 1e-2;
  return 0.0;   // not a length
}
}  // namespace

Json migrate_transitions(SubjectWriter& sub, const TransitionRepair& repair, const std::function<void(const Json&)>& say) {
  Database& db = sub.db();
  struct Fix { Row row; std::string from_unit, to_unit; bool voxel_from_one; double factor; };
  std::vector<Fix> fixes;
  for (const Row& r : db.all("SELECT o.id AS id, o.name AS name, o.path AS path, o.producer_json AS producer_json, cs.unit AS to_unit, cs.name AS to_name FROM operator o "
                             "JOIN coordinate_system cs ON cs.id = o.to_coordinate_system_id WHERE o.kind = 'transition' AND o.subject_id = ?", {V(sub.id())})) {
    const Json p = producer_of(r);
    const std::string convention = p.value("convention", std::string());
    const bool brainstorm = convention == "scs_mm = R @ (voxel * voxsize) + T" || convention == "ncs_mm = R @ (voxel * voxsize) + T";
    const std::string from_unit = brainstorm ? std::string("mm") : (p.contains("output_unit") && p["output_unit"].is_string() ? p["output_unit"].get<std::string>() : std::string());
    const std::string to_unit = opt_text(r, "to_unit").value_or("");
    if (from_unit.empty() || is_null(r, "path")) continue;   // states nothing to repair by
    const double a = metres_of(from_unit), b = metres_of(to_unit);
    if (a == 0 || b == 0) continue;                         // not lengths: nothing this repair knows
    if (!brainstorm && from_unit == to_unit) continue;      // already right
    fixes.push_back({r, from_unit, to_unit, brainstorm, a / b});
  }
  Json report{{"transitions", Json::array()}, {"dry_run", repair.dry_run}};
  for (const Fix& f : fixes)
    report["transitions"].push_back(Json{{"name", text(f.row, "name")}, {"from_unit", f.from_unit}, {"to_unit", f.to_unit}, {"voxel_from_one", f.voxel_from_one}});
  if (repair.dry_run || fixes.empty()) return report;

  ensure_coordinate_axes(db);
  Store& store = sub.store();
  for (const Fix& f : fixes) {
    const std::string path = text(f.row, "path");
    Loaded a = load(store, path);
    if (a.v.size() != 12) refuse(text(f.row, "name") + ": a transition is one affine [3 x 4]");
    for (int r = 0; r < 3; ++r) {
      if (f.voxel_from_one) a.v[r * 4 + 3] += a.v[r * 4] + a.v[r * 4 + 1] + a.v[r * 4 + 2];   // the voxel Brainstorm counts from 1: index + 1
      for (int c = 0; c < 4; ++c) a.v[r * 4 + c] *= f.factor;
    }
    store_back(store, path, a);
    if (say) say(Json{{"stage", "transition"}, {"name", text(f.row, "name")}});
  }
  const std::string now = now_utc();
  sub.update([&] {
    for (const Fix& f : fixes) {
      Json p = producer_of(f.row);
      if (f.voxel_from_one) {
        const std::string frame = p["convention"].get<std::string>().substr(0, 3);
        p["convention"] = frame == "scs" ? frame + "_m = (R @ ((index + 1) * voxsize) + T) / 1000, index from 0 (Brainstorm's voxel = index + 1)"
                                         : frame + "_mm = R @ ((index + 1) * voxsize) + T, index from 0 (Brainstorm's voxel = index + 1)";
      }
      p["output_unit"] = f.to_unit;
      p["repaired"] = Json{{"what", std::string(f.voxel_from_one ? "voxels counted from 0 (Brainstorm's from 1); " : "") + f.from_unit + " -> " + f.to_unit + ", the target system's unit"},
                           {"date", now}, {"by", repair.by}};
      db.execute("UPDATE operator SET producer_json = ?, modified_utc = ?, modified_by = ? WHERE id = ?", {V(jdump(p)), V(now), V(repair.by), V(text(f.row, "id"))});
    }
  });
  return report;
}

Json migrate_transitions_at(const std::optional<std::string>& package, const std::optional<std::string>& dataset, const std::optional<std::string>& subject,
                            const TransitionRepair& repair, const std::function<void(const Json&)>& say) {
  if (package && dataset) refuse("name a package or a dataset, not both");
  if (package) {
    DatasetWriter w = open_package_writer(*package);
    const auto row = w.db().one("SELECT name FROM subject");
    if (!row) refuse(*package + " holds no subject");
    SubjectWriter sub = SubjectWriter::open(w, text(*row, "name"));
    return migrate_transitions(sub, repair, say);
  }
  if (!dataset || !subject) refuse("name a package, or a dataset and a subject");
  DatasetWriter w = is_catalogue_dataset(*dataset) ? open_subject_package(*dataset, *subject) : open_writer(*dataset);
  SubjectWriter sub = SubjectWriter::open(w, *subject);
  return migrate_transitions(sub, repair, say);
}

}  // namespace nxr::io
