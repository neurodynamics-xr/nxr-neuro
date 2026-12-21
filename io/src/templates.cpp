#include "nxr/io/templates.h"

#include <algorithm>
#include <array>
#include <map>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>

#include "nxr/io/catalogue.h"
#include "nxr/io/hash.h"
#include "nxr/io/statistic.h"
#include "nxr/io/writer.h"

namespace fs = std::filesystem;

namespace nxr::io {

namespace {
Error refuse(const std::string& m) { return Error(code::invalid_argument, m); }

void check_component(const std::string& what, const std::string& v) {
  if (v.empty() || v.find_first_of("/\\@:+") != std::string::npos || v == "." || v == "..") throw refuse("invalid template " + what + ": '" + v + "' (no / \\ @ : + and not empty)");
}

fs::path absolute_of(const fs::path& p) {
  std::error_code ec;
  fs::path r = fs::weakly_canonical(fs::absolute(p), ec);
  return ec ? fs::absolute(p).lexically_normal() : r;
}

std::vector<fs::path> split_path_list(const std::string& s) {
#ifdef _WIN32
  const char sep = ';';
#else
  const char sep = ':';
#endif
  std::vector<fs::path> out;
  std::string cur;
  for (char c : s) { if (c == sep) { if (!cur.empty()) out.push_back(cur); cur.clear(); } else cur += c; }
  if (!cur.empty()) out.push_back(cur);
  return out;
}

void set_record(const fs::path& package, const std::function<void(PackageRecord&)>& edit) {
  Database db = Database::open(package / kPackageDatabaseFile);
  PackageRecord r = read_package_record(db);
  edit(r);
  write_package_record(db, r);
}

// the keys of a package under a prefix with their digests
std::map<std::string, std::pair<std::int64_t, std::string>> digests_under(const Database& db, const std::string& prefix) {
  std::map<std::string, std::pair<std::int64_t, std::string>> out;
  for (const auto& r : db.all("SELECT key, size_bytes, sha256 FROM key_digest WHERE key = ? OR (key >= ? AND key < ?)", {prefix, prefix + "/", prefix + "0"}))
    out[text(r, "key")] = {integer(r, "size_bytes"), text(r, "sha256")};
  return out;
}

std::string item_label(const PackageItem& i) { return i.table + " " + i.path; }

// what an item is made from, by the schema's source columns: (key in the manifest, table, id)
struct Source { std::string key, table, id; };
std::vector<Source> sources_of(const Database& db, const PackageItem& it) {
  static const std::map<std::string, std::vector<std::array<const char*, 3>>> columns = {
      {"manifold", {{"derived_from_id", "derived_from", "manifold"}, {"component_of_id", "component_of", "manifold"}}},
      {"field", {{"manifold_id", "on", "manifold"}, {"derived_from_id", "derived_from", "field"}}},
      {"operator", {{"from_manifold_id", "from", "manifold"}, {"to_manifold_id", "to", "manifold"}, {"derived_from_id", "derived_from", "operator"}}},
      {"selection", {{"manifold_id", "on", "manifold"}}},
      {"statistic", {}}};
  std::vector<Source> out;
  const auto& cs = columns.at(it.table);
  if (cs.empty()) return out;
  std::string cols;
  for (const auto& c : cs) cols += std::string(cols.empty() ? "" : ", ") + c[0];
  const auto row = db.one("SELECT " + cols + " FROM " + it.table + " WHERE id = ?", {it.id});
  for (const auto& c : cs) if (const auto v = opt_text(*row, c[0])) out.push_back({c[1], c[2], *v});
  return out;
}

Json manifest_of(const Database& db) {
  const PackageRecord rec = read_package_record(db);
  // a source named by its row's name in this package; an anchor row of another package keeps its id
  auto name_of = [&](const std::string& table, const std::string& id) -> Json {
    const auto r = db.one("SELECT name, subject_id FROM " + table + " WHERE id = ?", {id});
    return r && text(*r, "subject_id") == rec.subject_id ? Json(text(*r, "name")) : Json{{"id", id}};
  };
  Json forms = Json::array();
  for (const auto& it : package_items(db)) {
    Json f{{"table", it.table}, {"name", it.name}, {"path", it.path}};
    for (const auto& src : sources_of(db, it)) f[src.key] = name_of(src.table, src.id);
    if (it.table == "manifold") f["n_vertices"] = integer(*db.one("SELECT n_vertices FROM manifold WHERE id = ?", {it.id}), "n_vertices");
    std::string keys;
    for (const auto& [k, d] : digests_under(db, it.path)) keys += k + " " + std::to_string(d.first) + " " + d.second + "\n";
    f["sha256"] = sha256_hex(keys);
    forms.push_back(std::move(f));
  }
  return Json{{"subject", rec.name}, {"kind", rec.kind}, {"forms", forms}};
}

void write_manifest_beside(const fs::path& released, const Json& release) {
  Json m = release["manifest"];
  for (const char* k : {"name", "edition", "version", "released_by", "released_utc", "program"}) if (release.contains(k)) m[k] = release[k];
  std::ofstream(released.parent_path() / (released.filename().string().substr(0, released.filename().string().size() - std::string(kPackageSuffix).size()) + ".manifest.json")) << m.dump(2) << "\n";
}
}  // namespace

Json template_manifest(const fs::path& package) {
  SubjectPackage p = SubjectPackage::open(package);
  return manifest_of(p.db());
}

OriginCompletion complete_origins(const fs::path& package, const std::map<std::string, OriginRecord>& roots, bool dry_run) {
  OriginCompletion out;
  std::map<std::string, OriginRecord> given;                        // "table:id" -> the origin this completion sets
  std::vector<PackageItem> todo;
  std::map<std::string, std::string> label;                          // "table:id" -> "table name"
  {
    SubjectPackage p = SubjectPackage::open(package);
    if (p.record().kind != "template" && p.record().kind != "model") throw refuse(package.string() + ": origins are completed for a template or a model package, not a package of kind '" + p.record().kind + "'");
    const Database& db = p.db();
    for (const auto& it : package_items(db)) label[it.table + ":" + it.id] = it.table + " " + it.name;
    std::set<std::string> used;
    for (const auto& it : items_without_origin(db)) {
      if (const auto r = roots.find(it.name); r != roots.end()) { given[it.table + ":" + it.id] = r->second; used.insert(it.name); out.set.push_back({{"item", item_label(it)}, {"from", "stated"}}); }
      else todo.push_back(it);
    }
    for (const auto& [name, o] : roots)
      if (!used.count(name) && !(name == kObjectsOrigin && p.record().kind == "model"))
        throw refuse("the stated origin of '" + name + "' names no item of the package without an origin record");
    auto origin = [&](const Source& s) -> std::optional<OriginRecord> {
      if (const auto g = given.find(s.table + ":" + s.id); g != given.end()) return g->second;
      return origin_of(db, s.table, s.id);
    };
    // an item inherits its sources' terms (as a pipeline's outputs inherit its inputs'): repeated until nothing more is settled
    for (bool progress = true; progress && !todo.empty();) {
      progress = false;
      std::vector<PackageItem> left;
      for (const auto& it : todo) {
        const auto srcs = sources_of(db, it);
        std::vector<std::string> from, licences, attributions;
        bool redistributable = true, complete = !srcs.empty();
        auto add_unique = [](std::vector<std::string>& v, const std::string& x) { if (!x.empty() && std::find(v.begin(), v.end(), x) == v.end()) v.push_back(x); };
        for (const auto& s : srcs) {
          const auto o = origin(s);
          if (!o) { complete = false; break; }
          const auto l = label.find(s.table + ":" + s.id);
          from.push_back(l != label.end() ? l->second : s.table + " " + s.id);
          add_unique(licences, o->licence); add_unique(attributions, o->attribution);
          redistributable = redistributable && o->redistributable;
        }
        if (!complete) { left.push_back(it); continue; }
        auto join = [](const std::vector<std::string>& v) { std::string r; for (const auto& x : v) r += (r.empty() ? "" : "; ") + x; return r; };
        given[it.table + ":" + it.id] = OriginRecord{"made in the template from " + join(from), join(licences), join(attributions), redistributable};
        out.set.push_back({{"item", item_label(it)}, {"from", from}});
        progress = true;
      }
      todo = std::move(left);
    }
    for (const auto& it : todo) {
      Json missing = Json::array();
      for (const auto& s : sources_of(db, it)) if (!origin(s)) { const auto l = label.find(s.table + ":" + s.id); missing.push_back(l != label.end() ? l->second : s.table + " " + s.id); }
      out.unresolved.push_back({{"item", item_label(it)}, {"sources_without_origin", missing}});
    }
  }
  if (dry_run) return out;
  if (!out.unresolved.empty()) {
    std::string list;
    for (std::size_t i = 0; i < out.unresolved.size() && i < 10; ++i) list += (list.empty() ? "" : ", ") + out.unresolved[i]["item"].get<std::string>();
    throw refuse(package.string() + ": " + std::to_string(out.unresolved.size()) + " item(s) have no origin record and no source that has one; state theirs (or their sources'): " + list +
                 (out.unresolved.size() > 10 ? ", ..." : "") + " (nothing was written)");
  }
  DatasetWriter w = open_package_writer(package);
  for (const auto& [key, o] : given) { const auto c = key.find(':'); set_origin(w.db(), key.substr(0, c), key.substr(c + 1), o); }
  if (const auto r = roots.find(kObjectsOrigin); r != roots.end() && read_package_record(w.db()).kind == "model") {   // the operators a model keeps in the object store have no row to carry one
    PackageRecord rec = read_package_record(w.db());
    if (!rec.description.is_object()) rec.description = Json::object();
    rec.description["origin_of_objects"] = Json{{"source", r->second.source}, {"licence", r->second.licence}, {"attribution", r->second.attribution}, {"redistributable", r->second.redistributable}};
    write_package_record(w.db(), rec);
  }
  w.close();
  out.written = true;
  return out;
}

void record_vertex_blocks(const fs::path& package, const std::string& manifold, const std::vector<VertexBlock>& blocks) {
  DatasetWriter w = open_package_writer(package);
  PackageRecord rec = read_package_record(w.db());
  auto vertices_of = [&](const std::string& name) -> std::int64_t {
    const auto row = w.db().one("SELECT n_vertices, type FROM manifold WHERE name = ? AND status = 'complete'", {V(name)});
    if (!row) throw refuse(package.string() + ": no manifold '" + name + "' in the package");
    return integer(*row, "n_vertices");
  };
  const std::int64_t total = vertices_of(manifold);
  if (blocks.empty()) throw refuse("the vertex blocks of '" + manifold + "' are empty: name each mesh whose vertices it holds");
  std::int64_t next = 0;
  std::set<std::string> seen;
  for (const auto& b : blocks) {
    const auto row = w.db().one("SELECT type FROM manifold WHERE name = ? AND status = 'complete'", {V(b.mesh)});
    if (!row || text(*row, "type") != "surface") throw refuse("vertex block '" + b.mesh + "' names no surface of the package");
    if (!seen.insert(b.mesh).second) throw refuse("vertex block '" + b.mesh + "' is stated twice");
    if (b.first != next) throw refuse("vertex block '" + b.mesh + "' starts at row " + std::to_string(b.first) + " where the blocks must follow one another from row " + std::to_string(next));
    if (b.count != vertices_of(b.mesh)) throw refuse("vertex block '" + b.mesh + "' counts " + std::to_string(b.count) + " rows, its mesh has " + std::to_string(vertices_of(b.mesh)) + " vertices");
    next += b.count;
  }
  if (next != total) throw refuse("the vertex blocks of '" + manifold + "' hold " + std::to_string(next) + " rows, the manifold has " + std::to_string(total) + ": together they cover every vertex once");
  if (!rec.description.is_object()) rec.description = Json::object();
  if (!rec.description["vertex_blocks"].is_object()) rec.description["vertex_blocks"] = Json::object();
  Json rows = Json::array();
  for (const auto& b : blocks) rows.push_back(Json{{"mesh", b.mesh}, {"first", b.first}, {"count", b.count}});
  rec.description["vertex_blocks"][manifold] = rows;
  write_package_record(w.db(), rec);
  w.close();
}

std::vector<VertexBlock> vertex_blocks_of(const PackageRecord& record, const std::string& manifold) {
  std::vector<VertexBlock> out;
  if (!record.description.is_object() || !record.description.contains("vertex_blocks") || !record.description["vertex_blocks"].contains(manifold)) return out;
  for (const auto& r : record.description["vertex_blocks"][manifold]) out.push_back({r.value("mesh", std::string()), r.value("first", std::int64_t(0)), r.value("count", std::int64_t(0))});
  return out;
}

Json TemplateRef::to_json() const {
  Json j = Json{{"name", name}, {"edition", edition}, {"version", version}, {"content_hash", content_hash}};
  if (location_hint) j["location_hint"] = *location_hint;
  return j;
}
TemplateRef TemplateRef::from_json(const Json& j) {
  TemplateRef r;
  r.name = j.value("name", ""); r.version = j.value("version", ""); r.edition = j.value("edition", "full"); r.content_hash = j.value("content_hash", "");
  if (j.contains("location_hint") && j["location_hint"].is_string()) r.location_hint = j["location_hint"].get<std::string>();
  return r;
}

TemplateRef parse_template_ref(const std::string& text) {
  TemplateRef r;
  const auto at = text.rfind('@');
  if (at == std::string::npos || at == 0) throw refuse("a template is named NAME@VERSION (or NAME@VERSION:redistributable), not '" + text + "'");
  r.name = text.substr(0, at);
  std::string rest = text.substr(at + 1);
  if (const auto colon = rest.find(':'); colon != std::string::npos) {
    r.edition = rest.substr(colon + 1);
    rest = rest.substr(0, colon);
    if (r.edition != "redistributable" && r.edition != "full") throw refuse("the edition of '" + text + "' is 'full' or 'redistributable', not '" + r.edition + "'");
  }
  r.version = rest;
  check_component("name", r.name);
  check_component("version", r.version);
  return r;
}

std::string template_package_name(const std::string& name, const std::string& version, const std::string& edition) {
  check_component("name", name);
  check_component("version", version);
  if (edition != "full" && edition != "redistributable") throw refuse("the edition is 'full' or 'redistributable', not '" + edition + "'");
  return name + "@" + version + (edition == "redistributable" ? "+redistributable" : "") + kPackageSuffix;
}

fs::path user_settings_file() {
#ifdef _WIN32
  const char* a = std::getenv("APPDATA");
  return fs::path(a ? a : ".") / "nxr" / "settings.json";
#elif defined(__APPLE__)
  const char* h = std::getenv("HOME");
  return fs::path(h ? h : ".") / "Library" / "Application Support" / "nxr" / "settings.json";
#else
  if (const char* x = std::getenv("XDG_CONFIG_HOME"); x && *x) return fs::path(x) / "nxr" / "settings.json";
  const char* h = std::getenv("HOME");
  return fs::path(h ? h : ".") / ".config" / "nxr" / "settings.json";
#endif
}

std::vector<fs::path> template_search_path(const TemplateSearch& s) {
  std::vector<fs::path> out;
  auto add = [&](const fs::path& p) { if (std::find(out.begin(), out.end(), p) == out.end()) out.push_back(p); };
  for (const auto& p : s.command_paths) add(p);
  if (s.use_environment) if (const char* e = std::getenv(kTemplatePathEnv); e && *e) for (const auto& p : split_path_list(e)) add(p);
  const fs::path settings = s.settings_file.value_or(user_settings_file());
  std::error_code ec;
  if (fs::is_regular_file(settings, ec)) {
    std::ifstream in(settings);
    std::stringstream ss;
    ss << in.rdbuf();
    try {
      const Json j = Json::parse(ss.str());
      if (j.contains("template_path") && j["template_path"].is_array()) for (const auto& p : j["template_path"]) if (p.is_string()) add(p.get<std::string>());
    } catch (const std::exception& e) {
      throw refuse(settings.string() + ": the settings file is not JSON: " + e.what());
    }
  }
  return out;
}

ResolvedTemplate resolve_template(const TemplateRef& ref, const TemplateSearch& search) {
  if (ref.content_hash.empty()) throw refuse("a template reference names its content hash as well as its name and version: " + ref.name + "@" + ref.version);
  std::vector<fs::path> where = template_search_path(search);
  if (ref.location_hint) where.push_back(*ref.location_hint);
  const std::string file = template_package_name(ref.name, ref.version, ref.edition);
  std::string report;
  for (const auto& dir : where) {
    const fs::path cand = dir / file;
    if (!fs::is_regular_file(cand / kPackageDatabaseFile)) { report += "\n  " + dir.string() + ": no " + file; continue; }
    try {
      SubjectPackage p = SubjectPackage::open(cand);
      const PackageRecord rec = p.record();
      if (!rec.release.is_object()) { report += "\n  " + cand.string() + ": not a released package"; continue; }
      if (rec.release.value("name", "") != ref.name || rec.release.value("version", "") != ref.version || rec.release.value("edition", "full") != ref.edition) {
        report += "\n  " + cand.string() + ": released as " + rec.release.value("name", "") + "@" + rec.release.value("version", "") + " (" + rec.release.value("edition", "full") + ")";
        continue;
      }
      if (rec.content_hash != ref.content_hash) { report += "\n  " + cand.string() + ": content hash " + rec.content_hash + ", the reference names " + ref.content_hash; continue; }
      // a released package is never written again: a write since its release shows in its record (one row), never by hashing the whole package here
      if (!rec.hash_current()) { report += "\n  " + cand.string() + ": written since its release (`verify package --rehash` to check it)"; continue; }
      return {absolute_of(cand), rec};
    } catch (const Error& e) {
      report += "\n  " + cand.string() + ": " + e.what();
    }
  }
  std::string searched;
  for (const auto& dir : where) searched += (searched.empty() ? "" : ", ") + dir.string();
  throw Error(code::not_found, "template " + ref.name + "@" + ref.version + (ref.edition == "full" ? "" : ":" + ref.edition) + " with content hash " + ref.content_hash + " not found; searched: " +
                                   (searched.empty() ? "(nowhere: name --templates, set NXR_TEMPLATE_PATH or the user setting template_path)" : searched) + report);
}

std::vector<TemplateListing> list_templates(const TemplateSearch& search) {
  std::vector<TemplateListing> out;
  for (const auto& dir : template_search_path(search)) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) continue;
    std::vector<fs::path> entries;
    for (const auto& e : fs::directory_iterator(dir, ec)) entries.push_back(e.path());
    std::sort(entries.begin(), entries.end());
    for (const auto& p : entries) {
      if (!fs::is_regular_file(p / kPackageDatabaseFile, ec)) continue;
      try {
        const PackageRecord rec = SubjectPackage::open(p).record();
        if (!rec.release.is_object()) continue;
        out.push_back({p, rec.release.value("name", ""), rec.release.value("version", ""), rec.release.value("edition", "full"), rec.kind, rec.content_hash});
      } catch (const Error&) {}
    }
  }
  return out;
}

// ══ release ═════════════════════════════════════════════════════════════════════════════════════════════════════

ReleaseReport release_package(const fs::path& package_in, const ReleaseOptions& opt) {
  check_component("name", opt.name);
  check_component("version", opt.version);
  if (opt.released_by.empty()) throw refuse("release: say who releases it (released_by)");
  const fs::path package = absolute_of(package_in);
  PackageRecord rec;
  {
    SubjectPackage p = SubjectPackage::open(package);
    rec = p.record();
    if (rec.kind != "template" && rec.kind != "registration" && rec.kind != "model")
      throw refuse(package.string() + ": a package of kind '" + rec.kind + "' is not released; only a template, a registration or a model is");
    if (rec.release.is_object()) throw refuse(package.string() + ": already released as " + rec.release.value("name", "") + "@" + rec.release.value("version", ""));
    std::error_code ec;
    if (fs::exists(package / kWriterLockFile, ec)) throw refuse(package.string() + ": a writer holds it");
    const std::string now_hash = p.content_hash();   // a release names its content: hashed now
    if (rec.hash_current() && now_hash != rec.content_hash) throw refuse(package.string() + ": its rows and digests do not hash to its record: nxr-neuro package verify --package <it> --rehash; or open and close it with a writer first");
    rec.content_hash = now_hash; rec.hashed_generation = rec.generation;
    if (rec.kind == "model" && !(rec.description.is_object() && rec.description.contains("origin_of_objects")))
      throw refuse(package.string() + ": a model states the origin of the operators its object store keeps (they have no row to carry one): complete origins with the reserved name '" + kObjectsOrigin + "'");
    const auto missing = items_without_origin(p.db());
    if (!missing.empty()) {
      std::string list;
      for (std::size_t i = 0; i < missing.size() && i < 10; ++i) list += (list.empty() ? "" : ", ") + item_label(missing[i]);
      throw refuse(package.string() + ": " + std::to_string(missing.size()) + " item(s) have no origin record (source, licence, attribution): " + list + (missing.size() > 10 ? ", ..." : ""));
    }
  }
  fs::create_directories(opt.into);
  const fs::path final_dir = absolute_of(opt.into) / template_package_name(opt.name, opt.version, "full");
  if (fs::exists(final_dir)) {
    const PackageRecord have = SubjectPackage::open(final_dir).record();
    if (have.content_hash == rec.content_hash && have.release.is_object()) return {final_dir, rec.content_hash, Json::array()};   // the same release again
    throw refuse(final_dir.string() + ": " + opt.name + "@" + opt.version + " is already released with content hash " + have.content_hash + ": a released version is frozen, a change is a new version");
  }
  const fs::path tmp = final_dir.string() + ".building";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::copy(package, tmp, fs::copy_options::recursive);
  fs::remove(tmp / kWriterLockFile, ec);
  try {
    set_record(tmp, [&](PackageRecord& r) {
      r.release = Json{{"name", opt.name}, {"edition", "full"}, {"version", opt.version}, {"released_by", opt.released_by}, {"released_utc", now_utc()}, {"program", "nxr-io"}};
      r.content_hash = rec.content_hash; r.hashed_generation = r.generation; r.hashed_utc = now_utc();   // a released package carries its current content hash
    });
    {
      Json manifest = template_manifest(tmp);
      manifest["content_hash"] = rec.content_hash;
      set_record(tmp, [&](PackageRecord& r) { r.release["manifest"] = manifest; });
    }
    SubjectPackage copy = SubjectPackage::open(tmp);
    const VerifyReport v = copy.verify();
    if (!v.ok || v.content_hash != rec.content_hash) throw Error(code::hash_mismatch, tmp.string() + ": the released copy does not verify against the package it was made from");
  } catch (...) {
    fs::remove_all(tmp, ec);
    throw;
  }
  fs::rename(tmp, final_dir);
  write_manifest_beside(final_dir, SubjectPackage::open(final_dir).record().release);
  return {final_dir, rec.content_hash, Json::array()};
}

ReleaseReport release_redistributable(const fs::path& full_in, const fs::path& into, const std::string& released_by) {
  if (released_by.empty()) throw refuse("release: say who releases it (released_by)");
  const fs::path full = absolute_of(full_in);
  PackageRecord frec;
  {
    SubjectPackage p = SubjectPackage::open(full);
    frec = p.record();
    if (!frec.release.is_object() || frec.release.value("edition", "full") != "full") throw refuse(full.string() + ": the redistributable edition is made from a released full edition");
    if (frec.kind != "template") throw refuse(full.string() + ": only a template has a redistributable edition");
    const auto missing = items_without_origin(p.db());
    if (!missing.empty()) throw refuse(full.string() + ": " + std::to_string(missing.size()) + " item(s) have no origin record: " + item_label(missing[0]));
  }
  const std::string name = frec.release.value("name", ""), version = frec.release.value("version", "");
  fs::create_directories(into);
  const fs::path final_dir = absolute_of(into) / template_package_name(name, version, "redistributable");
  if (fs::exists(final_dir)) throw refuse(final_dir.string() + ": the redistributable edition of " + name + "@" + version + " is already released: a released version is frozen");
  const fs::path tmp = final_dir.string() + ".building";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::copy(full, tmp, fs::copy_options::recursive);
  fs::remove(tmp / kWriterLockFile, ec);
  Json left_out = Json::array();
  try {
    set_record(tmp, [&](PackageRecord& r) { r.release = nullptr; });   // being made: a writer may open it
    std::vector<PackageItem> before;
    {
      DatasetWriter w = open_package_writer(tmp);
      before = package_items(w.db());
      SubjectWriter sub = SubjectWriter::open(w, frec.name);
      for (const auto& it : before) {
        const auto o = origin_of(w.db(), it.table, it.id);
        if (!o) throw refuse(item_label(it) + ": no origin record");
        if (!o->redistributable && w.db().read(it.table, it.id)) sub.remove(it.table, it.id);
      }
      for (const char* t : {"manifold", "field", "operator", "selection", "statistic"})
        w.db().execute(std::string("DELETE FROM origin WHERE table_name = '") + t + "' AND row_id NOT IN (SELECT id FROM " + t + ")");
      std::set<std::string> kept;
      for (const auto& it : package_items(w.db())) kept.insert(it.table + "/" + it.id);
      for (const auto& it : before) if (!kept.count(it.table + "/" + it.id)) left_out.push_back(item_label(it));
    }
    PackageRecord kept_rec = SubjectPackage::open(tmp).record();
    // what is kept is the full edition's, byte for byte: every key under a kept item has the same size and SHA-256
    {
      SubjectPackage a = SubjectPackage::open(full), b = SubjectPackage::open(tmp);
      for (const auto& it : package_items(b.db())) {
        const auto x = digests_under(a.db(), it.path), y = digests_under(b.db(), it.path);
        if (x != y) throw Error(code::hash_mismatch, "the redistributable edition's item " + item_label(it) + " is not the full edition's, byte for byte");
      }
    }
    set_record(tmp, [&](PackageRecord& r) {
      r.release = Json{{"name", name}, {"edition", "redistributable"}, {"version", version}, {"released_by", released_by}, {"released_utc", now_utc()}, {"program", "nxr-io"},
                       {"derived_from", frec.content_hash}, {"left_out", left_out}};
    });
    const VerifyReport v = SubjectPackage::open(tmp).verify();
    if (!v.ok) throw Error(code::hash_mismatch, tmp.string() + ": the redistributable edition does not verify");
    set_record(tmp, [&](PackageRecord& r) { r.content_hash = v.content_hash; r.hashed_generation = r.generation; r.hashed_utc = now_utc(); });   // its current content hash
    Json manifest = template_manifest(tmp);
    manifest["content_hash"] = v.content_hash;
    set_record(tmp, [&](PackageRecord& r) { r.release["manifest"] = manifest; });
  } catch (...) {
    fs::remove_all(tmp, ec);
    throw;
  }
  fs::rename(tmp, final_dir);
  const PackageRecord done = SubjectPackage::open(final_dir).record();
  write_manifest_beside(final_dir, done.release);
  return {final_dir, done.content_hash, left_out};
}

// ══ a subject and its template ══════════════════════════════════════════════════════════════════════════════════

std::string template_manifold_id(const ResolvedTemplate& t, const std::string& manifold_name) {
  SubjectPackage p = SubjectPackage::open(t.folder);
  const auto r = p.db().one("SELECT id FROM manifold WHERE subject_id = ? AND name = ? AND status = 'complete'", {t.record.subject_id, manifold_name});
  if (!r) throw Error(code::no_such_row, "template " + t.record.release.value("name", "") + "@" + t.record.release.value("version", "") + " has no manifold '" + manifold_name + "'");
  return text(*r, "id");
}

// ══ a dataset's template: fetched from a release, compared with one ═════════════════════════════════════════════

ResolvedTemplate find_release(const TemplateRef& ref, const TemplateSearch& search) {
  if (!ref.content_hash.empty()) return resolve_template(ref, search);
  std::vector<TemplateListing> found;
  for (const auto& l : list_templates(search))
    if (l.name == ref.name && l.version == ref.version && l.edition == ref.edition) found.push_back(l);
  std::set<std::string> hashes;
  for (const auto& l : found) hashes.insert(l.content_hash);
  if (hashes.empty()) {
    std::string where;
    for (const auto& d : template_search_path(search)) where += (where.empty() ? "" : ", ") + d.string();
    throw Error(code::not_found, "no released template " + ref.name + "@" + ref.version + (ref.edition == "full" ? "" : ":" + ref.edition) + " on the template search path (" +
                                     (where.empty() ? "empty: name --templates, set NXR_TEMPLATE_PATH or the user setting template_path" : where) + ")");
  }
  if (hashes.size() > 1) {
    std::string list;
    for (const auto& l : found) list += "\n  " + l.folder.string() + ": " + l.content_hash;
    throw refuse("two releases of " + ref.name + "@" + ref.version + " with different content hashes: name the hash" + list);
  }
  TemplateRef pinned = ref;
  pinned.content_hash = *hashes.begin();
  return resolve_template(pinned, search);
}

Json fetch_template(const fs::path& dataset_folder, const TemplateRef& ref, const TemplateSearch& search, const std::string& registered_by, bool replace) {
  if (!is_catalogue_dataset(dataset_folder)) throw refuse(dataset_folder.string() + ": a template is fetched into a catalogue dataset (`create dataset --dataset PATH`)");
  std::optional<CatalogueEntry> have;
  for (const CatalogueEntry& e : Catalogue::open(dataset_folder).entries()) if (e.kind == "template" && e.status != "replaced") have = e;
  if (have && !replace)
    throw refuse(dataset_folder.string() + ": the dataset already has a template, '" + have->name + "' (a dataset has one; `migrate template --to` replaces it by a release)");
  const ResolvedTemplate rel = find_release(ref, search);
  if (rel.record.kind != "template") throw refuse(rel.folder.string() + ": a package of kind '" + rel.record.kind + "' is not a template");
  const fs::path target = absolute_of(dataset_folder) / (rel.record.name + kPackageSuffix);
  if (have && have->name != rel.record.name) throw refuse(dataset_folder.string() + ": its template is '" + have->name + "', the release's is '" + rel.record.name + "': a template is replaced by one of its name");
  if (fs::exists(target)) {
    if (!have) throw refuse(target.string() + ": already there (not registered as the template): move it away first");
    // the template replaced: kept aside under the path the catalogue then records for it (register's `replace`: `<path>.replaced`)
    const fs::path aside = target.string() + ".replaced";
    if (fs::exists(aside)) throw refuse(aside.string() + ": a template replaced before is still there: move it away first");
    fs::rename(target, aside);
  }
  const fs::path tmp = target.string() + ".fetching";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::copy(rel.folder, tmp, fs::copy_options::recursive);
  try {
    Json copy_of = Json{{"name", rel.record.release.value("name", "")}, {"edition", rel.record.release.value("edition", "full")},
                        {"version", rel.record.release.value("version", "")}, {"content_hash", rel.record.content_hash}};
    set_record(tmp, [&](PackageRecord& r) { r.release = nullptr; r.copy_of = copy_of; });
    fs::rename(tmp, target);
  } catch (...) {
    fs::remove_all(tmp, ec);
    throw;
  }
  const auto reg = register_packages(dataset_folder, {target}, RegisterOptions{replace && have.has_value(), registered_by, replace && have.has_value()});
  if (reg.empty() || reg[0].outcome == "refused") throw refuse(target.string() + ": not registered: " + (reg.empty() ? std::string("no result") : reg[0].reason));
  return Json{{"template", rel.record.name}, {"package", target.string()}, {"copy_of", SubjectPackage::open(target).record().copy_of}, {"from", rel.folder.string()}};
}

Json compare_template(const fs::path& dataset_folder, const ResolvedTemplate& rel) {
  const CatalogueEntry entry = dataset_template(dataset_folder);
  const SubjectPackage mine = open_dataset_template(dataset_folder);
  const PackageRecord rec = mine.record();
  const Json released = rel.record.release.contains("manifest") ? rel.record.release["manifest"] : manifest_of(SubjectPackage::open(rel.folder).db());
  const Json ours = manifest_of(mine.db());
  std::map<std::string, std::string> theirs_by, ours_by;
  for (const auto& f : released["forms"]) theirs_by[f["table"].get<std::string>() + " " + f["name"].get<std::string>()] = f["sha256"].get<std::string>();
  for (const auto& f : ours["forms"]) ours_by[f["table"].get<std::string>() + " " + f["name"].get<std::string>()] = f["sha256"].get<std::string>();
  Json same = Json::array(), differ = Json::array(), missing = Json::array(), extra = Json::array();
  for (const auto& [k, h] : theirs_by) {
    const auto o = ours_by.find(k);
    if (o == ours_by.end()) missing.push_back(k);
    else (o->second == h ? same : differ).push_back(k);
  }
  for (const auto& [k, h] : ours_by) if (!theirs_by.count(k)) extra.push_back(k);
  // the members' rows anchored on the template (the template's subject id): what re-pointing would touch
  Json members = Json::array();
  const Catalogue cat = Catalogue::open(dataset_folder);
  for (const auto& e : cat.entries()) {
    if (e.status == "replaced" || e.kind == "template") continue;
    const fs::path pkg = fs::path(e.path).is_absolute() ? fs::path(e.path) : cat.folder() / e.path;
    if (!fs::is_regular_file(pkg / kPackageDatabaseFile)) continue;
    std::int64_t rows = 0;
    try {
      const SubjectPackage p = SubjectPackage::open(pkg);
      for (const char* t : {"manifold", "field", "operator", "selection", "statistic"})
        if (p.db().one("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", {std::string(t)}))
          rows += integer(*p.db().one(std::string("SELECT count(*) AS n FROM ") + t + " WHERE subject_id = ?", {rec.subject_id}), "n");
    } catch (const Error& err) {
      members.push_back({{"subject", e.name}, {"error", err.what()}});
      continue;
    }
    if (rows > 0) members.push_back({{"subject", e.name}, {"rows", rows}});
  }
  const bool copy_matches = rec.copy_of.is_object() && rec.copy_of.value("content_hash", "") == rel.record.content_hash;
  return Json{{"dataset", absolute_of(dataset_folder).string()}, {"template", entry.name}, {"copy_of", rec.copy_of}, {"copy_of_matches", copy_matches},
              {"release", Json{{"name", rel.record.release.value("name", "")}, {"version", rel.record.release.value("version", "")}, {"content_hash", rel.record.content_hash}, {"folder", rel.folder.string()}}},
              {"standard", copy_matches && differ.empty() && missing.empty()},
              {"same", same.size()}, {"differ", differ}, {"missing", missing}, {"extra", extra}, {"members", members}};
}

// ══ a registration between two templates ═══════════════════════════════════════════════════════════════════════

fs::path create_registration_package(const fs::path& path, const RegistrationSpec& spec, const std::function<void(SubjectWriter&, const RegistrationIds&)>& write_operators) {
  if (spec.method.empty()) throw refuse("a registration says what its operators are (method)");
  if (spec.from.name == spec.to.name && spec.from.version == spec.to.version && spec.from.edition == spec.to.edition) throw refuse("a registration links two different templates");
  const ResolvedTemplate from = resolve_template(spec.from, spec.search), to = resolve_template(spec.to, spec.search);
  const std::string from_id = template_manifold_id(from, spec.from_manifold), to_id = template_manifold_id(to, spec.to_manifold);
  CreatePackageOptions po = spec.package;
  po.subject.kind = "registration";
  DatasetWriter w = create_package(path, spec.name, po);
  try {
    add_anchor_rows(w.db(), from.folder, {{"subject", from.record.subject_id}, {"manifold", from_id}});
    add_anchor_rows(w.db(), to.folder, {{"subject", to.record.subject_id}, {"manifold", to_id}});
    PackageRecord rec = read_package_record(w.db());
    TemplateRef a = spec.from, b = spec.to;
    a.content_hash = from.record.content_hash; b.content_hash = to.record.content_hash;
    Json ja = a.to_json(), jb = b.to_json();
    ja["subject_id"] = from.record.subject_id; jb["subject_id"] = to.record.subject_id;
    rec.template_reference = Json{{"from", ja}, {"to", jb}};
    rec.description = Json{{"method", spec.method}, {"warnings", spec.warnings}};
    write_package_record(w.db(), rec);
    SubjectWriter sub = SubjectWriter::open(w, spec.name);
    write_operators(sub, RegistrationIds{from_id, to_id, spec.name});
    sub.complete();
    for (const auto& it : package_items(w.db())) set_origin(w.db(), it.table, it.id, spec.origin);
  } catch (...) {
    const fs::path folder = w.root();
    try { w.close(); } catch (...) {}
    std::error_code ec;
    fs::remove_all(folder, ec);
    throw;
  }
  w.close();
  return path;
}

}  // namespace nxr::io
