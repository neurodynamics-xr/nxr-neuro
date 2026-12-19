#include "nxr/io/catalogue.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>

#include "nxr/io/hash.h"
#include "nxr/io/selection_store.h"
#include "nxr/io/bundle.h"
#include "nxr/io/participants.h"
#include "nxr/io/shared_vocabulary.h"
#include "nxr/io/statistic.h"
#include "nxr/io/writer_lock.h"

namespace fs = std::filesystem;

namespace nxr::io {

namespace {

// (`subject_entry` is the model's since schema 51; `template_reference` was dropped in 56)
const char* const kCatalogueTables =
    // the shared vocabulary the members' copies are held to by key (section 2.1): the first registrant's entries, as a digest
    "CREATE TABLE vocabulary (\n"
    "  scope TEXT NOT NULL, name TEXT NOT NULL, sha256 TEXT NOT NULL, first_subject_id TEXT NOT NULL,\n"
    "  PRIMARY KEY (scope, name)\n"
    ") STRICT;\n";

Error value_error(const std::string& m) { return Error(code::invalid_argument, m); }

void check_name(const std::string& what, const std::string& n) {
  if (n.empty() || n.find('/') != std::string::npos || n.find('\\') != std::string::npos || n.find("..") != std::string::npos) throw value_error("invalid " + what + " name: '" + n + "'");
}

fs::path absolute_of(const fs::path& p) {
  std::error_code ec;
  fs::path r = fs::weakly_canonical(fs::absolute(p), ec);
  return ec ? fs::absolute(p).lexically_normal() : r;
}

CatalogueEntry entry_of(const Row& r) {
  CatalogueEntry e;
  e.subject_id = text(r, "id"); e.name = text(r, "name"); e.path = text(r, "path"); e.kind = text(r, "kind");
  e.schema_version = static_cast<int>(integer(r, "schema_version")); e.store_format = static_cast<int>(integer(r, "store_format"));
  e.content_hash = text(r, "content_hash"); e.registered_utc = text(r, "registered_utc"); e.registered_by = text(r, "registered_by"); e.status = text(r, "status");
  e.n_acquisitions = integer(r, "n_acquisitions"); e.n_recordings = integer(r, "n_recordings"); e.n_surfaces = integer(r, "n_surfaces");
  e.n_fields = integer(r, "n_fields"); e.n_operators = integer(r, "n_operators");
  return e;
}

const char* const kEntrySelect =
    "SELECT s.id, s.name, s.path, s.kind, e.schema_version, e.store_format, e.content_hash, e.registered_utc, e.registered_by, e.status, "
    "e.n_acquisitions, e.n_recordings, e.n_surfaces, e.n_fields, e.n_operators FROM subject s JOIN subject_entry e ON e.subject_id = s.id ";

}  // namespace

Json CatalogueEntry::to_json() const {
  return Json{{"subject_id", subject_id}, {"name", name}, {"path", path}, {"kind", kind}, {"schema_version", schema_version}, {"store_format", store_format},
              {"content_hash", content_hash}, {"registered_utc", registered_utc}, {"registered_by", registered_by}, {"status", status},
              {"n_acquisitions", n_acquisitions}, {"n_recordings", n_recordings}, {"n_surfaces", n_surfaces}, {"n_fields", n_fields}, {"n_operators", n_operators}};
}

// ══ the catalogue ═══════════════════════════════════════════════════════════════════════════════════════════════

Catalogue Catalogue::open(const fs::path& folder_in) {
  const fs::path folder = absolute_of(folder_in);
  if (!fs::is_regular_file(folder / kCatalogueFile)) throw Error(code::not_found, folder.string() + ": not a dataset (no " + kCatalogueFile + ")");
  Catalogue c;
  c.folder_ = folder;
  c.db_ = std::make_unique<Database>(Database::open(folder / kCatalogueFile, false, "", true));
  const auto v = c.db_->one("SELECT value FROM meta WHERE key = 'catalogue_version'");
  const int version = v ? std::atoi(text(*v, "value").c_str()) : 0;
  if (version != kCatalogueVersion)
    throw Error(code::schema_version, folder.string() + ": catalogue version " + std::to_string(version) + ", this build reads " + std::to_string(kCatalogueVersion));
  if (store_format_number(*c.db_) > kStoreFormatPackage)
    throw Error(code::schema_version, folder.string() + ": store format " + std::to_string(store_format_number(*c.db_)) + " — this build reads up to " + std::to_string(kStoreFormatPackage));
  return c;
}
Catalogue::Catalogue(Catalogue&&) noexcept = default;
Catalogue& Catalogue::operator=(Catalogue&&) noexcept = default;
Catalogue::~Catalogue() = default;

Row Catalogue::dataset_row() const { return *db_->one("SELECT * FROM dataset ORDER BY name LIMIT 1"); }

std::vector<CatalogueEntry> Catalogue::entries() const {
  std::vector<CatalogueEntry> out;
  for (const auto& r : db_->all(std::string(kEntrySelect) + "ORDER BY (e.status = 'replaced'), s.name, s.id")) out.push_back(entry_of(r));
  return out;
}

std::optional<CatalogueEntry> Catalogue::find(const std::string& name_or_id) const {
  if (const auto r = db_->one(std::string(kEntrySelect) + "WHERE s.id = ?", {name_or_id})) return entry_of(*r);
  if (const auto r = db_->one(std::string(kEntrySelect) + "WHERE s.name = ? AND e.status <> 'replaced'", {name_or_id})) return entry_of(*r);
  return std::nullopt;
}

fs::path Catalogue::package_path(const CatalogueEntry& e) const {
  const fs::path p(e.path);
  return p.is_absolute() ? p : folder_ / p;
}

bool Catalogue::has_participants() const { return fs::is_regular_file(folder_ / kParticipantsFile); }

CreatePackageOptions Catalogue::package_options() const {
  const Row ds = dataset_row();
  CreatePackageOptions o;
  o.home_dataset = text(ds, "name");
  o.home_dataset_id = text(ds, "id");
  o.datastore_id = text(ds, "datastore_id");
  return o;
}

Catalogue create_catalogue_from(const fs::path& folder_in, const Row& dataset, const Row& datastore, const std::string& built_by, bool lock_it) {
  const fs::path folder = absolute_of(folder_in);
  if (fs::exists(folder / kCatalogueFile)) throw Error(code::already_exists, folder.string() + ": already a dataset");
  WriterLock lock;
  if (lock_it) lock = acquire_writer_lock(folder, built_by);
  const fs::path file = folder / kCatalogueFile;
  try {
    Database db = Database::open(file, true, built_by);
    db.execute("UPDATE meta SET value = ? WHERE key = 'store_format'", {std::string(kStoreFormat53)});
    db.execute("INSERT INTO meta (key, value) VALUES ('catalogue_version', ?)", {std::to_string(kCatalogueVersion)});
    db.exec_script(kCatalogueTables);
    db.tx([&] {
      db.insert("datastore", datastore);
      db.insert("dataset", dataset);
      db.execute("DELETE FROM sync_job");
    });
  } catch (...) {
    std::error_code ec;
    fs::remove(file, ec);
    throw;
  }
  return Catalogue::open(folder);
}

Catalogue create_catalogue(const fs::path& folder_in, const CreateCatalogueOptions& opt) {
  check_name("dataset", opt.name);
  const fs::path folder = absolute_of(folder_in);
  if (fs::exists(folder / kCatalogueFile)) throw Error(code::already_exists, folder.string() + ": already a dataset");
  const bool made = !fs::exists(folder);
  fs::create_directories(folder);
  WriterLock lock;
  try { lock = acquire_writer_lock(folder, opt.built_by.value_or("nxr-io")); } catch (...) { if (made) remove_folder(folder); throw; }
  try {
    {
      Database db = Database::open(folder / kCatalogueFile, true, opt.built_by.value_or("nxr-io"));
      db.execute("UPDATE meta SET value = ? WHERE key = 'store_format'", {std::string(kStoreFormat53)});
      db.execute("INSERT INTO meta (key, value) VALUES ('catalogue_version', ?)", {std::to_string(kCatalogueVersion)});
      db.exec_script(kCatalogueTables);
      const std::string now = now_utc(), datastore_id = uuid7();
      db.tx([&] {
        // the hint only: where the dataset was made; nothing reads it to find data
        db.insert("datastore", {{"id", datastore_id}, {"url", folder.parent_path().string()}, {"driver", "file"}, {"name", folder.parent_path().filename().string()}});
        db.insert("dataset", {{"id", uuid7()}, {"datastore_id", datastore_id}, {"name", opt.name}, {"path", folder.filename().string()}, {"source_tool", V(opt.source_tool)},
                              {"source_protocol", V(opt.source_protocol)}, {"source_path", V(opt.source_path)}, {"created_utc", now}, {"created_by", V(opt.created_by)},
                              {"modified_utc", now}, {"modified_by", V(opt.created_by)}});
        db.execute("DELETE FROM sync_job");
      });
    }
    lock.release();
  } catch (...) {
    lock.release();
    if (made) remove_folder(folder);
    else { std::error_code ec; fs::remove(folder / kCatalogueFile, ec); }
    throw;
  }
  return Catalogue::open(folder);
}

// ══ registering ═════════════════════════════════════════════════════════════════════════════════════════════════

namespace {

struct Candidate {
  fs::path path;
  std::size_t result = 0;
  PackageRecord rec;
  Row subject, counts;
  std::vector<VocabularyCopy> vocab;
  std::vector<PackageRowId> ids;                          // its row ids, checked against the catalogue's row_owner
};

// WHAT REGISTRATION KEEPS so that no other member is opened to register one: the owner of every member's row id (an indexed lookup per id of the
// candidate), and the dataset's copy of each shared vocabulary (the union of the members' copies), as JSON. Made in an older catalogue on the first
// registration that needs them, by reading its members once (`meta` key row_owner_filled).
const char* const kRegistrationTables =
    "CREATE TABLE IF NOT EXISTS row_owner (\n"
    "  table_name TEXT NOT NULL, row_id TEXT NOT NULL, subject_id TEXT NOT NULL, shared_key TEXT NOT NULL DEFAULT '',\n"
    "  PRIMARY KEY (table_name, row_id, subject_id)\n"
    ") STRICT;\n"
    "CREATE INDEX IF NOT EXISTS row_owner_subject ON row_owner (subject_id);\n"
    "CREATE TABLE IF NOT EXISTS vocabulary_entries (\n"
    "  scope TEXT NOT NULL, name TEXT NOT NULL, entries_json TEXT NOT NULL,\n"
    "  PRIMARY KEY (scope, name)\n"
    ") STRICT;\n";

Json entries_json(const VocabularyCopy& v) {
  Json a = Json::array();
  for (const auto& e : v.entries) a.push_back(Json{{"code", e.code}, {"name", e.name}, {"ordinal", e.ordinal ? Json(*e.ordinal) : Json(nullptr)}, {"rest", e.rest}});
  return a;
}
VocabularyCopy copy_of(const std::string& scope, const std::string& name, const std::string& entries) {
  VocabularyCopy v{scope, name, {}};
  for (const auto& e : Json::parse(entries)) {
    VocabularyEntry x;
    x.code = e["code"].get<std::int64_t>();
    x.name = e["name"].get<std::string>();
    if (!e["ordinal"].is_null()) x.ordinal = e["ordinal"].get<std::int64_t>();
    x.rest = e["rest"];
    v.entries.push_back(std::move(x));
  }
  return v;
}
void own_rows(Database& db, const std::string& subject_id, const std::vector<PackageRowId>& ids) {
  db.execute("DELETE FROM row_owner WHERE subject_id = ?", {subject_id});
  for (const auto& r : ids)
    db.execute("INSERT OR IGNORE INTO row_owner (table_name, row_id, subject_id, shared_key) VALUES (?, ?, ?, ?)", {r.table, r.id, subject_id, r.shared_key});
}

using VocabKey = std::pair<std::string, std::string>;   // (scope, name)
// what the catalogue's `vocabulary` table keeps of the dataset's copy: a digest of its entries
std::string vocabulary_digest(const VocabularyCopy& v) { return sha256_hex(jdump(entries_json(v))); }

// A package read for registration, or the reason it cannot be.
std::optional<std::string> examine(const fs::path& path, Candidate& c) {
  if (!fs::is_directory(path) || !fs::is_regular_file(path / kPackageDatabaseFile)) return path.string() + ": not a subject package (no " + kPackageDatabaseFile + ")";
  std::error_code ec;
  if (fs::exists(path / kWriterLockFile, ec)) return path.string() + ": a writer holds the package (or left its lock): close it, or open and close it with a writer to recover";
  try {
    SubjectPackage p = SubjectPackage::open(path);
    c.rec = p.record();
    if (c.rec.kind != "subject" && c.rec.kind != "template" && c.rec.kind != "model")
      return path.string() + ": a package of kind '" + c.rec.kind + "' is not a member of a dataset";
    for (const char* t : kStatusTables) {
      if (!has_table(p.db(), t)) continue;
      if (const auto r = p.db().one(std::string("SELECT name, status FROM ") + t + " WHERE status <> 'complete' LIMIT 1"))
        return path.string() + ": incomplete: " + t + " '" + text(*r, "name") + "' is " + text(*r, "status") + " (open it with a writer to recover)";
    }
    // no content hash here: registering reads the rows it needs, never the whole package (a package changed outside a writer is found by `package verify --rehash`)
    c.subject = p.subject_row();
    c.counts = *p.db().one("SELECT n_acquisitions, n_recordings, n_surfaces, n_fields, n_operators FROM subject_status WHERE id = ?", {c.rec.subject_id});
    c.vocab = shared_vocabulary(p.db());
    c.ids = package_row_ids(p.db());
  } catch (const Error& e) {
    return path.string() + ": " + e.what();
  }
  return std::nullopt;
}

std::string stored_path(const fs::path& folder, const fs::path& package) {
  const fs::path rel = package.lexically_relative(folder);
  if (!rel.empty() && *rel.begin() != "..") return rel.generic_string();
  return package.generic_string();
}

}  // namespace

std::vector<RegisterResult> register_packages(const fs::path& folder_in, const std::vector<fs::path>& packages, const RegisterOptions& opt) {
  if (opt.registered_by.empty()) throw value_error("register: say who registers (registered_by)");
  Catalogue cat = Catalogue::open(folder_in);
  const fs::path folder = cat.folder();
  std::vector<RegisterResult> results;
  std::vector<Candidate> cands;
  std::set<std::string> seen;
  for (const auto& p : packages) {
    RegisterResult r;
    r.package = absolute_of(p);
    results.push_back(r);
    Candidate c;
    c.path = absolute_of(p);
    c.result = results.size() - 1;
    if (!seen.insert(c.path.string()).second) { results.back().outcome = "refused"; results.back().reason = c.path.string() + ": named twice"; continue; }
    if (const auto why = examine(c.path, c)) { results.back().outcome = "refused"; results.back().reason = *why; continue; }
    results.back().name = c.rec.name;
    cands.push_back(std::move(c));
  }
  if (cands.empty()) return results;

  WriterLock lock = acquire_writer_lock(folder, opt.registered_by);
  Database db = Database::open(folder / kCatalogueFile);
  const std::string dataset_id = text(*db.one("SELECT id FROM dataset LIMIT 1"), "id");

  std::set<std::string> cand_ids;
  for (const auto& c : cands) cand_ids.insert(c.rec.subject_id);
  // the catalogue's registration tables; an older catalogue's are filled once from its members (the only time registering opens other members)
  db.exec_script(kRegistrationTables);
  if (!db.one("SELECT 1 FROM meta WHERE key = 'row_owner_filled'")) {
    std::map<VocabKey, VocabularyCopy> union_of;
    db.tx([&] {
      for (const auto& e : cat.entries()) {
        if (e.status == "replaced" || e.status == "missing") continue;
        const fs::path pp = cat.package_path(e);
        if (!fs::is_regular_file(pp / kPackageDatabaseFile)) continue;
        SubjectPackage member = SubjectPackage::open(pp);
        own_rows(db, e.subject_id, package_row_ids(member.db()));
        for (const auto& v : shared_vocabulary(member.db())) {
          auto it = union_of.find({v.scope, v.name});
          if (it == union_of.end()) union_of.emplace(VocabKey{v.scope, v.name}, v);
          else vocabulary_union(it->second, v);
        }
      }
      for (const auto& [k, v] : union_of)
        db.execute("INSERT OR REPLACE INTO vocabulary_entries (scope, name, entries_json) VALUES (?, ?, ?)", {k.first, k.second, jdump(entries_json(v))});
      db.execute("INSERT INTO meta (key, value) VALUES ('row_owner_filled', ?)", {now_utc()});
    });
  }

  // ids: each candidate's own ids looked up in row_owner (members it does not replace), and the candidates against each other
  {
    std::map<std::pair<std::string, std::string>, std::pair<std::size_t, std::string>> among;   // (table, id) -> (candidate, shared key), the first one
    for (std::size_t i = 0; i < cands.size(); ++i) {
      Candidate& c = cands[i];
      auto& res = results[c.result];
      for (const auto& r : c.ids) {
        if (res.outcome == "refused") break;
        const bool vocabulary = r.table == "dictionary";
        const auto shared_same = [&](const std::string& other) { return vocabulary && !r.shared_key.empty() && other == r.shared_key; };
        for (const auto& o : db.all("SELECT o.subject_id, o.shared_key FROM row_owner o JOIN subject_entry e ON e.subject_id = o.subject_id "
                                    "WHERE o.table_name = ? AND o.row_id = ? AND e.status NOT IN ('replaced', 'missing')", {r.table, r.id})) {
          const std::string owner = text(o, "subject_id");
          if (cand_ids.count(owner) || shared_same(text(o, "shared_key"))) continue;
          const auto member = cat.find(owner);
          res.outcome = "refused";
          res.reason = c.path.string() + ": the " + r.table + " id " + r.id + " is also in " + (member ? cat.package_path(*member).string() : owner);
          break;
        }
        if (res.outcome == "refused") break;
        const auto [it, fresh] = among.insert({{r.table, r.id}, {i, r.shared_key}});
        if (!fresh && it->second.first != i && !shared_same(it->second.second)) {
          res.outcome = "refused";
          res.reason = c.path.string() + ": the " + r.table + " id " + r.id + " is also in " + cands[it->second.first].path.string();
        }
      }
    }
  }

  // THE DATASET'S SHARED VOCABULARY: the union of its members' copies, kept in the catalogue (vocabulary_entries); the candidates replace their own entries
  std::map<VocabKey, VocabularyCopy> dataset_vocab;
  for (const auto& r : db.all("SELECT scope, name, entries_json FROM vocabulary_entries"))
    dataset_vocab.emplace(VocabKey{text(r, "scope"), text(r, "name")}, copy_of(text(r, "scope"), text(r, "name"), text(r, "entries_json")));
  const std::string dataset_name = text(cat.dataset_row(), "name");

  for (auto& c : cands) {
    RegisterResult& res = results[c.result];
    if (res.outcome == "refused") continue;
    try {
      // the shared vocabulary: a copy that disagrees with the dataset's (a code naming another entry, a name under another code) is refused, or, when the
      // caller asks, renumbered by name to the dataset's codes in the package itself (every stored code rewritten, the renumbering recorded there)
      std::vector<VocabularyRenumbering> renumber;
      for (const auto& v : c.vocab) {
        const auto it = dataset_vocab.find({v.scope, v.name});
        if (it == dataset_vocab.end()) continue;
        if (const auto why = vocabulary_disagreement(it->second, v)) {
          if (!opt.renumber_vocabulary)
            throw value_error(c.path.string() + ": its '" + v.name + "' vocabulary (" + v.scope + " scope) differs from the dataset's (" + *why +
                              "); two copies of one vocabulary are never merged silently: register it with --renumber-vocabulary to renumber its codes to the dataset's by name (recorded in the package)");
          renumber.push_back(renumbering_by_name(it->second, v));
        }
      }
      if (!renumber.empty()) {
        res.renumbered = renumber_vocabulary(c.path, renumber, opt.registered_by, Json{{"dataset", dataset_name}, {"dataset_id", dataset_id}, {"by", "register package"}});
        if (const auto why = examine(c.path, c)) throw value_error(*why);
        for (const auto& v : c.vocab)
          if (const auto it = dataset_vocab.find({v.scope, v.name}); it != dataset_vocab.end())
            if (const auto still = vocabulary_disagreement(it->second, v)) throw value_error(c.path.string() + ": renumbered, its '" + v.name + "' vocabulary still differs: " + *still);
      }
      std::string outcome;
      if (c.rec.kind == "model") allow_subject_kind(db, "model");   // the catalogue's own subject table takes the kind in place, as a package's does (additive, user_version unchanged)
      db.tx([&] {
        const std::string rel = stored_path(folder, c.path);
        const auto existing = db.one(std::string(kEntrySelect) + "WHERE s.id = ?", {c.rec.subject_id});
        Row srow = c.subject;
        srow["dataset_id"] = dataset_id;
        srow["path"] = rel;
        srow["template_id"] = std::monostate{};
        srow["status"] = std::string("complete");
        const std::string now = now_utc();
        Row ent = {{"subject_id", c.rec.subject_id}, {"schema_version", V(c.rec.schema_version)}, {"store_format", V(c.rec.store_format)}, {"content_hash", c.rec.state()},
                   {"registered_utc", now}, {"registered_by", opt.registered_by}, {"status", std::string("registered")},
                   {"n_acquisitions", c.counts.at("n_acquisitions")}, {"n_recordings", c.counts.at("n_recordings")}, {"n_surfaces", c.counts.at("n_surfaces")},
                   {"n_fields", c.counts.at("n_fields")}, {"n_operators", c.counts.at("n_operators")}};
        if (existing && text(*existing, "status") != "replaced") {
          const CatalogueEntry old = entry_of(*existing);
          const fs::path old_path = cat.package_path(old);
          std::error_code ec;
          if (old.path != rel && fs::is_directory(old_path, ec) && fs::is_regular_file(old_path / kPackageDatabaseFile, ec) && !fs::equivalent(old_path, c.path, ec))
            throw value_error(c.path.string() + ": subject " + old.name + " (" + old.subject_id + ") is already registered at " + old_path.string() + "; a copy elsewhere has the same id");
          if (old.content_hash == c.rec.state() && old.path == rel && old.status == "registered" && old.name == c.rec.name) { outcome = "unchanged"; return; }
          db.upsert("subject", srow);
          db.upsert("subject_entry", ent);
          outcome = "updated";
        } else {
          // another subject under this name or path
          std::vector<Row> clash = db.all(std::string(kEntrySelect) + "WHERE (s.name = ? OR s.path = ?) AND e.status <> 'replaced' AND s.id <> ?", {c.rec.name, rel, c.rec.subject_id});
          if (!clash.empty() && !opt.replace)
            throw value_error(c.path.string() + ": the catalogue already holds a subject '" + text(clash[0], "name") + "' (" + text(clash[0], "id") + ") under that name or path; replace it on purpose with --replace");
          for (const auto& o : clash) {
            const CatalogueEntry old = entry_of(o);
            std::string moved = old.path;
            const fs::path old_path = cat.package_path(old);
            std::error_code ec;
            const bool inside = !fs::path(old.path).is_absolute();
            if (inside && fs::exists(old_path, ec)) {
              fs::path aside = old_path.string() + ".replaced-" + now_utc().substr(0, 10);
              for (int k = 2; fs::exists(aside, ec); ++k) aside = old_path.string() + ".replaced-" + now_utc().substr(0, 10) + "-" + std::to_string(k);
              if (old_path != c.path) fs::rename(old_path, aside);   // the package being registered may be the one in place: then there is nothing to move
              moved = stored_path(folder, aside);
            }
            db.execute("UPDATE subject SET path = ? WHERE id = ?", {moved == old.path && old.path == rel ? old.path + ".replaced" : moved, old.subject_id});
            db.execute("UPDATE subject_entry SET status = 'replaced' WHERE subject_id = ?", {old.subject_id});
          }
          if (existing) { db.upsert("subject", srow); db.upsert("subject_entry", ent); }   // a replaced entry registered again
          else { db.insert("subject", srow); db.insert("subject_entry", ent); }
          outcome = clash.empty() ? "registered" : "replaced";
        }
        // the shared vocabulary: the dataset's copy (the union of its members') grows by the entries this copy adds
        for (const auto& v : c.vocab) {
          VocabularyCopy u = dataset_vocab.count({v.scope, v.name}) ? dataset_vocab.at({v.scope, v.name}) : VocabularyCopy{v.scope, v.name, {}};
          vocabulary_union(u, v);
          db.execute("INSERT OR REPLACE INTO vocabulary_entries (scope, name, entries_json) VALUES (?, ?, ?)", {v.scope, v.name, jdump(entries_json(u))});
          if (db.one("SELECT 1 FROM vocabulary WHERE scope = ? AND name = ?", {v.scope, v.name}))
            db.execute("UPDATE vocabulary SET sha256 = ? WHERE scope = ? AND name = ?", {vocabulary_digest(u), v.scope, v.name});
          else
            db.insert("vocabulary", {{"scope", v.scope}, {"name", v.name}, {"sha256", vocabulary_digest(u)}, {"first_subject_id", c.rec.subject_id}});
        }
        own_rows(db, c.rec.subject_id, c.ids);   // the ids this member owns, for the next registration's lookup
        db.execute("DELETE FROM sync_job");
      });
      res.outcome = outcome;
      for (const auto& v : c.vocab) {
        auto it = dataset_vocab.find({v.scope, v.name});
        if (it == dataset_vocab.end()) dataset_vocab.emplace(VocabKey{v.scope, v.name}, v);
        else vocabulary_union(it->second, v);
      }
    } catch (const Error& e) {
      res.outcome = "refused";
      res.reason = e.what();
    }
  }
  return results;
}

CatalogueEntry remove_member(const fs::path& folder, const std::string& name_or_id) {
  Catalogue cat = Catalogue::open(folder);
  const auto found = cat.find(name_or_id);
  if (!found) throw Error(code::not_found, folder.string() + ": the catalogue lists no subject '" + name_or_id + "'");
  const CatalogueEntry entry = *found;
  if (entry.kind == "template") throw Error(code::invalid_argument, entry.name + " is the dataset's template: the cohort's registrations and results are held there, so it is not deleted as a subject");
  const fs::path package = cat.package_path(entry);
  WriterLock lock = acquire_writer_lock(cat.folder());
  {
    Database db = Database::open(cat.folder() / kCatalogueFile);
    db.tx([&] {
      if (db.one("SELECT 1 AS x FROM sqlite_master WHERE type = 'table' AND name = 'row_owner'")) db.execute("DELETE FROM row_owner WHERE subject_id = ?", {entry.subject_id});   // made when a registration first needs it
      db.execute("DELETE FROM subject_entry WHERE subject_id = ?", {entry.subject_id});
      db.execute("DELETE FROM subject WHERE id = ?", {entry.subject_id});
      db.execute("DELETE FROM sync_job");
    });
  }
  std::error_code ec;
  fs::remove(cat.folder() / kIndexFile, ec);   // a cache of the members' rows: made again when asked for
  const fs::path inside = absolute_of(cat.folder());
  const fs::path where = absolute_of(package);
  if (where.parent_path() == inside && fs::is_directory(where, ec)) remove_folder(where);
  return entry;
}

std::vector<fs::path> scan_packages(const fs::path& folder) {
  std::vector<fs::path> out;
  std::error_code ec;
  for (const auto& e : fs::directory_iterator(folder, ec)) {
    const std::string n = e.path().filename().string();
    if (e.is_directory() && n.size() > std::strlen(kPackageSuffix) && n.compare(n.size() - std::strlen(kPackageSuffix), std::string::npos, kPackageSuffix) == 0 &&
        fs::is_regular_file(e.path() / kPackageDatabaseFile))
      out.push_back(e.path());
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<CatalogueEntry> refresh_member_status(const fs::path& folder_in) {
  Catalogue cat = Catalogue::open(folder_in);
  std::vector<std::pair<std::string, std::string>> changes;
  std::vector<CatalogueEntry> out = cat.entries();
  for (auto& e : out) {
    if (e.status == "replaced") continue;
    const fs::path p = cat.package_path(e);
    std::string now = "registered";
    if (!fs::is_regular_file(p / kPackageDatabaseFile)) now = "missing";
    else {
      try { if (SubjectPackage::open(p).record().state() != e.content_hash) now = "stale"; } catch (const Error&) { now = "stale"; }
    }
    if (now != e.status) { changes.push_back({e.subject_id, now}); e.status = now; }
  }
  if (!changes.empty()) {
    WriterLock lock = acquire_writer_lock(cat.folder());
    Database db = Database::open(cat.folder() / kCatalogueFile);
    db.tx([&] { for (const auto& [id, st] : changes) db.execute("UPDATE subject_entry SET status = ? WHERE subject_id = ?", {st, id}); });
  }
  return out;
}

// ══ selecting subjects ══════════════════════════════════════════════════════════════════════════════════════════

Json SelectedSubjects::provenance() const {
  Json members_json = Json::array();
  for (const auto& m : members) members_json.push_back(Json{{"subject_id", m.subject_id}, {"name", m.name}, {"content_hash", m.content_hash}});
  Json j = Json{{"how", how}, {"members", members_json}};
  if (how == "where") { j["filter"] = filter_text; j["filter_language_version"] = filter_language_version; }
  return j;
}

SelectedSubjects select_subjects(const fs::path& folder, const SubjectSelection& sel) {
  if (sel.subjects.empty() == !sel.where.has_value()) {
    throw value_error(!sel.where && sel.subjects.empty()
                          ? "select subjects: name them (--subjects NAME,NAME,...) or filter them (--where FILTER); there is no 'all subjects' default"
                          : "select subjects: give --subjects or --where, not both");
  }
  Catalogue cat = Catalogue::open(folder);
  SelectedSubjects out;
  if (!sel.subjects.empty()) {
    out.how = "subjects";
    std::string unknown;
    std::set<std::string> seen;
    for (const auto& n : sel.subjects) {
      const auto e = cat.find(n);
      if (!e) { unknown += (unknown.empty() ? "" : ", ") + n; continue; }
      if (seen.insert(e->subject_id).second) out.members.push_back(*e);
    }
    if (!unknown.empty()) throw value_error("select subjects: not in this dataset: " + unknown);
  } else {
    out.how = "where";
    out.filter_text = *sel.where;
    out.filter_language_version = kFilterLanguageVersion;
    const auto variables = participant_variables(cat.folder());
    const SubjectFilter filter = SubjectFilter::parse(*sel.where, variables);
    const auto values = participant_values(cat.folder());
    for (const auto& e : cat.entries()) {
      if (e.status == "replaced" || e.kind != "subject") continue;
      const auto it = values.find(e.subject_id);
      if (filter.selects(it == values.end() ? ParticipantValues{} : it->second)) out.members.push_back(e);
    }
    std::sort(out.members.begin(), out.members.end(), [](const CatalogueEntry& a, const CatalogueEntry& b) { return a.name < b.name; });
  }
  if (out.members.empty()) throw value_error("select subjects: the selection matches no subject");
  for (const auto& m : out.members) {
    if (m.kind != "subject") throw value_error("select subjects: " + m.name + " is a " + m.kind + ", not a subject: a cohort holds subjects only");
    if (m.status != "registered") throw value_error("select subjects: " + m.name + " is " + m.status + " (run the status check, then register again)");
    const fs::path p = cat.package_path(m);
    if (!fs::is_regular_file(p / kPackageDatabaseFile)) throw value_error("select subjects: " + m.name + ": its package is missing at " + p.string());
    std::string have;
    try { have = SubjectPackage::open(p).record().state(); } catch (const Error& e) { throw value_error("select subjects: " + m.name + ": " + e.what()); }
    if (have != m.content_hash) throw value_error("select subjects: " + m.name + " is stale: its package has changed since it was registered (register it again)");
  }
  return out;
}

// ══ the cohort's members ══════════════════════════════════════════════════════════════════════════════════════════

std::vector<GroupMemberStatus> cohort_member_status(const fs::path& folder, const Json& producer_group) {
  const Catalogue cat = Catalogue::open(folder);
  if (!producer_group.is_object() || !producer_group.contains("members") || !producer_group["members"].is_array())
    throw value_error("cohort member status: the result records no members (producer.group.members)");
  std::vector<GroupMemberStatus> out;
  for (const auto& m : producer_group["members"]) {
    GroupMemberStatus st;
    st.subject_id = m.value("subject_id", ""); st.name = m.value("name", ""); st.recorded_hash = m.value("content_hash", "");
    if (const auto now = cat.find(st.subject_id); now && now->status != "replaced" && fs::is_regular_file(cat.package_path(*now) / kPackageDatabaseFile))
      st.current_hash = SubjectPackage::open(cat.package_path(*now)).record().state();   // the package as it is now (a compute does not register it again)
    st.current = !st.current_hash.empty() && st.current_hash == st.recorded_hash;
    out.push_back(st);
  }
  return out;
}

CatalogueEntry dataset_template(const fs::path& folder) {
  const Catalogue cat = Catalogue::open(folder);
  std::vector<CatalogueEntry> found;
  for (const CatalogueEntry& e : cat.entries()) if (e.kind == "template" && e.status != "replaced") found.push_back(e);
  if (found.empty()) throw Error(code::not_found, folder.string() + ": no template subject (a cohort's results go into the dataset's own template: create or import it first)");
  if (found.size() > 1) {
    std::string list;
    for (const auto& e : found) list += (list.empty() ? "" : ", ") + e.name;
    throw Error(code::invalid_argument, folder.string() + ": " + std::to_string(found.size()) + " template subjects (" + list + "); a dataset has ONE template, its own copy");
  }
  if (found[0].status != "registered") throw Error(code::invalid_argument, found[0].name + ": the dataset's template is `" + found[0].status + "`; register its package again");
  return found[0];
}

DatasetWriter open_template_of(const DatasetWriter& member, const OpenOptions& opt) {
  if (!member.is_package()) throw Error(code::invalid_argument, "open_template_of: the writer is not over a subject package");
  const fs::path dataset = member.root().parent_path();
  if (!is_catalogue_dataset(dataset)) throw Error(code::not_found, member.root().string() + ": the package is not inside a catalogue dataset, so there is no dataset template to read");
  return open_subject_package(dataset, dataset_template(dataset).name, opt);
}

SubjectPackage open_dataset_template(const fs::path& folder) {
  const Catalogue cat = Catalogue::open(folder);
  const fs::path p = cat.package_path(dataset_template(folder));
  if (!fs::is_regular_file(p / kPackageDatabaseFile)) throw Error(code::not_found, p.string() + ": the dataset's template package is missing");
  return SubjectPackage::open(p);
}

bool is_catalogue_dataset(const std::filesystem::path& dataset_folder) { return std::filesystem::is_regular_file(dataset_folder / kCatalogueFile); }

namespace {
// THE ENTRY FOLLOWS ITS PACKAGE. A writer opened through the catalogue (a command naming --dataset and --subject, a group analysis's template) brings the member's entry up to
// date when it closes: the content hash its package's record now holds (recomputed by the package's own hook just before, from its key digests and rows), its versions and its
// counts. Only an entry still `registered` and only when the hash moved: a writer that wrote nothing leaves the catalogue as it was. The catalogue's own writer lock is not taken (a
// write into one member never waits on another's): the one-row update is its own SQLite transaction. A package written by its own path (`--package`) is not followed: its entry is
// `stale` until it is registered again, as before.
void follow_in_catalogue(DatasetWriter& w, const std::filesystem::path& catalogue_folder, const std::string& subject_id) {
  if (w.db().read_only()) return;
  w.also_before_close([folder = catalogue_folder, subject_id](DatasetWriter& d) {
    if (d.db().read_only()) return;
    const PackageRecord rec = read_package_record(d.db());
    if (rec.subject_id != subject_id) return;
    const auto n = d.db().one("SELECT n_acquisitions, n_recordings, n_surfaces, n_fields, n_operators FROM subject_status WHERE id = ?", {rec.subject_id});
    if (!n) return;
    Database cat = Database::open(folder / kCatalogueFile);
    cat.tx([&] {
      cat.execute("UPDATE subject_entry SET content_hash = ?, schema_version = ?, store_format = ?, n_acquisitions = ?, n_recordings = ?, n_surfaces = ?, n_fields = ?, n_operators = ? "
                  "WHERE subject_id = ? AND status = 'registered' AND content_hash <> ?",
                  {rec.state(), V(rec.schema_version), V(rec.store_format), n->at("n_acquisitions"), n->at("n_recordings"), n->at("n_surfaces"), n->at("n_fields"), n->at("n_operators"),
                   rec.subject_id, rec.state()});
    });
  });
}
}  // namespace

DatasetWriter open_subject_package(const std::filesystem::path& dataset_folder, const std::string& subject, const OpenOptions& opt) {
  namespace fs = std::filesystem;
  const Catalogue cat = Catalogue::open(dataset_folder);
  const auto entry = cat.find(subject);
  if (!entry) throw Error(code::no_such_row, subject + ": no such subject in the dataset " + dataset_folder.string());
  if (entry->status != "registered") throw Error(code::invalid_argument, subject + ": the catalogue lists it as `" + entry->status + "`; register its package again");
  const fs::path folder = cat.package_path(*entry);
  if (!fs::is_regular_file(folder / kPackageDatabaseFile)) throw Error(code::not_found, subject + ": its package " + folder.string() + " is missing");
  DatasetWriter w = open_package_writer(folder, opt);   // a subject is self-contained (format 56): nothing is routed to a template
  follow_in_catalogue(w, cat.folder(), entry->subject_id);
  return w;
}

namespace {
// A package made new holds a copy of the app-wide vocabulary under ids of its own; the rows it is about to carry from another package (its anchors) name that package's copy
// of the same dictionary. The one nothing here refers to yet goes, so the other arrives under its own name and id (a dictionary is found by scope and name).
void drop_unreferenced_vocabulary_held_elsewhere(Database& db, const std::filesystem::path& source) {
  db.execute("ATTACH DATABASE ? AS vsrc", {(source / kPackageDatabaseFile).string()});
  try {
    db.execute("DELETE FROM main.dictionary WHERE id IN (SELECT m.id FROM main.dictionary m JOIN vsrc.dictionary s ON s.scope = m.scope AND coalesce(s.dataset_id, '') = coalesce(m.dataset_id, '') "
               "AND coalesce(s.subject_id, '') = coalesce(m.subject_id, '') AND s.name = m.name AND s.id <> m.id "
               "WHERE NOT EXISTS (SELECT 1 FROM main.selection x WHERE x.dictionary_id = m.id))");
  } catch (...) { try { db.execute("DETACH DATABASE vsrc"); } catch (...) {} throw; }
  db.execute("DETACH DATABASE vsrc");
}
}  // namespace

struct GroupAnalysis::Impl {
  std::filesystem::path dataset, template_folder;
  std::string registered_by, template_name;
  SelectedSubjects selected;
  std::map<std::string, std::unique_ptr<DatasetWriter>> members;
  std::map<std::string, std::filesystem::path> member_folder;   // subject id -> its package folder
  std::unique_ptr<DatasetWriter> writer;                        // the dataset's template
};
GroupAnalysis::GroupAnalysis(GroupAnalysis&&) noexcept = default;
GroupAnalysis& GroupAnalysis::operator=(GroupAnalysis&&) noexcept = default;
GroupAnalysis::~GroupAnalysis() = default;

GroupAnalysis GroupAnalysis::open(const std::filesystem::path& dataset_folder, const std::vector<std::string>& subjects, const std::string& registered_by) {
  GroupAnalysis a;
  a.impl_ = std::make_unique<Impl>();
  Impl& m = *a.impl_;
  m.dataset = dataset_folder; m.registered_by = registered_by;
  SubjectSelection sel;
  sel.subjects = subjects;
  m.selected = select_subjects(dataset_folder, sel);
  const Catalogue cat = Catalogue::open(dataset_folder);
  for (const CatalogueEntry& e : m.selected.members) m.member_folder[e.subject_id] = cat.package_path(e);
  const CatalogueEntry t = dataset_template(dataset_folder);   // none or two: refused, by name
  m.template_name = t.name;
  m.template_folder = cat.package_path(t);
  m.writer = std::make_unique<DatasetWriter>(open_package_writer(m.template_folder));
  follow_in_catalogue(*m.writer, cat.folder(), t.subject_id);
  return a;
}

DatasetWriter& GroupAnalysis::member(const std::string& name) {
  Impl& m = *impl_;
  auto it = m.members.find(name);
  if (it != m.members.end()) return *it->second;
  bool listed = false;
  for (const auto& e : m.selected.members) if (e.name == name) listed = true;
  if (!listed) throw Error(code::no_such_row, name + ": not a member of this group analysis");
  OpenOptions oo;
  oo.lock = false;
  auto w = std::make_unique<DatasetWriter>(open_subject_package(m.dataset, name, oo));
  return *(m.members[name] = std::move(w));
}
DatasetWriter& GroupAnalysis::template_writer() { return *impl_->writer; }
const std::string& GroupAnalysis::template_name() const { return impl_->template_name; }
const SelectedSubjects& GroupAnalysis::selected() const { return impl_->selected; }

void GroupAnalysis::anchor_contributions(const std::vector<std::pair<std::string, std::string>>& subject_and_field) {
  Impl& m = *impl_;
  std::map<std::string, std::vector<std::pair<std::string, std::string>>> by_subject;
  for (const auto& [sid, fid] : subject_and_field) {
    if (!m.member_folder.count(sid)) throw Error(code::invalid_argument, "a contribution names subject " + sid + ", which is not a member of this group analysis");
    by_subject[sid].emplace_back("field", fid);
  }
  for (auto& [sid, roots] : by_subject) {
    roots.insert(roots.begin(), {"subject", sid});
    drop_unreferenced_vocabulary_held_elsewhere(m.writer->db(), m.member_folder.at(sid));
    add_anchor_rows(m.writer->db(), m.member_folder.at(sid), roots);
  }
}

std::string GroupAnalysis::finish() {
  Impl& m = *impl_;
  m.members.clear();
  m.writer->close();
  m.writer.reset();
  RegisterOptions ro;
  ro.registered_by = m.registered_by;
  const auto res = register_packages(m.dataset, {m.template_folder}, ro);
  if (res.empty() || res[0].outcome == "refused") throw Error(code::invalid_argument, m.template_name + ": the template was not registered again: " + (res.empty() ? std::string() : res[0].reason));
  return res[0].outcome;
}

}  // namespace nxr::io
