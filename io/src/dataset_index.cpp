#include "nxr/io/dataset_index.h"

#include <algorithm>
#include <map>
#include <set>

#include "nxr/io/hash.h"
#include "nxr/io/shared_vocabulary.h"
#include "nxr/io/writer_lock.h"

namespace fs = std::filesystem;

namespace nxr::io {

namespace {

Error refuse(const std::string& m) { return Error(code::invalid_argument, m); }

// the members the index is built from: registered, in name order
std::vector<CatalogueEntry> index_members(const Catalogue& cat) {
  std::vector<CatalogueEntry> out;
  for (const auto& e : cat.entries()) if (e.status == "registered") out.push_back(e);
  return out;
}

Json built_from(const std::vector<CatalogueEntry>& members) {
  Json j = Json::object();
  for (const auto& m : members) j[m.subject_id] = m.content_hash;
  return j;
}

// THE FOLD: the shapes of the index's tables (read once), and one package's rows folded into the index (the package attached as `pk`)
struct Fold {
  std::vector<std::string> tables;
  std::map<std::string, std::vector<std::string>> columns;
  std::map<std::string, std::vector<std::string>> dictionary_refs;   // table -> its columns that reference dictionary(id)
  std::string entry_cols, entry_sel;                                 // a dictionary entry's columns, its dictionary's id given
};

Fold fold_of(Database& db) {
  Fold shape;
  // the tables the packages fold into the index (the model's, but the home rows, the outbox and the package's own bookkeeping)
  for (const auto& r : db.all("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")) {
    const std::string t = text(r, "name");
    if (t == "meta" || t == "dataset" || t == "datastore" || t == "sync_job" || t.rfind("sqlite_", 0) == 0) continue;
    shape.tables.push_back(t);
  }
  for (const auto& t : shape.tables) {
    for (const auto& c : db.all("SELECT name FROM pragma_table_info(?) ORDER BY cid", {t})) shape.columns[t].push_back(text(c, "name"));
    for (const auto& k : db.all("SELECT \"from\" AS col, \"table\" AS parent FROM pragma_foreign_key_list(?)", {t}))
      if (text(k, "parent") == "dictionary") shape.dictionary_refs[t].push_back(text(k, "col"));
  }
  for (const auto& c : db.all("SELECT name FROM pragma_table_info('dictionary_entry') ORDER BY cid")) {
    const std::string n = text(c, "name");
    shape.entry_cols += (shape.entry_cols.empty() ? "" : ", ") + std::string("\"") + n + "\"";
    shape.entry_sel += (shape.entry_sel.empty() ? "" : ", ") + (n == "dictionary_id" ? std::string("?") : "e.\"" + n + "\"");
  }
  return shape;
}

void fold_package(Database& db, const Fold& f, const fs::path& package, const std::string& dataset_id, IndexProblems& problems) {
  const auto& tables = f.tables;
  auto columns = f.columns;
  auto dictionary_refs = f.dictionary_refs;
  const auto& entry_cols = f.entry_cols;
  const auto& entry_sel = f.entry_sel;
  db.execute("ATTACH DATABASE ? AS pk", {package.string() + "/" + kPackageDatabaseFile});
  try {
    db.tx([&] {
      db.execute("DELETE FROM dict_remap");
      // the shared vocabulary: matched by (scope, name), the first copy kept and the entries a later copy adds joined to it (shared_vocabulary.h); a copy that
      // disagrees (a code naming another entry, a name under another code) is a conflict: its codes would change meaning
      for (const auto& d : db.all("SELECT * FROM pk.dictionary WHERE scope IN ('app', 'dataset', 'user') ORDER BY name")) {
        const auto kept = db.one("SELECT id FROM main.dictionary WHERE scope = ? AND name = ?", {text(d, "scope"), text(d, "name")});
        if (kept) {
          if (const auto why = vocabulary_disagreement(vocabulary_copy(db, "main", text(*kept, "id")), vocabulary_copy(db, "pk", text(d, "id"))))
            problems.conflicts.push_back("'" + text(d, "name") + "' (" + text(d, "scope") + " scope) in " + package.string() + " has entries that differ from the copy already in the index: " + *why);
          else
            db.execute("INSERT INTO main.dictionary_entry (" + entry_cols + ") SELECT " + entry_sel + " FROM pk.dictionary_entry e WHERE e.dictionary_id = ? "
                       "AND e.code NOT IN (SELECT code FROM main.dictionary_entry WHERE dictionary_id = ?)", {text(*kept, "id"), text(d, "id"), text(*kept, "id")});
          db.execute("INSERT INTO dict_remap (old, new) VALUES (?, ?)", {text(d, "id"), text(*kept, "id")});
        } else {
          Row r = d;
          if (text(d, "scope") == "dataset") r["dataset_id"] = dataset_id;
          db.insert("dictionary", r);
          db.execute("INSERT OR IGNORE INTO main.dictionary_entry SELECT * FROM pk.dictionary_entry WHERE dictionary_id = ?", {text(d, "id")});
        }
      }
      // a subject's own dictionaries (and a template's, anchored in the subjects that name them): each is one row, once
      for (const auto& d : db.all("SELECT * FROM pk.dictionary WHERE scope = 'subject'")) {
        db.execute("INSERT OR IGNORE INTO main.dictionary SELECT * FROM pk.dictionary WHERE id = ?", {text(d, "id")});
        db.execute("INSERT OR IGNORE INTO main.dictionary_entry SELECT * FROM pk.dictionary_entry WHERE dictionary_id = ?", {text(d, "id")});
      }
      for (const auto& t : tables) {
        if (t == "dictionary" || t == "dictionary_entry" || t == "anchor_row" || t == "key_digest" || t == "small_files") continue;
        std::string cols, sel;
        for (const auto& c : columns[t]) {
          cols += (cols.empty() ? "" : ", ") + std::string("\"") + c + "\"";
          std::string expr = "x.\"" + c + "\"";
          if (c == "dataset_id") expr = "'" + dataset_id + "'";
          for (const auto& ref : dictionary_refs[t]) if (ref == c) expr = "COALESCE((SELECT new FROM dict_remap WHERE old = x.\"" + c + "\"), x.\"" + c + "\")";
          sel += (sel.empty() ? "" : ", ") + expr;
        }
        const bool has_id = !columns[t].empty() && std::find(columns[t].begin(), columns[t].end(), "id") != columns[t].end();
        std::string where;
        if (has_id) where = " WHERE NOT EXISTS (SELECT 1 FROM pk.anchor_row a WHERE a.table_name = '" + t + "' AND a.row_id = x.id)";
        // the subject rows of a member name no template in this file's rows: a catalogue's template_id is set from the packages' own
        db.execute("INSERT OR IGNORE INTO main.\"" + t + "\" (" + cols + ") SELECT " + sel + " FROM pk.\"" + t + "\" x" + where);   // a child row anchored in a subject is the template's own, once
      }
      // anchor rows no member supplied itself (a template that is not a member): taken from the package that names them
      for (const auto& a : db.all("SELECT table_name, row_id FROM pk.anchor_row")) {
        const std::string t = text(a, "table_name");
        if (!columns.count(t)) continue;
        std::string cols;
        for (const auto& c : columns[t]) cols += (cols.empty() ? "" : ", ") + std::string("\"") + c + "\"";
        db.execute("INSERT OR IGNORE INTO main.\"" + t + "\" (" + cols + ") SELECT " + cols + " FROM pk.\"" + t + "\" WHERE id = ?", {text(a, "row_id")});
      }
    });
  } catch (...) {
    db.execute("DETACH DATABASE pk");
    throw;
  }
  db.execute("DETACH DATABASE pk");
}

// The tables below a subject's own rows that carry no subject_id: each is reached through its parent's id (the model: io/schema/model.sql).
const std::map<std::string, std::pair<std::string, std::string>> kChildOf = {
    {"coordinate_system", {"space_id", "space"}},        {"dictionary_entry", {"dictionary_id", "dictionary"}},
    {"geometry_dimension", {"geometry_id", "geometry"}}, {"operator_factor", {"operator_id", "operator"}},
    {"selection_element", {"selection_id", "selection"}}, {"selection_extent", {"selection_id", "selection"}},
    {"selection_factor", {"selection_id", "selection"}},  {"selection_measurement", {"selection_id", "selection"}},
    {"selection_span", {"selection_id", "selection"}},    {"topology_cell", {"topology_id", "topology"}}};

// A subject's rows taken out of the index, table by table through the indexes on subject_id (children first; foreign keys are off in the index).
void remove_subject(Database& db, const Fold& f, const std::string& subject_id) {
  const auto has = [&](const std::string& t, const std::string& c) {
    const auto it = f.columns.find(t);
    return it != f.columns.end() && std::find(it->second.begin(), it->second.end(), c) != it->second.end();
  };
  for (const auto& [child, link] : kChildOf)
    if (has(child, link.first) && has(link.second, "subject_id"))
      db.execute("DELETE FROM main.\"" + child + "\" WHERE \"" + link.first + "\" IN (SELECT id FROM main.\"" + link.second + "\" WHERE subject_id = ?)", {subject_id});
  for (const auto& t : f.tables)
    if (t != "subject" && has(t, "subject_id")) db.execute("DELETE FROM main.\"" + t + "\" WHERE subject_id = ?", {subject_id});
  db.execute("DELETE FROM main.subject WHERE id = ?", {subject_id});
}

// Whether every table of the index is one a subject's rows can be taken out of (its own subject_id, or a parent's through kChildOf), or a dataset-level one
bool removable(const Fold& f) {
  static const std::set<std::string> dataset_level = {"dictionary", "variable_dictionary", "measure_declaration", "anchor_row", "key_digest", "small_files", "subject"};
  for (const auto& t : f.tables) {
    const auto& c = f.columns.at(t);
    if (dataset_level.count(t) || kChildOf.count(t) || std::find(c.begin(), c.end(), "subject_id") != c.end()) continue;
    return false;
  }
  return true;
}

}  // namespace

bool index_is_current(const fs::path& folder) {
  Catalogue cat = Catalogue::open(folder);
  if (!fs::is_regular_file(cat.folder() / kIndexFile)) return false;
  try {
    Database db = Database::open(cat.folder() / kIndexFile, false, "", true);
    const auto r = db.one("SELECT value FROM meta WHERE key = 'index_json'");
    if (!r) return false;
    return Json::parse(text(*r, "value")).value("built_from", Json::object()) == built_from(index_members(cat));
  } catch (const Error&) {
    return false;
  }
}

IndexReport build_index(const fs::path& folder_in, bool force) {
  Catalogue cat = Catalogue::open(folder_in);
  const fs::path folder = cat.folder();
  const auto members = index_members(cat);
  IndexReport rep;
  for (const auto& m : members) rep.subjects.push_back(m.name);
  rep.n_subjects = static_cast<std::int64_t>(members.size());
  if (!force && index_is_current(folder)) return rep;

  // WHAT CHANGED since the index was built: the members whose record differs or that are new, and the ones gone. Only those are opened and
  // folded; the index is rebuilt whole only when asked (force), when there is none, or when a change touches a template or anchored rows.
  Json was = nullptr;
  if (!force && fs::is_regular_file(folder / kIndexFile)) {
    try {
      Database old = Database::open(folder / kIndexFile, false, "", true);
      if (const auto r = old.one("SELECT value FROM meta WHERE key = 'index_json'")) was = Json::parse(text(*r, "value")).value("built_from", Json());
    } catch (const Error&) {
      was = nullptr;
    }
  }
  std::vector<std::size_t> changed;   // indexes into members
  std::vector<std::string> gone;
  bool whole = !was.is_object();
  if (!whole) {
    std::set<std::string> now;
    for (std::size_t i = 0; i < members.size(); ++i) {
      now.insert(members[i].subject_id);
      if (!was.contains(members[i].subject_id) || was[members[i].subject_id] != members[i].content_hash) changed.push_back(i);
    }
    for (auto it = was.begin(); it != was.end(); ++it) if (!now.count(it.key())) gone.push_back(it.key());
  }

  std::vector<fs::path> paths(members.size());
  for (std::size_t i = 0; i < members.size(); ++i) paths[i] = cat.package_path(members[i]);
  const auto check_member = [&](std::size_t i) {
    const auto& m = members[i];
    if (!fs::is_regular_file(paths[i] / kPackageDatabaseFile)) throw refuse("index: " + m.name + ": its package is missing at " + paths[i].string());
    // an unknown version refuses the whole build, naming the package (SubjectPackage::open does)
    SubjectPackage p = SubjectPackage::open(paths[i]);
    if (p.record().state() != m.content_hash) throw refuse("index: " + m.name + " is stale: its package has changed since it was registered (register it again)");
    return p.record().kind == "template" || p.db().one("SELECT 1 FROM anchor_row LIMIT 1").has_value();
  };
  if (!whole) {
    for (const std::size_t i : changed) if (check_member(i)) whole = true;   // a template's rows, or rows anchored in another package: rebuilt whole
    if (!gone.empty()) {
      Database old = Database::open(folder / kIndexFile, false, "", true);
      for (const auto& sid : gone)
        if (const auto r = old.one("SELECT kind FROM subject WHERE id = ?", {sid}); r && text(*r, "kind") == "template") whole = true;
    }
  }

  WriterLock lock = acquire_writer_lock(folder, "nxr-io");
  const Row dataset = cat.dataset_row();
  const std::string dataset_id = text(dataset, "id");
  const auto report = [](const IndexProblems& problems) {
    if (problems.clashes.empty() && problems.conflicts.empty()) return;
    std::string msg = "index: not built";
    for (const auto& c : problems.clashes) msg += "\n  id clash: " + c;
    for (const auto& c : problems.conflicts) msg += "\n  conflict: " + c;
    throw Error(problems.clashes.empty() ? code::invalid_argument : code::id_clash, msg);
  };

  if (!whole) {
    // IN PLACE: the changed and gone subjects' rows taken out, the changed ones folded in again. The record is cleared first, so a reader that
    // comes in between finds the index not current, and a failure leaves it so (the next build starts again from the same record).
    Database db = Database::open(folder / kIndexFile, true, "nxr-io");
    db.execute("PRAGMA foreign_keys = OFF");
    const Fold f = fold_of(db);
    if (removable(f)) {
      db.tx([&] {
        db.execute("DELETE FROM meta WHERE key = 'index_json'");
        for (const std::size_t i : changed) remove_subject(db, f, members[i].subject_id);
        for (const auto& sid : gone) remove_subject(db, f, sid);
      });
      db.execute("CREATE TEMP TABLE IF NOT EXISTS dict_remap (old TEXT PRIMARY KEY, new TEXT NOT NULL)");
      IndexProblems problems;   // id clashes were refused when each member was registered (the catalogue's row_owner)
      for (const std::size_t i : changed) fold_package(db, f, paths[i], dataset_id, problems);
      report(problems);
      db.tx([&] {
        db.execute("DELETE FROM sync_job");
        db.execute("INSERT INTO meta (key, value) VALUES ('index_json', ?)", {jdump(Json{{"dataset_id", dataset_id}, {"built_from", built_from(members)}, {"built_utc", now_utc()}})});
      });
      rep.rebuilt = true;
      return rep;
    }
  }

  // WHOLE: every member folded into a new file, which then replaces the old one
  for (std::size_t i = 0; i < members.size(); ++i) check_member(i);
  IndexProblems problems;
  for (const auto& c : find_id_clashes(paths)) problems.clashes.push_back("the " + c.table + " id " + c.id + " is in both " + c.first.string() + " and " + c.second.string());
  const fs::path tmp = folder / (std::string(kIndexFile) + ".tmp");
  std::error_code ec;
  fs::remove(tmp, ec);
  try {
    {
      Database db = Database::open(tmp, true, "nxr-io");
      db.execute("PRAGMA foreign_keys = OFF");
      db.tx([&] {
        db.insert("datastore", *Database::open(folder / kCatalogueFile, false, "", true).read("datastore", text(dataset, "datastore_id")));
        db.insert("dataset", dataset);
        db.execute("CREATE TEMP TABLE dict_remap (old TEXT PRIMARY KEY, new TEXT NOT NULL)");
      });
      const Fold f = fold_of(db);
      for (const auto& p : paths) fold_package(db, f, p, dataset_id, problems);
      if (problems.conflicts.empty() && problems.clashes.empty()) {
        for (const auto& r : db.all("PRAGMA foreign_key_check"))
          problems.conflicts.push_back("a row of " + text(r, "table") + " (rowid " + text(r, "rowid") + ") names a row of " + text(r, "parent") + " that no member holds");
      }
      if (problems.conflicts.empty() && problems.clashes.empty()) {
        db.tx([&] {
          db.execute("DELETE FROM sync_job");
          db.execute("INSERT INTO meta (key, value) VALUES ('index_json', ?)", {jdump(Json{{"dataset_id", dataset_id}, {"built_from", built_from(members)}, {"built_utc", now_utc()}})});
        });
      }
    }
    report(problems);
    fs::rename(tmp, folder / kIndexFile);
  } catch (...) {
    fs::remove(tmp, ec);
    throw;
  }
  rep.rebuilt = true;
  return rep;
}

}  // namespace nxr::io
