// The shared vocabulary across subject packages: agreement by key, the union, and the renumbering by name (nxr/io/shared_vocabulary.h; issue #309).
#include "nxr/io/shared_vocabulary.h"

#include <algorithm>
#include <map>
#include <set>

#include "nxr/io/array_writer.h"
#include "nxr/io/errors.h"
#include "nxr/io/selection_store.h"
#include "nxr/io/subject_package.h"
#include "nxr/io/writer.h"

namespace fs = std::filesystem;

namespace nxr::io {

namespace {
Error refuse(const std::string& m) { return Error(code::invalid_argument, m); }

Json value_json(const Value& v) {
  if (std::holds_alternative<std::monostate>(v)) return nullptr;
  if (const auto* n = std::get_if<std::int64_t>(&v)) return *n;
  if (const auto* x = std::get_if<double>(&v)) return *x;
  return std::get<std::string>(v);
}

bool same_entry(const VocabularyEntry& a, const VocabularyEntry& b) { return a.name == b.name && a.ordinal == b.ordinal && a.rest == b.rest; }
// one name's entry in two copies, the codes aside: the same attributes, and the same display order (or each one's order is its own code)
bool same_but_code(const VocabularyEntry& a, const VocabularyEntry& b) {
  const bool order = a.ordinal == b.ordinal || (a.ordinal == a.code && b.ordinal == b.code);
  return a.name == b.name && a.rest == b.rest && order;
}
std::string i2s(std::int64_t x) { return std::to_string(x); }
}  // namespace

VocabularyCopy vocabulary_copy(const Database& db, const std::string& schema, const std::string& dictionary_id) {
  VocabularyCopy c;
  const auto d = db.one("SELECT scope, name FROM " + schema + ".dictionary WHERE id = ?", {V(dictionary_id)});
  if (!d) throw Error(code::no_such_row, "no dictionary " + dictionary_id);
  c.scope = text(*d, "scope");
  c.name = text(*d, "name");
  std::vector<std::string> cols;
  for (const auto& k : db.all("SELECT name FROM pragma_table_info('dictionary_entry', '" + schema + "') ORDER BY cid")) {
    const std::string n = text(k, "name");
    if (n != "dictionary_id" && n != "code" && n != "name" && n != "ordinal") cols.push_back(n);
  }
  for (const auto& e : db.all("SELECT * FROM " + schema + ".dictionary_entry WHERE dictionary_id = ? ORDER BY code", {V(dictionary_id)})) {
    VocabularyEntry x;
    x.code = integer(e, "code");
    x.name = text(e, "name");
    if (!is_null(e, "ordinal")) x.ordinal = integer(e, "ordinal");
    x.rest = Json::object();
    for (const auto& k : cols) x.rest[k] = value_json(e.at(k));
    c.entries.push_back(std::move(x));
  }
  return c;
}

std::vector<VocabularyCopy> shared_vocabulary(const Database& db, const std::string& schema) {
  std::vector<VocabularyCopy> out;
  for (const auto& d : db.all("SELECT id FROM " + schema + ".dictionary WHERE scope IN ('app', 'dataset') ORDER BY scope, name")) out.push_back(vocabulary_copy(db, schema, text(d, "id")));
  return out;
}

std::optional<std::string> vocabulary_disagreement(const VocabularyCopy& have, const VocabularyCopy& copy) {
  std::map<std::int64_t, const VocabularyEntry*> by_code;
  std::map<std::string, std::int64_t> code_of;
  for (const auto& e : have.entries) { by_code[e.code] = &e; code_of.emplace(e.name, e.code); }
  for (const auto& e : copy.entries) {
    if (const auto it = by_code.find(e.code); it != by_code.end()) {
      if (it->second->name != e.name) return "code " + i2s(e.code) + " is '" + e.name + "' here and '" + it->second->name + "' in the dataset";
      if (!same_entry(*it->second, e)) return "'" + e.name + "' (code " + i2s(e.code) + ") has other attributes than the dataset's";
    } else if (const auto jt = code_of.find(e.name); jt != code_of.end()) {
      return "'" + e.name + "' has code " + i2s(e.code) + " here and " + i2s(jt->second) + " in the dataset";
    }
  }
  return std::nullopt;
}

void vocabulary_union(VocabularyCopy& have, const VocabularyCopy& copy) {
  std::set<std::int64_t> codes;
  for (const auto& e : have.entries) codes.insert(e.code);
  for (const auto& e : copy.entries) if (!codes.count(e.code)) { have.entries.push_back(e); codes.insert(e.code); }
  std::sort(have.entries.begin(), have.entries.end(), [](const auto& a, const auto& b) { return a.code < b.code; });
}

Json VocabularyRenumbering::to_json() const {
  Json c = Json::array();
  for (const auto& x : codes) c.push_back(Json{{"name", x.name}, {"from", x.from}, {"to", x.to}});
  return Json{{"scope", scope}, {"name", name}, {"codes", c}};
}

VocabularyRenumbering renumbering_by_name(const VocabularyCopy& have, const VocabularyCopy& copy) {
  VocabularyRenumbering r;
  r.scope = copy.scope;
  r.name = copy.name;
  std::map<std::string, const VocabularyEntry*> by_name;
  std::set<std::int64_t> taken;
  for (const auto& e : have.entries) { by_name.emplace(e.name, &e); taken.insert(e.code); }
  std::set<std::string> seen;
  for (const auto& e : copy.entries)
    if (!seen.insert(e.name).second) throw refuse("the '" + copy.name + "' vocabulary (" + copy.scope + " scope) names '" + e.name + "' under two codes: it cannot be renumbered by name");
  // the names the dataset holds take its codes; then each new name keeps its own code when that is free, else the next free one
  std::vector<const VocabularyEntry*> fresh;
  for (const auto& e : copy.entries) {
    const auto it = by_name.find(e.name);
    if (it == by_name.end()) { fresh.push_back(&e); continue; }
    if (!same_but_code(*it->second, e))
      throw refuse("the '" + copy.name + "' vocabulary (" + copy.scope + " scope): '" + e.name + "' has other attributes than the dataset's (its colour, measurement or order): it cannot be renumbered by name");
    r.codes.push_back({e.name, e.code, it->second->code});
  }
  for (const auto* e : fresh) {
    std::int64_t to = e->code;
    if (taken.count(to)) to = taken.empty() ? 0 : *taken.rbegin() + 1;
    taken.insert(to);
    r.codes.push_back({e->name, e->code, to});
  }
  std::sort(r.codes.begin(), r.codes.end(), [](const auto& a, const auto& b) { return a.from < b.from; });
  return r;
}

Json renumber_vocabulary(const fs::path& package, const std::vector<VocabularyRenumbering>& renumberings, const std::string& by, const Json& context) {
  if (by.empty()) throw refuse("renumber vocabulary: say who renumbers");
  const std::string subject = SubjectPackage::open(package).record().name;
  DatasetWriter w = open_package_writer(package);
  SubjectWriter sub = SubjectWriter::open(w, subject);
  Database& db = sub.db();
  Json report = Json::array();

  // the plan, every refusal before anything is written
  struct Labels { std::string selection_id, path; std::vector<std::int64_t> labels; };
  struct Plan { const VocabularyRenumbering* r; std::string dictionary_id; std::map<std::int64_t, std::int64_t> to; std::vector<Labels> labels; std::vector<std::string> selections;
                std::vector<std::pair<std::string, std::vector<SpanSpec>>> span_arrays; };   // an array-form spans set's members, their codes renumbered (rewritten whole)
  std::vector<Plan> plans;
  std::vector<std::pair<std::string, std::string>> other_refs;   // the columns of other tables that name a dictionary
  for (const auto& t : db.all("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")) {
    const std::string table = text(t, "name");
    for (const auto& f : db.all("SELECT \"from\" AS col, \"table\" AS parent FROM pragma_foreign_key_list(?)", {V(table)}))
      if (text(f, "parent") == "dictionary" && !(table == "dictionary_entry" || table == "selection")) other_refs.emplace_back(table, text(f, "col"));
  }
  for (const auto& r : renumberings) {
    Plan p;
    p.r = &r;
    const auto d = db.one("SELECT id FROM dictionary WHERE scope = ? AND name = ?", {V(r.scope), V(r.name)});
    if (!d) throw refuse(package.string() + ": no '" + r.name + "' dictionary (" + r.scope + " scope) to renumber");
    p.dictionary_id = text(*d, "id");
    std::set<std::int64_t> targets;
    for (const auto& c : r.codes) {
      if (!p.to.emplace(c.from, c.to).second) throw refuse(r.name + ": code " + i2s(c.from) + " renumbered twice");
      if (!targets.insert(c.to).second) throw refuse(r.name + ": two codes renumbered to " + i2s(c.to));
    }
    std::set<std::int64_t> entries;
    for (const auto& e : db.all("SELECT code FROM dictionary_entry WHERE dictionary_id = ?", {V(p.dictionary_id)})) entries.insert(integer(e, "code"));
    for (const std::int64_t c : entries) if (!p.to.count(c)) throw refuse(r.name + ": its code " + i2s(c) + " has no new code");
    const auto mapped = [&](std::int64_t c, const std::string& where) {
      const auto it = p.to.find(c);
      if (it == p.to.end()) throw refuse(package.string() + ": " + where + " holds the code " + i2s(c) + ", which is no entry of the '" + r.name + "' vocabulary: it cannot be renumbered");
      return it->second;
    };
    for (const auto& [table, col] : other_refs)
      if (db.one("SELECT 1 FROM \"" + table + "\" WHERE \"" + col + "\" = ? LIMIT 1", {V(p.dictionary_id)}))
        throw refuse(package.string() + ": the " + table + " table names the '" + r.name + "' vocabulary (" + col + "): its codes there cannot be renumbered");
    // the selections read with it: its own, and the members of a set read with it that have none of their own
    for (const auto& s : db.all("SELECT id, name, type, array_path, params_json, code FROM selection WHERE dictionary_id = ? OR (dictionary_id IS NULL AND member_of_id IN (SELECT id FROM selection WHERE dictionary_id = ?))",
                                {V(p.dictionary_id), V(p.dictionary_id)})) {
      const std::string id = text(s, "id"), name = text(s, "name"), type = text(s, "type");
      const Json params = is_null(s, "params_json") ? Json::object() : Json::parse(text(s, "params_json"));
      const std::string where = "selection '" + name + "'";
      if (type == "ladder" || (params.is_object() && (params.contains("grid") || params.contains("tiling") || params.contains("product"))))
        throw refuse(package.string() + ": " + where + " reads the '" + r.name + "' vocabulary as a grid's levels or a tiling's ordinals: its codes cannot be renumbered");
      if (!is_null(s, "code")) mapped(integer(s, "code"), where);
      for (const auto& x : db.all("SELECT code FROM selection_span WHERE selection_id = ? AND code IS NOT NULL", {V(id)})) mapped(integer(x, "code"), where + " (its spans)");
      if (selection::spans_path_of(db, id)) {                                 // the spans as ONE array: read, codes mapped, written again whole
        std::vector<SpanSpec> sp;
        for (const auto& x : selection::spans_of(db, sub.store(), id)) sp.push_back(SpanSpec{x.start, x.stop, x.code ? std::optional<std::int64_t>(mapped(*x.code, where + " (its spans)")) : std::nullopt});
        p.span_arrays.emplace_back(id, std::move(sp));
      }
      for (const auto& x : db.all("SELECT code FROM selection_element WHERE selection_id = ? AND code IS NOT NULL", {V(id)})) mapped(integer(x, "code"), where + " (its elements)");
      if (type == "set" && !is_null(s, "array_path")) {
        Labels l;
        l.selection_id = id;
        l.path = selection::member_labels_path(text(s, "array_path"));
        for (const std::int64_t c : selection::member_labels(db, sub.store(), id)) l.labels.push_back(mapped(c, where + " (its members' labels)"));
        p.labels.push_back(std::move(l));
      }
      p.selections.push_back(id);
    }
    plans.push_back(std::move(p));
  }

  sub.update([&] {
    for (const Plan& p : plans) {
      const std::string did = p.dictionary_id;
      // codes are a key of the entries: through negative codes first, so no two entries hold one code on the way
      db.execute("UPDATE dictionary_entry SET ordinal = CASE WHEN ordinal = code THEN -1 - ordinal ELSE ordinal END, code = -1 - code WHERE dictionary_id = ?", {V(did)});
      for (const auto& [from, to] : p.to) {
        db.execute("UPDATE dictionary_entry SET code = ?, ordinal = CASE WHEN ordinal = ? THEN ? ELSE ordinal END WHERE dictionary_id = ? AND code = ?", {V(to), V(-1 - from), V(to), V(did), V(-1 - from)});
      }
      std::string cases;
      std::vector<Value> args;
      for (const auto& [from, to] : p.to) { cases += " WHEN ? THEN ?"; args.push_back(V(from)); args.push_back(V(to)); }
      const std::string expr = "CASE code" + cases + " ELSE code END";
      for (const auto& id : p.selections) {
        std::vector<Value> a = args;
        a.push_back(V(id));
        db.execute("UPDATE selection SET code = " + expr + " WHERE id = ? AND code IS NOT NULL", a);
        db.execute("UPDATE selection_span SET code = " + expr + " WHERE selection_id = ? AND code IS NOT NULL", a);
        db.execute("UPDATE selection_element SET code = " + expr + " WHERE selection_id = ? AND code IS NOT NULL", a);
      }
      for (const auto& [sid, sp] : p.span_arrays) selection::write_spans(sub, sid, sp);
      for (const Labels& l : p.labels) {
        bool identity = true;
        for (std::size_t i = 0; i < l.labels.size(); ++i) if (l.labels[i] != static_cast<std::int64_t>(i)) identity = false;
        if (identity) sub.store().erase_prefix(l.path);   // member i labelled i: nothing beside the element array
        else sub.write_array(l.path, view(l.labels, {static_cast<std::int64_t>(l.labels.size())}));
      }
      Json j = p.r->to_json();
      j["selections"] = static_cast<std::int64_t>(p.selections.size());
      j["label_arrays"] = static_cast<std::int64_t>(p.labels.size());
      report.push_back(j);
    }
    const std::string now = now_utc();
    Row job{{"id", V(uuid7())}, {"kind", V("renumber vocabulary")}, {"host", V("main")}, {"status", V("done")}, {"dataset_id", V(w.id())}, {"subject_id", V(sub.id())},
            {"params_json", V(jdump(Json{{"renumbered", report}, {"to", context}}))}, {"requested_by", V(by)}, {"created_utc", V(now)}, {"started_utc", V(now)},
            {"finished_utc", V(now)}, {"progress", V(1.0)}};
    db.insert("job", job);
  });
  sub.complete();
  w.close();
  return report;
}

}  // namespace nxr::io
