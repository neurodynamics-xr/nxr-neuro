// `delete subject --node CLASS:NAME` and `--node measurement:SELECTION:MEASURE` (nxr/io/task/commands.h; docs/specs/2026-11-20-data-layer-queries.md, 3.7): one node of a subject removed with what it owns, refused while other nodes depend on it.
//
// A node is named by its class and its name (names repeat across classes). What it OWNS goes with it: a manifold's geometry and topology, a field's arrays, a selection's members and weights array,
// the measurements made of a field, an operator's by-products (its eigenvalues); the arrays go through io's own removal (writer.h `remove_node`: the paths only this row named). What DEPENDS on it
// (another node made from it, lying on it, or reading it) is never removed with it: the delete is refused, naming those nodes. The operator a deleted field was made by goes too, when nothing
// else uses it.
#include <algorithm>
#include <filesystem>
#include <functional>
#include <set>

#include "commands_open.h"
#include "nxr/io/errors.h"
#include "nxr/io/object_store.h"
#include "nxr/io/task/dataset.h"
#include "nxr/io/task/handle.h"
#include "nxr/io/database.h"
#include "nxr/io/store.h"
#include "nxr/io/writer.h"

namespace nxr::io::task {

using namespace commands_detail;

namespace {

const std::vector<std::string> kClasses = {"manifold", "field", "selection", "operator", "statistic", "dictionary"};

bool has_table(const Database& db, const std::string& t) { return db.one("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", {V(t)}).has_value(); }

// the nodes that depend on the node `id` of `cls`, each "class NAME" (qualified by its subject when it is another's)
std::vector<std::string> dependants(const Database& db, const std::string& cls, const std::string& id, const std::string& subject_id) {
  std::vector<std::string> out;
  std::set<std::string> seen;
  auto add = [&](const std::string& label, const std::string& sql, int binds) {
    const std::vector<Value> params(static_cast<std::size_t>(binds), V(id));
    for (const Row& r : db.all(sql, params)) {
      std::string n = label + " " + text(r, "name");
      if (r.count("subject") && text(r, "subject_id") != subject_id) n += " (subject " + text(r, "subject") + ")";
      if (seen.insert(n).second) out.push_back(n);
    }
  };
  const std::string axes_manifold = " AND EXISTS (SELECT 1 FROM json_each(x.axes_json) a WHERE json_extract(a.value, '$.manifold_id') = ?)";
  const std::string axes_selection = " EXISTS (SELECT 1 FROM json_each(x.axes_json) a WHERE json_extract(a.value, '$.selection_id') = ?)";
  const bool stats = has_table(db, "statistic");
  if (cls == "manifold") {
    add("field", "SELECT x.name AS name FROM field x WHERE x.manifold_id = ?", 1);
    add("selection", "SELECT x.name AS name FROM selection x WHERE x.manifold_id = ? AND x.member_of_id IS NULL", 1);
    add("operator", "SELECT x.name AS name FROM operator x WHERE x.from_manifold_id = ? OR x.to_manifold_id = ?", 2);
    if (stats) add("statistic", "SELECT x.name AS name FROM statistic x WHERE 1 = 1" + axes_manifold, 1);
    add("manifold", "SELECT x.name AS name FROM manifold x WHERE x.derived_from_id = ? OR x.component_of_id = ?", 2);
    // a product of it (a line over time, a surface over time), and what lies on a product
    add("manifold", "SELECT p.name AS name FROM manifold p JOIN geometry_dimension d ON d.geometry_id = p.geometry_id WHERE d.manifold_id = ? AND p.id <> ?", 2);
    // (the second binding of the next two is the same id)
    add("field", "SELECT f.name AS name FROM field f JOIN manifold p ON p.id = f.manifold_id JOIN geometry_dimension d ON d.geometry_id = p.geometry_id WHERE d.manifold_id = ? AND p.id <> ?", 2);
    add("selection", "SELECT s.name AS name FROM selection s JOIN manifold p ON p.id = s.manifold_id JOIN geometry_dimension d ON d.geometry_id = p.geometry_id WHERE d.manifold_id = ? AND p.id <> ? AND s.member_of_id IS NULL", 2);
  } else if (cls == "field") {
    add("field", "SELECT x.name AS name FROM field x WHERE x.derived_from_id = ? OR x.of_field_id = ?", 2);
    add("selection", "SELECT x.name AS name FROM selection x WHERE x.of_field_id = ? AND x.member_of_id IS NULL", 1);
    if (stats) add("statistic", "SELECT x.name AS name FROM statistic x WHERE x.of_field_id = ?", 1);
    add("field", "SELECT x.name AS name, s.name AS subject, x.subject_id AS subject_id FROM field_contribution c JOIN field x ON x.id = c.field_id JOIN subject s ON s.id = x.subject_id WHERE c.source_field_id = ?", 1);
  } else if (cls == "selection") {
    add("operator", "SELECT x.name AS name FROM operator x WHERE x.from_selection_id = ? OR x.to_selection_id = ?", 2);
    add("operator", "SELECT x.name AS name FROM operator_factor f JOIN operator x ON x.id = f.operator_id WHERE f.factor_selection_id = ?", 1);
    if (stats) add("statistic", "SELECT x.name AS name FROM statistic x WHERE x.partition_selection_id = ? OR" + axes_selection, 2);
    add("selection", "SELECT x.name AS name FROM selection_factor f JOIN selection x ON x.id = f.selection_id WHERE f.factor_selection_id = ?", 1);
  } else if (cls == "operator") {
    add("field", "SELECT x.name AS name FROM field x WHERE x.by_operator_id = ?", 1);
    add("operator", "SELECT x.name AS name FROM operator x WHERE x.derived_from_id = ? OR x.inverts_id = ?", 2);
    add("operator", "SELECT x.name AS name FROM operator_factor f JOIN operator x ON x.id = f.operator_id WHERE f.factor_operator_id = ?", 1);
  } else if (cls == "statistic") {
    add("statistic", "SELECT x.name AS name FROM statistic x WHERE x.of_statistic_id = ?", 1);
    add("operator", "SELECT x.name AS name FROM operator x WHERE x.of_statistic_id = ?", 1);
  } else if (cls == "dictionary") {
    add("selection", "SELECT x.name AS name FROM selection x WHERE x.dictionary_id = ?", 1);
  }
  return out;
}

struct Target {
  std::string cls, id, name;
  bool by_name = false;
};

std::string list_of(const std::vector<std::string>& v) {
  std::string t;
  for (const auto& x : v) t += (t.empty() ? "" : ", ") + x;
  return t;
}

// the node `NAME` of class `cls` in the subject (a dictionary: the subject's own, by name)
std::optional<Target> by_class_name(SubjectWriter& sub, const std::string& cls, const std::string& name) {
  if (cls == "dictionary") {
    if (const auto r = sub.db().one("SELECT id, name FROM dictionary WHERE scope = 'subject' AND subject_id = ? AND name = ?", {V(sub.id()), V(name)})) return Target{cls, text(*r, "id"), text(*r, "name"), true};
    if (const auto r = sub.db().one("SELECT scope FROM dictionary WHERE name = ? AND scope <> 'subject'", {V(name)}))
      throw Refused("dictionary " + name + " is " + text(*r, "scope") + "-scoped: it is not a node of subject " + sub.name() + " (a subject's own dictionaries are deleted here)");
    return std::nullopt;
  }
  if (const auto r = sub.by_name(cls, name)) return Target{cls, text(*r, "id"), text(*r, "name"), true};
  return std::nullopt;
}

Cls cls_of(const std::string& cls) {
  if (cls == "manifold") return Cls::manifold;
  if (cls == "field") return Cls::field;
  if (cls == "operator") return Cls::operator_;
  if (cls == "selection") return Cls::selection;
  return Cls::statistic;
}

// `measurement:SELECTION:MEASURE`: the selection's rows of one measure (narrowed by the field or statistic they are of and the manifold their rows lie on) and the
// arrays only they name (deleting_rows, D164: a path another remaining row names stays). The selection and its other measures stay. Refused when another
// measurement row (not deleted) names one of their arrays: that row reads it (a component of a shared array). Nothing else reads a measurement row by key.
CommandResult delete_measurement(DatasetWriter& ds, SubjectWriter& sub, const std::string& spec, const MeasurementWhich& which, const std::optional<std::string>& by_author) {
  const auto cut = spec.rfind(':');
  if (cut == std::string::npos || cut == 0 || cut + 1 == spec.size())
    throw Error(code::invalid_argument, "measurement:" + spec + ": name it measurement:SELECTION:MEASURE");
  if (which.of_field && which.of_statistic) throw Error(code::invalid_argument, "--of-field and --of-statistic: a measurement is of a field or of a statistic, not both");
  const std::string sel_name = spec.substr(0, cut), measure = spec.substr(cut + 1);
  Database& db = sub.db();
  const auto sel = sub.by_name("selection", sel_name);
  if (!sel) throw Error(code::no_such_row, "measurement:" + spec + ": subject " + sub.name() + " holds no selection named '" + sel_name + "'");
  auto id_of = [&](const std::string& cls, const std::string& n, const char* opt) {
    if (const auto r = sub.by_name(cls, n)) return text(*r, "id");
    if (const auto r = db.one("SELECT id FROM " + cls + " WHERE id = ? AND subject_id = ?", {V(n), V(sub.id())})) return text(*r, "id");
    throw Error(code::no_such_row, std::string(opt) + " " + n + ": subject " + sub.name() + " holds no " + cls + " of that name or id");
  };
  std::string where = " FROM selection_measurement WHERE selection_id = ? AND measure = ?";
  std::vector<Value> args = {V(text(*sel, "id")), V(measure)};
  if (which.of_field) { where += " AND of_field_id = ?"; args.push_back(V(id_of("field", *which.of_field, "--of-field"))); }
  if (which.of_statistic) { where += " AND of_statistic_id = ?"; args.push_back(V(id_of("statistic", *which.of_statistic, "--of-statistic"))); }
  if (which.rows_on) { where += " AND rows_manifold_id = ?"; args.push_back(V(id_of("manifold", *which.rows_on, "--rows-on"))); }
  const auto rows = db.all("SELECT rowid AS rid, array_path, computed_by" + where, args);
  if (rows.empty())
    throw Error(code::no_such_row, "measurement:" + spec + ": selection '" + sel_name + "' holds no rows of the measure '" + measure + "'" +
                                       (which.of_field || which.of_statistic || which.rows_on ? " as narrowed (--of-field, --of-statistic, --rows-on)" : ""));
  if (by_author)
    for (const Row& r : rows) {
      const std::string author = is_null(r, "computed_by") ? std::string() : text(r, "computed_by");
      if (author != *by_author)
        throw Error(code::invalid_argument, "measurement:" + spec + " was computed by " + (author.empty() ? std::string("no recorded author") : "'" + author + "'") + ", not '" + *by_author +
                                                "': --by deletes only what that author saved (nothing was deleted)");
    }
  // what reads them: another (remaining) row naming one of their arrays
  std::set<std::string> rids, paths;
  for (const Row& r : rows) {
    rids.insert(std::to_string(std::get<std::int64_t>(r.at("rid"))));
    if (!is_null(r, "array_path")) paths.insert(text(r, "array_path"));
  }
  std::vector<std::string> readers;
  for (const auto& p : paths)
    for (const Row& o : db.all("SELECT m.rowid AS rid, s.name AS sel, m.measure AS measure FROM selection_measurement m JOIN selection s ON s.id = m.selection_id WHERE m.array_path = ?", {V(p)}))
      if (!rids.count(std::to_string(std::get<std::int64_t>(o.at("rid"))))) readers.push_back("measurement " + text(o, "sel") + ":" + text(o, "measure"));
  if (!readers.empty())
    throw Error(code::invalid_argument, "measurement:" + spec + " is read by " + list_of(readers) + " (they name its array): delete those first (nothing was deleted)");
  PrefixStore store(ds.node_store(), store_path_of(db, sub.id()));
  std::int64_t n = 0;
  const std::vector<std::string> removed = deleting_rows(db, store, sub.id(), [&] {
    db.tx([&] {
      db.execute("DELETE" + where, args);
      n = std::get<std::int64_t>(db.one("SELECT changes() AS n")->at("n"));
    });
  });
  nxr::io::drain(db, ds.node_store());   // the node store: a subject package has no datastore (Dataset::drain reads the dataset's)
  CommandResult r;
  r.result = Json{{"removed", spec}, {"class", "measurement"}, {"table", "selection_measurement"}, {"by", "class"}, {"rows", n}, {"arrays_removed", removed}};
  return r;
}

}  // namespace

CommandResult delete_node(DatasetWriter& ds, const std::string& subject, const std::string& node, const std::string& created_by, const std::optional<std::string>& by_author,
                          const MeasurementWhich& which) {
  OpenSubjectOptions oo;
  oo.created_by = created_by;
  SubjectWriter sub = SubjectWriter::open(ds, subject, oo);
  if (node.rfind("measurement:", 0) == 0) return delete_measurement(ds, sub, node.substr(std::string("measurement:").size()), which, by_author);
  if (which.of_field || which.of_statistic || which.rows_on)
    throw Error(code::invalid_argument, "--of-field, --of-statistic and --rows-on go with --node measurement:SELECTION:MEASURE");
  const Dataset td = Dataset::of(ds);
  Database& db = sub.db();
  std::optional<Target> t;
  std::string by;
  const auto colon = node.find(':');
  if (colon != std::string::npos && std::find(kClasses.begin(), kClasses.end(), node.substr(0, colon)) != kClasses.end()) {
    const std::string cls = node.substr(0, colon), name = node.substr(colon + 1);
    t = by_class_name(sub, cls, name);
    if (!t) throw Error(code::no_such_row, node + ": subject " + subject + " holds no " + cls + " named '" + name + "'");
    by = "class";
  } else {
    // a store path first (unique by construction), then a name; a name several classes hold is refused, naming the CLASS:NAME forms
    for (const char* c : {"manifold", "field", "operator", "selection"})
      if (const auto row = sub.find(c, node)) { t = Target{c, text(*row, "id"), text(*row, "name"), false}; by = "path"; break; }
    if (!t) {
      std::vector<Target> hits;
      for (const auto& c : kClasses) if (const auto h = by_class_name(sub, c, node)) hits.push_back(*h);
      if (hits.size() > 1) {
        std::string forms;
        for (const auto& h : hits) forms += (forms.empty() ? "" : ", ") + h.cls + ":" + node;
        throw Error(code::ambiguous, node + ": subject " + subject + " holds several nodes with this name; name the class: " + forms);
      }
      if (hits.empty()) throw Error(code::no_such_row, node + ": no node of " + subject + " by CLASS:NAME, store path or name");
      t = hits[0];
      by = "name";
    }
  }
  if (by_author) {   // only what this author saved: the node's own `created_by` (`add <class> --by`)
    const auto row = db.one("SELECT created_by FROM " + t->cls + " WHERE id = ?", {V(t->id)});
    const std::string author = row && !is_null(*row, "created_by") ? text(*row, "created_by") : std::string();
    if (author != *by_author)
      throw Error(code::invalid_argument, t->cls + " " + t->name + " was saved by " + (author.empty() ? std::string("no recorded author") : "'" + author + "'") + ", not '" + *by_author +
                                              "': --by deletes only the nodes that author saved (" + t->cls + " " + t->name + " was not deleted)");
  }
  const std::vector<std::string> deps = dependants(db, t->cls, t->id, sub.id());
  if (!deps.empty())
    throw Error(code::invalid_argument, t->cls + " " + t->name + " is used by " + list_of(deps) + ": delete those first (" + t->cls + " " + t->name + " was not deleted)");
  if (t->cls == "dictionary") {
    db.tx([&] { delete_row(db, "dictionary", t->id); });
  } else {
    td.remove(cls_of(t->cls), t->id);
  }
  CommandResult r;
  r.result = Json{{"removed", t->name}, {"class", t->cls}, {"table", t->cls}, {"by", by}};
  // the operator a field was made by (an inverse kernel, a forward model) is never removed with it: it is a stored node of its own, deleted only when named
  return r;
}

// ── `delete object` ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

namespace {

// an object's name in this subject, else its id: how the refusal names it
std::string label_of(const ObjectStore& store, const std::string& subject_id, const std::string& id) {
  for (const auto& r : store.database().all("SELECT name FROM ref WHERE object_id = ? AND subject_id = ? ORDER BY name LIMIT 1", {Value(id), Value(subject_id)})) return text(r, "name");
  const auto kept = store.object(id);
  return (kept ? kept->cls + " " : std::string("object ")) + id;
}

// the objects of the store that go with `target`: those made ONLY from it (every input of their derivation inside the set) and its placement (the torsor field on it that
// gives its points their positions), each only when nothing outside the set uses it; refused naming whatever else uses any of them. Postorder: users before what they use.
std::vector<std::string> plan_removal(const ObjectStore& store, const std::string& subject_id, const std::string& target) {
  std::set<std::string> going{target};
  const auto owned_by_going = [&](const std::string& user, const std::string& used) {
    const auto kept = store.object(user);
    if (!kept) return false;
    if (kept->cls == "field" && kept->type.is_object() && kept->type.value("value_structure", std::string()) == "torsor" && !kept->factors.empty()) {   // a placement: only of what it places
      bool places_only_this = true;
      for (const auto& f : kept->factors) places_only_this = places_only_this && going.count(f.value("manifold_id", std::string())) > 0;
      if (places_only_this) return true;
    }
    if (!kept->derivation_id) return false;
    const auto inputs = store.database().all("SELECT input_id FROM input WHERE object_id = ?", {Value(user)});   // made only from objects that are going
    bool only = !inputs.empty();
    for (const auto& in : inputs) only = only && going.count(text(in, "input_id")) > 0;
    (void)used;
    return only;
  };
  for (bool grew = true; grew;) {   // until nothing more is made only from what goes
    grew = false;
    for (const auto& used : std::vector<std::string>(going.begin(), going.end()))
      for (const auto& user : store.users_of(used))
        if (!going.count(user) && owned_by_going(user, used)) { going.insert(user); grew = true; }
  }
  std::vector<std::string> blockers;
  for (const auto& used : going)
    for (const auto& user : store.users_of(used))
      if (!going.count(user)) blockers.push_back(label_of(store, subject_id, user) + " (uses " + label_of(store, subject_id, used) + ")");
  if (!blockers.empty()) {
    std::sort(blockers.begin(), blockers.end());
    blockers.erase(std::unique(blockers.begin(), blockers.end()), blockers.end());
    throw Error(code::invalid_argument, label_of(store, subject_id, target) + " is used by " + list_of(blockers) + ": delete those first (nothing was deleted)");
  }
  // users before what they use: an object leaves the list once nothing still in it uses it
  std::vector<std::string> order, left(going.begin(), going.end());
  while (!left.empty()) {
    bool any = false;
    for (auto it = left.begin(); it != left.end();) {
      bool used = false;
      for (const auto& user : store.users_of(*it)) used = used || std::find(left.begin(), left.end(), user) != left.end();
      if (used) { ++it; continue; }
      order.push_back(*it);
      it = left.erase(it);
      any = true;
    }
    if (!any) throw Error(code::invalid_argument, "objects that use one another cannot be deleted in an order (" + list_of(left) + ")");
  }
  return order;
}

}  // namespace

CommandResult delete_object(const DeleteObjectRequest& rq, const Progress& progress) {
  if (rq.object.empty()) throw Refused("delete object: name the object to delete (its name or its id)");
  Lease lease = open_writing(rq.dataset, rq.subject, progress);
  DatasetWriter& ds = *lease;
  // 1. a row of the subject's own tables (by id or name, whatever its class): `delete subject --node CLASS:NAME`'s work, which also takes the object store's names for it away
  std::string node;
  std::string subject_id;
  {
    OpenSubjectOptions oo;
    oo.created_by = rq.created_by;
    SubjectWriter sub = SubjectWriter::open(ds, rq.subject, oo);
    subject_id = sub.id();
    std::vector<std::string> hits;
    for (const auto& cls : kClasses) {
      if (cls == "dictionary") continue;
      if (const auto r = sub.db().one("SELECT name FROM " + cls + " WHERE id = ? AND subject_id = ?", {V(rq.object), V(sub.id())})) hits.push_back(cls + ":" + text(*r, "name"));
      else if (const auto n = sub.by_name(cls, rq.object)) hits.push_back(cls + ":" + text(*n, "name"));
    }
    if (hits.size() > 1) {
      std::string forms;
      for (const auto& h : hits) forms += (forms.empty() ? "" : ", ") + h;
      throw Error(code::ambiguous, rq.object + ": subject " + rq.subject + " holds several objects with this name; name the class (delete subject --node CLASS:NAME): " + forms);
    }
    if (hits.size() == 1) node = hits[0];
  }
  if (!node.empty()) {
    CommandResult r = delete_node(ds, rq.subject, node, rq.created_by);
    r.result["object"] = rq.object;
    return r;
  }
  // 2. an object the store alone holds (a pipeline's outputs): by name in the subject's scope, else by id; its users refused, what is made only from it taken with it
  const fs::path file = ds.root() / "store.sqlite";
  if (!fs::exists(file)) throw Error(code::no_such_row, rq.object + ": subject " + rq.subject + " holds no object by that name or id");
  ObjectStore store = ObjectStore::open(file);
  std::optional<std::string> id = store.resolve(RefScope{subject_id, ""}, rq.object);
  if (!id) {
    const auto row = store.database().one("SELECT o.id AS id FROM object o JOIN ref r ON r.object_id = o.id WHERE o.id = ? AND r.subject_id = ? LIMIT 1", {Value(rq.object), Value(subject_id)});
    if (row) id = text(*row, "id");
  }
  if (!id) {
    store.close();
    throw Error(code::no_such_row, rq.object + ": subject " + rq.subject + " holds no object by that name or id");
  }
  Json removed = Json::array(), arrays = Json::array();
  std::vector<std::string> paths, gone;
  std::string cls;
  try {
    const std::vector<std::string> order = plan_removal(store, subject_id, *id);
    cls = store.object(*id)->cls;
    for (const auto& x : order) {
      removed.push_back(label_of(store, subject_id, x));   // named before its names go with it
      for (auto& p : store.remove(x)) paths.push_back(std::move(p));
      gone.push_back(x);
    }
  } catch (...) {
    store.close();
    throw;
  }
  store.close();
  // the arrays' files go with the rows: each object's own folder of the subject's tree (`objects/<id>/...`), found by the paths its rows named
  SubjectWriter sub = SubjectWriter::open(ds, rq.subject, OpenSubjectOptions{});
  PrefixStore tree(ds.node_store(), store_path_of(sub.db(), sub.id()));
  for (const auto& p : paths)
    if (remove_store_node(tree, p)) arrays.push_back(p);
  for (const auto& id_gone : gone) {   // an object's own folder, emptied of its arrays
    try { remove_store_node(tree, "objects/" + id_gone); } catch (const std::invalid_argument&) {}
  }
  CommandResult r;
  r.result = Json{{"removed", rq.object}, {"class", cls}, {"by", "object"}, {"objects_removed", removed}, {"arrays_removed", arrays}};
  return r;
}


}  // namespace nxr::io::task
