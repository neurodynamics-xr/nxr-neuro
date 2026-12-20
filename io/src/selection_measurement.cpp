// nxr-io — what is measured on a selection (selection_measurement.h): the row-level writes, reads and deletes of `selection_measurement`; the batch calls forward to measures.cpp.
#include "nxr/io/selection_measurement.h"

#include "nxr/io/array_writer.h"
#include "nxr/io/measures.h"
#include "nxr/io/statistic.h"
#include "nxr/io/records/records.h"
#include "nxr/io/bundle.h"
#include "nxr/io/layout.h"

#include <algorithm>
#include <limits>

namespace nxr::io::selection {

void save_measurement(SubjectWriter& sub, const std::string& selection_id, const Cols& row) {
  sub.update([&] {
    Row mr = {{"selection_id", selection_id}};
    for (const auto& [k, v] : row) mr[k] = v;
    sub.db().insert("selection_measurement", mr);
  });
}

void save_measurement_array(SubjectWriter& sub, const std::string& selection_id, const std::string& array_path, const ArrayView& values, const Cols& row) {
  sub.write_array(array_path, values);
  Cols c = row;
  c.set("array_path", array_path);
  save_measurement(sub, selection_id, c);
}

// VALUES ARE ARRAYS (2026-11-29): the members' values are ONE array a measure, never a row a value. One value a member: [1 x members x 1] (a member not given is NaN);
// a value a pair of members (a region's value within a region: `within_selection_id`): [within's members x members x 1], its rows the within selection's members. The row
// names the array (code null; for pairs within_selection_id set, within_code null). Returns the values written.
std::int64_t save_member_values(SubjectWriter& sub, const std::string& selection_id, const std::string& measure, const std::vector<MemberValue>& values,
                                const std::optional<std::string>& unit, const std::string& computed_by, const std::optional<std::string>& within_selection_id) {
  if (values.empty()) return 0;
  ensure_member_arrays(sub.db());
  const auto members_of = [&](const std::string& id) {
    const auto r = sub.db().one("SELECT name, n_members FROM selection WHERE id = ?", {V(id)});
    if (!r) throw Error(code::no_such_row, "measurements: no selection " + id);
    return std::make_pair(text(*r, "name"), is_null(*r, "n_members") ? std::int64_t(0) : integer(*r, "n_members"));
  };
  const auto [name, declared] = members_of(selection_id);
  std::int64_t members = declared, rows = 1;
  const bool pairs = within_selection_id && std::any_of(values.begin(), values.end(), [](const MemberValue& v) { return v.within_code.has_value(); });
  if (pairs) rows = members_of(*within_selection_id).second;
  for (const MemberValue& v : values) {
    members = std::max(members, v.code + 1);
    if (pairs && v.within_code) rows = std::max(rows, *v.within_code + 1);
  }
  std::vector<double> laid(static_cast<std::size_t>(rows * members), std::numeric_limits<double>::quiet_NaN());
  for (const MemberValue& v : values) {
    if (pairs && !v.within_code) throw Error(code::invalid_argument, "measurements: '" + measure + "' gives pairs and a value with no pair");
    laid[static_cast<std::size_t>((pairs ? *v.within_code : 0) * members + v.code)] = v.value;
  }
  const std::string path = node_folder_name("measurements/" + safe_name(name) + "/" + safe_name(measure) + (pairs ? "_pairs" : ""));
  Cols c;
  c.set("measure", measure).set("component", std::int64_t(0)).set("computed_by", computed_by).set("computed_utc", now_utc());
  if (unit) c.set("unit", *unit);
  if (pairs) c.set("within_selection_id", *within_selection_id);
  sub.db().tx([&] { save_measurement_array(sub, selection_id, path, view(laid, {rows, members, 1}), c); });
  return static_cast<std::int64_t>(values.size());
}

std::int64_t member_rows_to_arrays(SubjectWriter& sub) {
  Database& db = sub.db();
  const std::string own = "array_path IS NULL AND code IS NOT NULL AND of_field_id IS NULL" + std::string(has_column(db, "selection_measurement", "of_statistic_id") ? " AND of_statistic_id IS NULL" : "");
  const auto groups = db.all("SELECT selection_id, measure, within_selection_id, min(unit) AS unit, min(computed_by) AS by FROM selection_measurement WHERE " + own +
                             " GROUP BY selection_id, measure, coalesce(within_selection_id, '')");
  std::int64_t moved = 0;
  for (const Row& g : groups) {
    const std::string sid = text(g, "selection_id"), measure = text(g, "measure");
    const std::optional<std::string> within = opt_text(g, "within_selection_id");
    const std::string match = " AND selection_id = ? AND measure = ? AND " + std::string(within ? "within_selection_id = ?" : "within_selection_id IS NULL");
    std::vector<Value> a = {V(sid), V(measure)};
    if (within) a.push_back(V(*within));
    std::vector<MemberValue> values;
    for (const Row& r : db.all("SELECT code, value, within_code FROM selection_measurement WHERE " + own + match, a))
      values.push_back({integer(r, "code"), is_null(r, "value") ? std::numeric_limits<double>::quiet_NaN() : row_json(r)["value"].get<double>(),
                        is_null(r, "within_code") ? std::nullopt : std::optional<std::int64_t>(integer(r, "within_code"))});
    db.tx([&] {
      db.execute("DELETE FROM selection_measurement WHERE " + own + match, a);
      save_member_values(sub, sid, measure, values, opt_text(g, "unit"), opt_text(g, "by").value_or("nxr-io"), within);
    });
    moved += static_cast<std::int64_t>(values.size());
  }
  return moved;
}

std::int64_t save_measurements(Database& db, const Json& rows, const std::optional<std::string>& by) { return write_measurements(db, rows, by); }

std::vector<records::SelectionMeasurementRow> measurements_of(const Database& db, const std::string& selection_id, bool own) { return records::Selections(db).measurements(selection_id, own); }

Json measurement_kinds_of(const Database& db, const std::string& selection_id) { return measurement_kinds(db, selection_id); }

void update_own_measurements(SubjectWriter& sub, const std::string& selection_id, const std::vector<Cols>& rows) {
  sub.update([&] {
    sub.db().execute("DELETE FROM selection_measurement WHERE selection_id = ? AND code IS NULL", {V(selection_id)});
    for (const auto& c : rows) {
      Row mr = {{"selection_id", selection_id}};
      for (const auto& [k, v] : c) mr[k] = v;
      sub.db().insert("selection_measurement", mr);
    }
  });
}

std::int64_t remove_measurements(Database& db, const std::string& selection_id, const std::optional<std::string>& of_field_id, const std::optional<std::string>& measure,
                                 const std::optional<std::string>& of_statistic_id) {
  Json where{{"selectionId", selection_id}};
  if (of_field_id) where["ofFieldId"] = *of_field_id;
  if (of_statistic_id) where["ofStatisticId"] = *of_statistic_id;
  if (measure) where["measure"] = *measure;
  return delete_measurements(db, where);
}

bool has_measurement(const Database& db, const std::string& selection_id, const MeasurementFilter& f) {
  std::string sql = "SELECT 1 AS x FROM selection_measurement WHERE selection_id = ?";
  std::vector<Value> a{V(selection_id)};
  if (f.measure) { sql += " AND measure = ?"; a.push_back(V(*f.measure)); }
  if (f.of_field_id) { sql += " AND of_field_id = ?"; a.push_back(V(*f.of_field_id)); }
  if (f.of_field_none) sql += " AND of_field_id IS NULL";
  if (f.of_statistic_id) { sql += " AND of_statistic_id = ?"; a.push_back(V(*f.of_statistic_id)); }
  if (f.of_index) { sql += " AND of_index = ?"; a.push_back(V(*f.of_index)); }
  if (f.whole_only) sql += " AND within_code IS NULL";
  if (f.rows_manifold_id) {
    if (!has_column(db, "selection_measurement", "rows_manifold_id")) return false;
    sql += " AND rows_manifold_id = ?"; a.push_back(V(*f.rows_manifold_id));
  }
  return db.one(sql + " LIMIT 1", a).has_value();
}

std::vector<std::string> selections_measured(const Database& db, const std::string& of_field_id, const std::string& measure) {
  std::vector<std::string> out;
  for (const Row& r : db.all("SELECT DISTINCT selection_id FROM selection_measurement WHERE of_field_id = ? AND measure = ? ORDER BY selection_id", {V(of_field_id), V(measure)}))
    out.push_back(text(r, "selection_id"));
  return out;
}

std::vector<std::string> measurement_array_paths_of_field(const Database& db, const std::string& of_field_id) {
  std::vector<std::string> out;
  for (const Row& r : db.all("SELECT array_path FROM selection_measurement WHERE of_field_id = ? AND array_path IS NOT NULL", {V(of_field_id)})) out.push_back(text(r, "array_path"));
  return out;
}

std::vector<std::pair<std::string, std::string>> measurement_array_paths_of_subject(const Database& db, const std::string& subject_id) {
  std::vector<std::pair<std::string, std::string>> out;
  // only the rows that name an array (a few hundred of a subject's 10^5 measurements): filtered in SQL, never materialised and dropped
  // (a package's index selection_measurement_array_path holds exactly them)
  for (const Row& r : db.all("SELECT m.selection_id AS id, m.array_path AS p FROM selection_measurement m WHERE m.array_path IS NOT NULL "
                             "AND EXISTS (SELECT 1 FROM selection s WHERE s.id = m.selection_id AND s.subject_id = ?)", {V(subject_id)}))
    out.emplace_back(text(r, "id"), text(r, "p"));
  return out;
}

std::vector<SubjectArray> measurement_array_paths_in_dataset(const Query& all) {
  std::vector<SubjectArray> out;
  for (const Row& r : all("SELECT s.path AS sp, s.name AS sn, r.array_path AS p FROM selection_measurement r JOIN selection x ON x.id = r.selection_id JOIN subject s ON s.id = x.subject_id WHERE r.array_path IS NOT NULL"))
    out.push_back({text(r, "sp"), text(r, "sn"), text(r, "p")});
  return out;
}

std::vector<Row> subject_own_measurement_rows(const Database& db, const std::string& subject_id) {
  return db.all("SELECT m.* FROM selection_measurement m JOIN selection s ON s.id = m.selection_id WHERE s.subject_id = ? AND m.code IS NULL ORDER BY m.selection_id, m.measure", {V(subject_id)});
}

}  // namespace nxr::io::selection
