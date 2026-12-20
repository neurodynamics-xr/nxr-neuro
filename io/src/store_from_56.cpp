#include "nxr/io/store_from_56.h"
#include "nxr/io/classes/made_objects.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <set>
#include <sstream>

#include "nxr/io/array_reader.h"
#include "nxr/io/errors.h"
#include "nxr/io/coordinate_axes.h"
#include "nxr/io/hash.h"
#include "nxr/io/uuid.h"
#include "nxr/io/subject_package.h"
#include "nxr/io/catalogue.h"
#include "nxr/io/store.h"

#include <sqlite3.h>

namespace fs = std::filesystem;

namespace nxr::io {
namespace {
std::optional<std::int64_t> number(const Row& r, const std::string& c) {
  const auto it = r.find(c);
  if (it == r.end() || std::holds_alternative<std::monostate>(it->second)) return std::nullopt;
  if (const auto* i = std::get_if<std::int64_t>(&it->second)) return *i;
  if (const auto* d = std::get_if<double>(&it->second)) return static_cast<std::int64_t>(*d);
  return std::stoll(std::get<std::string>(it->second));
}
std::optional<double> real(const Row& r, const std::string& c) {
  const auto it = r.find(c);
  if (it == r.end() || std::holds_alternative<std::monostate>(it->second)) return std::nullopt;
  if (const auto* i = std::get_if<std::int64_t>(&it->second)) return static_cast<double>(*i);
  if (const auto* d = std::get_if<double>(&it->second)) return *d;
  return std::stod(std::get<std::string>(it->second));
}
Json parsed(const Row& r, const std::string& c) {
  const auto t = opt_text(r, c);
  return t && !t->empty() ? Json::parse(*t) : Json(nullptr);
}
// the dtype a zarr array states in its zarr.json (metadata only)
std::string zarr_dtype(const fs::path& folder, const std::string& path) {
  std::ifstream in(folder / path / "zarr.json");
  if (!in) throw Error(code::not_found, (folder / path / "zarr.json").string() + ": no array metadata");
  std::stringstream s;
  s << in.rdbuf();
  return Json::parse(s.str()).value("data_type", std::string());
}
// schema 56's value types as the store's coefficient structure
void value_type_into(Json& type, const std::string& vt, std::int64_t n_components) { classes::coefficients_into(type, vt, n_components); }
// a cell array's rows (its first axis), from its zarr.json; and a surface's edges counted from its faces (a conversion reads the faces once)
std::int64_t cell_rows(const fs::path& folder, const std::string& path) {
  const FolderStore store(folder);
  return ArrayReader::open(store, path).shape().at(0);
}
// a small integer array's values (a labelling's codes), whatever integer width it is stored in
std::vector<std::int64_t> integers(const fs::path& folder, const std::string& path) {
  const FolderStore store(folder);
  const ArrayReader a = ArrayReader::open(store, path);
  const auto& shape = a.shape();
  const std::vector<std::int64_t> start(shape.size(), 0);
  const std::vector<std::uint8_t> bytes = a.read(start, shape);
  const std::string dtype = zarr_dtype(folder, path);
  std::vector<std::int64_t> out;
  const auto take = [&](auto tag) {
    using T = decltype(tag);
    for (std::size_t k = 0; k < bytes.size() / sizeof(T); ++k) out.push_back(static_cast<std::int64_t>(reinterpret_cast<const T*>(bytes.data())[k]));
  };
  if (dtype == "int32") take(std::int32_t{});
  else if (dtype == "int64") take(std::int64_t{});
  else if (dtype == "int16") take(std::int16_t{});
  else if (dtype == "uint8") take(std::uint8_t{});
  else if (dtype == "uint16") take(std::uint16_t{});
  else if (dtype == "uint32") take(std::uint32_t{});
  else throw Error(code::invalid_argument, path + ": codes stored as " + dtype + ", not an integer");
  return out;
}
std::int64_t edges_of_faces(const fs::path& folder, const std::string& path) {
  const FolderStore store(folder);
  const ArrayReader faces = ArrayReader::open(store, path);
  const auto& shape = faces.shape();
  const std::vector<std::uint8_t> bytes = faces.read({0, 0}, shape);
  const std::size_t n = static_cast<std::size_t>(shape[0] * shape[1]);
  std::vector<std::int64_t> corner(n);
  if (bytes.size() == n * 4) for (std::size_t k = 0; k < n; ++k) corner[k] = reinterpret_cast<const std::int32_t*>(bytes.data())[k];
  else for (std::size_t k = 0; k < n; ++k) corner[k] = reinterpret_cast<const std::int64_t*>(bytes.data())[k];
  std::set<std::pair<std::int64_t, std::int64_t>> edges;
  const std::size_t w = static_cast<std::size_t>(shape[1]);
  for (std::size_t f = 0; f < static_cast<std::size_t>(shape[0]); ++f)
    for (std::size_t k = 0; k < w; ++k) {
      const std::int64_t a = corner[f * w + k], b = corner[f * w + (k + 1) % w];
      edges.insert({std::min(a, b), std::max(a, b)});
    }
  return static_cast<std::int64_t>(edges.size());
}

// WHAT A MAPPING KNOWS: the records it has made (by id) and, in an incremental mapping (`only`: the rows it maps), the objects kept before, read from
// the store on first use: a row's object, a product's factors, an object's type and factors
struct Known {
  Mapped56& out;
  const std::set<std::string>* only = nullptr;
  const ObjectStore* kept = nullptr;
  std::map<std::string, std::size_t> at;                          // a record's place by its id
  std::map<std::string, ObjectRecord> fetched;                    // kept objects read back
  std::map<std::string, std::vector<std::string>> kept_factors;   // kept products' factors
  bool made_here(const std::string& object_id) const { return at.count(object_id) > 0; }
  std::string push(ObjectRecord rec) {   // a record made twice is kept once
    const std::string id = rec.id();
    if (at.emplace(id, out.records.size()).second) out.records.push_back(std::move(rec));
    return id;
  }
  std::optional<std::string> id(const std::string& id56) {
    if (const auto i = out.ids.find(id56); i != out.ids.end()) return i->second;
    if (kept)
      if (const auto r = kept->database().one("SELECT object_id FROM from_56 WHERE row_id = ? AND object_id IS NOT NULL", {V(id56)})) return text(*r, "object_id");
    return std::nullopt;
  }
  const std::vector<std::string>* factors(const std::string& manifold56) {
    if (const auto f = out.factors.find(manifold56); f != out.factors.end()) return &f->second;
    if (!kept) return nullptr;
    if (const auto f = kept_factors.find(manifold56); f != kept_factors.end()) return &f->second;
    const auto r = kept->database().one("SELECT factors FROM from_56 WHERE row_id = ? AND factors IS NOT NULL", {V(manifold56)});
    if (!r) return nullptr;
    return &(kept_factors[manifold56] = Json::parse(text(*r, "factors")).get<std::vector<std::string>>());
  }
  // a record made here (valid until the next push) or kept before
  ObjectRecord* record(const std::string& object_id) {
    if (const auto a = at.find(object_id); a != at.end()) return &out.records[a->second];
    if (!kept) return nullptr;
    if (const auto f = fetched.find(object_id); f != fetched.end()) return &f->second;
    const auto o = kept->object(object_id);
    if (!o) return nullptr;
    ObjectRecord r;
    r.cls = o->cls;
    r.type = o->type;
    r.factors = o->factors;
    r.labels = o->labels;
    r.grid = o->grid;
    return &(fetched[object_id] = std::move(r));
  }
};
// the rows to map from `select` (a query ending in its WHERE clause): every one, in the order given, or the incremental mapping's (by `id_column`)
std::vector<Row> rows_to_map(const Database& db, const Known& known, const std::string& select, const std::string& id_column, const std::string& order) {
  if (!known.only) return db.all(select + " ORDER BY " + order);
  std::vector<Row> out;
  for (const auto& id : *known.only)
    for (auto& r : db.all(select + " AND " + id_column + " = ?", {V(id)})) out.push_back(std::move(r));
  std::stable_sort(out.begin(), out.end(), [](const Row& a, const Row& b) {
    return std::make_pair(opt_text(a, "created_utc").value_or(""), text(a, "id")) < std::make_pair(opt_text(b, "created_utc").value_or(""), text(b, "id"));
  });
  return out;
}

// the cells a schema-56 `cell` names on each factor ("1,0" on a product; "0*" a dual cell)
std::vector<std::pair<std::int64_t, std::int64_t>> cells_of(const std::string& cell) {
  std::vector<std::pair<std::int64_t, std::int64_t>> out;
  std::stringstream in(cell);
  for (std::string part; std::getline(in, part, ',');) {
    const bool dual = !part.empty() && part.back() == '*';
    out.emplace_back(std::stoll(dual ? part.substr(0, part.size() - 1) : part), dual ? 1 : 0);
  }
  if (out.empty()) out.emplace_back(0, 0);
  return out;
}
// the factors of a schema-56 manifold id as an object's factor rows, with the degrees `cell` gives
std::optional<std::vector<Json>> factor_rows(Known& known, const std::string& manifold56, const std::string& cell) {
  std::vector<std::string> on;
  if (const auto f = known.factors(manifold56)) on = *f;
  else if (const auto i = known.id(manifold56)) on = {*i};
  else return std::nullopt;
  const auto cells = cells_of(cell);
  std::vector<Json> rows;
  for (std::size_t k = 0; k < on.size(); ++k) {
    const auto& c = cells[std::min(k, cells.size() - 1)];
    rows.push_back(Json{{"position", static_cast<std::int64_t>(k)}, {"manifold_id", on[k]}, {"degree", k < cells.size() ? c.first : 0},
                        {"dual", k < cells.size() ? c.second : 0}});
  }
  return rows;
}
using Imported = std::function<ImportSource(const std::string&)>;
using Named = std::function<void(const Row&, const std::string&)>;

// SELECTIONS (§8b): a selection is a threshold on a field, a binary labelling of a grid level's cells, kept as its value side (the field or the function at
// its centres; its centres and extents, or its value set) and recomputed when read. Schema 56's other kinds are not selections:
//   a partition (an atlas, flags, a ladder's level)  an integer field into its LOOKUP TABLE (a points manifold whose points are its codes, named)
//   a tiling (closed-form spans)                     the cells of a level of the line's grid: a points manifold made by the grid (L-S04)
//   a ladder                                         the grid of its manifold (the `grid` row); its levels are partitions
//   a set of kernels                                 a filter bank: its members (a points manifold, named) and its gains, a field on the manifold
//                                                    times the members made by the bank's design (L-M13)
//   a group of member rows                           names only: its members are named "<group>/<member>"
//   a product                                        no object: the joint cells are the product of its factors' parts, which fields name
// A member of a partition is the threshold of its field at its code (L-S05, the selection makers); a point, span, distance or extent is the threshold
// of the distance from its centre at its extent; listed spans are their centres and extents; a members array is a stored pick.
void map_selections(const Database& db, const fs::path& folder, const std::map<std::string, std::string>& library, const Imported& imported,
                    const Named& ref, Known& known) {
  Mapped56& out = known.out;
  std::vector<Row> rows;
  if (!known.only) {
    rows = db.all("SELECT * FROM selection WHERE status = 'complete' ORDER BY created_utc, id");
  } else {   // each selection named, with its family: the set at its root and every member below it
    std::set<std::string> roots;
    for (const auto& id56 : *known.only) {
      std::optional<std::string> at = id56;
      std::string root;
      for (int depth = 0; at && depth < 16; ++depth) {
        const auto r = db.one("SELECT id, member_of_id FROM selection WHERE id = ?", {V(*at)});
        if (!r) break;
        root = text(*r, "id");
        at = opt_text(*r, "member_of_id");
      }
      if (!root.empty()) roots.insert(root);
    }
    for (const auto& root : roots)
      for (auto& r : db.all("WITH RECURSIVE family(id) AS (SELECT ? UNION SELECT s.id FROM selection s JOIN family f ON s.member_of_id = f.id) "
                            "SELECT s.* FROM selection s JOIN family USING (id) WHERE s.status = 'complete'", {V(root)}))
        rows.push_back(std::move(r));
    std::stable_sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
      return std::make_pair(opt_text(a, "created_utc").value_or(""), text(a, "id")) < std::make_pair(opt_text(b, "created_utc").value_or(""), text(b, "id"));
    });
  }
  std::map<std::string, const Row*> by_id;
  std::map<std::string, std::vector<const Row*>> children;   // a set -> its member rows, in member order
  std::set<std::string> products;
  for (const auto& r : rows) by_id[text(r, "id")] = &r;
  std::vector<const Row*> members;
  for (const auto& r : rows) if (const auto m = opt_text(r, "member_of_id"); m && by_id.count(*m)) members.push_back(&r);
  std::stable_sort(members.begin(), members.end(), [](const Row* a, const Row* b) {   // as stored: unnumbered first, then by number, then as written
    return std::make_tuple(number(*a, "member_ordinal").has_value(), number(*a, "member_ordinal").value_or(0), opt_text(*a, "created_utc").value_or(""), text(*a, "id")) <
           std::make_tuple(number(*b, "member_ordinal").has_value(), number(*b, "member_ordinal").value_or(0), opt_text(*b, "created_utc").value_or(""), text(*b, "id"));
  });
  for (const Row* c : members) children[text(*c, "member_of_id")].push_back(c);
  for (const auto& r : rows)
    if (db.one("SELECT 1 FROM selection_factor WHERE selection_id = ? LIMIT 1", {V(text(r, "id"))})) products.insert(text(r, "id"));
  const auto type_of = [&](const std::string& id) { return text(*by_id.at(id), "type"); };
  const auto is_bank = [&](const std::string& id) {
    const auto c = children.find(id);
    return type_of(id) == "set" && c != children.end() && !c->second.empty() &&
           std::all_of(c->second.begin(), c->second.end(), [&](const Row* k) { return text(*k, "type") == "kernel"; });
  };
  const auto is_group = [&](const std::string& id) {
    return type_of(id) == "set" && !opt_text(*by_id.at(id), "array_path") && !products.count(id) && !is_bank(id);
  };
  const auto record_of = [&](const std::string& object_id) { return known.record(object_id); };
  const auto push = [&](ObjectRecord rec) { return known.push(std::move(rec)); };
  const auto keep = [&](const Row& r, const std::string& name, ObjectRecord rec) {
    if (rec.type.is_null()) rec.type = Json::object();
    if (rec.source) rec.source->row_id = text(r, "id");   // an import keeps its row's id
    const std::string id = push(std::move(rec));
    out.ids[text(r, "id")] = id;
    Row named = r;
    named["name"] = name;
    ref(named, id);
    return id;
  };
  std::size_t products_left = 0;
  std::vector<std::pair<int, const Row*>> ordered;   // a set before its members, at any depth
  for (const auto& r : rows) {
    int depth = 0;
    for (auto m = opt_text(r, "member_of_id"); m && by_id.count(*m) && depth < 16; m = opt_text(*by_id.at(*m), "member_of_id")) ++depth;
    ordered.emplace_back(depth, &r);
  }
  std::stable_sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  for (const auto& [depth, row] : ordered) {
    const Row& r = *row;
    const std::string id56 = text(r, "id"), type = text(r, "type");
    const auto member_of = opt_text(r, "member_of_id");
    if (type == "kernel" && member_of && by_id.count(*member_of) && is_bank(*member_of)) continue;   // a bank member: its bank's point
    if (products.count(id56)) { ++products_left; continue; }
    if (type == "set" && is_group(id56)) continue;
    std::string name = text(r, "name");
    if (member_of && by_id.count(*member_of) && (is_group(*member_of) || type_of(*member_of) == "ladder"))
      name = text(*by_id.at(*member_of), "name") + "/" + name;
    const auto manifold56 = opt_text(r, "manifold_id");
    if (!manifold56) { out.notes.push_back(name + ": a position on a space is session state, not stored"); continue; }
    const auto on = factor_rows(known, *manifold56, opt_text(r, "cell").value_or("0"));
    if (!on) { out.notes.push_back(name + ": its manifold is not mapped; left out"); continue; }
    const auto path = opt_text(r, "array_path");
    const Json params56 = parsed(r, "params_json");
    std::map<std::string, std::vector<std::string>> on_inputs{{"on", {}}};
    for (const auto& f : *on) on_inputs["on"].push_back(f["manifold_id"].get<std::string>());

    if (type == "ladder") {   // the grid of its manifold; its levels follow as partitions
      const Json grid = params56.value("grid", Json::object());
      const std::string on_id = on->size() == 1 ? (*on)[0]["manifold_id"].get<std::string>() : std::string();
      ObjectRecord* m = on->size() == 1 ? record_of(on_id) : nullptr;
      if (!m || m->cls != "manifold") { out.notes.push_back(name + ": a ladder off a stored manifold; left out"); continue; }
      const Json laid{{"kind", grid.value("kind", std::string("dyadic"))}, {"depth", grid.value("depth", params56.value("depth", 0))}, {"parameters", grid}};
      if (known.made_here(on_id)) m->grid = laid;
      else out.grids[on_id] = laid;   // on a manifold kept before
      continue;
    }
    if (type == "set" && path) {   // a partition: an integer field into its lookup table
      std::vector<Json> labels;
      const std::int64_t n = number(r, "n_members").value_or(0);
      std::vector<std::int64_t> codes(static_cast<std::size_t>(n));
      for (std::int64_t k = 0; k < n; ++k) codes[static_cast<std::size_t>(k)] = k;
      if (fs::exists(folder / (*path + ".labels") / "zarr.json")) codes = integers(folder, *path + ".labels");
      std::map<std::int64_t, Row> entries;
      if (const auto dictionary = opt_text(r, "dictionary_id"))
        for (const auto& e : db.all("SELECT code, name, color_json FROM dictionary_entry WHERE dictionary_id = ?", {*dictionary})) entries[*number(e, "code")] = e;
      for (std::size_t k = 0; k < codes.size(); ++k) {
        Json label{{"point", static_cast<std::int64_t>(k)}, {"code", codes[k]}};
        const auto e = entries.find(codes[k]);
        label["name"] = e == entries.end() ? std::to_string(codes[k]) : text(e->second, "name");
        if (e != entries.end()) if (const auto c = parsed(e->second, "color_json"); !c.is_null()) label["colour"] = c;
        labels.push_back(label);
      }
      ObjectRecord lookup;   // shared by content: one table for every partition with the same codes and names
      lookup.cls = "manifold";
      lookup.source = classes::lookup_source(labels);
      lookup.type = Json{{"n0", n}};
      lookup.labels = labels;
      const std::string lookup_id = lookup.id();
      if (!record_of(lookup_id)) push(lookup);
      const FolderStore store(folder);
      ObjectRecord map;
      map.cls = "field";
      map.source = imported(*path);
      map.type = Json{{"n_components", 1}, {"unit", ""}, {"values_in", lookup_id}};
      map.factors = *on;
      map.arrays = {Json{{"part", "values"}, {"layout", "dense"}, {"dtype", zarr_dtype(folder, *path)}, {"shape", ArrayReader::open(store, *path).shape()}, {"path", *path}}};
      keep(r, name, map);
      continue;
    }
    if (type == "set" && is_bank(id56)) {   // a filter bank: its members and its gains
      std::vector<Json> labels, kernels;
      std::map<std::int64_t, Row> entries;
      if (const auto dictionary = opt_text(r, "dictionary_id"))
        for (const auto& e : db.all("SELECT code, name, color_json FROM dictionary_entry WHERE dictionary_id = ?", {*dictionary})) entries[*number(e, "code")] = e;
      const auto& members = children.at(id56);
      for (std::size_t k = 0; k < members.size(); ++k) {
        const Row& m = *members[k];
        const std::int64_t code = number(m, "code").value_or(static_cast<std::int64_t>(k));
        const auto e = entries.find(code);
        labels.push_back(Json{{"point", static_cast<std::int64_t>(k)}, {"code", code}, {"name", e == entries.end() ? text(m, "name") : text(e->second, "name")}});
        Json kernel{{"name", text(m, "name")}};
        for (const char* c : {"center"}) if (const auto v = number(m, c)) kernel[c] = *v;
        for (const char* c : {"position", "radius"}) if (const auto v = real(m, c)) kernel[c] = *v;
        for (const char* c : {"unit", "weight_fn"}) if (const auto v = opt_text(m, c)) kernel[c] = *v;
        if (const auto p = parsed(m, "params_json"); !p.is_null()) kernel["params"] = p;
        kernels.push_back(kernel);
      }
      ObjectRecord bank_members;
      bank_members.cls = "manifold";
      bank_members.source = imported(text(r, "name") + "#members");
      bank_members.type = Json{{"n0", static_cast<std::int64_t>(members.size())}};
      bank_members.labels = labels;
      const std::string members_id = push(bank_members);
      ObjectRecord gains;
      gains.cls = "field";
      gains.derivation = Derivation{library.at("L-M13"), on_inputs, Json{{"bank", params56}, {"kernels", kernels}}, "schema 56"};
      gains.output = "gains";
      gains.type = Json{{"value_structure", "ordered_vector_space"}, {"number_system", "real"}, {"n_components", 1}, {"unit", ""}};
      gains.factors = *on;
      gains.factors.push_back(Json{{"position", static_cast<std::int64_t>(on->size())}, {"manifold_id", members_id}, {"degree", 0}, {"dual", 0}});
      keep(r, name, gains);
      out.ids[id56 + "#parts"] = members_id;
      continue;
    }
    if (type == "spans" && params56.contains("tiling")) {   // the cells of a level of the line's grid
      ObjectRecord tiles;
      tiles.cls = "manifold";
      tiles.derivation = Derivation{library.at("L-S04"), on_inputs, Json{{"tiling", params56["tiling"]}, {"end", params56.value("end", Json())}}, "schema 56"};
      tiles.output = "tiles";
      tiles.type = Json{{"n0", params56["tiling"].value("count", 0)}};
      const std::string tiles_id = keep(r, name, tiles);
      out.ids[id56 + "#parts"] = tiles_id;
      continue;
    }
    ObjectRecord rec;   // a selection
    rec.cls = "selection";
    rec.factors = *on;
    rec.type = Json::object();
    if (type == "spans" && params56.contains("spans_path")) {   // events found from data: their [start, stop, code] rows, onset and offset as stored
      const std::string spans = params56["spans_path"].get<std::string>();
      const FolderStore store(folder);
      const auto shape = ArrayReader::open(store, spans).shape();
      rec.source = imported(spans);
      rec.arrays = {Json{{"part", "spans"}, {"layout", "dense"}, {"dtype", zarr_dtype(folder, spans)}, {"shape", shape}, {"path", spans}}};
      ObjectRecord events;   // the events as parts, for what is measured per event
      events.cls = "manifold";
      events.source = imported(spans + "#events");
      events.type = Json{{"n0", shape.empty() ? 0 : static_cast<std::int64_t>(shape[0])}};
      out.ids[id56 + "#parts"] = push(events);
      if (const auto dictionary = opt_text(r, "dictionary_id")) {   // what the codes mean
        std::vector<Json> labels;
        for (const auto& e : db.all("SELECT code, name, color_json FROM dictionary_entry WHERE dictionary_id = ? ORDER BY code", {*dictionary})) {
          Json label{{"point", static_cast<std::int64_t>(labels.size())}, {"code", *number(e, "code")}, {"name", text(e, "name")}};
          if (const auto c = parsed(e, "color_json"); !c.is_null()) label["colour"] = c;
          labels.push_back(label);
        }
        ObjectRecord lookup;
        lookup.cls = "manifold";
        lookup.source = classes::lookup_source(labels);
        lookup.type = Json{{"n0", static_cast<std::int64_t>(labels.size())}};
        lookup.labels = labels;
        const std::string lookup_id = lookup.id();
        if (!record_of(lookup_id)) push(lookup);
        Row named = r;
        named["name"] = name + "/codes";
        ref(named, lookup_id);
      }
    } else if (type == "indices" && path) {   // a stored pick
      const FolderStore store(folder);
      rec.source = imported(*path);
      rec.arrays = {Json{{"part", "members"}, {"layout", "dense"}, {"dtype", zarr_dtype(folder, *path)}, {"shape", ArrayReader::open(store, *path).shape()}, {"path", *path}}};
    } else if (const auto partition = member_of ? known.id(*member_of) : std::nullopt; partition && number(r, "code")) {   // a coded member of a partition: the threshold of its field at its code
      const std::string field = *partition;
      const std::int64_t code = *number(r, "code");
      rec.derivation = Derivation{library.at("L-S05"), {{"field", {field}}}, Json{{"values", Json::array({code})}}, "schema 56"};
      rec.output = "selection";
      const ObjectRecord* f = record_of(field);
      rec.type = Json{{"code", code}};
      if (f && f->type.contains("values_in")) rec.type["lookup"] = f->type["values_in"];
    } else {   // around centres: the threshold of the distance from its centres at its extents
      Json centres = Json::array(), extents = Json::array(), codes = Json::array();
      if (type == "spans") {
        for (const auto& s : db.all("SELECT start, stop, code FROM selection_span WHERE selection_id = ? ORDER BY start", {id56})) {
          const double a = real(s, "start").value_or(0), b = real(s, "stop").value_or(0);
          centres.push_back((a + b) / 2);
          extents.push_back((b - a) / 2);
          codes.push_back(number(s, "code") ? Json(*number(s, "code")) : Json());
        }
      } else if (type == "span") {
        Json lo = Json::array(), hi = Json::array();
        for (const auto& e : db.all("SELECT start, stop FROM selection_extent WHERE selection_id = ? ORDER BY axis", {id56})) {
          const double a = real(e, "start").value_or(0), b = real(e, "stop").value_or(0);
          lo.push_back((a + b) / 2);
          hi.push_back((b - a) / 2);
        }
        centres.push_back(lo);
        extents.push_back(hi);
      } else if (type == "point" || type == "distance") {
        if (const auto c = number(r, "center")) centres.push_back(*c);
        else if (const auto p = real(r, "position")) centres.push_back(*p);
        extents.push_back(real(r, "radius").value_or(0.0));
      } else {
        out.notes.push_back(name + ": a " + type + " selection with nothing to map; left out");
        continue;
      }
      if (centres.empty()) { out.notes.push_back(name + ": a " + type + " selection with no centres; left out"); continue; }
      Json params{{"function", type == "span" ? "box distance" : "distance"}, {"centres", centres}, {"extents", extents}};
      if (const auto u = opt_text(r, "unit")) params["unit"] = *u;
      if (!codes.empty() && std::any_of(codes.begin(), codes.end(), [](const Json& c) { return !c.is_null(); })) params["codes"] = codes;
      rec.derivation = Derivation{library.at("L-S05"), on_inputs, params, "schema 56"};
      rec.output = "selection";
    }
    if (const auto code = number(r, "code"); code && !rec.type.contains("code")) rec.type["code"] = *code;
    keep(r, name, rec);
  }
  if (products_left) out.notes.push_back(std::to_string(products_left) + " products of selections: the joint cells are the product of their factors' parts, no object");
}

// RESULTS PER PART (§8b): a schema-56 measurement is an array [rows, parts, components] on a selection's members; it becomes a field on the parts it
// was measured over: a tiling's tiles, a bank's members, a partition's lookup table, and for a product each factor's parts, the last factor first (the
// flat product code takes the first factor fastest, so this order is the stored one). Its rows are the rows manifold, or the measured field's sensors.
// a selection's parts, in its factors' order: a tiling's tiles, a bank's members, a partition's lookup table, events; false when it has none
bool selection_parts(const Database& db, Known& known, const std::string& id56, std::vector<std::string>& parts) {
  const auto factors = db.all("SELECT factor_selection_id FROM selection_factor WHERE selection_id = ? ORDER BY ordinal", {V(id56)});
  if (!factors.empty()) {
    for (const auto& f : factors) if (!selection_parts(db, known, text(f, "factor_selection_id"), parts)) return false;
    return true;
  }
  if (const auto p = known.id(id56 + "#parts")) { parts.push_back(*p); return true; }
  if (const auto i = known.id(id56)) {   // a partition: its lookup table
    const ObjectRecord* r = known.record(*i);
    if (r && r->cls == "field" && r->type.contains("values_in") && r->type["values_in"].is_string()) { parts.push_back(r->type["values_in"].get<std::string>()); return true; }
  }
  return false;
}
void map_measurements(const Database& db, const fs::path& folder, const Imported& imported, const Named& ref, Known& known) {
  Mapped56& out = known.out;
  const auto parts_of = [&](const std::string& id56, std::vector<std::string>& parts) { return selection_parts(db, known, id56, parts); };
  const FolderStore store(folder);
  std::optional<std::map<std::string, std::vector<std::string>>> products;   // a product manifold that is no object, by its node name -> its factors
  const auto product_named = [&](const std::string& folder_name) -> const std::vector<std::string>* {
    if (!products) {   // shortcut: reads every product's name once (a few rows); a stored folder name per product would make it one lookup
      products.emplace();
      for (const auto& prod : db.all("SELECT id, name FROM manifold WHERE type IN ('product', 'image', 'volume') AND status = 'complete'")) {
        const auto f = known.factors(text(prod, "id"));
        if (!f) continue;
        std::string n = text(prod, "name");
        for (std::size_t k = 0; (k = n.find(" x ", k)) != std::string::npos;) n.replace(k, 3, "_x_");
        std::replace(n.begin(), n.end(), ' ', '_');
        (*products)[n] = *f;
      }
    }
    const auto p = products->find(folder_name);
    return p == products->end() ? nullptr : &p->second;
  };
  std::size_t flat = 0, left = 0;
  const std::string measured = "SELECT sm.*, s.name AS selection_name, s.acquisition_id AS acquisition_id FROM selection_measurement sm "
                               "JOIN selection s ON s.id = sm.selection_id WHERE sm.array_path IS NOT NULL";
  std::vector<Row> rows;
  if (!known.only) rows = db.all(measured + " ORDER BY sm.computed_utc, sm.selection_id, sm.measure");
  else
    for (const auto& id56 : *known.only)
      for (auto& r : db.all(measured + " AND sm.selection_id = ? ORDER BY sm.computed_utc, sm.measure", {V(id56)})) rows.push_back(std::move(r));
  for (const auto& m : rows) {
    // its name says what it measures: <selection>/<measure>, of the field measured, on the rows' manifold (a selection may hold one measure of several
    // fields, or over several manifolds' rows); its id is the measurement's key (selection, measure, field, rows), as the classes address it
    const auto named_row = [&](const char* column, const char* table) -> std::string {
      const auto id = opt_text(m, column);
      if (!id) return {};
      const auto r = db.one(std::string("SELECT name FROM ") + table + " WHERE id = ?", {V(*id)});
      return r ? text(*r, "name") : *id;
    };
    const std::string of_name = named_row("of_field_id", "field"), rows_name = named_row("rows_manifold_id", "manifold");
    const std::string path = text(m, "array_path"),
                      name = text(m, "selection_name") + "/" + text(m, "measure") + (of_name.empty() ? "" : " of " + of_name) + (rows_name.empty() ? "" : " on " + rows_name);
    const std::string key = text(m, "selection_id") + "/" + text(m, "measure") + (opt_text(m, "of_field_id") ? "/" + *opt_text(m, "of_field_id") : std::string()) +
                            (opt_text(m, "rows_manifold_id") ? "/" + *opt_text(m, "rows_manifold_id") : std::string());
    std::vector<std::string> parts;
    if (!parts_of(text(m, "selection_id"), parts)) { ++left; out.notes.push_back(name + ": its selection has no parts object; left out"); continue; }
    const auto shape = ArrayReader::open(store, path).shape();
    std::vector<Json> on;
    if (shape.size() == 3 && shape[0] != 1) {   // rows: the rows manifold, else the measured field's first factor of that size
      std::optional<std::string> rows;
      const auto of_field = opt_text(m, "of_field_id") ? known.id(*opt_text(m, "of_field_id")) : std::nullopt;
      if (const auto r = opt_text(m, "rows_manifold_id") ? known.id(*opt_text(m, "rows_manifold_id")) : std::nullopt) rows = *r;
      else if (const ObjectRecord* f = of_field ? known.record(*of_field) : nullptr) {
        const std::vector<Json> field_factors = f->factors;
        for (const auto& x : field_factors) {
          const std::string on = x["manifold_id"].get<std::string>();
          const ObjectRecord* man = known.record(on);
          if (!rows && man && man->type.value("n0", std::int64_t(-1)) == static_cast<std::int64_t>(shape[0])) rows = on;
        }
      }
      std::vector<std::string> row_factors;
      if (rows) row_factors = {*rows};
      else {
        // rows on a product that is no object (every pair of sensors): the product its folder names, by its factors
        if (const auto p = product_named(fs::path(path).parent_path().filename().string())) row_factors = *p;
        std::int64_t parts_size = 1;   // rows over the parts themselves (region by region)
        for (const auto& p : parts) parts_size *= known.record(p) ? known.record(p)->type.value("n0", std::int64_t(0)) : 0;
        if (row_factors.empty() && static_cast<std::int64_t>(shape[0]) == parts_size) row_factors.assign(parts.rbegin(), parts.rend());
      }
      if (row_factors.empty()) { ++left; out.notes.push_back(name + ": its rows are not a mapped manifold; left out"); continue; }
      for (const auto& f : row_factors) on.push_back(Json{{"position", static_cast<std::int64_t>(on.size())}, {"manifold_id", f}, {"degree", 0}, {"dual", 0}});
    }
    for (auto p = parts.rbegin(); p != parts.rend(); ++p)
      on.push_back(Json{{"position", static_cast<std::int64_t>(on.size())}, {"manifold_id", *p}, {"degree", 0}, {"dual", 0}});
    if (parts.size() > 1) ++flat;
    const std::string dtype = zarr_dtype(folder, path);
    ObjectRecord rec;
    rec.cls = "field";
    rec.source = imported(path);
    rec.source->row_id = key;
    rec.type = Json{{"value_structure", "ordered_vector_space"}, {"number_system", dtype.rfind("complex", 0) == 0 ? "complex" : "real"},
                    {"n_components", shape.empty() ? 1 : static_cast<std::int64_t>(shape.back())}, {"unit", opt_text(m, "unit").value_or("")}};
    if (rec.type["number_system"] == "complex") rec.type["value_structure"] = "vector_space";
    rec.factors = on;
    rec.arrays = {Json{{"part", "values"}, {"layout", "dense"}, {"dtype", dtype}, {"shape", shape}, {"path", path}}};
    const std::string id = known.push(std::move(rec));
    Row named;
    named["name"] = name;
    named["id"] = text(m, "selection_id");   // the row the name comes from: its selection's
    if (const auto a = opt_text(m, "acquisition_id")) named["acquisition_id"] = *a;
    ref(named, id);
  }
  if (flat) out.notes.push_back(std::to_string(flat) + " results on products: stored flat over the parts (first factor fastest), the field's factors last first");
}

// STATISTICS ARE FIELDS (§8f): a schema-56 statistic's values are a field on the product of the spaces its axes are, in the axes' order: the axes are
// the array's axes in C order, and the store lays a field on a product out with factor 0 slowest, so the stored array is read as it is. Each axis is
// a space of the four classes, in this order:
//   a manifold of its size                      that manifold
//   a selection                                 its parts (as a measurement's); a stored pick's members (L-M14, restriction to the selection)
//   a stated part of a manifold (a member list  a Selection of that range (L-S05), once per range, and the field on its members (L-M14)
//     or a first index, of another size)
//   chunks of a line (listed spans)             the tiles of the line's tiling with those spans (the schema-56 tiling when one states them, L-S04)
//   the last axis, named values or as many      the field's channels (its components)
//     as the components
//   listed values                               a line when regularly spaced (origin, spacing, count, unit), else points named by the values
//   an index (no values)                        an index line (origin 0, spacing 1), one per axis name and size
//   a manifold the package does not hold        nothing to put it on: the statistic is left out with a note
// An axis of size 1 drops out. The statistic is kept only when its axes' sizes times its components are the array's elements. Each space made is
// content-keyed (its source or its derivation is its content), so equal axes are one object, named "<statistic>/<axis>". The field stays imported:
// what its row said of how it was made is its import_source's `made_as`.
void map_statistics(const Database& db, const fs::path& folder, const std::map<std::string, std::string>& library, const Imported& imported,
                    const Named& ref, Known& known) {
  Mapped56& out = known.out;
  if (!db.one("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'statistic'")) return;   // a package made before the table
  const FolderStore store(folder);
  std::set<std::pair<std::string, std::string>> given;   // the names given so far in this mapping (scope's acquisition, name)
  for (const auto& [scope, n, id] : out.refs) given.emplace(scope.acquisition_id, n);
  const auto store_id = [&](const Row& r, const std::string& c) -> Json {
    const auto id56 = opt_text(r, c);
    const auto id = id56 ? known.id(*id56) : std::nullopt;
    return id ? Json(*id) : Json(nullptr);
  };
  // the spaces an axis is, each content-keyed: a made object's id is its derivation, an imported one's its source
  const auto members_of = [&](const std::string& selection, std::int64_t n, bool line) {   // a selection's members as points (L-M14)
    ObjectRecord parts;
    parts.cls = "manifold";
    parts.derivation = Derivation{library.at("L-M14"), {{"selection", {selection}}}, Json::object(), "schema 56"};
    parts.output = "members";
    parts.type = Json{{"n0", n}};
    if (line) parts.type["n1"] = std::max<std::int64_t>(n - 1, 0);
    return known.push(std::move(parts));
  };
  const auto range_of = [&](const std::string& manifold, std::int64_t first, std::int64_t count) {   // consecutive points of a manifold (L-S05)
    ObjectRecord sel;
    sel.cls = "selection";
    sel.derivation = Derivation{library.at("L-S05"), {{"on", {manifold}}}, Json{{"function", "index range"}, {"first", first}, {"count", count}}, "schema 56"};
    sel.output = "selection";
    sel.factors = {Json{{"position", 0}, {"manifold_id", manifold}, {"degree", 0}, {"dual", 0}}};
    return known.push(std::move(sel));
  };
  const auto line_of = [&](double origin, double spacing, std::int64_t n, const std::string& unit, const std::string& what) {   // and its positions
    ObjectRecord line;
    line.cls = "manifold";
    line.source = imported(what + " " + Json{origin, spacing, n, unit}.dump());
    line.type = Json{{"n0", n}, {"n1", std::max<std::int64_t>(n - 1, 0)}};
    const std::string id = known.push(std::move(line));
    ObjectRecord pos;
    pos.cls = "field";
    pos.derivation = Derivation{library.at("L-M23"), {{"on", {id}}}, Json{{"type", "regular grid"}, {"origin", origin}, {"spacing", spacing}, {"unit", unit}}, "schema 56"};
    pos.output = "positions";
    pos.type = Json{{"value_structure", "torsor"}, {"number_system", "real"}, {"unit", unit}};
    pos.factors = {Json{{"position", 0}, {"manifold_id", id}, {"degree", 0}}};
    pos.arrays = {Json{{"part", "values"}, {"layout", "analytic"}, {"shape", {n}}}};
    known.push(std::move(pos));
    return id;
  };
  const auto points_of = [&](const Json& values) {   // points named by their values
    // shortcut: the values are the points' names (JSON text unless a string), no positions field; a numeric positions array when one is needed
    ObjectRecord points;
    points.cls = "manifold";
    points.source = imported("listed values " + sha256_hex(canonical_json(values)));
    points.type = Json{{"n0", static_cast<std::int64_t>(values.size())}};
    for (std::size_t j = 0; j < values.size(); ++j)
      points.labels.push_back(Json{{"point", static_cast<std::int64_t>(j)}, {"name", values[j].is_string() ? values[j].get<std::string>() : values[j].dump()}});
    return known.push(std::move(points));
  };
  const auto chunks_of = [&](const Json& values) -> std::optional<std::string> {   // the tiles of a line, as its schema-56 tiling states them or made
    const Json& m56 = values[0]["manifold_id"];
    for (const auto& v : values) if (v["manifold_id"] != m56) return std::nullopt;
    const auto line = m56.is_string() ? known.id(m56.get<std::string>()) : std::nullopt;
    if (!line) return std::nullopt;
    const double origin = values[0]["span"][0].get<double>(), width = values[0]["span"][1].get<double>() - origin;
    const double hop = values.size() > 1 ? values[1]["span"][0].get<double>() - origin : width, end = values.back()["span"][1].get<double>();
    const auto near = [](double x, double y) { return std::abs(x - y) <= 1e-9 * std::max(1.0, std::abs(y)); };
    const std::int64_t count = static_cast<std::int64_t>(values.size());
    for (const auto& t : db.all("SELECT id, params_json FROM selection WHERE manifold_id = ? AND type = 'spans' AND status = 'complete'", {V(m56.get<std::string>())})) {
      const Json p = parsed(t, "params_json");
      if (!p.contains("tiling")) continue;
      const Json& g = p["tiling"];
      if (g.value("count", std::int64_t(-1)) == count && near(g.value("origin", 0.0), origin) && near(g.value("width", 0.0), width) && near(g.value("hop", 0.0), hop) &&
          (!p.contains("end") || !p["end"].is_number() || near(p["end"].get<double>(), end)))
        if (const auto tiles = known.id(text(t, "id") + "#parts")) return tiles;
    }
    ObjectRecord tiles;
    tiles.cls = "manifold";
    tiles.derivation = Derivation{library.at("L-S04"), {{"on", {*line}}},
                                  Json{{"tiling", Json{{"origin", origin}, {"width", width}, {"hop", hop}, {"count", count}}}, {"end", end}}, "schema 56"};
    tiles.output = "tiles";
    tiles.type = Json{{"n0", count}};
    return known.push(std::move(tiles));
  };
  for (const auto& r : rows_to_map(db, known, "SELECT * FROM statistic WHERE status = 'complete' AND path IS NOT NULL", "id", "created_utc, id")) {
    const std::string name = text(r, "name"), path = text(r, "path");
    const Json axes = parsed(r, "axes_json");
    std::vector<Json> on;
    std::vector<std::pair<std::string, std::string>> axis_names;   // (axis name, space) of the spaces made for it, named after the field
    std::int64_t components = number(r, "n_components").value_or(1), elements = components;
    Json component_names;
    std::string unplaced;
    for (std::size_t k = 0; k < axes.size(); ++k) {
      const Json& a = axes[k];
      const std::int64_t size = a.value("size", std::int64_t(1));
      const std::string axis = a.value("name", std::string("?"));
      const auto leave = [&](const std::string& why) { unplaced += (unplaced.empty() ? "" : ", ") + axis + " (" + why + ")"; };
      const auto factor = [&](const std::string& space) {
        on.push_back(Json{{"position", static_cast<std::int64_t>(on.size())}, {"manifold_id", space}, {"degree", 0}, {"dual", 0}});
      };
      const auto made = [&](const std::string& space) { factor(space); axis_names.emplace_back(axis, space); elements *= size; };
      const Json values = a.contains("values") && a["values"].is_array() ? a["values"] : Json();
      if (a.contains("selection_id") && a["selection_id"].is_string()) {   // a selection: its parts, else a stored pick's members
        const std::string sel56 = a["selection_id"].get<std::string>();
        std::vector<std::string> parts;
        std::int64_t n = 1;
        if (selection_parts(db, known, sel56, parts)) {
          for (const auto& p : parts) n *= known.record(p) ? known.record(p)->type.value("n0", std::int64_t(0)) : 0;
          if (n != size) { leave("its selection's parts are not its size"); continue; }
          for (auto p = parts.rbegin(); p != parts.rend(); ++p) factor(*p);   // a product's flat code takes the first factor fastest
          elements *= size;
        } else if (const auto s = known.id(sel56); s && known.record(*s) && known.record(*s)->cls == "selection") {
          made(members_of(*s, size, false));
        } else {
          leave("its selection is not mapped");
        }
        continue;
      }
      if (a.contains("manifold_id") && a["manifold_id"].is_string()) {
        const std::string m56 = a["manifold_id"].get<std::string>();
        const auto m = known.id(m56);
        const ObjectRecord* mr = m ? known.record(*m) : nullptr;
        if (!mr) { leave(db.one("SELECT 1 FROM manifold WHERE id = ?", {V(m56)}) ? "its manifold is not mapped" : "its manifold is not in the package"); continue; }
        if (mr->type.value("n0", std::int64_t(-1)) == size) { factor(*m); elements *= size; continue; }
        if (size == 1) continue;   // one point of it: no axis
        // a part of the manifold the row states: a member list of consecutive points, or a first point
        std::optional<std::int64_t> first;
        if (a.contains("members") && a["members"].is_array() && static_cast<std::int64_t>(a["members"].size()) == size && size > 0) {
          const Json& members = a["members"];
          bool consecutive = true;
          for (std::size_t j = 0; j < members.size() && consecutive; ++j)
            consecutive = members[j].is_number_integer() && members[j].get<std::int64_t>() == members[0].get<std::int64_t>() + static_cast<std::int64_t>(j);
          if (!consecutive) { leave("its stated members are not consecutive points of its manifold"); continue; }
          first = members[0].get<std::int64_t>();
        } else {
          for (const char* c : {"first", "offset"}) if (!first && a.contains(c) && a[c].is_number_integer()) first = a[c].get<std::int64_t>();
        }
        if (!first) { leave("its size is not its manifold's and the row does not state which part"); continue; }
        if (*first < 0 || *first + size > mr->type.value("n0", std::int64_t(0))) { leave("its stated part is outside its manifold"); continue; }
        const bool line = mr->type.contains("n1") && !mr->type.contains("n2");
        made(members_of(range_of(*m, *first, size), size, line));
        continue;
      }
      if (size == 1) continue;
      if (values.is_array() && !values.empty() && std::all_of(values.begin(), values.end(), [](const Json& v) {
            return v.is_object() && v.contains("span") && v["span"].is_array() && v["span"].size() == 2 && v.contains("manifold_id");
          })) {   // chunks: the tiles of the line they tile
        if (const auto tiles = chunks_of(values)) made(*tiles);
        else leave("its chunks are not on one mapped line");
        continue;
      }
      const bool named_values = values.is_array() && std::all_of(values.begin(), values.end(), [](const Json& v) { return v.is_string(); });
      if (k + 1 == axes.size() && ((named_values && components == 1) || size == components)) {   // the field's channels
        if (named_values) component_names = values;
        if (components != size) { elements *= size; components = size; }
        continue;
      }
      if (values.is_array() && static_cast<std::int64_t>(values.size()) != size) { leave("its listed values are not its size"); continue; }
      const bool numbers = values.is_array() && std::all_of(values.begin(), values.end(), [](const Json& v) { return v.is_number(); });
      const auto regular = [&]() -> std::optional<std::pair<double, double>> {   // origin and spacing of evenly spaced values
        if (a.contains("origin") && a.contains("spacing") && a["origin"].is_number() && a["spacing"].is_number()) return std::make_pair(a["origin"].get<double>(), a["spacing"].get<double>());
        if (!numbers) return std::nullopt;
        const double o = values[0].get<double>(), d = values[1].get<double>() - o;
        for (std::size_t j = 2; j < values.size(); ++j)
          if (std::abs(values[j].get<double>() - (o + d * static_cast<double>(j))) > 1e-9 * std::max(1.0, std::abs(values[j].get<double>()))) return std::nullopt;
        return std::make_pair(o, d);
      }();
      if (regular) made(line_of(regular->first, regular->second, size, a.value("unit", std::string()), "line"));
      else if (values.is_array()) made(points_of(values));
      else made(line_of(0, 1, size, "", "index line " + axis));
    }
    if (!unplaced.empty()) { out.notes.push_back(name + ": a statistic with axes that are no space (" + unplaced + "); left out"); continue; }
    if (on.empty()) { out.notes.push_back(name + ": a statistic with no axis on a space; left out"); continue; }
    const auto shape = ArrayReader::open(store, path).shape();
    std::int64_t held = 1;
    for (const auto n : shape) held *= n;
    if (held != elements) {
      out.notes.push_back(name + ": a statistic whose array (" + Json(shape).dump() + ") is not its axes' manifolds times its components; left out");
      continue;
    }
    const std::string dtype = zarr_dtype(folder, path);
    ObjectRecord rec;
    rec.cls = "field";
    rec.source = imported(path);
    rec.source->made_as = Json{{"measure", text(r, "measure")}, {"method", text(r, "method")}, {"description", opt_text(r, "description") ? Json(*opt_text(r, "description")) : Json(nullptr)},
                               {"of_field", store_id(r, "of_field_id")}, {"of_statistic", store_id(r, "of_statistic_id")}, {"over", store_id(r, "partition_selection_id")},
                               {"span", parsed(r, "span_json")}, {"n_members", number(r, "n_members") ? Json(*number(r, "n_members")) : Json(nullptr)},
                               {"members_skipped", number(r, "members_skipped") ? Json(*number(r, "members_skipped")) : Json(nullptr)},
                               {"dof", real(r, "dof") ? Json(*real(r, "dof")) : Json(nullptr)}, {"scaling", parsed(r, "scaling_json")},
                               {"options", parsed(r, "options_json")}, {"producer", parsed(r, "producer_json")}};
    if (!component_names.is_null()) rec.source->made_as["components"] = component_names;
    Json t{{"unit", opt_text(r, "unit").value_or("")}};
    value_type_into(t, opt_text(r, "value_type").value_or("scalar"), components);
    if (dtype.rfind("complex", 0) == 0) {
      t["number_system"] = "complex";
      if (t["value_structure"] == "ordered_vector_space") t["value_structure"] = "vector_space";
    }
    rec.type = t;
    rec.factors = on;
    rec.arrays = {Json{{"part", "values"}, {"layout", "dense"}, {"dtype", dtype}, {"shape", shape}, {"path", path}}};
    rec.source->row_id = text(r, "id");
    const std::string id = out.ids[text(r, "id")] = known.push(std::move(rec));
    // schema 56 keeps names per class: a statistic named as another object of its scope (a manifold) leaves that name where it is
    const std::string acquisition = opt_text(r, "acquisition_id").value_or("");
    const auto kept_as = known.kept ? known.kept->resolve(RefScope{out.subject_id, acquisition}, name) : std::nullopt;
    if (given.count({acquisition, name}) || (kept_as && *kept_as != id)) {
      out.notes.push_back(name + ": a statistic named as another object; named '" + name + " (statistic)'");
      Row renamed = r;
      renamed["name"] = name + " (statistic)";
      ref(renamed, id);
    } else {
      ref(r, id);
    }
    for (const auto& [axis, space] : axis_names) {   // each space made for an axis, named by it
      out.refs.emplace_back(RefScope{out.subject_id, acquisition}, name + "/" + axis, space);
      out.ref_rows.push_back(text(r, "id"));
    }
  }
}

// OPERATORS (§8a): a stored matrix is an import of a linear operator; one stated by its method (analytic) is made by the library's operator for its
// kind from the manifold it acts on. Its two ends, x (in) and y (out), are its in_ and out_ columns. The kind names its library row where one exists.
void map_operators(const Database& db, const fs::path& folder, const std::map<std::string, std::string>& library, const Imported& imported,
                   const Named& ref, Known& known) {
  Mapped56& out = known.out;
  static const std::map<std::string, std::string> kinds{
      {"hodge star", "L-H01"}, {"eigenvectors", "L-B05"}, {"analysis", "L-B05"}, {"inverse kernel", "L-M16"}, {"inverse remainder", "L-M16"},
      {"inverse source factor", "L-M16"}, {"whitener", "L-E11"}, {"forward", "L-M17"}, {"projector", "L-E11"}, {"ctf compensation", "L-E11"},
      {"registration", "L-M19"}, {"gradient", "L-D07"}, {"transform", "L-M23"}, {"transition", "L-M23"}, {"coil weights", "L-M23"},
      {"fibre ends", "L-M23"}, {"flow mode factors", "L-M18"}, {"source_pair_current", "L-M18"}, {"source_pair_power", "L-M18"},
      {"source_pair_standing", "L-M18"}};
  bool dropped = false;
  for (const auto& r : rows_to_map(db, known, "SELECT * FROM operator WHERE status = 'complete'", "id", "created_utc, id")) {
    const std::string kind = text(r, "kind"), layout = opt_text(r, "layout").value_or("dense");
    std::string library_id = kinds.count(kind) ? kinds.at(kind) : "";
    const auto from_cells = cells_of(opt_text(r, "from_cell").value_or("0")), to_cells = cells_of(opt_text(r, "to_cell").value_or("0"));
    if (kind == "exterior derivative") library_id = from_cells[0].first == 0 ? "L-D01" : "L-D02";
    ObjectRecord rec;
    rec.cls = "operator";
    Json t{{"form", kind}, {"linearity", "linear"}};   // every schema-56 operator is a matrix: linear
    if (!library_id.empty()) {
      t["library_id"] = library_id;   // what it is: the declaration's (family, toolbox, maths), read through the view
    } else {
      out.notes.push_back(text(r, "name") + ": kind '" + kind + "' has no library row");
    }
    // schema 56's from_ and to_ columns are the object's in_ and out_ ends
    const auto end = [&](const std::string& prefix56, const std::string& prefix, const std::vector<std::pair<std::int64_t, std::int64_t>>& cells) {
      t[prefix + "_degree"] = cells[0].first;
      t[prefix + "_dual"] = cells[0].second;
      if (const auto m = opt_text(r, prefix56 + "_manifold_id")) if (const auto id = known.id(*m)) t[prefix + "_manifold_id"] = *id;
      if (const auto vt = opt_text(r, prefix56 + "_value_type")) {
        Json coefficients;
        value_type_into(coefficients, *vt, 1);
        t[prefix + "_value_structure"] = coefficients["value_structure"];
      }
    };
    end("from", "in", from_cells);
    end("to", "out", to_cells);
    rec.type = t;
    const std::vector<std::int64_t> shape{number(r, "n_rows").value_or(0), number(r, "n_cols").value_or(0)};
    const auto path = opt_text(r, "path");
    if (layout == "analytic" || !path) {
      if (library_id.empty() || !library.count(library_id)) { out.notes.push_back(text(r, "name") + ": an analytic operator with no library row; left out"); continue; }
      Json params{{"type", kind}, {"from_cell", opt_text(r, "from_cell").value_or("0")}, {"to_cell", opt_text(r, "to_cell").value_or("0")}};
      if (const auto m = opt_text(r, "method")) params["method"] = *m;
      if (const auto p = parsed(r, "params_json"); !p.is_null()) params["params"] = p;
      std::map<std::string, std::vector<std::string>> inputs;
      for (const char* end56 : {"from_manifold_id", "to_manifold_id"})
        if (const auto m = opt_text(r, end56)) if (const auto id = known.id(*m)) inputs[end56 == std::string("from_manifold_id") ? "from" : "to"] = {*id};
      rec.derivation = Derivation{library.at(library_id), inputs, params, "schema 56"};
      rec.output = "operator";
      rec.arrays = {Json{{"part", "values"}, {"layout", "analytic"}, {"shape", shape}}};
    } else {
      rec.source = imported(*path);
      if (layout == "csr" || layout == "csc") {
        for (const char* part : {"data", "indices", "indptr"}) {
          const std::string p = *path + "/" + part;
          const FolderStore store(folder);
          rec.arrays.push_back(Json{{"part", part}, {"layout", layout}, {"dtype", zarr_dtype(folder, p)}, {"shape", ArrayReader::open(store, p).shape()},
                                    {"path", p}, {"nnz", number(r, "nnz").value_or(0)}});
        }
      } else {
        const FolderStore store(folder);
        rec.arrays = {Json{{"part", "values"}, {"layout", "dense"}, {"dtype", zarr_dtype(folder, *path)}, {"shape", ArrayReader::open(store, *path).shape()}, {"path", *path}}};
      }
      dropped = dropped || opt_text(r, "method") || opt_text(r, "params_json");
    }
    if (rec.source) rec.source->row_id = text(r, "id");
    out.ids[text(r, "id")] = known.push(rec);
    ref(r, rec.id());
  }
  if (dropped) out.notes.push_back("stored operators: method and parameters are not kept (the matrix is the operator; a derivation records how one is made)");
}
void map_56(const Database& db, const fs::path& folder, Known& known) {
  Mapped56& out = known.out;
  // the package's own subject (its record names it; a registration also holds its templates' subjects, anchored)
  if (const auto meta = db.one("SELECT value FROM meta WHERE key = 'package_json'")) out.subject_id = PackageRecord::from_json(Json::parse(text(*meta, "value"))).subject_id;
  if (out.subject_id.empty()) {
    const auto subject = db.one("SELECT id FROM subject LIMIT 1");
    if (!subject) throw Error(code::not_found, folder.string() + ": no subject row");
    out.subject_id = text(*subject, "id");
  }
  // AN IMPORT IS ITS NODE: its path and the time its row was written (the row that owns the path: the path itself, else its nearest folder), never the
  // package's state, so a later write to the package leaves every other object's id as it was. A content-named source (a lookup table) has no row.
  std::map<std::string, std::optional<std::string>> written;   // a path -> when the row owning it was written, looked up once (one indexed read a table)
  const auto written_at = [&](const std::string& path) -> std::optional<std::string> {
    if (const auto w = written.find(path); w != written.end()) return w->second;
    std::optional<std::string> t;
    for (const char* table : {"manifold", "field", "selection", "operator"}) {
      const std::string when = std::string(table) == "manifold" ? "coalesce(modified_utc, created_utc)" : "created_utc";
      if (const auto r = db.one("SELECT " + when + " AS t FROM " + table + " WHERE subject_id = ? AND path = ?", {V(out.subject_id), V(path)})) {
        t = opt_text(*r, "t").value_or("");
        break;
      }
    }
    return written[path] = t;
  };
  const auto imported = [&](const std::string& path) {
    std::string key = path.substr(0, path.find('#'));
    for (;;) {
      if (const auto t = written_at(key)) return ImportSource{path, 0, 0, "schema 56", "store 1 " + *t};
      const auto slash = key.rfind('/');
      if (slash == std::string::npos) return ImportSource{path, 0, 0, "schema 56", "store 1"};
      key.resize(slash);
    }
  };
  const auto ref = [&](const Row& r, const std::string& id) {
    if (const auto name = opt_text(r, "name"); name && !name->empty()) {
      out.refs.emplace_back(RefScope{out.subject_id, opt_text(r, "acquisition_id").value_or("")}, *name, id);
      out.ref_rows.push_back(opt_text(r, "id").value_or(""));
    }
  };

  // coordinate systems: a FRAME (axes, stored or known by its name, or a transition to another) is a rank-0 manifold of its axes; any other is only a
  // line's coordinate, whose unit its positions field carries
  const auto is_frame = [](const Row& c) {
    const std::string name = text(c, "name");
    return opt_text(c, "axes") || known_axes(name) || name == "freesurfer" || name.rfind("voxel:", 0) == 0 ||
           opt_text(c, "transition") == std::optional<std::string>("operator");   // identity and power transitions are a line's coordinates
  };
  const auto unit_of = [&](const std::string& cs56) -> std::optional<std::string> {   // a coordinate system that is not a frame: its unit
    const auto c = db.one("SELECT * FROM coordinate_system WHERE id = ?", {V(cs56)});
    if (!c || is_frame(*c)) return std::nullopt;
    return opt_text(*c, "unit").value_or("");
  };
  for (const auto& c : rows_to_map(db, known, "SELECT * FROM coordinate_system WHERE 1", "id", "id")) {
    if (!is_frame(c)) continue;
    ObjectRecord rec;
    rec.cls = "manifold";
    rec.source = imported("coordinate system " + text(c, "name"));
    rec.type = Json{{"n0", opt_text(c, "axes") ? 3 : 1}};
    rec.source->row_id = text(c, "id");
    out.ids[text(c, "id")] = known.push(rec);
  }
  // the library's operators' objects, by their row id (a store keeps one when an object made by it is kept)
  std::map<std::string, std::string> library;
  for (const auto& op : operations_library().operations) {
    const std::string lid = op.at("library_id").get<std::string>();
    library[lid] = library_operator(lid).id();
  }
  const std::string grid_id = library.at("L-M23");   // a regular grid's positions: point sampling and positions

  // manifolds; products and images are not objects: their factors are kept for the fields on them
  const auto manifolds = rows_to_map(db, known, "SELECT m.*, t.closed AS closed, g.form AS geometry_form, g.positions_path AS positions_path, "
                                     "g.coordinate_system_id AS coordinate_system_id FROM manifold m LEFT JOIN topology t ON t.id = m.topology_id "
                                     "LEFT JOIN geometry g ON g.id = m.geometry_id WHERE m.status = 'complete'", "m.id", "m.created_utc, m.id");
  std::vector<const Row*> later;   // products and images, after their factors
  // ANCHORED rows: another package's own rows copied in to be named here (a registration's templates); their arrays stay in that package, their home
  const bool anchors = db.one("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'anchor_row'").has_value();
  const auto home_of = [&](const std::string& table, const std::string& id56) -> std::optional<std::string> {
    if (!anchors) return std::nullopt;
    const auto a = db.one("SELECT from_subject_id FROM anchor_row WHERE table_name = ? AND row_id = ?", {V(table), V(id56)});
    return a ? std::optional<std::string>(text(*a, "from_subject_id")) : std::nullopt;
  };
  for (const auto& m : manifolds) {
    const std::string type = text(m, "type"), id56 = text(m, "id");
    if (type == "product" || type == "image" || type == "volume") { later.push_back(&m); continue; }
    const auto home = home_of("manifold", id56);   // kept here as its home's object: its counts from the row, its arrays and positions its home's
    ObjectRecord rec;
    rec.cls = "manifold";
    rec.source = imported(text(m, "path"));
    if (home) rec.home = *home;
    const std::int64_t n0 = number(m, "n_vertices").value_or(0);
    Json t{{"n0", n0}};
    const bool closed = number(m, "closed").value_or(0) == 1;
    if (type == "line" || type == "curve" || type == "graph")
      t["n1"] = number(m, "n_edges").value_or(type == "graph" ? 0 : (closed ? n0 : std::max<std::int64_t>(n0 - 1, 0)));
    if (type == "surface" || type == "tetrahedral") {
      const auto faces = db.one("SELECT c.path FROM topology_cell c JOIN manifold m ON m.topology_id = c.topology_id WHERE m.id = ? AND c.rank = 2", {id56});
      std::int64_t nf = number(m, "n_faces").value_or(-1), ne = number(m, "n_edges").value_or(-1);
      if (nf < 0 && faces && !home) nf = cell_rows(folder, text(*faces, "path"));
      if (ne < 0 && faces && !home) ne = edges_of_faces(folder, text(*faces, "path"));
      if ((nf < 0 || ne < 0) && home) { out.notes.push_back(text(m, "path") + ": anchored from another package with no counts in its row; kept by its home"); continue; }
      if (nf < 0 || ne < 0) throw Error(code::invalid_argument, text(m, "path") + ": a surface with no face array and no stated counts");
      t["n1"] = ne;
      t["n2"] = nf;
    }
    if (type == "tetrahedral") t["n3"] = number(m, "n_volumes").value_or(0);
    rec.type = t;
    // its cells as vertex lists (`cells_1` edges, `cells_2` faces, `cells_3` volumes), from which the boundary maps are made; a path or a cycle stores none
    for (const auto& c : home ? std::vector<Row>{} : db.all("SELECT c.rank, c.path FROM topology_cell c JOIN manifold m ON m.topology_id = c.topology_id WHERE m.id = ? ORDER BY c.rank", {id56})) {
      const FolderStore store(folder);
      const ArrayReader cells = ArrayReader::open(store, text(c, "path"));
      rec.arrays.push_back(Json{{"part", "cells_" + std::to_string(number(c, "rank").value_or(0))}, {"layout", "dense"}, {"dtype", zarr_dtype(folder, text(c, "path"))},
                                {"shape", cells.shape()}, {"path", text(c, "path")}});
    }
    // ONE MANIFOLD PER CONTENT: a manifold equal to one mapped before (its counts, its frame or unit, its positions' and cells' bytes, or its regular
    // grid) is that object, named twice; so is its positions field. Its key is a row of from_56 ("content <key>"), so a writer's later mapping finds
    // the object kept before by one indexed read. A manifold with no geometry is not compared (nothing says two such are the same space).
    const auto cs = opt_text(m, "coordinate_system_id");
    const auto ladders = [&](const std::string& row) {   // a ladder laid on it is its grid (mapped with the selections): two manifolds with different grids are not one
      std::string k;
      for (const auto& l : db.all("SELECT params_json FROM selection WHERE manifold_id = ? AND type = 'ladder' AND status = 'complete' ORDER BY id", {V(row)}))
        k += "|ladder " + opt_text(l, "params_json").value_or("");
      return k;
    };
    std::optional<std::string> content;
    if (!home) {
      const FolderStore store(folder);
      const auto bytes_of = [&](const std::string& path) {
        const ArrayReader a = ArrayReader::open(store, path);
        const std::vector<std::int64_t> start(a.shape().size(), 0);
        const std::vector<std::uint8_t> b = a.read(start, a.shape());
        return zarr_dtype(folder, path) + Json(a.shape()).dump() + sha256_hex(std::string(b.begin(), b.end()));
      };
      std::string key = rec.type.dump() + "|" + (cs ? known.id(*cs).value_or(unit_of(*cs).value_or("")) : std::string()) + "|";
      if (opt_text(m, "geometry_form") == std::optional<std::string>("stored")) {
        key += bytes_of(text(m, "positions_path"));
        for (const auto& a : rec.arrays) key += "|" + a["part"].get<std::string>() + bytes_of(a["path"].get<std::string>());
        key += ladders(id56);
        content = "content " + sha256_hex(key);
      } else if (opt_text(m, "geometry_form") == std::optional<std::string>("closed_form")) {
        if (const auto d = db.one("SELECT origin, spacing, unit FROM geometry_dimension WHERE geometry_id = ? ORDER BY ordinal LIMIT 1", {text(m, "geometry_id")}))
          content = "content " + sha256_hex(key + ladders(id56) + "grid " + Json{real(*d, "origin").value_or(0), real(*d, "spacing").value_or(1), opt_text(*d, "unit").value_or("")}.dump());
      }
    }
    if (const auto same = content ? known.id(*content) : std::nullopt) {
      out.ids[id56] = *same;
      ref(m, *same);
      if (const auto pos = known.id(*content + " positions")) {
        out.refs.emplace_back(RefScope{out.subject_id, ""}, text(m, "name") + " positions", *pos);
        out.ref_rows.push_back(id56);
      }
      continue;
    }
    if (rec.source) rec.source->row_id = id56;
    const std::string id = out.ids[id56] = known.push(rec);
    if (content) out.ids[*content] = id;
    ref(m, id);
    if (home) continue;

    // its geometry: stored positions, or a regular grid made from origin and spacing
    if (opt_text(m, "geometry_form") == std::optional<std::string>("stored")) {
      const std::string path = text(m, "positions_path");
      ObjectRecord pos;
      pos.cls = "field";
      pos.source = imported(path);
      pos.type = Json{{"value_structure", "torsor"}, {"number_system", "real"}, {"n_components", 3}};
      if (const auto frame = cs ? known.id(*cs) : std::nullopt) pos.type["coordinate_system"] = *frame;
      else if (const auto unit = cs ? unit_of(*cs) : std::nullopt; unit && !unit->empty()) pos.type["unit"] = *unit;
      // the positions carry their frame's length unit, whether the frame is an object or only a line's coordinate: no caller states it again (#398)
      if (cs && !pos.type.contains("unit"))
        if (const auto c = db.one("SELECT unit FROM coordinate_system WHERE id = ?", {V(*cs)}))
          if (const auto u = opt_text(*c, "unit"); u && !u->empty()) pos.type["unit"] = *u;
      pos.factors = {Json{{"position", 0}, {"manifold_id", id}, {"degree", 0}}};
      pos.arrays = {Json{{"part", "values"}, {"layout", "dense"}, {"dtype", zarr_dtype(folder, path)}, {"shape", {n0, 3}}, {"path", path}}};
      const std::string pos_id = known.push(pos);
      if (content) out.ids[*content + " positions"] = pos_id;
      { out.refs.emplace_back(RefScope{out.subject_id, ""}, text(m, "name") + " positions", pos_id); out.ref_rows.push_back(id56); }
    } else if (opt_text(m, "geometry_form") == std::optional<std::string>("closed_form")) {
      const auto d = db.one("SELECT * FROM geometry_dimension WHERE geometry_id = ? ORDER BY ordinal LIMIT 1", {text(m, "geometry_id")});
      if (d) {
        std::string unit = opt_text(*d, "unit").value_or("");
        if (unit.empty() && cs) unit = unit_of(*cs).value_or("");
        ObjectRecord pos;
        pos.cls = "field";
        pos.derivation = Derivation{grid_id, {{"on", {id}}}, Json{{"type", "regular grid"}, {"origin", real(*d, "origin").value_or(0)},
                                                                    {"spacing", real(*d, "spacing").value_or(1)}, {"unit", unit}}, "schema 56"};
        pos.output = "positions";
        pos.type = Json{{"value_structure", "torsor"}, {"number_system", "real"}, {"unit", unit}};
        pos.factors = {Json{{"position", 0}, {"manifold_id", id}, {"degree", 0}}};
        pos.arrays = {Json{{"part", "values"}, {"layout", "analytic"}, {"shape", {n0}}}};
        const std::string pos_id = known.push(pos);
        if (content) out.ids[*content + " positions"] = pos_id;
        { out.refs.emplace_back(RefScope{out.subject_id, ""}, text(m, "name") + " positions", pos_id); out.ref_rows.push_back(id56); }
      }
    }
  }
  for (const Row* m : later) {
    std::vector<std::string> f;
    for (const auto& d : db.all("SELECT * FROM geometry_dimension WHERE geometry_id = ? ORDER BY ordinal", {text(*m, "geometry_id")})) {
      if (const auto mid = opt_text(d, "manifold_id") ? known.id(*opt_text(d, "manifold_id")) : std::nullopt) { f.push_back(*mid); continue; }
      // an image's axis with no manifold of its own: a line made for it
      ObjectRecord axis;
      axis.cls = "manifold";
      axis.source = imported(text(*m, "path") + "#axis" + std::to_string(number(d, "ordinal").value_or(0)));
      const std::int64_t n = number(d, "n_vertices").value_or(0);
      axis.type = Json{{"n0", n}, {"n1", std::max<std::int64_t>(n - 1, 0)}};
      f.push_back(known.push(axis));
    }
    out.factors[text(*m, "id")] = f;
  }

  // fields: factors from their manifold, coefficients from their value type, one array row
  for (const auto& r : rows_to_map(db, known, "SELECT * FROM field WHERE status = 'complete'", "id", "created_utc, id")) {
    const std::string mid = text(r, "manifold_id");
    std::vector<std::string> on;
    if (const auto f = known.factors(mid)) on = *f;
    else if (const auto i = known.id(mid)) on = {*i};
    else { out.notes.push_back(text(r, "path") + ": its manifold is not mapped; the field is left out"); continue; }
    ObjectRecord rec;
    rec.cls = "field";
    rec.source = imported(text(r, "path"));
    Json t{{"unit", opt_text(r, "unit").value_or("")}};
    value_type_into(t, text(r, "value_type"), number(r, "n_components").value_or(1));
    rec.type = t;
    const std::int64_t degree = std::stoll(opt_text(r, "cell").value_or("0"));
    std::vector<std::int64_t> shape;
    bool placed = false;
    for (std::size_t k = 0; k < on.size(); ++k) {
      const ObjectRecord* mt = known.record(on[k]);
      const auto has = [&](const std::string& c) { return mt && mt->type.contains(c) && !mt->type[c].is_null(); };
      const bool line = has("n1") && !has("n2") && mt->type["n0"].get<std::int64_t>() > 0;
      const std::int64_t deg = (!placed && !line) ? degree : 0;
      placed = placed || !line;
      rec.factors.push_back(Json{{"position", static_cast<std::int64_t>(k)}, {"manifold_id", on[k]}, {"degree", deg}});
      if (has("n" + std::to_string(deg))) shape.push_back(mt->type["n" + std::to_string(deg)].get<std::int64_t>());
    }
    if (!placed && degree != 0) rec.factors[0]["degree"] = degree;
    if (t["n_components"].get<std::int64_t>() > 1) shape.push_back(t["n_components"].get<std::int64_t>());
    const std::string layout = opt_text(r, "layout").value_or("dense");
    if (layout == "factored") {   // a cross-spectrum kept as its draws, right draws and weights: one array row a part, each at the path `parts_json` names
      const Json paths = parsed(r, "parts_json");
      const FolderStore store(folder);
      if (!paths.is_object() || paths.empty()) { out.notes.push_back(text(r, "path") + ": a factored field with no parts_json; left out"); continue; }
      for (auto it = paths.begin(); it != paths.end(); ++it) {
        const std::string part_path = it.value().get<std::string>();
        rec.arrays.push_back(Json{{"part", it.key()}, {"layout", "factored"}, {"dtype", zarr_dtype(folder, part_path)}, {"shape", ArrayReader::open(store, part_path).shape()}, {"path", part_path}});
      }
      if (rec.source) rec.source->row_id = text(r, "id");
      const std::string id = out.ids[text(r, "id")] = known.push(rec);
      ref(r, id);
      continue;
    }
    // the array row states what the file holds (its zarr.json); a field on a product written flat keeps its flat shape, noted for the converter
    if (layout == "dense") {
      const FolderStore store(folder);
      const auto held = ArrayReader::open(store, text(r, "path")).shape();
      if (held != shape) out.notes.push_back(text(r, "path") + ": stored as " + Json(held).dump() + ", its factors give " + Json(shape).dump());
      shape = held;
    }
    Json a{{"part", "values"}, {"layout", layout}, {"dtype", text(r, "data_type")}, {"shape", shape}, {"path", text(r, "path")}};
    if (const auto c = parsed(r, "chunk_shape_json"); !c.is_null()) a["chunks"] = c;
    if (const auto c = parsed(r, "codecs_json"); !c.is_null()) a["codecs"] = c;
    if (const auto c = parsed(r, "fill_value_json"); !c.is_null()) a["fill_value"] = c;
    if (const auto n = number(r, "nnz")) a["nnz"] = *n;
    rec.arrays = {a};
    if (rec.source) rec.source->row_id = text(r, "id");
    const std::string id = out.ids[text(r, "id")] = known.push(rec);
    ref(r, id);
  }
  map_selections(db, folder, library, imported, ref, known);
  map_measurements(db, folder, imported, ref, known);
  map_statistics(db, folder, library, imported, ref, known);
  map_operators(db, folder, library, imported, ref, known);
}
}  // namespace

namespace {
// ONE READ TRANSACTION for a whole mapping: a statement outside one takes and drops the database's shared lock, which cost most of a mapping's time
struct ReadTransaction {
  const Database& db;
  bool began;
  explicit ReadTransaction(const Database& d) : db(d), began(sqlite3_get_autocommit(static_cast<sqlite3*>(d.handle())) != 0) { if (began) db.execute("BEGIN"); }
  ~ReadTransaction() {
    if (began) try { db.execute("COMMIT"); } catch (...) {}
  }
};
}  // namespace

Mapped56 map_package_56(const Database& db, const fs::path& folder) {
  Mapped56 out;
  Known known{out};
  const ReadTransaction reading(db);
  map_56(db, folder, known);
  return out;
}

Mapped56 map_rows_56(const Database& db, const fs::path& folder, const std::set<std::string>& rows, const ObjectStore& kept) {
  Mapped56 out;
  Known known{out, &rows, &kept};
  const ReadTransaction reading(db), reading_kept(kept.database());
  map_56(db, folder, known);
  return out;
}

std::set<std::string> keep_mapped(ObjectStore& store, const Mapped56& m, const Database& db) {
  Database& s = store.database();
  if (!s.one("SELECT 1 FROM subject WHERE id = ?", {V(m.subject_id)})) {
    const auto subject = db.one("SELECT id, name, kind FROM subject WHERE id = ?", {V(m.subject_id)});
    if (!subject) throw Error(code::not_found, "no subject row " + m.subject_id);
    store.add_subject(m.subject_id, text(*subject, "name"), opt_text(*subject, "kind") == std::optional<std::string>("template") ? "template" : "subject");
  }
  for (const auto& a : db.all("SELECT * FROM acquisition ORDER BY id")) {
    if (s.one("SELECT 1 FROM acquisition WHERE id = ?", {V(text(a, "id"))})) continue;
    Json entities = Json::object();
    for (const char* e : {"ses", "task", "run", "acq", "proc", "split"}) if (const auto v = opt_text(a, e)) entities[e] = *v;
    store.add_acquisition(text(a, "id"), text(a, "subject_id"), text(a, "label"), entities);
  }
  std::set<std::string> ids;
  for (const auto& r : m.records) ids.insert(store.keep(r));
  // a row mapped again takes away the names it gave before and gives no more (a measurement deleted from a selection that stays)
  using Key = std::tuple<std::string, std::string, std::string>;
  std::set<Key> given;
  for (const auto& [scope, name, id] : m.refs) given.emplace(scope.subject_id, scope.acquisition_id, name);
  std::set<std::string> mapped(m.ref_rows.begin(), m.ref_rows.end());
  for (const auto& [row, id] : m.ids) mapped.insert(row);
  for (const auto& row : mapped)
    for (const auto& n : s.all("SELECT subject_id, acquisition_id, name FROM from_56_name WHERE row_id = ?", {V(row)}))
      if (!given.count({text(n, "subject_id"), text(n, "acquisition_id"), text(n, "name")})) {
        store.remove_ref(RefScope{text(n, "subject_id"), text(n, "acquisition_id")}, text(n, "name"));
        s.execute("DELETE FROM from_56_name WHERE subject_id = ? AND acquisition_id = ? AND name = ?", {V(text(n, "subject_id")), V(text(n, "acquisition_id")), V(text(n, "name"))});
      }
  for (const auto& [scope, name, id] : m.refs) store.set_ref(scope, name, id);
  s.tx([&] {
    for (std::size_t i = 0; i < m.refs.size() && i < m.ref_rows.size(); ++i) {
      const auto& [scope, name, id] = m.refs[i];
      s.execute("INSERT OR REPLACE INTO from_56_name (subject_id, acquisition_id, name, row_id) VALUES (?, ?, ?, ?)", {V(scope.subject_id), V(scope.acquisition_id), V(name), V(m.ref_rows[i])});
    }
    for (const auto& [manifold, grid] : m.grids)
      s.execute("INSERT OR REPLACE INTO grid (manifold_id, kind, depth, parameters) VALUES (?, ?, ?, ?)",
                {V(manifold), V(grid.value("kind", std::string("dyadic"))), V(grid.value("depth", std::int64_t(0))), V(canonical_json(grid.value("parameters", Json::object())))});
    for (const auto& [row, id] : m.ids) s.execute("INSERT OR REPLACE INTO from_56 (row_id, object_id, factors) VALUES (?, ?, NULL)", {V(row), V(id)});
    for (const auto& [row, f] : m.factors) s.execute("INSERT OR REPLACE INTO from_56 (row_id, object_id, factors) VALUES (?, NULL, ?)", {V(row), V(Json(f).dump())});
  });
  // checked: every object kept is read back, every name resolves to the object it was last given
  for (const auto& id : ids)
    if (!store.object(id)) throw Error(code::hash_mismatch, "object " + id + " was not kept");
  std::map<std::tuple<std::string, std::string, std::string>, std::string> last;
  for (const auto& [scope, name, id] : m.refs) last[{scope.subject_id, scope.acquisition_id, name}] = id;
  for (const auto& [key, id] : last)
    if (store.resolve(RefScope{std::get<0>(key), std::get<1>(key)}, std::get<2>(key)) != std::optional<std::string>(id))
      throw Error(code::hash_mismatch, "the name '" + std::get<2>(key) + "' does not resolve to its object");
  return ids;
}

void forget_rows_56(ObjectStore& store, const std::set<std::string>& rows) {
  Database& s = store.database();
  for (const auto& row : rows) {
    for (const auto& n : s.all("SELECT subject_id, acquisition_id, name FROM from_56_name WHERE row_id = ?", {V(row)}))
      store.remove_ref(RefScope{text(n, "subject_id"), text(n, "acquisition_id")}, text(n, "name"));
    s.tx([&] {
      s.execute("DELETE FROM from_56_name WHERE row_id = ?", {V(row)});
      s.execute("DELETE FROM from_56 WHERE row_id = ? OR row_id = ?", {V(row), V(row + "#parts")});
    });
  }
}

namespace {
Json migrate_one(const fs::path& package, const StoreMigration& options) {
  const fs::path file = package / "store.sqlite", building = package / "store.sqlite.building";
  if (fs::exists(file) && !options.replace && !options.dry_run) return Json{{"package", package.string()}, {"status", "has a store"}};
  Database db = Database::open_plain(package / kPackageDatabaseFile, false, true);
  const Mapped56 m = map_package_56(db, package);
  Json report{{"package", package.string()}, {"records", m.records.size()}, {"names", m.refs.size()}, {"rows", m.ids.size()}, {"notes", m.notes}};
  // a dry run builds and checks the store in a temporary folder, so it refuses what a write would, and leaves the package untouched
  const fs::path target = options.dry_run ? fs::temp_directory_path() / ("nxr-store-dry-run-" + uuid7() + ".sqlite") : building;
  fs::remove(target);
  struct Discard {
    fs::path path;
    bool on;
    ~Discard() { if (on) for (const char* x : {"", "-wal", "-shm", "-journal"}) fs::remove(fs::path(path.string() + x)); }
  } discard{target, options.dry_run};
  {
    ObjectStore store = ObjectStore::create(target);
    report["objects_kept"] = keep_mapped(store, m, db).size();
    store.close();
  }
  if (options.dry_run) {
    report["status"] = "would write";
    return report;
  }
  if (fs::exists(file)) fs::rename(file, package / "store.sqlite.replaced");
  fs::rename(building, file);
  report["status"] = "written";
  return report;
}
}  // namespace

Json migrate_store_at(const std::optional<std::string>& package, const std::optional<std::string>& dataset, const std::optional<std::string>& subject,
                      const StoreMigration& options, const std::function<void(const Json&)>& say) {
  if (package && dataset) throw Error(code::invalid_argument, "name a package or a dataset, not both");
  std::vector<fs::path> packages;
  if (package) packages.push_back(*package);
  else if (dataset) {
    const Catalogue c = Catalogue::open(*dataset);
    for (const auto& e : c.entries())
      if (e.status != "replaced" && (!subject || e.name == *subject || e.subject_id == *subject)) packages.push_back(c.package_path(e));
    if (subject && packages.empty()) throw Error(code::not_found, *dataset + ": no subject " + *subject);
  } else {
    throw Error(code::invalid_argument, "name a package, or a dataset (and a subject)");
  }
  Json results = Json::array();
  for (const auto& p : packages) {
    Json r = migrate_one(p, options);
    if (say) say(r);
    results.push_back(r);
  }
  return Json{{"packages", results.size()}, {"results", results}};
}

}  // namespace nxr::io
