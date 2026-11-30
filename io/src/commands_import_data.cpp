// The importers of arrays and tables made outside nxr-neuro (nxr/io/task/commands.h, "arrays and tables made outside"): each reads its file natively and stores what the
// file holds as what it IS in the four classes, through the `add` commands' writers (add field, add selection, add measurements), so every check those make is made here too.
// Each node made records the file's name and SHA-256 in its producer and, in a subject package, in its origin record.
#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <iterator>
#include <map>
#include <set>

#include "commands_open.h"
#include "nxr/convert/import_origin.h"
#include "nxr/formats/byte_source.h"
#include "nxr/formats/csv.h"
#include "nxr/formats/tar.h"
#include "nxr/formats/tsv.h"
#include "nxr/formats/zip.h"
#include "nxr/io/database.h"
#include "nxr/io/errors.h"
#include "nxr/io/hash.h"
#include "nxr/io/npy.h"
#include "nxr/io/subject_api.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/task/handle.h"
#include "nxr/io/task/jobs.h"

namespace nxr::io::task {

using namespace commands_detail;

namespace {

std::vector<std::uint8_t> file_bytes(const std::string& file) {
  std::ifstream in(file, std::ios::binary);
  if (!in) throw Error(code::not_found, "no such file: " + file);
  return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in), {});
}

std::string sha256_of(const std::vector<std::uint8_t>& bytes) {
  Sha256 h;
  h.update(bytes.data(), bytes.size());
  return h.hex();
}

// the file an import read, as each node it made records it: its recorded source (relative, never an absolute path), its name and its SHA-256
struct ReadFile {
  std::string path, source, name, sha256;
  FileOrigin origin;
  Json producer(const std::string& format, const Json& more = Json::object()) const {
    Json j = Json{{"imported_from", Json{{"format", format}, {"file", name}, {"source", source}, {"sha256", sha256}}}};
    for (auto it = more.begin(); it != more.end(); ++it) j["imported_from"][it.key()] = it.value();
    return j;
  }
};
ReadFile read_file_record(const std::string& file, const FileOrigin& origin, const std::vector<std::uint8_t>& bytes) {
  return ReadFile{file, source_of(file, origin.source_root, fs::path(file).parent_path()), fs::path(file).filename().string(), sha256_of(bytes), origin};
}

// THE ORIGIN of each node an import made (a subject package's `origin` table; a one-database dataset has none: its producer records the file): the format, the recorded source with
// the file's SHA-256, the licence and attribution the caller gives ("unknown" when not given)
void stamp_origins(const std::string& dataset, const std::string& subject, const std::string& created_by, const ReadFile& f, const std::string& format,
                   const std::vector<std::pair<std::string, std::string>>& made, const Progress& progress) {
  if (!is_catalogue_dataset(dataset) || made.empty()) return;
  nxr::convert::ImportOrigin o;
  o.format = format;
  o.source = f.source;
  o.licence = f.origin.licence.value_or("unknown");
  o.attribution = f.origin.attribution.value_or("unknown");
  const Json rec = nxr::convert::origin_record(o, f.path);
  const std::string source = rec["source"].get<std::string>() + "#sha256=" + f.sha256;
  Lease lease = open_writing(dataset, subject, progress);
  OpenSubjectOptions oo;
  oo.created_by = created_by;
  SubjectWriter sub = SubjectWriter::open(*lease, subject, oo);
  for (const auto& [table, id] : made) set_origin(sub, table, id, OriginRecord{source, o.licence, o.attribution, false});
}

Json oj(const std::optional<std::string>& v) { return v ? Json(*v) : Json(); }

}  // namespace

// ---- import numpy ----

static CommandResult import_numpy_work(const ImportNumpyRequest& rq, const Progress& progress);
CommandResult import_numpy(const ImportNumpyRequest& rq, const Progress& progress) {
  return recorded("import:numpy", JobTarget{rq.dataset, "", rq.subject}, Json{{"subject", rq.subject}, {"from", fs::path(rq.from).filename().string()}, {"manifold", rq.manifold}, {"name", oj(rq.name)},
                                                                                {"key", rq.key}, {"replace", rq.replace}},
                  rq.created_by, [&] { return import_numpy_work(rq, progress); });
}

static CommandResult import_numpy_work(const ImportNumpyRequest& rq, const Progress& progress) {
  if (rq.dataset.empty() || rq.subject.empty() || rq.from.empty() || rq.manifold.empty())
    throw Refused("the following arguments are required: --dataset, --subject, --from, --manifold");
  require_file(rq.from);
  const std::vector<std::uint8_t> bytes = file_bytes(rq.from);
  const ReadFile file = read_file_record(rq.from, rq.origin, bytes);
  const bool npz = bytes.size() >= 4 && bytes[0] == 'P' && bytes[1] == 'K' && bytes[2] == 3 && bytes[3] == 4;
  const bool npy = bytes.size() >= 6 && std::memcmp(bytes.data(), "\x93NUMPY", 6) == 0;
  if (!npz && !npy) throw Refused(file.name + ": neither a .npy file nor an .npz archive");

  // THE ARRAYS, each with the name it is stored under
  struct Named {
    std::string name, member;   // member: the .npz key ("" for a .npy)
    NpyBytes array;
  };
  std::vector<Named> arrays;
  if (npy) {
    if (!rq.key.empty()) throw Refused("--key names members of an .npz archive; " + file.name + " is a .npy file (give --name)");
    if (!rq.name || rq.name->empty()) throw Refused("--name NAME: the name the array of " + file.name + " is stored under");
    arrays.push_back(Named{*rq.name, "", parse_npy(bytes, file.name)});
  } else {
    if (rq.name) throw Refused("--name is for a .npy file; an .npz archive's members are named by --key KEY[=NAME]");
    const nxr::formats::zip::Reader zip = nxr::formats::zip::Reader::open(std::make_shared<nxr::formats::MemorySource>(std::vector<unsigned char>(bytes.begin(), bytes.end())));
    std::string members;
    for (const auto& e : zip.entries()) {
      std::string k = e.name;
      if (k.size() > 4 && k.compare(k.size() - 4, 4, ".npy") == 0) k.resize(k.size() - 4);
      members += (members.empty() ? "" : ", ") + k;
    }
    if (rq.key.empty()) throw Refused("--key KEY[=NAME]: name the members of " + file.name + " to import (it holds " + members + ")");
    std::set<std::string> names;
    for (const std::string& k : rq.key) {
      const auto eq = k.find('=');
      const std::string key = k.substr(0, eq), name = eq == std::string::npos ? key : k.substr(eq + 1);
      if (key.empty() || name.empty()) throw Refused("--key " + k + ": a member is KEY or KEY=NAME");
      const nxr::formats::zip::Entry* e = zip.find(key + ".npy");
      if (!e) e = zip.find(key);
      if (!e) throw Refused(file.name + " has no member '" + key + "' (it holds " + members + ")");
      if (!names.insert(name).second) throw Refused("--key: the name '" + name + "' is given twice");
      const std::vector<unsigned char> raw = zip.read(*e);
      arrays.push_back(Named{name, key, parse_npy(std::vector<std::uint8_t>(raw.begin(), raw.end()), file.name + ":" + key)});
    }
  }

  // a boolean array is a selection; every other array is a field, which states its unit and kind
  bool any_field = false;
  for (const auto& a : arrays) any_field = any_field || a.array.dtype != "bool";
  if (any_field && (!rq.unit || rq.unit->empty() || !rq.kind || rq.kind->empty()))
    throw Refused("an array of numbers is stored as a field, whose unit and kind are stated: give --unit (1 for a number with no unit) and --kind (what the values are)");
  if (!any_field && (rq.unit || rq.kind)) throw Refused("--unit and --kind belong to a field; the arrays of " + file.name + " are boolean (each a selection)");

  Json made_json = Json::array();
  std::vector<std::pair<std::string, std::string>> made;   // (table, id) for the origin records
  for (const auto& a : arrays) {
    const std::string label = a.member.empty() ? file.name : file.name + ":" + a.member;
    const Json producer = file.producer(npz ? "npz" : "npy", a.member.empty() ? Json::object() : Json{{"member", a.member}});
    CommandResult r;
    if (a.array.dtype != "bool") {
      AddFieldRequest f;
      f.dataset = rq.dataset;
      f.subject = rq.subject;
      f.name = a.name;
      f.manifold = rq.manifold;
      f.values = ArrayInput::memory(label, a.array.dtype, a.array.shape, a.array.bytes);
      f.value_type = rq.value_type;
      f.kind = *rq.kind;
      f.unit = rq.unit;
      f.cell = rq.cell;
      f.description = rq.description;
      f.producer = producer.dump();
      f.replace = rq.replace;
      f.created_by = rq.created_by;
      r = add_field(f, progress);
      made.emplace_back("field", r.result["id"].get<std::string>());
    } else {
      // the set's ONE member is the elements that are true (member number 0, its entry the array's name); the others belong to none
      if (a.array.shape.size() != 1) {
        std::string t;
        for (const auto d : a.array.shape) t += (t.empty() ? "" : " x ") + std::to_string(d);
        throw Refused(label + " is a boolean array of shape [" + t + "]: a selection of a manifold's elements is one value an element [n]");
      }
      std::vector<std::int32_t> members(a.array.bytes.size());
      for (std::size_t i = 0; i < members.size(); ++i) members[i] = a.array.bytes[i] ? 0 : -1;
      std::vector<std::uint8_t> raw(members.size() * sizeof(std::int32_t));
      if (!members.empty()) std::memcpy(raw.data(), members.data(), raw.size());
      AddSelectionRequest s;
      s.dataset = rq.dataset;
      s.subject = rq.subject;
      s.name = a.name;
      s.manifold = rq.manifold;
      s.type = "set";
      s.members = ArrayInput::memory(label, "int32", a.array.shape, raw);
      s.entries = {a.name};
      s.description = rq.description;
      s.producer = producer.dump();
      s.replace = rq.replace;
      s.created_by = rq.created_by;
      r = add_selection(s, progress);
      made.emplace_back("selection", r.result["id"].get<std::string>());
    }
    if (!a.member.empty()) r.result["member"] = a.member;
    made_json.push_back(r.result);
  }
  stamp_origins(rq.dataset, rq.subject, rq.created_by, file, npz ? "npz" : "npy", made, progress);
  CommandResult out;
  out.result = Json{{"from", file.name}, {"sha256", file.sha256}, {"stored", made_json}, {"origin", is_catalogue_dataset(rq.dataset)}};
  return out;
}

// ---- import regional-table ----

namespace {

// a table cell as a number: empty, n/a, NA, nan and NaN are missing (NaN); any other text that is not a whole number is refused, naming where
double cell_number(const std::string& s, const std::string& column, std::size_t row, const std::string& where) {
  if (s.empty() || s == "n/a" || s == "NA" || s == "nan" || s == "NaN") return std::numeric_limits<double>::quiet_NaN();
  char* end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (end == s.c_str() || *end != '\0') throw Refused(where + ": row " + std::to_string(row + 1) + ", column '" + column + "': '" + s + "' is not a number");
  return v;
}

// the separator of a table file by its extension (.csv comma, .tsv tab), or the one named
char separator_of(const std::string& name, const std::optional<std::string>& named) {
  if (named) {
    if (*named == "comma") return ',';
    if (*named == "tab") return '\t';
    throw Refused("--separator " + *named + ": comma or tab");
  }
  std::string n = name;
  for (auto& c : n) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  auto ends = [&](const std::string& x) { return n.size() >= x.size() && n.compare(n.size() - x.size(), x.size(), x) == 0; };
  if (ends(".csv")) return ',';
  if (ends(".tsv")) return '\t';
  throw Refused(name + ": not a .csv or .tsv name; give --separator comma|tab");
}

nxr::formats::tsv::Table table_of(const std::vector<unsigned char>& bytes, char sep) {
  const nxr::formats::MemorySource src(bytes);
  return sep == '\t' ? nxr::formats::tsv::read(src) : nxr::formats::csv::read(src, sep);
}

// a name pattern with * (any run) and ? (one character), matched against the whole name
bool matches(const std::string& pattern, const std::string& name) {
  std::size_t p = 0, n = 0, star = std::string::npos, mark = 0;
  while (n < name.size()) {
    if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == name[n])) { ++p; ++n; }
    else if (p < pattern.size() && pattern[p] == '*') { star = p++; mark = n; }
    else if (star != std::string::npos) { p = star + 1; n = ++mark; }
    else return false;
  }
  while (p < pattern.size() && pattern[p] == '*') ++p;
  return p == pattern.size();
}

std::string listed(const std::vector<std::string>& names) {
  std::string t;
  for (const auto& n : names) t += (t.empty() ? "" : ", ") + n;
  return t;
}

// THE PARCELLATION's members as a measurement keys them (add measurements: a set's labels in member order) with each member's dictionary name
struct Regions {
  std::string selection;
  std::vector<std::string> names;          // in member order
  std::map<std::string, std::size_t> at;   // name -> member number (a name used twice maps to npos)
};
Regions regions_of(const std::string& dataset, const std::string& subject, const std::string& parcellation, const Progress& progress) {
  Lease lease = open_writing(dataset, subject, progress);
  SubjectWriter sub = SubjectWriter::open(*lease, subject, OpenSubjectOptions{});
  const Subject ts = Subject::of(sub);
  const auto sel = ts.by_id_or_name(Cls::selection, parcellation);
  if (!sel) throw Error(code::no_such_row, "the subject '" + subject + "' holds no selection named '" + parcellation + "' (--parcellation)");
  selection::ElementMembers em;
  try {
    em = ts.element_members(sel->id);
  } catch (const Error&) {
    throw Refused("'" + parcellation + "' of '" + subject + "' is not a partition or set with named members (a parcellation's regions are its members)");
  }
  Regions r;
  r.selection = sel->name;
  for (std::size_t k = 0; k < em.member_codes.size(); ++k) {
    const std::string name = em.name_of(em.member_codes[k]);
    r.names.push_back(name);
    const auto [it, fresh] = r.at.emplace(name, k);
    if (!fresh) it->second = std::string::npos;
  }
  return r;
}

}  // namespace

static CommandResult import_regional_table_work(const ImportRegionalTableRequest& rq, const Progress& progress);
CommandResult import_regional_table(const ImportRegionalTableRequest& rq, const Progress& progress) {
  // the job is recorded once per subject, inside the work (the subjects of an --all-subjects run are known only once the table is read)
  return import_regional_table_work(rq, progress);
}

static CommandResult import_regional_table_work(const ImportRegionalTableRequest& rq, const Progress& progress) {
  if (rq.dataset.empty() || rq.from.empty() || rq.parcellation.empty() || rq.subject_column.empty() || rq.region_column.empty())
    throw Refused("the following arguments are required: --dataset, --from, --parcellation, --subject-column, --region-column");
  if (rq.value.empty()) throw Refused("--value COLUMN:UNIT[:MEASURE]: name each value column, its unit and the measure it is stored as");
  if ((rq.subject ? 1 : 0) + (rq.all_subjects ? 1 : 0) != 1) throw Refused("give one of --subject NAME (one subject's rows) and --all-subjects (every subject the table names that the dataset holds)");
  if (rq.query && rq.member) throw Refused("--query reads a SQLite file and --member a tar archive's members: give the one the file takes");
  require_file(rq.from);
  const std::vector<std::uint8_t> bytes = file_bytes(rq.from);
  const ReadFile file = read_file_record(rq.from, rq.origin, bytes);
  const std::vector<unsigned char> ubytes(bytes.begin(), bytes.end());

  // THE TABLE: a CSV or TSV file, a SQLite file's query, or a tar archive's members (one table: every member has the same columns)
  nxr::formats::tsv::Table t;
  Json read_as;
  const bool sqlite = bytes.size() >= 16 && std::memcmp(bytes.data(), "SQLite format 3\0", 16) == 0;
  const bool gz = bytes.size() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b;
  const bool ustar = bytes.size() >= 262 && std::memcmp(bytes.data() + 257, "ustar", 5) == 0;
  if (sqlite) {
    if (!rq.query) throw Refused(file.name + " is a SQLite file: give --query SQL (the rows it returns are the table)");
    const Database db = Database::open_plain(rq.from, false, true);   // read only: the query can change nothing
    std::vector<Row> rows;
    try {
      rows = db.all(*rq.query);
    } catch (const Error& e) {
      throw Refused("--query: " + std::string(e.what()));
    }
    if (rows.empty()) throw Refused("--query returned no rows from " + file.name);
    for (const auto& [k, v] : rows.front()) t.columns.push_back(k);
    for (const Row& r : rows) {
      std::vector<std::string> cells;
      for (const auto& c : t.columns) {
        const Value& v = r.at(c);
        if (std::holds_alternative<std::int64_t>(v)) cells.push_back(std::to_string(std::get<std::int64_t>(v)));
        else if (std::holds_alternative<double>(v)) { char b[32]; std::snprintf(b, sizeof b, "%.17g", std::get<double>(v)); cells.push_back(b); }
        else if (std::holds_alternative<std::string>(v)) cells.push_back(std::get<std::string>(v));
        else cells.emplace_back();
      }
      t.rows.push_back(std::move(cells));
    }
    read_as = Json{{"format", "sqlite"}, {"query", *rq.query}};
  } else if (gz || ustar) {
    if (!rq.member) throw Refused(file.name + " is a tar archive: give --member PATTERN (the CSV or TSV members to read; * and ? match)");
    const nxr::formats::tar::Archive ar = nxr::formats::tar::Archive::from_bytes(ubytes);
    std::vector<std::string> read, all;
    for (const auto& m : ar.members()) {
      all.push_back(m.name);
      const std::string base = fs::path(m.name).filename().string();
      if (!matches(*rq.member, m.name) && !matches(*rq.member, base)) continue;
      nxr::formats::tsv::Table part = table_of(ar.read(m), separator_of(m.name, rq.separator));
      if (read.empty()) t.columns = part.columns;
      else if (part.columns != t.columns) throw Refused(file.name + ": the member " + m.name + " has other columns than " + read.front() + " (one table: the same columns in every member)");
      for (auto& r : part.rows) t.rows.push_back(std::move(r));
      read.push_back(m.name);
    }
    if (read.empty()) throw Refused(file.name + ": no member matches --member " + *rq.member + " (it holds " + listed(all) + ")");
    read_as = Json{{"format", "tar"}, {"members", read}};
  } else {
    if (rq.query) throw Refused("--query reads a SQLite file; " + file.name + " is not one");
    if (rq.member) throw Refused("--member reads a tar archive's members; " + file.name + " is not one");
    t = table_of(ubytes, separator_of(file.name, rq.separator));
    read_as = Json{{"format", t.columns.empty() ? "csv" : (separator_of(file.name, rq.separator) == '\t' ? "tsv" : "csv")}};
  }

  // THE COLUMNS named, each in the table
  auto column = [&](const std::string& name, const char* option) {
    const int c = t.column(name);
    if (c < 0) throw Refused(std::string(option) + " " + name + ": the table has no such column (it has " + listed(t.columns) + ")");
    return static_cast<std::size_t>(c);
  };
  const std::size_t subject_col = column(rq.subject_column, "--subject-column"), region_col = column(rq.region_column, "--region-column");
  struct Measure {
    std::string column, unit, name;
    std::size_t at = 0;
  };
  std::vector<Measure> measures;
  for (const std::string& v : rq.value) {
    const auto a = v.find(':');
    if (a == std::string::npos || a == 0 || a + 1 == v.size()) throw Refused("--value " + v + ": COLUMN:UNIT[:MEASURE] (the unit is stated: 1 for a number with no unit)");
    const auto b = v.find(':', a + 1);
    Measure m;
    m.column = v.substr(0, a);
    m.unit = v.substr(a + 1, b == std::string::npos ? std::string::npos : b - a - 1);
    m.name = b == std::string::npos ? m.column : v.substr(b + 1);
    if (m.unit.empty() || m.name.empty()) throw Refused("--value " + v + ": COLUMN:UNIT[:MEASURE]");
    m.at = column(m.column, "--value");
    for (const auto& o : measures) if (o.name == m.name) throw Refused("--value: the measure '" + m.name + "' is named twice");
    measures.push_back(m);
  }
  std::vector<std::pair<std::size_t, std::string>> where;
  for (const std::string& w : rq.where) {
    const auto eq = w.find('=');
    if (eq == std::string::npos || eq == 0) throw Refused("--where " + w + ": COLUMN=VALUE");
    where.emplace_back(column(w.substr(0, eq), "--where"), w.substr(eq + 1));
  }

  // THE ROWS kept (every --where holds), by subject, in the table's order
  std::map<std::string, std::vector<std::size_t>> by_subject;
  std::vector<std::string> subject_order;
  for (std::size_t i = 0; i < t.rows.size(); ++i) {
    bool keep = true;
    for (const auto& [c, value] : where) keep = keep && t.rows[i][c] == value;
    if (!keep) continue;
    const std::string& s = t.rows[i][subject_col];
    if (!by_subject.count(s)) subject_order.push_back(s);
    by_subject[s].push_back(i);
  }
  std::vector<std::string> subjects, not_in_dataset;
  if (rq.subject) {
    if (!by_subject.count(*rq.subject)) throw Refused(file.name + ": no row of the subject '" + *rq.subject + "'" + (where.empty() ? std::string() : " that the --where filters keep"));
    subjects.push_back(*rq.subject);
  } else {
    std::set<std::string> held;
    ListSubjectsRequest ls;
    ls.dataset = rq.dataset;
    const CommandResult listing = list_subjects(ls, progress);   // kept: a range over a member of a temporary would dangle
    for (const auto& s : listing.result["subjects"]) held.insert(s["name"].get<std::string>());
    for (const auto& s : subject_order) (held.count(s) ? subjects : not_in_dataset).push_back(s);
    if (subjects.empty()) throw Refused(file.name + ": the table names no subject the dataset holds (it names " + listed(subject_order) + ")");
  }

  // ONE SUBJECT AT A TIME: a value a region (a member of its parcellation, by name; NaN for a region the table does not give), one measure a value column, in one unit
  Json done = Json::array();
  for (const std::string& s : subjects) {
   done.push_back(recorded("import:regional-table", JobTarget{rq.dataset, "", s}, Json{{"from", file.name}, {"parcellation", rq.parcellation}, {"subject", s},
                                                                                         {"value", rq.value}, {"where", rq.where}, {"replace", rq.replace}},
                           rq.created_by, [&] {
    const Regions regions = regions_of(rq.dataset, s, rq.parcellation, progress);
    const std::size_t n = regions.names.size();
    std::vector<std::vector<double>> values(measures.size(), std::vector<double>(n, std::numeric_limits<double>::quiet_NaN()));
    std::vector<bool> given(n, false);
    std::vector<std::string> unknown;
    for (const std::size_t i : by_subject.at(s)) {
      const std::string& region = t.rows[i][region_col];
      const auto it = regions.at.find(region);
      if (it == regions.at.end()) { if (std::find(unknown.begin(), unknown.end(), region) == unknown.end()) unknown.push_back(region); continue; }
      if (it->second == std::string::npos) throw Refused("'" + regions.selection + "' of '" + s + "' names two members '" + region + "': the region is ambiguous");
      if (given[it->second]) throw Refused(file.name + ": the subject '" + s + "' has two rows of the region '" + region + "'" + (where.empty() ? " (give --where on the column that tells them apart)" : ""));
      given[it->second] = true;
      for (std::size_t k = 0; k < measures.size(); ++k) values[k][it->second] = cell_number(t.rows[i][measures[k].at], measures[k].column, i, file.name);
    }
    if (!unknown.empty()) throw Refused(file.name + ": the regions " + listed(unknown) + " of '" + s + "' are not members of '" + regions.selection + "'");
    AddMeasurementsRequest am;
    am.dataset = rq.dataset;
    am.subject = s;
    am.selection = rq.parcellation;
    for (std::size_t k = 0; k < measures.size(); ++k) {
      std::vector<std::uint8_t> raw(n * sizeof(double));
      if (n) std::memcpy(raw.data(), values[k].data(), raw.size());
      am.measure_arrays.emplace_back(measures[k].name, ArrayInput::memory(file.name + ":" + measures[k].column, "float64", {static_cast<std::int64_t>(n)}, raw));
      am.declare.push_back(Json{{"name", measures[k].name}, {"merge", "none"}, {"unit", measures[k].unit}}.dump());
    }
    Json facts = read_as;
    facts["subject_column"] = rq.subject_column;
    facts["region_column"] = rq.region_column;
    if (!rq.where.empty()) facts["where"] = rq.where;
    am.producer = file.producer("table", facts).dump();
    am.replace = rq.replace;
    am.created_by = rq.created_by;
    Json r = add_measurements(am, progress).result;
    std::int64_t regions_given = 0;
    for (const bool g : given) regions_given += g ? 1 : 0;
    r["subject"] = s;
    r["regions"] = static_cast<std::int64_t>(n);
    r["regions_given"] = regions_given;
    CommandResult one;
    one.result = r;
    return one;
   }).result);
    if (progress) progress(Json{{"stage", "subject"}, {"subject", s}, {"regions_given", done.back()["regions_given"]}});
  }
  CommandResult out;
  out.result = Json{{"from", file.name}, {"sha256", file.sha256}, {"read", read_as}, {"subjects", done}};
  if (!not_in_dataset.empty()) out.result["not_in_dataset"] = not_in_dataset;
  return out;
}
// ---- import megqc ----

namespace {

// THE RECORDING'S SPAN: one span over the whole time line of the recording (`<recording>_span`, a spans selection of the line, of the recording), the address of a measure of the
// recording as a whole; made once (add selection), found after. A selection of that name that is not one span of that line is refused.
std::string recording_span(const std::string& dataset, const std::string& subject, const std::string& recording, const std::string& created_by, const Progress& progress) {
  const std::string name = recording + "_span";
  double start = 0, stop = 0;
  std::string line_name;
  {
    Lease lease = open_writing(dataset, subject, progress);
    SubjectWriter sub = SubjectWriter::open(*lease, subject, OpenSubjectOptions{});
    const Subject ts = Subject::of(sub);
    const auto rec = ts.by_id_or_name(Cls::field, recording);
    if (!rec || rec->kind != std::optional<std::string>("recording")) throw Error(code::no_such_row, "the subject '" + subject + "' holds no recording named '" + recording + "' (--recording)");
    const auto line_id = ts.recording_time_line(recording);
    if (!line_id) throw Refused("'" + recording + "' lies on no time line");
    const Node line = ts.require_id(Cls::manifold, *line_id);
    line_name = line.name;
    const Geometry g = ts.geometry(*line_id);
    if (g.axes.empty() || !g.axes[0].spacing || *g.axes[0].spacing <= 0) throw Refused("the time line of '" + recording + "' states no sample spacing");
    start = g.axes[0].origin.value_or(0.0);
    stop = start + static_cast<double>(line.n_vertices.value_or(0)) * *g.axes[0].spacing;
    if (const auto have = ts.by_id_or_name(Cls::selection, name)) {
      const std::vector<Span> spans = ts.spans(*have);
      if (have->type != std::optional<std::string>("spans") || have->manifold_id != std::optional<std::string>(*line_id) || spans.size() != 1)
        throw Refused("'" + name + "' is already in the subject and is not the one span of the time line of '" + recording + "'");
      return name;
    }
  }
  const std::vector<double> span = {start, stop, 0.0};
  std::vector<std::uint8_t> raw(span.size() * sizeof(double));
  std::memcpy(raw.data(), span.data(), raw.size());
  AddSelectionRequest s;
  s.dataset = dataset;
  s.subject = subject;
  s.name = name;
  s.manifold = line_name;   // the recording's time line, by name
  s.type = "spans";
  s.spans = ArrayInput::memory(name + ".npy", "float64", {1, 3}, raw);
  s.of_field = recording;
  s.description = "the whole of the recording '" + recording + "' as one span: where a measure of the recording as a whole is stored";
  s.created_by = created_by;
  add_selection(s, progress);
  return name;
}

}  // namespace

static CommandResult import_megqc_work(const ImportMegqcRequest& rq, const Progress& progress);
CommandResult import_megqc(const ImportMegqcRequest& rq, const Progress& progress) {
  return recorded("import:megqc", JobTarget{rq.dataset, "", rq.subject}, Json{{"subject", rq.subject}, {"from", fs::path(rq.from).filename().string()}, {"recording", rq.recording},
                                                                                {"session", oj(rq.session)}, {"replace", rq.replace}},
                  rq.created_by, [&] { return import_megqc_work(rq, progress); });
}

static CommandResult import_megqc_work(const ImportMegqcRequest& rq, const Progress& progress) {
  if (rq.dataset.empty() || rq.subject.empty() || rq.from.empty() || rq.recording.empty()) throw Refused("the following arguments are required: --dataset, --subject, --from, --recording");
  require_file(rq.from);
  const std::vector<std::uint8_t> bytes = file_bytes(rq.from);
  const ReadFile file = read_file_record(rq.from, rq.origin, bytes);
  const nxr::formats::tar::Archive ar = nxr::formats::tar::Archive::from_bytes(std::vector<unsigned char>(bytes.begin(), bytes.end()));

  // THE METRICS: the archive's `*_megqc.json` member, its `sessions` [{session, METRIC: value, ...}]
  const nxr::formats::tar::Member* member = nullptr;
  std::vector<std::string> all;
  for (const auto& m : ar.members()) {
    all.push_back(m.name);
    const std::string suffix = "_megqc.json";
    if (m.name.size() >= suffix.size() && m.name.compare(m.name.size() - suffix.size(), suffix.size(), suffix) == 0) {
      if (member) throw Refused(file.name + " holds two metrics files (" + member->name + ", " + m.name + ")");
      member = &m;
    }
  }
  if (!member) throw Refused(file.name + " holds no *_megqc.json member (it holds " + listed(all) + ")");
  const std::vector<unsigned char> text = ar.read(*member);
  const Json doc = Json::parse(text.begin(), text.end(), nullptr, false);
  if (doc.is_discarded() || !doc.is_object() || !doc.contains("sessions") || !doc["sessions"].is_array() || doc["sessions"].empty())
    throw Refused(member->name + ": not a meg-qc metrics file (a JSON object whose `sessions` list each session's metrics)");
  std::vector<std::string> sessions;
  for (const auto& s : doc["sessions"]) sessions.push_back(s.is_object() && s.contains("session") && s["session"].is_string() ? s["session"].get<std::string>() : std::string("?"));
  if (!rq.session && sessions.size() > 1) throw Refused(member->name + " holds the sessions " + listed(sessions) + ": give --session, the one whose metrics are the recording's");
  const std::string session = rq.session.value_or(sessions.front());
  const Json* metrics = nullptr;
  for (std::size_t k = 0; k < sessions.size(); ++k) if (sessions[k] == session) metrics = &doc["sessions"][k];
  if (!metrics) throw Refused(member->name + " has no session '" + session + "' (it holds " + listed(sessions) + ")");

  std::map<std::string, std::string> units;
  for (const std::string& u : rq.unit) {
    const auto eq = u.find('=');
    if (eq == std::string::npos || eq == 0 || eq + 1 == u.size()) throw Refused("--unit " + u + ": METRIC=UNIT");
    if (!metrics->contains(u.substr(0, eq))) throw Refused("--unit " + u + ": the session '" + session + "' has no metric '" + u.substr(0, eq) + "'");
    units[u.substr(0, eq)] = u.substr(eq + 1);
  }

  // ONE MEASURE A METRIC that is a number, stored as `megqc_<metric>` on the recording's span (merge none: a session's figure is never merged); the others are named in the result
  const std::string span = recording_span(rq.dataset, rq.subject, rq.recording, rq.created_by, progress);
  AddMeasurementsRequest am;
  am.dataset = rq.dataset;
  am.subject = rq.subject;
  am.selection = span;
  am.field = rq.recording;
  std::vector<std::string> not_numbers, stored;
  for (auto it = metrics->begin(); it != metrics->end(); ++it) {
    if (it.key() == "session") continue;
    if (!it.value().is_number()) { not_numbers.push_back(it.key()); continue; }
    const double v = it.value().get<double>();
    std::vector<std::uint8_t> raw(sizeof(double));
    std::memcpy(raw.data(), &v, sizeof v);
    const std::string measure = "megqc_" + it.key();
    am.measure_arrays.emplace_back(measure, ArrayInput::memory(file.name + ":" + it.key(), "float64", {1}, raw));
    Json d = Json{{"name", measure}, {"merge", "none"}, {"description", "meg-qc's session metric '" + it.key() + "'"}};
    if (units.count(it.key())) d["unit"] = units[it.key()];
    am.declare.push_back(d.dump());
    stored.push_back(measure);
  }
  if (stored.empty()) throw Refused(member->name + ": the session '" + session + "' holds no metric that is a number");
  am.producer = file.producer("meg-qc", Json{{"member", member->name}, {"session", session}}).dump();
  am.replace = rq.replace;
  am.created_by = rq.created_by;
  Json r = add_measurements(am, progress).result;
  CommandResult out;
  out.result = Json{{"from", file.name}, {"sha256", file.sha256}, {"member", member->name}, {"session", session}, {"recording", rq.recording}, {"selection", span}, {"measures", stored}, {"stored", r}};
  if (!not_numbers.empty()) out.result["not_numbers"] = not_numbers;
  return out;
}

}  // namespace nxr::io::task
