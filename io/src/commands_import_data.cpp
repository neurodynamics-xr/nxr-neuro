// The importers of arrays and tables made outside nxr-neuro (nxr/io/task/commands.h, "arrays and tables made outside"): each reads its file natively and stores what the
// file holds as what it IS in the four classes, through the `add` commands' writers (add field, add selection, add measurements), so every check those make is made here too.
// Each node made records the file's name and SHA-256 in its producer and, in a subject package, in its origin record.
#include <fstream>
#include <iterator>
#include <map>
#include <set>

#include "commands_open.h"
#include "nxr/convert/import_origin.h"
#include "nxr/formats/byte_source.h"
#include "nxr/formats/zip.h"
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

}  // namespace nxr::io::task
