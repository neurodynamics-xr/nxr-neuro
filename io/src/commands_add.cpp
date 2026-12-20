// The `add <class>` commands (nxr/io/task/commands.h; docs/specs/2026-11-19-io-service.md, 4.2): what a user computed, read from .npy files, checked against what it
// lies on, and stored as ONE unit through io's typed writes (task::Unit), with a producer record naming the command and its input files (by name, never by path).
#include "commands_open.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <type_traits>

#include "nxr/io/errors.h"
#include "nxr/io/task/handle.h"
#include "pieces.h"
#include "nxr/io/layout.h"
#include "nxr/io/measures.h"
#include "nxr/io/npy.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/task/task.h"
#include "nxr/io/writer.h"
#include "nxr/io/value_types.h"

namespace fs = std::filesystem;

namespace nxr::io::task {

using namespace commands_detail;

namespace {

std::string shape_text(const std::vector<std::int64_t>& shape) {
  std::string t;
  for (const auto d : shape) t += (t.empty() ? "" : " x ") + std::to_string(d);
  return "[" + t + "]";
}

std::string file_name(const ArrayInput& a) { return a.label(); }

// An array input (a .npy file or in memory) as io's Values, in its own precision: float32 and float64 kept; integers as int32 (refused when a value does not fit); uint8 and bool as uint8.
Values values_of(const ArrayInput& in, const std::string& what) {
  const std::string dtype = array_dtype(in);
  Values v;
  v.shape = array_shape(in);
  if (dtype == "float32") v.f32 = array_all<float>(in);
  else if (dtype == "float64") v.f64 = array_all<double>(in);
  else if (dtype == "uint8" || dtype == "bool") v.u8 = array_all<std::uint8_t>(in);
  else {
    const std::vector<std::int64_t> all = array_all<std::int64_t>(in);
    if (dtype == "uint64") {   // read through int64: a value above its range wraps negative
      const std::vector<double> check = array_all<double>(in);
      for (const double x : check) if (x > static_cast<double>(std::numeric_limits<std::int32_t>::max())) throw Refused(what + " (" + file_name(in) + "): a value does not fit int32");
    }
    v.i32.reserve(all.size());
    for (const auto x : all) {
      if (x < std::numeric_limits<std::int32_t>::min() || x > std::numeric_limits<std::int32_t>::max()) throw Refused(what + " (" + file_name(in) + "): the value " + std::to_string(x) + " does not fit int32");
      v.i32.push_back(static_cast<std::int32_t>(x));
    }
  }
  return v;
}
std::string dtype_of(const Values& v) { return !v.f32.empty() ? "float32" : !v.f64.empty() ? "float64" : !v.u8.empty() ? "uint8" : !v.i32.empty() ? "int32" : "float64"; }
// float32 or float64 values, refused otherwise (a statistic, an operator, measurements, positions)
void need_real(const Values& v, const std::string& what, const ArrayInput& path) {
  if (v.f32.empty() && v.f64.empty() && v.size() > 0) throw Refused(what + " (" + file_name(path) + ") holds " + dtype_of(v) + " values: give float32 or float64");
}
Values as_f64(const Values& v) {
  Values out;
  out.shape = v.shape;
  if (!v.f64.empty()) out.f64 = v.f64;
  else if (!v.f32.empty()) out.f64.assign(v.f32.begin(), v.f32.end());
  return out;
}

// each value's own shape for a value type (the one list: value_element_shape, nxr/io/writer.h)
std::vector<std::int64_t> element_shape(const std::string& value_type) {
  try { return value_element_shape(value_type); } catch (const Error&) {
    throw Refused("--value-type " + value_type + " is not a value type (scalar, integer, complex, vector2, vector3, matrix3, quaternion, hermitian3)");
  }
}

// the subject opened for writing, one unit committed when `body` returns
template <class F>
// `created_by`: the author the rows name (`--by`, else the program); the unit's tool is the program the producer record names
CommandResult in_unit(const std::string& dataset, const std::string& subject, const std::string& created_by, const Json& producer,
                      const Progress& progress, F&& body) {
  Lease lease = open_writing(dataset, subject, progress);   // a handle's batch: its writer of the subject, kept open; otherwise the command's own
  DatasetWriter& ds = *lease;
  OpenSubjectOptions oo;
  oo.created_by = created_by;
  SubjectWriter sub = SubjectWriter::open(ds, subject, oo);
  const Subject ts = Subject::of(sub);
  CommandResult r;
  {
    const std::string program = producer.is_object() && producer.contains("program") && producer["program"].is_string() ? producer["program"].get<std::string>() : created_by;
    Unit u = ts.unit(By{program, producer});
    if constexpr (std::is_invocable_v<F, const Subject&, Unit&, DatasetWriter&>) r.result = body(ts, u, ds);   // a body that looks in other subjects of the dataset
    else r.result = body(ts, u);
    u.commit();
  }
  return r;
}

// who the rows name as their author (created_by): the request's `by` (`--by`), else the program; the producer record names the program either way
template <class Req>
std::string author_of(const Req& rq) { return rq.by && !rq.by->empty() ? *rq.by : rq.created_by; }

// a JSON option (`--producer`, `--params`): its text parsed, refused with the option's name when it is not JSON (or not an object)
Json json_of(const std::string& text, const std::string& option, bool object = true) {
  Json j = Json::parse(text, nullptr, false);
  if (j.is_discarded()) throw Refused(option + ": not JSON (" + text.substr(0, 40) + ")");
  if (object && !j.is_object()) throw Refused(option + ": a JSON object ({...})");
  return j;
}
// what a maker says of how a node was made (`--producer`): keys of its own, never the ones the record keeps for the command itself
Json maker_producer(const std::optional<std::string>& text) {
  if (!text) return Json();
  Json j = json_of(*text, "--producer");
  for (const char* k : {"command", "program", "inputs", "output", "cache"})
    if (j.contains(k)) throw Refused(std::string("--producer: the key '") + k + "' is the command's own record; name the maker's facts under other keys");
  // THE ELEMENT ORDER: a stored array is in its manifold's STORED order, always (absent: stored); an array in any other order (a grid's) is brought back first
  if (j.is_object() && j.contains("element_order") && j["element_order"] != "stored")
    throw Refused("--producer: element_order " + j["element_order"].dump() + ": an array is stored only in its manifold's stored order; bring it back (Manifold.from_grid) before writing");
  return j;
}

// the producer record of an added node: the command, the program, the input files' names, the user's description
Json producer_of(const std::string& command, const std::string& created_by, const Json& inputs, const std::optional<std::string>& description) {
  Json p = Json{{"command", command}, {"program", created_by}, {"inputs", inputs}};
  if (description) p["description"] = *description;
  return p;
}

Node require_manifold(const Subject& ts, const std::string& name, const std::string& option) {
  const auto m = ts.by_id_or_name(Cls::manifold, name);
  if (!m) throw Error(code::no_such_row, "the subject holds no manifold named '" + name + "' (" + option + ")");
  return *m;
}

// a node of the same name already in the subject: refused unless `replace`, then moved aside (never deleted); returns where its arrays went
std::string clear_name(const Subject& ts, Unit& u, Cls cls, const std::string& name, const std::string& fallback_path, bool replace) {
  const auto have = ts.by_id_or_name(cls, name);
  const std::string what = std::string(to_string(cls)) + " " + name;
  if (have && !replace) throw Error(code::already_exists, "the subject already holds a " + std::string(to_string(cls)) + " named '" + name + "': pass --replace to move it aside");
  if (have && !have->path) {   // a node with no arrays (an operator stored by its method): nothing to move aside, its row goes
    u.remove_unstored(cls, have->id);
    return {};
  }
  return u.replace(cls, have && have->path ? *have->path : fallback_path, replace, what);
}

Json stored(const char* cls, const std::string& name, const std::string& id, const std::string& path, const std::string& moved) {
  Json j = Json{{"class", cls}, {"name", name}, {"id", id}, {"path", path}};
  if (!moved.empty()) j["replaced"] = moved;
  return j;
}

// the number of cells of a manifold its values sit on: "0" vertices, "1" edges, "2" faces
std::int64_t cell_count(const Node& m, const std::string& cell) {
  if (cell == "0") return m.n_vertices.value_or(-1);
  const Json n = m.fact(cell == "1" ? "n_edges" : cell == "2" ? "n_faces" : "");
  if (cell != "1" && cell != "2") throw Refused("--cell " + cell + " (0 vertices, 1 edges, 2 faces)");
  return n.is_number_integer() ? n.get<std::int64_t>() : -1;
}


// what a field's values must be: the manifold's cells (and a time line's samples), then the value type's components
struct FieldShape {
  Node m;
  std::int64_t n = 0, samples = -1;
  std::optional<Node> line;
  std::vector<std::int64_t> want;
};
FieldShape plan_field_shape(const Subject& ts, const AddFieldRequest& rq, const std::vector<std::int64_t>& elem, const std::string& cell) {
  FieldShape p{require_manifold(ts, rq.manifold, "--manifold"), 0, -1, std::nullopt, {}};
  p.n = cell_count(p.m, cell);
  p.want = {p.n};
  if (rq.time) {
    p.line = require_manifold(ts, *rq.time, "--time");
    if (p.line->type != std::optional<std::string>("line")) throw Refused("--time " + *rq.time + " is a " + p.line->type.value_or("manifold") + ", not a line");
    p.samples = p.line->n_vertices.value_or(-1);
    p.want.push_back(p.samples);
  }
  p.want.insert(p.want.end(), elem.begin(), elem.end());
  return p;
}
std::string field_shape_message(const FieldShape& p, const AddFieldRequest& rq, const std::string& what, const std::vector<std::int64_t>& got, const std::string& cell) {
  return what + " is " + shape_text(got) + "; a " + rq.value_type + " field on '" + p.m.name + "' (" + std::to_string(p.n) + " " + (cell == "0" ? "vertices" : cell == "1" ? "edges" : "faces") +
         (rq.time ? ", " + std::to_string(p.samples) + " samples of " + *rq.time : std::string()) + ") is " + shape_text(p.want);
}

// a statistic's values: one axis a --axes entry, then the value type's components; each axis the size of the manifold it runs along
// (no axis: ONE value of the value type, e.g. a recording's threshold: shape [] for a scalar, [2] for a complex value)
void check_statistic_rank(const AddStatisticRequest& rq, const std::vector<std::int64_t>& shape, const std::string& what) {
  const std::vector<std::int64_t> elem = element_shape(rq.value_type);
  if (rq.axes.empty() && shape.size() != elem.size())
    throw Refused(what + " is " + shape_text(shape) + ": with no --axes a statistic is ONE " + rq.value_type + " value (" + shape_text(elem) + "); name each axis of the values and what it runs along: --axes NAME:MANIFOLD (or NAME:selection=PICK) ...");
  if (shape.size() != rq.axes.size() + elem.size())
    throw Refused(what + " is " + shape_text(shape) + ": " + std::to_string(rq.axes.size()) + " axes and a " + rq.value_type + " value make " + std::to_string(rq.axes.size() + elem.size()) + " dimensions");
}
// an axis along a stored PICK (a selection of type indices: sites, a channel subset), spelled NAME:selection=<name>: its size the picked elements, the axis recording the selection and its
// manifold. Values over the MEMBERS of a set, a partition, spans or a band set are a measurement over that selection (`add measurements --selection NAME`), never a statistic's axis.
struct AxisAlong { std::string name, manifold_id; std::optional<std::string> selection_id; std::int64_t size = -1; };
AxisAlong statistic_axis(const Subject& ts, const std::string& a) {
  const auto colon = a.find(':');
  if (colon == std::string::npos || colon == 0 || colon + 1 == a.size()) throw Refused("--axes " + a + ": an axis is NAME:MANIFOLD or NAME:selection=PICK");
  AxisAlong out;
  out.name = a.substr(0, colon);
  const std::string what = a.substr(colon + 1);
  if (what.rfind("selection=", 0) == 0) {
    const std::string sel = what.substr(10);
    const auto s = ts.by_id_or_name(Cls::selection, sel);
    if (!s) throw Error(code::no_such_row, "the subject holds no selection named '" + sel + "' (--axes " + a + ")");
    if (s->type != std::optional<std::string>("indices"))
      throw Refused("--axes " + a + ": '" + sel + "' is a " + s->type.value_or("selection") + ": values over a selection's members are a measurement over it (add measurements --selection " + sel +
                    "), not a statistic's axis; an axis lies along a manifold or a pick (a selection of type indices)");
    out.selection_id = s->id;
    out.manifold_id = s->manifold_id.value_or("");
    if (s->n_elements) out.size = *s->n_elements;
    return out;
  }
  const Node m = require_manifold(ts, what, "--axes " + a);
  out.manifold_id = m.id;
  if (m.n_vertices) out.size = *m.n_vertices;
  return out;
}
void check_statistic_axis(const AxisAlong& ax, std::int64_t size, const std::string& what) {
  if (ax.size >= 0 && ax.size != size)
    throw Refused(what + " has " + std::to_string(size) + " along axis '" + ax.name + "'; what it runs along has " + std::to_string(ax.size) + (ax.selection_id ? " picked elements" : " elements"));
}

// the options the one-shot form of add field | statistic requires (the write in pieces takes fewer: its begin names them once)
void need_options(const std::vector<std::pair<const char*, const std::string&>>& given, const ArrayInput& values, const std::string& command) {
  std::string missing;
  for (const auto& [option, v] : given) if (v.empty()) missing += (missing.empty() ? "" : ", ") + std::string(option);
  if (!values.in_memory && values.path.empty()) missing += (missing.empty() ? "" : ", ") + std::string("--values");
  if (!missing.empty()) throw Refused("the following arguments are required: " + missing + (command.empty() ? "" : " (or --begin, to write in pieces)"));
}
}  // namespace

// an id the maker gave (the session's made objects keep theirs when stored): refused when the subject already holds a node with that id
namespace {
std::optional<std::string> given_id(const Subject& ts, Cls cls, const std::optional<std::string>& id) {
  if (id && (id->empty() || ts.by_id_or_name(cls, *id))) throw Refused("id '" + *id + "' is " + (id->empty() ? "empty" : "in use in the subject: a stored node keeps its id"));
  return id;
}
}  // namespace

CommandResult add_field(const AddFieldRequest& rq, const Progress& progress) {
  if (rq.piece.active()) return pieces::field(rq, progress);
  need_options({{"--subject", rq.subject}, {"--name", rq.name}, {"--manifold", rq.manifold}}, rq.values, "add field");
  const Values v = values_of(rq.values, "--values");
  const std::vector<std::int64_t> elem = element_shape(rq.value_type);
  const std::string cell = rq.cell.value_or("0");
  if (rq.time && cell != "0") throw Refused("a time-resolved field (--time) lies on the manifold's vertices (--cell 0)");
  Json inputs = Json{{"values", file_name(rq.values)}};
  const Json maker = maker_producer(rq.producer);
  return in_unit(rq.dataset, rq.subject, author_of(rq), producer_of("add field", rq.created_by, inputs, rq.description), progress, [&](const Subject& ts, Unit& u, DatasetWriter& ds) {
    const FieldShape plan = plan_field_shape(ts, rq, elem, cell);
    const Node& m = plan.m;
    const std::optional<Node>& line = plan.line;
    std::vector<std::int64_t> shape = v.shape;
    if (!rq.time && elem.empty() && shape.size() == 2 && shape[1] == 1) shape.pop_back();   // [n x 1] is a scalar a cell
    if (shape != plan.want) throw Refused(field_shape_message(plan, rq, "--values " + file_name(rq.values), v.shape, cell));
    FieldOut f;
    f.name = rq.name;
    f.output = rq.name;
    f.kind = rq.kind;
    f.manifold_id = rq.time ? u.product(ProductOut{{m.id, line->id}, std::nullopt}) : m.id;
    f.value_type = rq.value_type;
    f.unit = rq.unit;
    f.description = rq.description;
    if (rq.cell) f.cell = cell;
    if (rq.derived_from) {
      const auto d = ts.by_id_or_name(Cls::field, *rq.derived_from);
      if (!d) throw Error(code::no_such_row, "the subject holds no field named '" + *rq.derived_from + "' (--derived-from)");
      f.derived_from_id = d->id;
    }
    if (rq.by_operator) {
      const auto o = ts.by_id_or_name(Cls::operator_, *rq.by_operator);
      if (!o) throw Error(code::no_such_row, "the subject holds no operator named '" + *rq.by_operator + "' (--by-operator)");
      f.by_operator_id = o->id;
    }
    std::set<std::pair<std::string, std::string>> seen;
    for (const std::string& c : rq.contribution) {   // SUBJECT:FIELD[:WEIGHT]
      std::string rest = c, weight_text;
      const auto first = rest.find(':'), last = rest.rfind(':');
      if (first == std::string::npos || first == 0 || first + 1 == rest.size()) throw Refused("--contribution " + c + ": a contribution is SUBJECT:FIELD or SUBJECT:FIELD:WEIGHT");
      double weight = 1;
      if (last != first) {   // a trailing number is the weight
        try {
          std::size_t used = 0;
          const std::string tail = rest.substr(last + 1);
          const double w = std::stod(tail, &used);
          if (used == tail.size()) { weight = w; rest = rest.substr(0, last); }
        } catch (const std::exception&) {}
      }
      if (!std::isfinite(weight)) throw Refused("--contribution " + c + ": the weight is a finite number");
      const std::string subject_key = rest.substr(0, first), field_key = rest.substr(first + 1);
      const auto owner = ds.db().one("SELECT id FROM subject WHERE id = ? OR name = ? ORDER BY (id = ?) DESC", {V(subject_key), V(subject_key), V(subject_key)});
      if (!owner) throw Error(code::no_such_row, "the dataset holds no subject named '" + subject_key + "' (--contribution " + c + ")");
      const std::string owner_id = text(*owner, "id");
      const auto source = Subject::of(ds, owner_id).by_id_or_name(Cls::field, field_key);
      if (!source) throw Error(code::no_such_row, "the subject '" + subject_key + "' holds no field named '" + field_key + "' (--contribution " + c + ")");
      if (!seen.insert({owner_id, source->id}).second) throw Refused("--contribution " + c + ": that field is named twice");
      f.contributions.push_back(FieldOut::Contribution{owner_id, source->id, weight});
    }
    f.producer = maker;
    f.data = v;
    f.data.shape = shape;
    const std::string path = u.path_of(f);
    const std::string moved = clear_name(ts, u, Cls::field, rq.name, path, rq.replace);
    f.id = given_id(ts, Cls::field, rq.id);
    const std::string id = u.field(f);
    Json out = stored("field", rq.name, id, path, moved);
    out["manifold"] = m.name;
    if (rq.time) out["time"] = *rq.time;
    out["cell"] = cell;
    out["shape"] = shape;
    out["dtype"] = dtype_of(v);
    if (rq.by_operator) out["by_operator"] = *rq.by_operator;
    if (!f.contributions.empty()) out["contributions"] = f.contributions.size();
    return out;
  });
}

CommandResult add_selection(const AddSelectionRequest& rq, const Progress& progress) {
  const std::map<std::string, std::optional<ArrayInput>> files = {{"partition", rq.members}, {"set", rq.members}, {"indices", rq.indices}, {"spans", rq.spans}};
  const auto it = files.find(rq.type);
  if (it == files.end()) throw Refused("--type " + rq.type + " (partition, set, indices or spans)");
  const char* option = rq.type == "indices" ? "--indices" : rq.type == "spans" ? "--spans" : "--members";
  if (!it->second) throw Refused("a selection of type " + rq.type + " takes its arrays from " + option + " FILE.npy");
  if ((rq.members ? 1 : 0) + (rq.indices ? 1 : 0) + (rq.spans ? 1 : 0) != 1) throw Refused("give one of --members, --indices and --spans: the one its --type takes (" + std::string(option) + ")");
  const ArrayInput path_in = *it->second;
  const Values v = values_of(path_in, option);
  Json inputs = Json{{option + 2, file_name(path_in)}};
  std::optional<Values> weights;
  if (rq.weights) {
    weights = values_of(*rq.weights, "--weights");
    need_real(*weights, "--weights", *rq.weights);
    if (weights->shape.size() != 1) throw Refused("--weights " + file_name(*rq.weights) + " is " + shape_text(weights->shape) + ": one weight a member [members]");
    for (const float x : weights->f32) if (!std::isfinite(x)) throw Refused("--weights " + file_name(*rq.weights) + ": a weight is not a finite number");
    for (const double x : weights->f64) if (!std::isfinite(x)) throw Refused("--weights " + file_name(*rq.weights) + ": a weight is not a finite number");
    inputs["weights"] = file_name(*rq.weights);
  }
  const Json maker = maker_producer(rq.producer);
  return in_unit(rq.dataset, rq.subject, author_of(rq), producer_of("add selection", rq.created_by, inputs, rq.description), progress, [&](const Subject& ts, Unit& u) {
    const Node m = require_manifold(ts, rq.manifold, "--manifold");
    const std::int64_t n = m.n_vertices.value_or(-1);
    SelectionOut s;
    s.name = rq.name;
    s.output = rq.name;
    s.type = rq.type;
    s.manifold_id = m.id;
    s.description = rq.description;
    s.entries = rq.entries;
    s.producer = maker;
    if (rq.of_field) {
      const auto f = ts.by_id_or_name(Cls::field, *rq.of_field);
      if (!f) throw Error(code::no_such_row, "the subject holds no field named '" + *rq.of_field + "' (--of-field)");
      s.of_field_id = f->id;
    }
    if (rq.type == "partition" || rq.type == "set") {
      if (!v.f32.empty() || !v.f64.empty()) throw Refused("--members " + file_name(path_in) + " holds " + dtype_of(v) + " values: a label per element is an integer (-1: none)");
      if (v.shape.size() != 1 || v.shape[0] != n)
        throw Refused("--members " + file_name(path_in) + " is " + shape_text(v.shape) + "; a label per element of '" + m.name + "' is [" + std::to_string(n) + "]");
      // the labels as io stores a set: each element's member NUMBER (0 .. k-1, -1: none) and each member's label, ascending
      std::vector<std::int64_t> labels;
      if (!v.u8.empty()) labels.assign(v.u8.begin(), v.u8.end()); else labels.assign(v.i32.begin(), v.i32.end());
      std::set<std::int64_t> distinct;
      for (const auto l : labels) if (l >= 0) distinct.insert(l);
      s.member_codes.assign(distinct.begin(), distinct.end());
      std::map<std::int64_t, std::int32_t> number;
      for (std::size_t k = 0; k < s.member_codes.size(); ++k) number[s.member_codes[k]] = static_cast<std::int32_t>(k);
      for (const auto l : labels) s.member_of.push_back(l < 0 ? -1 : number.at(l));
      if (s.member_codes.empty()) throw Refused("--members " + file_name(path_in) + " labels no element (every label is negative)");
    } else if (rq.type == "indices") {
      if (!v.f32.empty() || !v.f64.empty() || v.shape.size() != 1) throw Refused("--indices " + file_name(path_in) + " is " + shape_text(v.shape) + " " + dtype_of(v) + ": the elements picked are integers [k]");
      std::vector<std::int64_t> picks;
      if (!v.u8.empty()) picks.assign(v.u8.begin(), v.u8.end()); else picks.assign(v.i32.begin(), v.i32.end());
      for (const auto i : picks) if (i < 0 || i >= n) throw Refused("--indices " + file_name(path_in) + ": element " + std::to_string(i) + " is not one of the " + std::to_string(n) + " of '" + m.name + "'");
      s.codes = picks;
    } else {
      if (m.type != std::optional<std::string>("line")) throw Refused("spans lie on a line: '" + m.name + "' is a " + m.type.value_or("manifold"));
      if (v.shape.size() != 2 || (v.shape[1] != 2 && v.shape[1] != 3)) throw Refused("--spans " + file_name(path_in) + " is " + shape_text(v.shape) + ": spans are [k x 2] (start, stop) or [k x 3] (start, stop, code)");
      const Values d = v.i32.empty() && v.u8.empty() ? as_f64(v) : Values{};
      if (d.f64.empty() && v.shape[0] > 0) throw Refused("--spans " + file_name(path_in) + ": start and stop are float32 or float64, in the line's unit");
      const std::int64_t w = v.shape[1];
      for (std::int64_t k = 0; k < v.shape[0]; ++k) {
        Span sp;
        sp.ordinal = k;
        sp.start = d.f64[static_cast<std::size_t>(k * w)];
        sp.stop = d.f64[static_cast<std::size_t>(k * w + 1)];
        if (!(sp.stop >= sp.start)) throw Refused("--spans " + file_name(path_in) + ": span " + std::to_string(k) + " stops before it starts");
        if (w == 3 && d.f64[static_cast<std::size_t>(k * w + 2)] >= 0) sp.code = static_cast<std::int64_t>(d.f64[static_cast<std::size_t>(k * w + 2)]);
        s.spans.push_back(sp);
      }
    }
    if (weights) {   // one weight a member: a set's labelled members, the picks, the spans
      const std::int64_t members = rq.type == "indices" ? static_cast<std::int64_t>(s.codes.size()) : rq.type == "spans" ? static_cast<std::int64_t>(s.spans.size()) : static_cast<std::int64_t>(s.member_codes.size());
      if (weights->shape[0] != members)
        throw Refused("--weights " + file_name(*rq.weights) + " has " + std::to_string(weights->shape[0]) + " values; '" + rq.name + "' has " + std::to_string(members) + " members (one weight a member)");
      s.weights = *weights;
    }
    const std::string path = u.path_of(s);
    const std::string moved = clear_name(ts, u, Cls::selection, rq.name, path, rq.replace);
    s.id = given_id(ts, Cls::selection, rq.id);
    const std::string id = u.selection(s);
    Json out = stored("selection", rq.name, id, path, moved);
    out["manifold"] = m.name;
    out["type"] = rq.type;
    out["shape"] = v.shape;
    if (!s.member_codes.empty()) out["members"] = s.member_codes.size();
    if (rq.of_field) out["of_field"] = *rq.of_field;
    if (weights) out["weights"] = weights->shape[0];
    return out;
  });
}

// `--declare` of add statistic: {measure: {description, unit_rule?}, method: {description}}, either part alone (the other registered); what the subject's writer checks
Json statistic_declaration(const std::string& text) {
  Json j = json_of(text, "--declare");
  for (auto it = j.begin(); it != j.end(); ++it) {
    if (it.key() != "measure" && it.key() != "method") throw Refused("--declare: a statistic declares its measure and its method ({measure: {description, unit_rule}, method: {description}}), not '" + it.key() + "'");
    if (!it.value().is_object()) throw Refused("--declare: '" + it.key() + "' is an object ({description, ...})");
    for (auto k = it.value().begin(); k != it.value().end(); ++k) {
      const bool ok = k.key() == "description" || (it.key() == "measure" && k.key() == "unit_rule");
      if (!ok) throw Refused("--declare: the " + it.key() + " declares " + (it.key() == "measure" ? "description and unit_rule" : "description") + ", not '" + k.key() + "'");
      if (!k.value().is_string()) throw Refused("--declare: " + it.key() + "." + k.key() + " is a text");
    }
  }
  return j;
}

CommandResult add_statistic(const AddStatisticRequest& rq, const Progress& progress) {
  if (rq.piece.active()) return pieces::statistic(rq, progress);
  need_options({{"--subject", rq.subject}, {"--name", rq.name}, {"--measure", rq.measure}, {"--method", rq.method}}, rq.values, "add statistic");
  const Values v = values_of(rq.values, "--values");
  need_real(v, "--values", rq.values);
  check_statistic_rank(rq, v.shape, "--values " + file_name(rq.values));
  Json inputs = Json{{"values", file_name(rq.values)}};
  Json maker = maker_producer(rq.producer);
  if (rq.declare) {
    if (maker.is_null()) maker = Json::object();
    maker["declared"] = statistic_declaration(*rq.declare);
  }
  return in_unit(rq.dataset, rq.subject, author_of(rq), producer_of("add statistic", rq.created_by, inputs, rq.description), progress, [&](const Subject& ts, Unit& u) {
    StatisticOut st;
    st.producer = maker;
    st.name = rq.name;
    st.output = rq.name;
    st.measure = rq.measure;
    st.method = rq.method;
    st.value_type = rq.value_type;
    st.unit = rq.unit;
    st.description = rq.description;
    st.axes = Json::array();
    for (std::size_t i = 0; i < rq.axes.size(); ++i) {
      const AxisAlong ax = statistic_axis(ts, rq.axes[i]);
      check_statistic_axis(ax, v.shape[i], "--values " + file_name(rq.values));
      Json one = Json{{"name", ax.name}, {"size", v.shape[i]}};
      if (ax.selection_id) one["selection_id"] = *ax.selection_id;   // along a pick: the picked elements, in its order (the pick names its manifold)
      else one["manifold_id"] = ax.manifold_id;
      st.axes.push_back(std::move(one));
    }
    if (rq.of_field) {
      const auto f = ts.by_id_or_name(Cls::field, *rq.of_field);
      if (!f) throw Error(code::no_such_row, "the subject holds no field named '" + *rq.of_field + "' (--of-field)");
      st.of_field_id = f->id;
    } else {
      st.detached = true;                               // computed elsewhere: of no field of the subject, its provenance in its options
      st.options = Json{{"computed_elsewhere", true}};
    }
    if (rq.partition) {
      const auto p = ts.by_id_or_name(Cls::selection, *rq.partition);
      if (!p) throw Error(code::no_such_row, "the subject holds no selection named '" + *rq.partition + "' (--partition)");
      st.partition_selection_id = p->id;
    }
    st.data = v;
    const std::string path = u.path_of(st);
    const std::string moved = clear_name(ts, u, Cls::statistic, rq.name, path, rq.replace);
    const std::string id = u.statistic(st);
    Json out = stored("statistic", rq.name, id, path, moved);
    out["shape"] = v.shape;
    out["dtype"] = dtype_of(v);
    return out;
  });
}

// the declarations of `add measurements` (--declare JSON, one a measure): parsed and checked to name a measure given; the subject checks them against the registry when they are stored
std::vector<Json> measurement_declarations(const std::vector<std::string>& texts, const std::vector<std::string>& names) {
  std::vector<Json> out;
  std::vector<std::pair<std::string, Json>> each;   // a text may hold one declaration or a list of them (the Python face's list of dicts)
  for (const auto& t : texts) {
    const Json j = json_of(t, "--declare", false);
    if (j.is_array()) { for (const auto& x : j) each.emplace_back(x.dump(), x); }
    else each.emplace_back(t, j);
  }
  for (auto& [t, j] : each) {
    if (!j.is_object()) throw Refused("--declare " + t.substr(0, 60) + ": a declaration is a JSON object {name, merge, ...}");
    try {
      (void)measure_declaration_of(j);
    } catch (const Error& e) {
      throw Refused("--declare " + t.substr(0, 60) + ": " + e.what());
    }
    const std::string name = j["name"].get<std::string>();
    if (std::find(names.begin(), names.end(), name) == names.end()) throw Refused("--declare names the measure '" + name + "', which is not among the measures given (--measure)");
    for (const auto& o : out) if (o["name"] == name) throw Refused("--declare: the measure '" + name + "' is declared twice");
    out.push_back(std::move(j));
  }
  return out;
}

CommandResult add_measurements(const AddMeasurementsRequest& rq, const Progress& progress) {
  if (rq.piece.active()) return pieces::measurements(rq, progress);
  need_options({{"--subject", rq.subject}, {"--selection", rq.selection}}, ArrayInput("-"), "");
  if (rq.measure.empty() && rq.measure_arrays.empty()) throw Refused("give each measure and its values: --measure NAME=FILE.npy ...");
  for (const auto& [name, array] : rq.measure_arrays)
    if (name.empty()) throw Refused("--values belongs to a write in pieces (--append); the one-shot command takes each measure as --measure NAME=FILE.npy");
  std::vector<std::pair<std::string, ArrayInput>> given;
  Json inputs = Json::object();
  for (const auto& m : rq.measure) {
    const auto eq = m.find('=');
    if (eq == std::string::npos || eq == 0 || eq + 1 == m.size()) throw Refused("--measure " + m + ": a measure is NAME=FILE.npy");
    given.emplace_back(m.substr(0, eq), ArrayInput(m.substr(eq + 1)));
    inputs[m.substr(0, eq)] = file_name(given.back().second);
  }
  for (const auto& [name, array] : rq.measure_arrays) {
    given.emplace_back(name, array);
    inputs[name] = file_name(array);
  }
  std::vector<std::string> names;
  for (const auto& g : given) names.push_back(g.first);
  const std::vector<Json> declarations = measurement_declarations(rq.declare, names);
  const Json maker = maker_producer(rq.producer);
  return in_unit(rq.dataset, rq.subject, author_of(rq), producer_of("add measurements", rq.created_by, inputs, std::nullopt), progress, [&](const Subject& ts, Unit& u) {
    Json declared = Json::array();
    for (const auto& d : declarations) declared.push_back(u.declare_measure(d));   // in the unit: refused declarations store nothing
    std::optional<std::string> rows_on;   // the manifold an array's rows lie on (issue #264)
    std::optional<std::int64_t> rows_on_size;   // its vertices: an array's rows are checked against them (issue #332)
    if (rq.rows_on) { const Node rm = require_manifold(ts, *rq.rows_on, "--rows-on"); rows_on = rm.id; rows_on_size = rm.n_vertices; }
    const auto sel = ts.by_id_or_name(Cls::selection, rq.selection);
    if (!sel) throw Error(code::no_such_row, "the subject holds no selection named '" + rq.selection + "' (--selection)");
    std::optional<Node> field;
    if (rq.field) {
      field = ts.by_id_or_name(Cls::field, *rq.field);
      if (!field) throw Error(code::no_such_row, "the subject holds no field named '" + *rq.field + "' (--field)");
    }
    // the members' codes, in member order: a set's labels (as its measurements are keyed), else the members' ordinals
    std::vector<std::int64_t> codes;
    try {
      codes = ts.element_members(sel->id).member_codes;
    } catch (const Error&) {}
    if (codes.empty() && sel->n_members) for (std::int64_t k = 0; k < *sel->n_members; ++k) codes.push_back(k);
    if (codes.empty()) throw Refused("'" + sel->name + "' has no members to measure (a set, partition, pick or spans has)");
    Json replaced = Json::array();
    std::int64_t array_rows = 0;
    for (const auto& [measure, file] : given) {
      const Values v = values_of(file, "--measure " + measure);
      need_real(v, "--measure " + measure, file);
      const std::int64_t n_members = static_cast<std::int64_t>(codes.size());
      if (v.shape.empty() || v.shape[0] != n_members || v.shape.size() > 3)
        throw Refused("--measure " + measure + "=" + file_name(file) + " is " + shape_text(v.shape) + "; the values of '" + sel->name + "' are [" + std::to_string(n_members) +
                      "] (one a member), [" + std::to_string(n_members) + " x N] (an array a member: a value a vertex, an edge, a mode) or [" + std::to_string(n_members) + " x N x C] (C components a value)");
      if (rows_on && v.shape.size() < 2) throw Refused("--rows-on names the manifold an array's rows lie on: --measure " + measure + " is one value a member");
      if (rows_on && rows_on_size && v.shape[1] != *rows_on_size)
        throw Refused("--measure " + measure + "=" + file_name(file) + " has " + std::to_string(v.shape[1]) + " rows a member; --rows-on " + *rq.rows_on + " has " + std::to_string(*rows_on_size) + " vertices");
      if (ts.has_measure(sel->id, measure, field ? std::optional<std::string>(field->id) : std::nullopt, std::nullopt, rows_on)) {
        if (!rq.replace) throw Error(code::already_exists, "'" + sel->name + "' already holds the measure '" + measure + "'" + (field ? " of " + field->name : std::string()) + (rows_on ? " on " + *rq.rows_on : std::string()) + ": pass --replace");
        u.remove_measurements(sel->id, field ? std::optional<std::string>(field->id) : std::nullopt, measure, std::nullopt, rows_on);
        replaced.push_back(measure);
      }
      if (v.shape.size() == 1) {   // ONE VALUE A MEMBER: one array [1 x members x 1] a measure, never a row a value (2026-11-29); of the field when one is named
        Values laid = as_f64(v);
        laid.shape = {1, n_members, 1};
        MeasurementOut mo;
        mo.selection_id = sel->id;
        if (field) mo.of_field_id = field->id;
        mo.path = field ? node_folder_name(field->path.value_or(safe_name(field->name)) + "_" + safe_name(sel->name)) : "measurements/" + safe_name(sel->name);
        mo.measures.push_back(MeasurementOut::Measure{measure, rq.unit.value_or(""), std::move(laid), Json()});
        mo.producer = maker;
        array_rows += u.measurements(mo);
        continue;
      }
      if (v.shape.size() >= 2) {   // AN ARRAY A MEMBER: stored as the pipelines store it, [rows x members x components] (Unit::measurements), one row naming the array
        if (!field) throw Refused("--measure " + measure + ": an array a member is a measurement OF a field (the recording or map it was computed from, as a pipeline's measurements are of their recording): give --field");
        const Values d = as_f64(v);
        const std::int64_t rows_n = v.shape[1], comps = v.shape.size() == 3 ? v.shape[2] : 1;
        Values laid;
        laid.shape = {rows_n, n_members, comps};
        laid.f64.resize(static_cast<std::size_t>(rows_n * n_members * comps));
        for (std::int64_t m = 0; m < n_members; ++m)
          for (std::int64_t r = 0; r < rows_n; ++r)
            for (std::int64_t c = 0; c < comps; ++c) laid.f64[static_cast<std::size_t>((r * n_members + m) * comps + c)] = d.f64[static_cast<std::size_t>((m * rows_n + r) * comps + c)];
        MeasurementOut mo;
        mo.selection_id = sel->id;
        mo.of_field_id = field->id;
        mo.path = node_folder_name(field->path.value_or(safe_name(field->name)) + "_" + safe_name(sel->name));   // beside the field's arrays, under the selection's name (as the runner lays them)
        mo.measures.push_back(MeasurementOut::Measure{measure, rq.unit.value_or(""), std::move(laid), Json()});
        mo.producer = maker;
        mo.rows_manifold_id = rows_on;
        if (comps > 1) mo.attributes = Json{{"components", comps}};
        array_rows += u.measurements(mo);
        continue;
      }
    }
    const std::int64_t written = array_rows;   // every value is an array (one row a measure names it): no row a value
    Json out = Json{{"class", "measurements"}, {"selection", sel->name}, {"field", field ? Json(field->name) : Json()}, {"measures", static_cast<std::int64_t>(given.size())}, {"rows", written}};
    if (!replaced.empty()) out["replaced"] = replaced;
    if (!declared.empty()) out["declared"] = declared;
    return out;
  });
}

// A coordinate system named `SPACE:NAME` (`head:scs`): its id, the key matched whole (a name may hold a colon: `head:voxel:T1_volume`, a space too: `spectrum:laplaceBeltrami`); a refusal names what exists
std::string coordinate_system_id(const Subject& ts, const std::string& key, const char* option) {
  const auto systems = ts.coordinate_systems();
  for (const auto& [id, k] : systems) if (k == key) return id;
  std::string have;
  for (const auto& [id, k] : systems) have += (have.empty() ? "" : ", ") + k;
  throw Error(code::no_such_row, std::string(option) + " " + key + ": the subject holds no such coordinate system (SPACE:NAME); it holds " + (have.empty() ? std::string("none") : have));
}

// The affine of a transition: [3 x 4] (the rotation, scale and shear of [x y z] and its translation), finite, its 3 x 3 part invertible
void check_affine(const Values& v, const ArrayInput& file) {
  const std::string name = "--values " + file_name(file);
  if (v.shape != std::vector<std::int64_t>{3, 4})
    throw Refused(name + " is " + shape_text(v.shape) + "; a transition between two coordinate systems is one affine [3 x 4] (the rotation, scale and shear of [x y z] in the first three columns, the translation in the fourth)");
  double m[12];
  for (int k = 0; k < 12; ++k) {
    m[k] = !v.f64.empty() ? v.f64[static_cast<std::size_t>(k)] : static_cast<double>(v.f32[static_cast<std::size_t>(k)]);
    if (!std::isfinite(m[k])) throw Refused(name + ": entry [" + std::to_string(k / 4) + ", " + std::to_string(k % 4) + "] is not finite");
  }
  auto a = [&](int r, int c) { return m[r * 4 + c]; };
  const double det = a(0, 0) * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1)) - a(0, 1) * (a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0)) + a(0, 2) * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0));
  double bound = 1;   // Hadamard's bound: |det| <= the product of the columns' lengths, so a determinant that small beside it is a rank-deficient matrix
  for (int c = 0; c < 3; ++c) bound *= std::sqrt(a(0, c) * a(0, c) + a(1, c) * a(1, c) + a(2, c) * a(2, c));
  if (!(std::fabs(det) > 1e-12 * bound)) throw Refused(name + ": the 3 x 3 part is singular (determinant " + std::to_string(det) + "): the transition could not be inverted");
}

CommandResult add_operator(const AddOperatorRequest& rq, const Progress& progress) {
  if (rq.layout && *rq.layout != "dense" && *rq.layout != "csr" && *rq.layout != "analytic") throw Refused("--layout " + *rq.layout + " (dense, csr or analytic)");
  const bool analytic = rq.layout && *rq.layout == "analytic";
  const bool transition = rq.from_coordinate_system || rq.to_coordinate_system;
  if (transition) {
    if (!rq.from_coordinate_system || !rq.to_coordinate_system) throw Refused("--from-coordinate-system and --to-coordinate-system go together: a transition names both systems (SPACE:NAME), or neither");
    if (rq.data || rq.indices || rq.indptr || analytic || rq.method || rq.params || rq.from_selection || (rq.layout && *rq.layout != "dense"))
      throw Refused("a transition between coordinate systems is one dense affine: give --values FILE.npy [3 x 4] and leave out --data, --indices, --indptr, --layout, --method, --params and --from-selection");
    if (!rq.values) throw Refused("a transition between coordinate systems takes --values FILE.npy: one affine [3 x 4]");
  } else if (rq.to_manifold.empty()) {
    throw Refused("--to-manifold: the manifold the operator maps to (required unless the operator is a transition between coordinate systems)");
  }
  if (analytic) {
    if (!rq.method || rq.method->empty()) throw Refused("--layout analytic takes --method NAME: how the operator is evaluated");
    if (rq.values || rq.data || rq.indices || rq.indptr) throw Refused("an analytic operator is stored by its method and holds no matrix: leave out --values, --data, --indices and --indptr");
  } else if (rq.method) {
    throw Refused("--method belongs to --layout analytic (--params may describe any operator: an inverse kernel's {\"inverse\": {...}})");
  }
  if (transition && (rq.to_selection || rq.from_value_type || rq.to_value_type || rq.inverts))
    throw Refused("a transition between coordinate systems is one affine: leave out --to-selection, --from-value-type, --to-value-type and --inverts");
  for (const auto* vt : {&rq.from_value_type, &rq.to_value_type})
    if (*vt && **vt != "scalar" && **vt != "vector3") throw Refused("--from-value-type / --to-value-type: scalar or vector3, not " + **vt);
  const bool sparse = !analytic && (rq.data || rq.indices || rq.indptr);
  if (!analytic) {
    if (sparse == rq.values.has_value()) throw Refused("give --values FILE.npy (dense) or --data, --indices and --indptr (sparse, CSR): one of the two (or --layout analytic with --method)");
    if (sparse && !(rq.data && rq.indices && rq.indptr)) throw Refused("a sparse operator takes all three of --data, --indices and --indptr (scipy.sparse.csr_matrix's arrays)");
    if (rq.layout && *rq.layout == "dense" && sparse) throw Refused("--layout dense takes --values");
    if (rq.layout && *rq.layout == "csr" && !sparse) throw Refused("--layout csr takes --data, --indices and --indptr");
  }
  Json inputs = analytic ? Json::object() : sparse ? Json{{"data", file_name(*rq.data)}, {"indices", file_name(*rq.indices)}, {"indptr", file_name(*rq.indptr)}} : Json{{"values", file_name(*rq.values)}};
  Values v;
  if (!analytic) {
    v = values_of(sparse ? *rq.data : *rq.values, sparse ? "--data" : "--values");
    need_real(v, sparse ? "--data" : "--values", sparse ? *rq.data : *rq.values);
    if (transition) check_affine(v, *rq.values);
  }
  const Json parameters = rq.params ? json_of(*rq.params, "--params") : Json();
  const Json maker = maker_producer(rq.producer);
  return in_unit(rq.dataset, rq.subject, author_of(rq), producer_of("add operator", rq.created_by, inputs, rq.description), progress, [&](const Subject& ts, Unit& u) {
    const Node from = require_manifold(ts, rq.from_manifold, "--from-manifold");
    std::optional<Node> to_node;
    if (!rq.to_manifold.empty()) to_node = require_manifold(ts, rq.to_manifold, "--to-manifold");
    const Node& to = to_node ? *to_node : from;   // read only where a manifold map is checked against its manifolds' sizes (not a transition)
    // the sizes of its two ends: a selection's members when the end is a pick (a kernel's channels), else the manifold's vertices; three a member for vector3
    using End = std::pair<std::optional<std::string>, std::int64_t>;
    auto end_of = [&](const std::optional<std::string>& selection, const Node& on, const char* flag) -> End {
      if (!selection) return {std::nullopt, on.n_vertices.value_or(-1)};
      const auto sel = ts.by_id_or_name(Cls::selection, *selection);
      if (!sel) throw Error(code::no_such_row, std::string("the subject holds no selection named '") + *selection + "' (" + flag + ")");
      if (sel->manifold_id != std::optional<std::string>(on.id)) throw Refused(std::string(flag) + " " + *selection + " does not lie on '" + on.name + "'");
      // a pick (indices: a kernel's channels) is its elements, in order (n_elements); a set its members (n_members)
      const std::int64_t n = sel->type == std::optional<std::string>("indices") ? sel->n_elements.value_or(0) : sel->n_members.value_or(0);
      if (!n) throw Refused(std::string(flag) + " " + *selection + ": a selection with no members");
      return {sel->id, n};
    };
    const End fe = transition ? End{std::nullopt, 4} : end_of(rq.from_selection, from, "--from-selection");
    const End te = transition ? End{std::nullopt, 3} : end_of(rq.to_selection, to, "--to-selection");
    std::int64_t rows = transition ? 3 : te.second * (rq.to_value_type == std::optional<std::string>("vector3") ? 3 : 1);
    if (rq.to_cell && *rq.to_cell != "0") {      // rows on the to manifold's cells of several ranks, in rank order (a mixed form a column: 0-forms, 1-forms, 2-forms)
      if (transition || rq.to_selection || rq.to_value_type) throw Refused("--to-cell " + *rq.to_cell + ": rows on a manifold's cells; leave out --to-selection and --to-value-type");
      rows = 0;
      std::string prev;
      for (std::size_t a = 0; a <= rq.to_cell->size();) {
        const std::size_t b = std::min(rq.to_cell->find('+', a), rq.to_cell->size());
        const std::string c = rq.to_cell->substr(a, b - a);
        if (!prev.empty() && c <= prev) throw Refused("--to-cell " + *rq.to_cell + ": ranks in increasing order, joined by + (0+1+2)");
        const std::int64_t n = cell_count(to, c);
        if (n < 0) throw Refused("--to-cell " + *rq.to_cell + ": '" + to.name + "' states no count of its rank-" + c + " cells");
        rows += n; prev = c; a = b + 1;
      }
    }
    const std::int64_t cols = transition ? 4 : fe.second * (rq.from_value_type == std::optional<std::string>("vector3") ? 3 : 1);
    OperatorOut o;
    o.name = rq.name;
    o.output = rq.name;
    o.kind = rq.kind;
    o.from_manifold_id = from.id;
    o.to_manifold_id = to_node ? to_node->id : std::string();
    o.description = rq.description;
    o.data = v;
    o.params = parameters;
    o.producer = maker;
    if (transition) {   // as the Brainstorm MRI importer stores one: kind transition, the two systems, the affine [3 x 4]; the convention is said in the row and its producer record
      if (rq.kind == "added") o.kind = "transition";
      o.from_coordinate_system_id = coordinate_system_id(ts, *rq.from_coordinate_system, "--from-coordinate-system");
      o.to_coordinate_system_id = coordinate_system_id(ts, *rq.to_coordinate_system, "--to-coordinate-system");
      const std::string convention = *rq.to_coordinate_system + " = A [x y z 1]^T, the 3 x 4 affine A applied to the point's numbers in " + *rq.from_coordinate_system;
      if (!o.description) o.description = *rq.from_coordinate_system + " \xe2\x86\x92 " + *rq.to_coordinate_system + " (3x4 affine, " + convention + ")";
      if (!o.producer.is_object()) o.producer = Json::object();
      o.producer["convention"] = convention;
    }
    o.from_selection_id = fe.first;
    o.to_selection_id = te.first;
    if (rq.from_value_type) o.from_value_type = *rq.from_value_type;
    if (rq.to_value_type) o.to_value_type = *rq.to_value_type;
    if (rq.acquisition) o.acquisition = *rq.acquisition;
    if (rq.to_cell && *rq.to_cell != "0") o.to_cell = *rq.to_cell;
    if (rq.inverts) {   // a kernel of its forward model (the pair D106): the forward maps the kernel's ends swapped
      const auto g = ts.by_id_or_name(Cls::operator_, *rq.inverts);
      if (!g) throw Error(code::no_such_row, "the subject holds no operator named '" + *rq.inverts + "' (--inverts)");
      if (g->from_manifold_id != std::optional<std::string>(o.to_manifold_id) || g->to_manifold_id != std::optional<std::string>(o.from_manifold_id))
        throw Refused("--inverts " + *rq.inverts + ": it does not map '" + to.name + "' to '" + from.name + "' (an inverse maps the forward's ends swapped)");
      o.inverts_id = g->id;
      o.inverse_kind = "regularized";
    }
    if (analytic) {
      o.analytic = OperatorOut::Analytic{*rq.method, rows, cols};
    } else if (sparse) {
      if (v.shape.size() != 1) throw Refused("--data " + file_name(*rq.data) + " is " + shape_text(v.shape) + ": the nonzero values [nnz]");
      const Values ix = values_of(*rq.indices, "--indices"), ip = values_of(*rq.indptr, "--indptr");
      if (ix.i32.empty() && ix.u8.empty() && v.shape[0] > 0) throw Refused("--indices " + file_name(*rq.indices) + ": the column of each value, an integer");
      OperatorOut::Sparse sp;
      sp.layout = "csr";
      sp.n_rows = rows;
      sp.n_cols = cols;
      sp.indices = ix.i32;
      if (!ix.u8.empty()) sp.indices.assign(ix.u8.begin(), ix.u8.end());
      if (!ip.i32.empty()) sp.indptr.assign(ip.i32.begin(), ip.i32.end());
      else if (!ip.u8.empty()) sp.indptr.assign(ip.u8.begin(), ip.u8.end());
      else throw Refused("--indptr " + file_name(*rq.indptr) + ": the row offsets, integers");
      if (static_cast<std::int64_t>(sp.indptr.size()) != rows + 1)
        throw Refused("--indptr " + file_name(*rq.indptr) + " has " + std::to_string(sp.indptr.size()) + " offsets; an operator to '" + to.name + "' (" + std::to_string(rows) + " rows) has " + std::to_string(rows + 1));
      for (const auto c : sp.indices) if (c < 0 || c >= cols) throw Refused("--indices " + file_name(*rq.indices) + ": column " + std::to_string(c) + " is not one of the " + std::to_string(cols) + " of '" + from.name + "'");
      o.sparse = sp;
    } else if (!transition && v.shape != std::vector<std::int64_t>{rows, cols}) {
      throw Refused("--values " + file_name(*rq.values) + " is " + shape_text(v.shape) + "; an operator from '" + from.name + "' (" + std::to_string(cols) + ") to '" + to.name + "' (" +
                    std::to_string(rows) + ") is [" + std::to_string(rows) + " x " + std::to_string(cols) + "]");
    }
    const std::string path = u.path_of(o);
    const std::string moved = clear_name(ts, u, Cls::operator_, rq.name, path, rq.replace);
    o.id = given_id(ts, Cls::operator_, rq.id);
    const std::string id = u.operator_(o);
    Json out = stored("operator", rq.name, id, analytic ? std::string() : path, moved);
    out["layout"] = analytic ? "analytic" : sparse ? "csr" : "dense";
    out["shape"] = Json::array({rows, cols});
    if (analytic) out["method"] = *rq.method; else out["dtype"] = dtype_of(v);
    return out;
  });
}

CommandResult add_points(const AddPointsRequest& rq, const Progress& progress) {
  const Values v = values_of(rq.positions, "--positions");
  need_real(v, "--positions", rq.positions);
  const bool xyz = v.shape.size() == 2 && v.shape[1] == 3;
  if (v.shape.size() != 1 && !xyz) throw Refused("--positions " + file_name(rq.positions) + " is " + shape_text(v.shape) + ": positions [n x 3] or one coordinate each [n]");
  if (xyz && rq.require_coordinate_system && !rq.coordinate_system) throw Refused("--coordinate-system is required: the positions [n x 3] lie in one frame, and none is assumed for them (the subject's reference frame may count in another unit): state it (scs, mni, ...)");
  Json inputs = Json{{"positions", file_name(rq.positions)}};
  return in_unit(rq.dataset, rq.subject, author_of(rq), producer_of("add points", rq.created_by, inputs, rq.description), progress, [&](const Subject& ts, Unit& u) {
    PointsOut p;
    p.name = rq.name;
    p.output = rq.name;
    p.cs_key = rq.coordinate_system.value_or(xyz ? "scs" : rq.name);
    p.description = rq.description;
    p.positions = as_f64(v);                            // io stores a manifold's coordinates in float64
    p.id = given_id(ts, Cls::manifold, rq.id);
    const std::string path = u.path_of(p);
    const std::string moved = clear_name(ts, u, Cls::manifold, rq.name, path, rq.replace);
    const std::string id = u.points(p);
    Json out = stored("manifold", rq.name, id, path, moved);
    out["type"] = "points";
    out["n"] = v.shape[0];
    out["coordinate_system"] = p.cs_key;
    return out;
  });
}

CommandResult add_volume(const AddVolumeRequest& rq, const Progress& progress) {
  if (rq.name.empty()) throw Refused("--name: the name the volume is stored under");
  if (rq.shape.size() != 3 || std::any_of(rq.shape.begin(), rq.shape.end(), [](std::int64_t n) { return n < 1; })) throw Refused("--shape: the voxels along each of the three axes, three positive whole numbers (24,24,24)");
  std::vector<double> transform = rq.voxel_to_mm_values;
  Json inputs = Json::object();
  if (rq.voxel_to_mm) {
    if (!transform.empty()) throw Refused("--voxel-to-mm is given twice, as numbers and as an array");
    const Values v = values_of(*rq.voxel_to_mm, "--voxel-to-mm");
    need_real(v, "--voxel-to-mm", *rq.voxel_to_mm);
    if (v.size() != 16 || (v.shape != std::vector<std::int64_t>{16} && v.shape != std::vector<std::int64_t>{4, 4}))
      throw Refused("--voxel-to-mm " + file_name(*rq.voxel_to_mm) + " is " + shape_text(v.shape) + ": the 4 x 4 transform from voxel indices to millimetres, 16 numbers row by row");
    transform = as_f64(v).f64;
    inputs["voxel_to_mm"] = file_name(*rq.voxel_to_mm);
  }
  if (!transform.empty() && transform.size() != 16) throw Refused("--voxel-to-mm: 16 numbers, the 4 x 4 transform row by row (" + std::to_string(transform.size()) + " given)");
  if (!transform.empty() && (transform[12] != 0 || transform[13] != 0 || transform[14] != 0 || transform[15] != 1)) throw Refused("--voxel-to-mm: the last row of the transform is 0 0 0 1");
  std::vector<std::string> axes = rq.axes.empty() ? std::vector<std::string>{"i", "j", "k"} : rq.axes;
  if (axes.size() != 3) throw Refused("--axes: three names (i,j,k)");
  inputs["shape"] = rq.shape;
  return in_unit(rq.dataset, rq.subject, author_of(rq), producer_of("add volume", rq.created_by, inputs, rq.description), progress, [&](const Subject& ts, Unit& u) {
    VolumeOut o;
    o.name = rq.name;
    o.output = rq.name;
    o.shape = rq.shape;
    o.voxel_to_mm = transform;
    o.axes = axes;
    o.coordinate_system = rq.coordinate_system;
    o.description = rq.description;
    o.id = given_id(ts, Cls::manifold, rq.id);
    const std::string path = u.path_of(o);
    const std::string moved = clear_name(ts, u, Cls::manifold, rq.name, path, rq.replace);
    const std::string id = u.volume(o);
    Json out = stored("manifold", rq.name, id, path, moved);
    out["type"] = "volume";
    out["shape"] = rq.shape;
    out["axes"] = axes;
    return out;
  });
}

CommandResult add_line(const AddLineRequest& rq, const Progress& progress) {
  if (rq.unit.empty()) throw Refused("--unit: the unit of the line's coordinates (s for a time line)");
  Values coordinates, kinds;
  Json inputs = Json::object();
  if (rq.coordinates) {   // a line whose points are not evenly spaced: its coordinates, and a code a point
    if (rq.n || rq.spacing || rq.origin) throw Refused("--coordinates gives every point: leave out --n, --spacing and --origin");
    if (rq.dimension == "time" || rq.dimension == "frequency" || rq.dimension == "phase")
      throw Refused("--coordinates stores a line whose points are not evenly spaced (an operator's spectrum: --dimension eigenvalue; a parameter's values: --dimension NAME); a " + rq.dimension + " line is evenly spaced: --n and --spacing");
    coordinates = values_of(*rq.coordinates, "--coordinates");
    need_real(coordinates, "--coordinates", *rq.coordinates);
    if (coordinates.shape.size() != 1 || coordinates.shape[0] < 1) throw Refused("--coordinates " + file_name(*rq.coordinates) + " is " + shape_text(coordinates.shape) + ": one coordinate a point [n]");
    coordinates = as_f64(coordinates);
    inputs["coordinates"] = file_name(*rq.coordinates);
    if (rq.kinds) {
      kinds = values_of(*rq.kinds, "--kinds");
      if (!kinds.f32.empty() || !kinds.f64.empty()) throw Refused("--kinds " + file_name(*rq.kinds) + " holds " + dtype_of(kinds) + " values: one integer code a point");
      if (kinds.shape != coordinates.shape) throw Refused("--kinds " + file_name(*rq.kinds) + " is " + shape_text(kinds.shape) + "; one code a point is " + shape_text(coordinates.shape));
      if (kinds.i32.empty()) kinds.i32.assign(kinds.u8.begin(), kinds.u8.end());
      inputs["kinds"] = file_name(*rq.kinds);
    }
  } else {
    if (rq.kinds) throw Refused("--kinds goes with --coordinates");
    if (!rq.n) throw Refused("give --n and --spacing (an evenly spaced line), or --coordinates (points as given)");
    if (!rq.spacing) throw Refused("--spacing: the line's step, in --unit");
    if (*rq.n < 1) throw Refused("--n: a line has at least one point");
    if (!(*rq.spacing > 0) || !std::isfinite(*rq.spacing)) throw Refused("--spacing: a positive number (the line's step, in --unit)");
    if (rq.dimension == "time" && rq.unit != "s") throw Refused("a time line is in seconds (--unit s), the clock every recording is read on");
    if (rq.dimension == "phase") {                                         // a PHASE line: radians over one cycle [0, 2 pi), periodic (its last point joins the first)
      if (rq.unit != "rad") throw Refused("a phase line is in radians (--unit rad)");
      const double origin = rq.origin.value_or(0), span = static_cast<double>(*rq.n) * *rq.spacing;
      if (origin < 0 || origin >= 2 * M_PI || std::abs(span - 2 * M_PI) > 1e-9 * 2 * M_PI)
        throw Refused("a phase line covers one cycle [0, 2 pi): --n times --spacing is 2 pi (" + std::to_string(span) + " given) and --origin lies in [0, 2 pi)");
    }
  }
  return in_unit(rq.dataset, rq.subject, author_of(rq), producer_of("add line", rq.created_by, inputs, std::nullopt), progress, [&](const Subject& ts, Unit& u) {
    LineOut l;
    l.name = rq.name;
    l.id = given_id(ts, Cls::manifold, rq.id);
    if (rq.id && rq.coordinates) throw Refused("a made line kept under its id is evenly spaced (--n and --spacing)");
    l.n = rq.n.value_or(0);
    l.spacing = rq.spacing.value_or(1);
    l.origin = rq.origin.value_or(0);
    l.unit = rq.unit;
    l.dimension = rq.dimension;
    const bool eigen = rq.dimension == "eigenvalue" || rq.dimension.rfind("eigenvalue:", 0) == 0;
    if (rq.coordinates) { l.coordinates = coordinates.f64; l.kinds = kinds.i32; l.n = static_cast<std::int64_t>(l.coordinates.size()); l.folder = eigen ? "eigen" : "line"; l.cs_key = rq.dimension; }
    else if (rq.dimension == "time") { l.folder = "time"; l.cs_key = "clock"; }
    else if (rq.dimension != "frequency") { l.folder = rq.dimension == "phase" ? "phase" : "line"; l.cs_key = rq.dimension; l.periodic = rq.dimension == "phase"; }
    std::string moved;
    if (const auto have = ts.by_id_or_name(Cls::manifold, rq.name)) {
      if (!rq.replace) throw Error(code::already_exists, "the subject already holds a manifold named '" + rq.name + "': pass --replace to move it aside");
      moved = u.replace(Cls::manifold, have->path.value_or(""), true, "manifold " + rq.name);
    }
    const std::string id = u.line(l);
    Json out = stored("manifold", rq.name, id, ts.by_id(Cls::manifold, id) ? ts.by_id(Cls::manifold, id)->path.value_or("") : std::string(), moved);
    out["type"] = "line";
    out["n"] = l.n;
    out["dimension"] = rq.dimension;
    if (rq.coordinates) out["spacing"] = "uneven";
    return out;
  });
}

CommandResult add_product(const AddProductRequest& rq, const Progress& progress) {
  if (rq.name.empty()) throw Refused("--name: the name the product is stored under");
  if (rq.factors.size() < 2) throw Refused("--factors A,B: the manifolds the product is of, two or more, in axis order");
  return in_unit(rq.dataset, rq.subject, author_of(rq), producer_of("add product", rq.created_by, Json{{"factors", rq.factors}}, std::nullopt), progress, [&](const Subject& ts, Unit& u) {
    if (ts.by_id_or_name(Cls::manifold, rq.name)) throw Error(code::already_exists, "the subject already holds a manifold named '" + rq.name + "'");
    ProductOut p;
    Json names = Json::array();
    for (const std::string& f : rq.factors) {
      const Node m = require_manifold(ts, f, "--factors");
      if (m.type == std::optional<std::string>("product")) throw Refused("--factors " + f + " is a product: the factors of a product are not products themselves");
      p.factors.push_back(m.id);
      names.push_back(m.name);
    }
    p.name = rq.name;
    p.id = given_id(ts, Cls::manifold, rq.id);
    const std::string id = u.product(p);
    const auto made = ts.by_id(Cls::manifold, id);
    if (made && made->name != rq.name) throw Error(code::already_exists, "the factors already make the product '" + made->name + "'");
    if (rq.id && id != *rq.id) throw Error(code::already_exists, "the factors already make a stored product (" + id + ")");
    Json out = stored("manifold", rq.name, id, std::string(), std::string());
    out["type"] = "product";
    out["factors"] = names;
    out["n"] = made && made->n_vertices ? Json(*made->n_vertices) : Json();
    return out;
  });
}


// ---- what `begin` of a write in pieces checks (pieces.h): the one-shot command's refusals that do not need the values ----
namespace pieces {

void plan_field(const AddFieldRequest& rq, const std::vector<std::int64_t>& shape, const Progress& progress) {
  need_options({{"--subject", rq.subject}, {"--name", rq.name}, {"--manifold", rq.manifold}}, ArrayInput("-"), "");
  const std::vector<std::int64_t> elem = element_shape(rq.value_type);
  const std::string cell = rq.cell.value_or("0");
  if (rq.time && cell != "0") throw Refused("a time-resolved field (--time) lies on the manifold's vertices (--cell 0)");
  Lease lease = open_reader(rq.dataset, rq.subject, progress);
  SubjectWriter sub = SubjectWriter::open(*lease, rq.subject);
  const Subject ts = Subject::of(sub);
  const FieldShape plan = plan_field_shape(ts, rq, elem, cell);
  if (shape != plan.want) throw Refused(field_shape_message(plan, rq, "--shape", shape, cell));
  if (ts.by_id_or_name(Cls::field, rq.name) && !rq.replace) throw Error(code::already_exists, "the subject already holds a field named '" + rq.name + "': pass --replace to move it aside");
  if (rq.derived_from && !ts.by_id_or_name(Cls::field, *rq.derived_from)) throw Error(code::no_such_row, "the subject holds no field named '" + *rq.derived_from + "' (--derived-from)");
  if (rq.by_operator && !ts.by_id_or_name(Cls::operator_, *rq.by_operator)) throw Error(code::no_such_row, "the subject holds no operator named '" + *rq.by_operator + "' (--by-operator)");
  (void)maker_producer(rq.producer);
}

void plan_statistic(const AddStatisticRequest& rq, const std::vector<std::int64_t>& shape, const Progress& progress) {
  need_options({{"--subject", rq.subject}, {"--name", rq.name}, {"--measure", rq.measure}, {"--method", rq.method}}, ArrayInput("-"), "");
  check_statistic_rank(rq, shape, "--shape");
  Lease lease = open_reader(rq.dataset, rq.subject, progress);
  SubjectWriter sub = SubjectWriter::open(*lease, rq.subject);
  const Subject ts = Subject::of(sub);
  for (std::size_t i = 0; i < rq.axes.size(); ++i) check_statistic_axis(statistic_axis(ts, rq.axes[i]), shape[i], "--shape " + shape_text(shape));
  if (ts.by_id_or_name(Cls::statistic, rq.name) && !rq.replace) throw Error(code::already_exists, "the subject already holds a statistic named '" + rq.name + "': pass --replace to move it aside");
  if (rq.of_field && !ts.by_id_or_name(Cls::field, *rq.of_field)) throw Error(code::no_such_row, "the subject holds no field named '" + *rq.of_field + "' (--of-field)");
  if (rq.partition && !ts.by_id_or_name(Cls::selection, *rq.partition)) throw Error(code::no_such_row, "the subject holds no selection named '" + *rq.partition + "' (--partition)");
  (void)maker_producer(rq.producer);
  if (rq.declare) (void)statistic_declaration(*rq.declare);
}

void plan_measurements(const AddMeasurementsRequest& rq, const std::vector<std::int64_t>& shape, const Progress& progress) {
  if (rq.measure.size() != 1 || rq.measure.front().find('=') != std::string::npos || !rq.measure_arrays.empty())
    throw Refused("a write of measurements in pieces is of ONE measure: begin names it (--measure NAME) with --shape and --dtype; append gives each region's values");
  need_options({{"--subject", rq.subject}, {"--selection", rq.selection}}, ArrayInput("-"), "");
  const std::string measure = rq.measure.front();
  (void)measurement_declarations(rq.declare, {measure});
  (void)maker_producer(rq.producer);
  Lease lease = open_reader(rq.dataset, rq.subject, progress);
  SubjectWriter sub = SubjectWriter::open(*lease, rq.subject);
  const Subject ts = Subject::of(sub);
  const auto sel = ts.by_id_or_name(Cls::selection, rq.selection);
  if (!sel) throw Error(code::no_such_row, "the subject holds no selection named '" + rq.selection + "' (--selection)");
  std::optional<Node> field;
  if (rq.field) {
    field = ts.by_id_or_name(Cls::field, *rq.field);
    if (!field) throw Error(code::no_such_row, "the subject holds no field named '" + *rq.field + "' (--field)");
  }
  std::int64_t n_members = 0;
  try { n_members = static_cast<std::int64_t>(ts.element_members(sel->id).member_codes.size()); } catch (const Error&) {}
  if (!n_members && sel->n_members) n_members = *sel->n_members;
  if (shape.empty() || shape[0] != n_members || shape.size() > 3)
    throw Refused("--shape " + shape_text(shape) + ": the values of '" + sel->name + "' are [" + std::to_string(n_members) + "], [" + std::to_string(n_members) + " x N] or [" + std::to_string(n_members) + " x N x C]");
  if (shape.size() >= 2 && !field) throw Refused("--measure " + measure + ": an array a member is a measurement OF a field: give --field");
  if (ts.has_measure(sel->id, measure, field ? std::optional<std::string>(field->id) : std::nullopt) && !rq.replace)
    throw Error(code::already_exists, "'" + sel->name + "' already holds the measure '" + measure + "'" + (field ? " of " + field->name : std::string()) + ": pass --replace");
}

}  // namespace pieces

}  // namespace nxr::io::task
