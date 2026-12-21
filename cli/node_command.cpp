// nxr-neuro read <class> · add <class> (docs/specs/2026-11-19-io-service.md, section 4): one stored node by name, read as arrays; what a user computed, stored as one unit.
//
//   nxr-neuro read field --dataset D --subject S --name N [--from S --to S | --all] [--rows 0,2] [--projectors active|none|NAME[,NAME...]] [--shape-only | --projection-only] [--out FILE.npy]
//   nxr-neuro read statistic | operator --dataset D --subject S --name N [--out FILE.npy]
//   nxr-neuro read selection --dataset D --subject S --name N [--measure M [--field F]] [--out FILE.npy]
//   nxr-neuro read manifold --dataset D --subject S --name N [--family NAME] [--out FILE.npy]
//   (every read <class> but a time-resolved field also takes --region START:STOP,... (each array's part, per leading axis))
//   nxr-neuro add field --dataset D --subject S --name N --manifold M --values FILE.npy [--time LINE] [--value-type T] [--kind K] [--unit U] [--cell 0|1|2] [--derived-from F] [--description TEXT] [--replace]
//   nxr-neuro add selection --dataset D --subject S --name N --manifold M --type partition|set|indices|spans (--members | --indices | --spans FILE.npy) [--entries A,B] [--description TEXT] [--replace]
//   nxr-neuro add statistic --dataset D --subject S --name N --measure M --method X --values FILE.npy --axes NAME:MANIFOLD ... [--value-type T] [--of-field F] [--partition P] [--unit U] [--description TEXT] [--replace]
//   nxr-neuro add measurements --dataset D --subject S --selection SEL --measure NAME=FILE.npy ... [--declare JSON ...] [--producer JSON] [--field F] [--unit U] [--replace]
//   (or ONE measure in pieces: --begin --measure NAME --shape N,... --dtype T; --append --write ID --region A:B,... --values R.npy; --commit --write ID)
//   nxr-neuro add operator --dataset D --subject S --name N --from-manifold A --to-manifold B (--values FILE.npy | --data F --indices F --indptr F) [--kind K] [--description TEXT] [--replace]
//   nxr-neuro add operator --dataset D --subject S --name N --from-manifold A --from-coordinate-system SPACE:NAME --to-coordinate-system SPACE:NAME --values AFFINE_3x4.npy   (a transition)
//   nxr-neuro add points --dataset D --subject S --name N --positions FILE.npy [--coordinate-system KEY] [--description TEXT] [--replace]
//   nxr-neuro add volume --dataset D --subject S --name N --shape NI,NJ,NK [--voxel-to-mm 16,numbers,row,by,row|FILE.npy] [--axes i,j,k] [--coordinate-system KEY] [--description TEXT] [--replace]
//   nxr-neuro add line --dataset D --subject S --name N --n N --spacing X --unit U [--origin X] [--dimension time|frequency|...] [--replace]
//   nxr-neuro add line --dataset D --subject S --name N --coordinates FILE.npy --dimension eigenvalue --unit U [--kinds FILE.npy] [--replace]
//   nxr-neuro add product --dataset D --subject S --name N --factors A,B
//   nxr-neuro add dictionary --dataset D [--subject S] --name N --scope dataset|subject --entries FILE.json [--description TEXT]
//   nxr-neuro edit manifold --dataset D --subject S --name N [--primary yes|no] [--label TEXT] [--description TEXT]
//   nxr-neuro edit operator --dataset D --subject S --name N --status 0|1 [--note TEXT] [--by TEXT]   (a projector's status)
//   nxr-neuro edit dictionary --dataset D [--subject S] --name N (--entry CODE [--name-of TEXT] [--label TEXT] [--colour #rrggbb] [--description TEXT] [--params JSON] | --entries FILE.json --replace)
//   (add field also takes --by-operator NAME, --contribution SUBJECT:FIELD[:WEIGHT] ..., --producer JSON; add selection --of-field NAME, --weights FILE.npy, --producer JSON;
//    add operator --layout analytic --method NAME [--params JSON] [--from-selection NAME] [--producer JSON]; every add takes --by TEXT, the author recorded as created_by)
//
// Arrays go in and out as .npy files (C order, little-endian, the stored precision). The command parses, calls its library function once (nxr/pipelines/face.h for read,
// nxr/io/task/commands.h for add) and prints the result.
#include <algorithm>
#include <array>
#include <set>
#include <string>
#include <vector>

#include "cli.h"
#include "registry.h"
#include "nxr/io/chunk_loop.h"
#include "nxr/io/errors.h"
#ifdef NXR_NEURO_WITH_PIPELINES
#include "nxr/pipelines/face.h"
#endif

using namespace cli;
namespace task = nxr::io::task;

namespace {

double number_of(const std::string& prog, const std::string& option, const std::string& text) {
  try {
    std::size_t used = 0;
    const double v = std::stod(text, &used);
    if (used == text.size()) return v;
  } catch (const std::exception&) {}
  throw Usage(prog + ": error: argument " + option + ": a number (got '" + text + "')");
}
std::int64_t integer_of(const std::string& prog, const std::string& option, const std::string& text) {
  try {
    std::size_t used = 0;
    const long long v = std::stoll(text, &used);
    if (used == text.size()) return v;
  } catch (const std::exception&) {}
  throw Usage(prog + ": error: argument " + option + ": a whole number (got '" + text + "')");
}

void need_noun(const std::vector<std::string>& argv, const std::string& verb, const char* nouns) {
  if (argv.empty()) throw Usage("nxr-neuro " + verb + ": error: the following arguments are required: what (" + nouns + ")");
}


// --region START:STOP,...: [start, stop) for each axis
std::vector<std::array<std::int64_t, 2>> region_of(const std::string& prog, const std::string& text) {
  std::vector<std::array<std::int64_t, 2>> region;
  for (const auto& r : split_commas(text)) {
    const auto colon = r.find(':');
    if (colon == std::string::npos) throw Usage(prog + ": error: argument --region: START:STOP for each axis, comma separated (got '" + r + "')");
    region.push_back({integer_of(prog, "--region", r.substr(0, colon)), integer_of(prog, "--region", r.substr(colon + 1))});
  }
  return region;
}

// a write in pieces (commands.h `PieceOptions`): --begin --shape N,N --dtype D | --append --write ID --region A:B,C:D --values FILE.npy | --commit --write ID
task::PieceOptions piece_of(const std::string& prog, const Args& a) {
  task::PieceOptions p;
  p.begin = a.flag.count("--begin") > 0;
  p.append = a.flag.count("--append") > 0;
  p.commit = a.flag.count("--commit") > 0;
  p.write = a.maybe("--write");
  if (const auto v = a.maybe("--shape")) {
    std::vector<std::int64_t> shape;
    for (const auto& d : split_commas(*v)) shape.push_back(integer_of(prog, "--shape", d));
    p.shape = shape;
  }
  p.dtype = a.maybe("--dtype");
  if (const auto v = a.maybe("--region")) p.region = region_of(prog, *v);
  return p;
}

}  // namespace

static task::CommandResult read_subject_call(const task::ReadSubjectRequest& rq) {
#ifdef NXR_NEURO_WITH_PIPELINES
  return nxr::pipelines::face::read_subject(rq, progress());   // with the nodes' types
#else
  return task::read_subject(rq, progress());
#endif
}
static task::CommandResult list_class_call(const task::ListClassRequest& rq) {
#ifdef NXR_NEURO_WITH_PIPELINES
  return nxr::pipelines::face::list_class(rq, progress());
#else
  return task::list_class(rq, progress());
#endif
}

// ── nxr-neuro read subject: what a subject holds, every node's description ──
static int read_subject_main(const std::vector<std::string>& rest) {
  const std::string prog = "nxr-neuro read subject";
  const Args a = parse(prog, rest, {"--dataset", "--subject", "--classes"}, {"--related"}, {"--dataset", "--subject"});
  task::ReadSubjectRequest rq;
  rq.dataset = a.get("--dataset");
  rq.subject = a.get("--subject");
  if (const auto v = a.maybe("--classes")) rq.classes = split_commas(*v);
  rq.related = a.flag.count("--related") > 0;
  emit_result(call(prog, [&] { return read_subject_call(rq); }).result);
  return 0;
}

// ── nxr-neuro list fields|manifolds|selections|operators|statistics|dictionaries|spaces|acquisitions|jobs ──
int list_class_main(const std::string& what, const std::vector<std::string>& rest) {
  const std::string prog = "nxr-neuro list " + what;
  std::set<std::string> valued = {"--dataset", "--subject", "--limit", "--after", "--columns"};
  if (what != "jobs") valued.insert("--name");
  if (what != "acquisitions") valued.insert("--kind");
  if (what == "manifolds" || what == "fields" || what == "selections" || what == "operators" || what == "statistics") valued.insert("--on");
  const Args a = parse(prog, rest, valued, {}, {"--dataset"}, 0, {});
  task::ListClassRequest rq;
  rq.cls = what;
  rq.dataset = a.get("--dataset");
  rq.subject = a.maybe("--subject");
  rq.name = a.maybe("--name");
  rq.kind = a.maybe("--kind");
  rq.on = a.maybe("--on");
  rq.after = a.maybe("--after");
  if (const auto v = a.maybe("--limit")) rq.limit = integer_of(prog, "--limit", *v);
  if (const auto v = a.maybe("--columns")) rq.columns = split_commas(*v);
  emit_result(call(prog, [&] { return list_class_call(rq); }).result);
  return 0;
}

// ── nxr-neuro read field|statistic|operator|selection|manifold ──
int read_node_main(const std::vector<std::string>& argv) {
  if (!argv.empty() && argv[0] == "subject") return read_subject_main(std::vector<std::string>(argv.begin() + 1, argv.end()));
#ifdef NXR_NEURO_WITH_PIPELINES
  need_noun(argv, "read", "subject, field, statistic, operator, selection, manifold");
  const std::string what = argv[0];
  const std::vector<std::string> rest(argv.begin() + 1, argv.end());
  const std::string prog = "nxr-neuro read " + what;
  std::set<std::string> valued = {"--dataset", "--subject", "--name", "--out", "--region"}, flags;
  if (what == "field") { valued.insert({"--from", "--to", "--rows", "--projectors", "--onto"}); flags = {"--all", "--shape-only", "--projection-only"}; }
  else if (what == "operator") valued.insert("--onto");
  else if (what == "selection") valued.insert({"--measure", "--field", "--of-statistic", "--rows-on"});
  else if (what == "manifold") valued.insert("--family");
  else if (what != "statistic" && what != "operator") throw Usage("nxr-neuro read: error: argument what: invalid choice: '" + what + "'");
  const Args a = parse(prog, rest, valued, flags, {"--dataset", "--subject", "--name"});
  namespace face = nxr::pipelines::face;
  face::ReadNodeRequest rq;
  rq.dataset = a.get("--dataset");
  rq.subject = a.get("--subject");
  rq.name = a.get("--name");
  if (const auto v = a.maybe("--from")) rq.from = parse_time("--from", *v);
  if (const auto v = a.maybe("--to")) rq.to = parse_time("--to", *v);
  rq.all = a.flag.count("--all") > 0;
  rq.shape_only = a.flag.count("--shape-only") > 0;
  rq.projection_only = a.flag.count("--projection-only") > 0;
  if (const auto v = a.maybe("--rows")) for (const auto& r : split_commas(*v)) rq.rows.push_back(static_cast<std::int32_t>(integer_of(prog, "--rows", r)));
  if (const auto v = a.maybe("--projectors")) {
    try { nxr::io::projectors_from(*v); } catch (const nxr::io::Error& e) { throw Usage(prog + ": error: argument --projectors: " + e.what()); }
    rq.projectors = *v;                                                // active | none | NAME[,NAME...]: the names are checked against the channels' projectors when read
  }
  rq.measure = a.maybe("--measure");
  rq.field = a.maybe("--field");
  rq.of_statistic = a.maybe("--of-statistic");
  rq.rows_on = a.maybe("--rows-on");
  rq.family = a.maybe("--family");
  rq.onto = a.maybe("--onto");
  rq.out = a.maybe("--out");
  if (const auto v = a.maybe("--region")) rq.region = region_of(prog, *v);
  const auto r = call(prog, [&] {
    if (what == "field") return face::read_field(rq);
    if (what == "statistic") return face::read_statistic(rq);
    if (what == "operator") return face::read_operator(rq);
    if (what == "selection") return face::read_selection(rq);
    return face::read_manifold(rq);
  });
  emit_result(r.result);
  return 0;
#else
  (void)argv;
  throw nxr::io::Error(nxr::io::code::unsupported, "nxr-neuro read <class> needs the pipelines: build with -DNXR_NEURO_BUILD_PIPELINES=ON");
#endif
}

// ── nxr-neuro add field|selection|statistic|measurements|operator|points|line|product|dictionary|fibres ──
int add_node_main(const std::vector<std::string>& argv) {
  need_noun(argv, "add", "field, selection, statistic, measurements, operator, points, line, product, dictionary, fibres");
  const std::string what = argv[0];
  const std::vector<std::string> rest(argv.begin() + 1, argv.end());
  const std::string prog = "nxr-neuro add " + what;
  const std::string by = stamp();
  auto common = [&](const Args& a, auto& rq) {
    rq.dataset = a.get("--dataset");
    rq.subject = a.get("--subject");
    rq.replace = a.flag.count("--replace") > 0;
    rq.created_by = by;
    rq.by = a.maybe("--by");
  };
  task::CommandResult r;
  if (what == "field") {
    const Args a = parse(prog, rest, {"--by", "--dataset", "--subject", "--name", "--manifold", "--values", "--time", "--value-type", "--kind", "--unit", "--cell", "--derived-from", "--description", "--by-operator", "--producer", "--contribution",
                                      "--write", "--shape", "--dtype", "--region"},
                         {"--replace", "--begin", "--append", "--commit"}, {"--dataset"}, 0, {"--contribution"});
    task::AddFieldRequest rq;
    rq.dataset = a.get("--dataset");
    rq.subject = a.maybe("--subject").value_or("");
    rq.replace = a.flag.count("--replace") > 0;
    rq.created_by = by;
    rq.by = a.maybe("--by");
    rq.piece = piece_of(prog, a);
    rq.name = a.maybe("--name").value_or("");
    rq.manifold = a.maybe("--manifold").value_or("");
    if (const auto v = a.maybe("--values")) rq.values = *v;
    rq.time = a.maybe("--time");
    if (const auto v = a.maybe("--value-type")) rq.value_type = *v;
    if (const auto v = a.maybe("--kind")) rq.kind = *v;
    rq.unit = a.maybe("--unit");
    rq.cell = a.maybe("--cell");
    rq.derived_from = a.maybe("--derived-from");
    rq.description = a.maybe("--description");
    rq.by_operator = a.maybe("--by-operator");
    rq.contribution = values_of(a, "--contribution");
    rq.producer = a.maybe("--producer");
    r = call(prog, [&] { return task::add_field(rq, progress()); });
  } else if (what == "selection") {
    const Args a = parse(prog, rest, {"--by", "--dataset", "--subject", "--name", "--manifold", "--type", "--members", "--indices", "--spans", "--entries", "--description", "--of-field", "--weights", "--producer"}, {"--replace"},
                         {"--dataset", "--subject", "--name", "--manifold", "--type"});
    task::AddSelectionRequest rq;
    common(a, rq);
    rq.name = a.get("--name");
    rq.manifold = a.get("--manifold");
    rq.type = a.get("--type");
    rq.members = a.maybe("--members");
    rq.indices = a.maybe("--indices");
    rq.spans = a.maybe("--spans");
    if (const auto v = a.maybe("--entries")) rq.entries = split_commas(*v);
    rq.description = a.maybe("--description");
    rq.of_field = a.maybe("--of-field");
    rq.weights = a.maybe("--weights");
    rq.producer = a.maybe("--producer");
    r = call(prog, [&] { return task::add_selection(rq, progress()); });
  } else if (what == "statistic") {
    const Args a = parse(prog, rest, {"--by", "--dataset", "--subject", "--name", "--measure", "--method", "--values", "--value-type", "--of-field", "--partition", "--unit", "--description", "--write", "--shape", "--dtype", "--region", "--producer", "--declare"},
                         {"--replace", "--begin", "--append", "--commit"}, {"--dataset"}, 0, {"--axes"});
    task::AddStatisticRequest rq;
    rq.dataset = a.get("--dataset");
    rq.subject = a.maybe("--subject").value_or("");
    rq.replace = a.flag.count("--replace") > 0;
    rq.created_by = by;
    rq.by = a.maybe("--by");
    rq.piece = piece_of(prog, a);
    rq.name = a.maybe("--name").value_or("");
    rq.measure = a.maybe("--measure").value_or("");
    rq.method = a.maybe("--method").value_or("");
    if (const auto v = a.maybe("--values")) rq.values = *v;
    rq.axes = values_of(a, "--axes");
    if (const auto v = a.maybe("--value-type")) rq.value_type = *v;
    rq.of_field = a.maybe("--of-field");
    rq.partition = a.maybe("--partition");
    rq.unit = a.maybe("--unit");
    rq.description = a.maybe("--description");
    rq.producer = a.maybe("--producer");
    rq.declare = a.maybe("--declare");
    r = call(prog, [&] { return task::add_statistic(rq, progress()); });
  } else if (what == "measurements") {
    const Args a = parse(prog, rest, {"--by", "--dataset", "--subject", "--selection", "--field", "--unit", "--producer", "--values", "--write", "--shape", "--dtype", "--region", "--rows-on"},
                         {"--replace", "--begin", "--append", "--commit"}, {"--dataset"}, 0, {"--measure", "--declare"});
    task::AddMeasurementsRequest rq;
    rq.dataset = a.get("--dataset");
    rq.subject = a.maybe("--subject").value_or("");
    rq.replace = a.flag.count("--replace") > 0;
    rq.created_by = by;
    rq.by = a.maybe("--by");
    rq.piece = piece_of(prog, a);
    rq.selection = a.maybe("--selection").value_or("");
    rq.field = a.maybe("--field");
    rq.unit = a.maybe("--unit");
    rq.measure = values_of(a, "--measure");
    rq.declare = values_of(a, "--declare");
    rq.producer = a.maybe("--producer");
    rq.rows_on = a.maybe("--rows-on");
    if (const auto v = a.maybe("--values")) rq.measure_arrays.emplace_back("", task::ArrayInput(*v));   // a write in pieces: the region's values of its one measure
    if (rq.measure.empty() && rq.measure_arrays.empty() && !rq.piece.active()) throw Usage(prog + ": error: the following arguments are required: --measure");
    r = call(prog, [&] { return task::add_measurements(rq, progress()); });
  } else if (what == "operator") {
    const Args a = parse(prog, rest, {"--by", "--dataset", "--subject", "--name", "--kind", "--from-manifold", "--to-manifold", "--values", "--data", "--indices", "--indptr", "--description", "--layout", "--method", "--params", "--from-selection", "--from-coordinate-system", "--to-coordinate-system", "--producer", "--to-selection", "--from-value-type", "--to-cell", "--to-value-type", "--acquisition", "--inverts"}, {"--replace"},
                         {"--dataset", "--subject", "--name", "--from-manifold"});
    task::AddOperatorRequest rq;
    common(a, rq);
    rq.name = a.get("--name");
    if (const auto v = a.maybe("--kind")) rq.kind = *v;
    rq.from_manifold = a.get("--from-manifold");
    if (const auto v = a.maybe("--to-manifold")) rq.to_manifold = *v;
    rq.values = a.maybe("--values");
    rq.data = a.maybe("--data");
    rq.indices = a.maybe("--indices");
    rq.indptr = a.maybe("--indptr");
    rq.description = a.maybe("--description");
    rq.layout = a.maybe("--layout");
    rq.method = a.maybe("--method");
    rq.params = a.maybe("--params");
    rq.from_selection = a.maybe("--from-selection");
    rq.from_coordinate_system = a.maybe("--from-coordinate-system");
    rq.to_coordinate_system = a.maybe("--to-coordinate-system");
    rq.producer = a.maybe("--producer");
    rq.to_selection = a.maybe("--to-selection");
    rq.from_value_type = a.maybe("--from-value-type");
    rq.to_value_type = a.maybe("--to-value-type");
    rq.acquisition = a.maybe("--acquisition");
    rq.inverts = a.maybe("--inverts");
    rq.to_cell = a.maybe("--to-cell");
    r = call(prog, [&] { return task::add_operator(rq, progress()); });
  } else if (what == "points") {
    const Args a = parse(prog, rest, {"--by", "--dataset", "--subject", "--name", "--positions", "--coordinate-system", "--description"}, {"--replace"}, {"--dataset", "--subject", "--name", "--positions"});
    task::AddPointsRequest rq;
    common(a, rq);
    rq.name = a.get("--name");
    rq.positions = a.get("--positions");
    rq.coordinate_system = a.maybe("--coordinate-system");
    rq.require_coordinate_system = true;
    rq.description = a.maybe("--description");
    r = call(prog, [&] { return task::add_points(rq, progress()); });
  } else if (what == "volume") {
    const Args a = parse(prog, rest, {"--by", "--dataset", "--subject", "--name", "--shape", "--voxel-to-mm", "--axes", "--coordinate-system", "--description"}, {"--replace"},
                         {"--dataset", "--subject", "--name", "--shape"});
    task::AddVolumeRequest rq;
    common(a, rq);
    rq.name = a.get("--name");
    for (const auto& d : split_commas(a.get("--shape"))) rq.shape.push_back(integer_of(prog, "--shape", d));
    if (const auto v = a.maybe("--voxel-to-mm")) {
      if (v->size() > 4 && v->compare(v->size() - 4, 4, ".npy") == 0) rq.voxel_to_mm = *v;
      else for (const auto& d : split_commas(*v)) rq.voxel_to_mm_values.push_back(number_of(prog, "--voxel-to-mm", d));
    }
    if (const auto v = a.maybe("--axes")) rq.axes = split_commas(*v);
    rq.coordinate_system = a.maybe("--coordinate-system");
    rq.description = a.maybe("--description");
    r = call(prog, [&] { return task::add_volume(rq, progress()); });
  } else if (what == "line") {
    const Args a = parse(prog, rest, {"--by", "--dataset", "--subject", "--name", "--n", "--spacing", "--origin", "--unit", "--dimension", "--coordinates", "--kinds"}, {"--replace"},
                         {"--dataset", "--subject", "--name", "--unit"});
    task::AddLineRequest rq;
    common(a, rq);
    rq.name = a.get("--name");
    if (const auto v = a.maybe("--n")) rq.n = integer_of(prog, "--n", *v);
    if (const auto v = a.maybe("--spacing")) rq.spacing = number_of(prog, "--spacing", *v);
    if (const auto v = a.maybe("--origin")) rq.origin = number_of(prog, "--origin", *v);
    rq.unit = a.get("--unit");
    if (const auto v = a.maybe("--dimension")) rq.dimension = *v;
    rq.coordinates = a.maybe("--coordinates");
    rq.kinds = a.maybe("--kinds");
    r = call(prog, [&] { return task::add_line(rq, progress()); });
  } else if (what == "product") {
    const Args a = parse(prog, rest, {"--by", "--dataset", "--subject", "--name", "--factors"}, {}, {"--dataset", "--subject", "--name", "--factors"});
    task::AddProductRequest rq;
    rq.dataset = a.get("--dataset");
    rq.subject = a.get("--subject");
    rq.created_by = by;
    rq.by = a.maybe("--by");
    rq.name = a.get("--name");
    rq.factors = split_commas(a.get("--factors"));
    r = call(prog, [&] { return task::add_product(rq, progress()); });
  } else if (what == "dictionary") {
    const Args a = parse(prog, rest, {"--by", "--dataset", "--subject", "--name", "--scope", "--entries", "--description"}, {}, {"--dataset", "--name", "--scope", "--entries"}, 0, {});
    task::AddDictionaryRequest rq;
    rq.dataset = a.get("--dataset");
    rq.subject = a.maybe("--subject");
    rq.created_by = by;
    rq.by = a.maybe("--by");
    rq.name = a.get("--name");
    rq.scope = a.get("--scope");
    rq.entries = a.get("--entries");
    rq.description = a.maybe("--description");
    r = call(prog, [&] { return task::add_dictionary(rq, progress()); });
  } else if (what == "fibres") {
    const Args a = parse(prog, rest, {"--by", "--dataset", "--subject", "--name", "--points", "--points-per-fibre", "--origin", "--source", "--comment", "--producer"}, {},
                         {"--dataset", "--subject", "--name", "--points"});
    task::AddFibresRequest rq;
    rq.dataset = a.get("--dataset");
    rq.subject = a.get("--subject");
    rq.created_by = by;
    rq.by = a.maybe("--by");
    rq.name = a.get("--name");
    rq.points = a.get("--points");
    if (const auto v = a.maybe("--points-per-fibre")) rq.points_per_fibre = integer_of(prog, "--points-per-fibre", *v);
    rq.origin = a.maybe("--origin");
    rq.source = a.maybe("--source");
    rq.comment = a.maybe("--comment");
    rq.producer = a.maybe("--producer");
    r = call(prog, [&] { return task::add_fibres(rq, progress()); });
  } else {
    throw Usage("nxr-neuro add: error: argument what: invalid choice: '" + what + "' (choose from 'field', 'selection', 'statistic', 'measurements', 'operator', 'points', 'line', 'product', 'dictionary', 'fibres', 'surface')");
  }
  emit_result(r.result);
  return 0;
}

// ── nxr-neuro edit manifold|dictionary|operator ──
int edit_node_main(const std::vector<std::string>& argv) {
  need_noun(argv, "edit", "manifold, dictionary, operator");
  const std::string what = argv[0];
  const std::vector<std::string> rest(argv.begin() + 1, argv.end());
  const std::string prog = "nxr-neuro edit " + what;
  const std::string by = stamp();
  task::CommandResult r;
  if (what == "manifold") {
    const Args a = parse(prog, rest, {"--dataset", "--subject", "--name", "--primary", "--label", "--description"}, {}, {"--dataset", "--subject", "--name"});
    task::EditManifoldRequest rq;
    rq.dataset = a.get("--dataset");
    rq.subject = a.get("--subject");
    rq.name = a.get("--name");
    rq.primary = a.maybe("--primary");
    rq.label = a.maybe("--label");
    rq.description = a.maybe("--description");
    rq.created_by = by;
    r = call(prog, [&] { return task::edit_manifold(rq, progress()); });
  } else if (what == "dictionary") {
    const Args a = parse(prog, rest, {"--dataset", "--subject", "--name", "--entry", "--name-of", "--label", "--colour", "--description", "--params", "--entries"}, {"--replace"}, {"--dataset", "--name"}, 0, {});
    task::EditDictionaryRequest rq;
    rq.dataset = a.get("--dataset");
    rq.subject = a.maybe("--subject");
    rq.name = a.get("--name");
    if (const auto v = a.maybe("--entry")) rq.entry = integer_of(prog, "--entry", *v);
    rq.name_of = a.maybe("--name-of");
    rq.label = a.maybe("--label");
    rq.colour = a.maybe("--colour");
    rq.description = a.maybe("--description");
    rq.params = a.maybe("--params");
    rq.entries = a.maybe("--entries");
    rq.replace = a.flag.count("--replace") > 0;
    rq.created_by = by;
    r = call(prog, [&] { return task::edit_dictionary(rq, progress()); });
  } else if (what == "operator") {
    const Args a = parse(prog, rest, {"--dataset", "--subject", "--name", "--status", "--note", "--by"}, {}, {"--dataset", "--subject", "--name", "--status"}, 0, {});
    task::EditOperatorRequest rq;
    rq.dataset = a.get("--dataset");
    rq.subject = a.get("--subject");
    rq.name = a.get("--name");
    rq.status = a.maybe("--status");
    rq.note = a.maybe("--note");
    rq.by = a.maybe("--by");
    rq.created_by = by;
    r = call(prog, [&] { return task::edit_operator(rq, progress()); });
  } else {
    throw Usage("nxr-neuro edit: error: argument what: invalid choice: '" + what + "' (choose from 'manifold', 'dictionary', 'operator')");
  }
  emit_result(r.result);
  return 0;
}
