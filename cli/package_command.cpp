// The legacy parser of the commands over subject packages (`create package`, `register package`, `split dataset`, ...: cli/command_table.cpp maps each new
// command to one action here). The subject packages and the dataset module (store format 53), a thin front on io/include/nxr/io/{subject_package,catalogue,participants,
// dataset_index,migrate,templates}.h: it parses and prints; every choice of data is named on the command line.
//
//   package create  --package P --name S --home-dataset N [--kind subject|template]
//   package verify  --package P [--rehash]
//   package show    --package P
//   package register --dataset D (--package P ... | --scan) --registered-by WHO [--replace] [--renumber-vocabulary]
//   package status  --dataset D
//   package select  --dataset D (--subjects A,B,... | --where FILTER)
//   package index   --dataset D [--force]
//   package participants-import --dataset D --tsv TSV [--sidecar JSON]    package participants-export --dataset D --tsv TSV [--sidecar JSON]
//   package split   --dataset D --registered-by WHO [--dry-run]            package join --dataset D
//   package migrate-selections --dataset D [--dry-run]                     package migrate-measurements --dataset D [--dry-run] [--remove-statistics]
//   package migrate-transitions (--package P | --dataset D --subject S) [--dry-run]
//   package migrate-frame (--package P | --dataset D --subject S) --rotation R [--to scs] [--system NAME ...] [--manifold NAME ...] [--dry-run]
//   package migrate-eigensolve --dataset D --subject S [--name STEM]      package migrate-glue --dataset D --subject S [--name GLUED] [--hemispheres L] [--left E] [--right E]
//   package release --package P --name N --template-version V --released-by WHO --into DIR    package release-redistributable --package P --into DIR --released-by WHO
//   package templates [--templates DIR ...]
//   package copy-nodes --dataset D --subject S --from PACKAGE --manifold NAME [--manifold NAME ...] [--dry-run]
//   package template-create --recipe fsaverage|fsaverage5|icbm152 --sources DIR --package P [--name N] [--surface S ...] [--parcellation NAME ...] [--cortex-mask] [--hcp-trk FILE --hcp-end-surface S
//                            [--max-end-distance MM] [--hcp-points N]] [--accept-unlisted-sources] [--home-dataset N]
//   package registration-create --package P --name N --from NAME@VERSION --to NAME@VERSION --from-sphere S --to-sphere S [--method shepard|nearest|barycentric]
//                               [--neighbours K] [--one-direction] [--templates DIR ...] [--home-dataset N] [--source TEXT --licence TEXT --attribution TEXT --redistributable yes|no]
#include <fstream>
#include <map>

#include "cli.h"
#include "nxr/io/catalogue.h"
#include "nxr/io/migrate.h"
#include "nxr/io/migrate_frame.h"
#include "nxr/io/store_from_56.h"
#include "nxr/io/subject_package.h"
#include "nxr/io/templates.h"
#ifdef NXR_NEURO_WITH_PIPELINES
#include "nxr/pipelines/face.h"
#include "nxr/pipelines/eigen_migrate.h"
#endif

using namespace nxr::io;
using namespace cli;
namespace task = nxr::io::task;

int package_main(const std::vector<std::string>& argv) {
  if (argv.empty()) throw Usage("nxr-neuro package: error: the following arguments are required: action");
  const std::string action = argv[0];
  const std::vector<std::string> rest(argv.begin() + 1, argv.end());
  const std::string prog = "nxr-neuro package " + action;
  if (action == "create") {
    const Args a = parse(prog, rest, {"--package", "--name", "--home-dataset", "--kind"}, {}, {"--package", "--name", "--home-dataset"});
    const task::CommandResult r = task::create_package({a.get("--package"), a.get("--name"), a.get("--home-dataset"), a.maybe("--kind").value_or("subject"), stamp()});
    emit(Json{{"stage", "result"}, {"package", r.result["package"]}, {"subject_id", r.result["subject_id"]}});   // two result lines, as it always printed
    emit(Json{{"stage", "result"}, {"content_hash", r.result["content_hash"]}});
  } else if (action == "verify") {
    const Args a = parse(prog, rest, {"--package"}, {"--rehash"}, {"--package"});
    const task::CommandResult r = task::verify_package({a.get("--package"), a.flag.count("--rehash") > 0});
    emit_result(r.result);
    return r.result["ok"].get<bool>() ? 0 : 1;
  } else if (action == "copy-nodes") {
    // A SUBJECT'S STORED NODES FROM ANOTHER PACKAGE (io/copy_nodes.h): rows and bytes, every chunk checked against the source's digests; nothing solved
    const Args a = parse(prog, rest, {"--dataset", "--subject", "--from"}, {"--dry-run"}, {"--dataset", "--subject", "--from", "--manifold"}, 0, {"--manifold"});
    task::CopyNodesRequest rq;
    rq.dataset = a.get("--dataset");
    rq.subject = a.get("--subject");
    rq.from = a.get("--from");
    rq.manifold = values_of(a, "--manifold");
    if (rq.manifold.empty()) throw Usage(prog + ": error: the following arguments are required: --manifold");
    rq.dry_run = a.flag.count("--dry-run") > 0;
    rq.created_by = stamp();
    emit_result(call(prog, [&] { return task::copy_nodes(rq, progress()); }).result);
  } else if (action == "show") {
    const Args a = parse(prog, rest, {"--package"}, {}, {"--package"});
    emit_result(task::show_package({a.get("--package")}).result);
  } else if (action == "register") {
    const Args a = parse(prog, rest, {"--dataset", "--registered-by"}, {"--scan", "--replace", "--renumber-vocabulary"}, {"--dataset", "--registered-by"}, 0, {"--package"});
    task::RegisterPackageRequest rq;
    rq.dataset = a.get("--dataset");
    rq.registered_by = a.get("--registered-by");
    rq.package = values_of(a, "--package");
    rq.scan = a.flag.count("--scan") > 0;
    rq.replace = a.flag.count("--replace") > 0;
    rq.renumber_vocabulary = a.flag.count("--renumber-vocabulary") > 0;
    const task::CommandResult r = call(prog, [&] { return task::register_package(rq); });
    emit_result(r.result);
    for (const auto& x : r.result["results"]) if (x["outcome"] == "refused") return 1;
    return 0;
  } else if (action == "status") {
    const Args a = parse(prog, rest, {"--dataset"}, {}, {"--dataset"});
    emit_result(task::list_members({a.get("--dataset")}).result);
  } else if (action == "select") {
    const Args a = parse(prog, rest, {"--dataset", "--subjects", "--where"}, {}, {"--dataset"});
    SubjectSelection sel;
    if (const auto s = a.maybe("--subjects")) sel.subjects = split_commas(*s);
    sel.where = a.maybe("--where");
    emit(Json{{"stage", "result"}, {"selection", select_subjects(a.get("--dataset"), sel).provenance()}});
  } else if (action == "index") {
    const Args a = parse(prog, rest, {"--dataset"}, {"--force"}, {"--dataset"});
    emit_result(task::create_index({a.get("--dataset"), a.flag.count("--force") > 0}).result);
  } else if (action == "participants-import") {
    const Args a = parse(prog, rest, {"--dataset", "--tsv", "--sidecar"}, {}, {"--dataset", "--tsv"});
    emit_result(task::import_participants({a.get("--dataset"), a.get("--tsv"), a.maybe("--sidecar")}).result);
  } else if (action == "participants-export") {
    const Args a = parse(prog, rest, {"--dataset", "--tsv", "--sidecar"}, {}, {"--dataset", "--tsv"});   // written only where the command names
    emit_result(task::export_participants({a.get("--dataset"), a.get("--tsv"), a.maybe("--sidecar")}).result);
  } else if (action == "split") {
    const Args a = parse(prog, rest, {"--dataset", "--registered-by"}, {"--dry-run"}, {"--dataset", "--registered-by"});
    emit_result(task::split_dataset({a.get("--dataset"), a.get("--registered-by"), a.flag.count("--dry-run") > 0}, progress()).result);
  } else if (action == "migrate-selections") {
    const Args a = parse(prog, rest, {"--dataset"}, {"--dry-run"}, {"--dataset"});
    SelectionStorageOptions o;
    o.dry_run = a.flag.count("--dry-run") > 0;
    o.on_stage = [](const std::string& stage, const std::string& subject) { emit(Json{{"stage", stage}, {"subject", subject}}); };
    emit(Json{{"stage", "result"}, {"report", migrate_selection_storage(a.get("--dataset"), o)}});
  } else if (action == "migrate-template-links") {
    // FORMAT 56 (io/migrate.h): the template holds the cohort; every subject's link to the template undone, every database brought to 56, the packages registered again.
    const Args a = parse(prog, rest, {"--dataset", "--registered-by"}, {"--dry-run"}, {"--dataset"});
    const bool dry = a.flag.count("--dry-run") > 0;
    if (!dry && !a.maybe("--registered-by")) throw Usage(prog + ": error: --registered-by WHO is required (recorded with each catalogue entry)");
    emit_result(task::migrate_template_links({a.get("--dataset"), a.maybe("--registered-by").value_or(""), dry}, progress()).result);
  } else if (action == "migrate-measurements") {
    // THE MEASUREMENTS' STORAGE (schema 53, io/migrate.h): one table for a value over a selection's members. Subject by subject, resumable, verified; the old statistics are KEPT unless the explicit second step is asked.
    const Args a = parse(prog, rest, {"--dataset"}, {"--dry-run", "--remove-statistics"}, {"--dataset"});
    emit_result(task::migrate_measurements({a.get("--dataset"), a.flag.count("--dry-run") > 0, a.flag.count("--remove-statistics") > 0}, progress()).result);
  } else if (action == "migrate-frame") {
    // POSITIONS AND VECTOR VALUES TURNED IN PLACE by a fixed rotation (io/migrate_frame.h): nothing resampled, nothing solved; a package alone (--package) or a dataset's subject
    const Args a = parse(prog, rest, {"--dataset", "--subject", "--package", "--rotation", "--to", "--description"}, {"--dry-run"}, {"--rotation"}, 0, {"--system", "--manifold"});
    FrameTurn t;
    t.rotation = parse_rotation(a.get("--rotation"));
    t.to = a.maybe("--to").value_or("scs");
    t.systems = values_of(a, "--system");
    t.manifolds = values_of(a, "--manifold");
    t.description = a.maybe("--description").value_or("");
    t.by = stamp();
    t.dry_run = a.flag.count("--dry-run") > 0;
    emit_result(call(prog, [&] { return migrate_frame_at(a.maybe("--package"), a.maybe("--dataset"), a.maybe("--subject"), t, [](const Json& j) { emit(j); }); }));
  } else if (action == "migrate-store") {
    // THE OBJECT STORE (io/store_from_56.h): each package's objects written to its own store.sqlite from its schema-56 rows, which are only read
    const Args a = parse(prog, rest, {"--dataset", "--subject", "--package"}, {"--dry-run", "--replace"}, {});
    StoreMigration o;
    o.dry_run = a.flag.count("--dry-run") > 0;
    o.replace = a.flag.count("--replace") > 0;
    emit_result(call(prog, [&] { return migrate_store_at(a.maybe("--package"), a.maybe("--dataset"), a.maybe("--subject"), o, [](const Json& j) { emit(j); }); }));
  } else if (action == "migrate-transitions") {
    // TRANSITIONS made what the importers write now (io/migrate_frame.h): the target system's unit, indices from 0 (Brainstorm's T1 frames gain the voxel they missed)
    const Args a = parse(prog, rest, {"--dataset", "--subject", "--package"}, {"--dry-run"}, {});
    TransitionRepair t;
    t.by = stamp();
    t.dry_run = a.flag.count("--dry-run") > 0;
    emit_result(call(prog, [&] { return migrate_transitions_at(a.maybe("--package"), a.maybe("--dataset"), a.maybe("--subject"), t, [](const Json& j) { emit(j); }); }));
  } else if (action == "migrate-eigensolve") {
#ifdef NXR_NEURO_WITH_PIPELINES
    // THE HODGE-DIRAC EIGENSOLVE in the four classes (pipelines/eigen_migrate.h): a stored solve of the earlier form converted in place, no solve, idempotent
    const Args a = parse(prog, rest, {"--dataset", "--subject", "--name"}, {}, {"--dataset", "--subject"});
    DatasetWriter ds = open_dataset(a);
    SubjectWriter sub = SubjectWriter::open(ds, a.get("--subject"));
    emit_result(call(prog, [&] { return nxr::pipelines::migrate_eigensolve(sub, a.maybe("--name"), [](const Json& j) { emit(j); }); }));
#else
    throw Usage(prog + ": this build has no pipelines");
#endif
  } else if (action == "migrate-glue") {
#ifdef NXR_NEURO_WITH_PIPELINES
    // THE GLUED CORTEX as selections (pipelines/eigen_migrate.h): a map field and a bridge selection converted in place to the hemispheres labelling and the kept vertices; idempotent
    const Args a = parse(prog, rest, {"--dataset", "--subject", "--name", "--hemispheres", "--left", "--right"}, {}, {"--dataset", "--subject"});
    DatasetWriter ds = open_dataset(a);
    SubjectWriter sub = SubjectWriter::open(ds, a.get("--subject"));
    emit_result(call(prog, [&] { return nxr::pipelines::migrate_glue(sub, a.maybe("--name"), a.maybe("--hemispheres").value_or("Structures"), a.maybe("--left").value_or("Cortex L"),
                                                                     a.maybe("--right").value_or("Cortex R"), [](const Json& j) { emit(j); }); }));
#else
    throw Usage(prog + ": this build has no pipelines");
#endif
  } else if (action == "join") {
    const Args a = parse(prog, rest, {"--dataset"}, {}, {"--dataset"});
    emit_result(task::join_dataset({a.get("--dataset")}).result);
  } else if (action == "release") {
    const Args a = parse(prog, rest, {"--package", "--name", "--template-version", "--released-by", "--into"}, {}, {"--package", "--name", "--template-version", "--released-by", "--into"});
    emit_result(task::release_template({a.get("--package"), a.get("--name"), a.get("--template-version"), a.get("--released-by"), a.get("--into")}).result);
  } else if (action == "migrate-template") {
    const Args a = parse(prog, rest, {"--dataset", "--to", "--template-hash"}, {"--dry-run"}, {"--dataset", "--to"}, 0, {"--template-path"});
    emit_result(task::migrate_template({a.get("--dataset"), a.get("--to"), a.maybe("--template-hash"), values_of(a, "--template-path"), a.flag.count("--dry-run") > 0}).result);
  } else if (action == "origins") {
    const Args a = parse(prog, rest, {"--package", "--roots"}, {"--dry-run"}, {"--package"});
    std::map<std::string, OriginRecord> roots;
    if (const auto f = a.maybe("--roots")) {
      std::ifstream in(*f);
      if (!in) throw Error(code::not_found, *f + ": cannot read the stated origins");
      const Json stated = Json::parse(in);   // kept: a range over a temporary's items() would dangle
      for (const auto& [name, o] : stated.items())
        roots[name] = OriginRecord{o.at("source").get<std::string>(), o.at("licence").get<std::string>(), o.at("attribution").get<std::string>(), o.at("redistributable").get<bool>()};
    }
    const OriginCompletion c = complete_origins(a.get("--package"), roots, a.flag.count("--dry-run") > 0);
    emit_result(Json{{"set", c.set}, {"unresolved", c.unresolved}, {"written", c.written}});
  } else if (action == "release-redistributable") {
    const Args a = parse(prog, rest, {"--package", "--into", "--released-by"}, {}, {"--package", "--into", "--released-by"});
    emit_result(task::release_redistributable({a.get("--package"), a.get("--into"), a.get("--released-by")}).result);
  } else if (action == "templates") {
    const Args a = parse(prog, rest, {}, {}, {}, 0, {"--templates"});
    emit_result(task::list_templates({values_of(a, "--templates")}).result);
  } else if (action == "template-create") {
    const Args a = parse(prog, rest, {"--recipe", "--sources", "--package", "--name", "--hcp-trk", "--hcp-end-surface", "--max-end-distance", "--hcp-points", "--home-dataset"},
                         {"--cortex-mask", "--scalp", "--accept-unlisted-sources"}, {"--recipe", "--sources", "--package"}, 0, {"--surface", "--parcellation"});
    task::CreateTemplateRequest rq;
    rq.recipe = a.get("--recipe");
    rq.sources = a.get("--sources");
    rq.package = a.get("--package");
    rq.name = a.maybe("--name");
    rq.home_dataset = a.maybe("--home-dataset");
    rq.created_by = stamp();
    rq.accept_unlisted_sources = a.flag.count("--accept-unlisted-sources") > 0;
    rq.cortex_mask = a.flag.count("--cortex-mask") > 0;
    rq.scalp = a.flag.count("--scalp") > 0;
    rq.surface = maybe_values(a, "--surface");
    rq.parcellation = maybe_values(a, "--parcellation");
    rq.hcp_trk = a.maybe("--hcp-trk");
    rq.hcp_end_surface = a.maybe("--hcp-end-surface");
    try {
      if (const auto m = a.maybe("--max-end-distance")) rq.max_end_distance = std::stod(*m);
      if (const auto n = a.maybe("--hcp-points")) rq.hcp_points = std::stoi(*n);
    } catch (const std::exception&) { throw Usage(prog + ": error: --max-end-distance and --hcp-points take numbers"); }
    Json out = task::create_template(rq).result;   // the library's report, "stage" last as it always printed
    out["stage"] = "result";
    emit(out);
  } else if (action == "registration-create") {
#ifdef NXR_NEURO_WITH_PIPELINES
    const Args a = parse(prog, rest, {"--package", "--name", "--from", "--to", "--from-sphere", "--to-sphere", "--method", "--neighbours", "--home-dataset", "--source", "--licence", "--attribution", "--redistributable"},
                         {"--one-direction"}, {"--package", "--name", "--from", "--to", "--from-sphere", "--to-sphere"}, 0, {"--templates"});
    nxr::pipelines::face::CreateRegistrationRequest rq;
    rq.package = a.get("--package");
    rq.name = a.get("--name");
    rq.from = a.get("--from");
    rq.to = a.get("--to");
    rq.from_sphere = a.get("--from-sphere");
    rq.to_sphere = a.get("--to-sphere");
    rq.method = a.maybe("--method");
    if (const auto k = a.maybe("--neighbours")) {
      try { rq.neighbours = std::stoi(*k); } catch (const std::exception&) { throw Usage(prog + ": error: argument --neighbours: invalid integer value: '" + *k + "'"); }
    }
    rq.one_direction = a.flag.count("--one-direction") > 0;
    rq.templates = values_of(a, "--templates");
    rq.home_dataset = a.maybe("--home-dataset");
    rq.created_by = stamp();
    rq.source = a.maybe("--source");
    rq.licence = a.maybe("--licence");
    rq.attribution = a.maybe("--attribution");
    rq.redistributable = a.maybe("--redistributable");
    const task::CommandResult r = call(prog, [&] { return nxr::pipelines::face::create_registration(rq, progress()); });
    Json out;                                      // the registration's info, then "stage", the package and its content hash, as it always printed
    for (auto it = r.result.begin(); it != r.result.end(); ++it) if (it.key() != "package" && it.key() != "content_hash") out[it.key()] = it.value();
    out["stage"] = "result";
    out["package"] = r.result["package"];
    out["content_hash"] = r.result["content_hash"];
    emit(out);
#else
    throw Error(code::unsupported, "nxr-neuro create registration needs the pipelines: build with -DNXR_NEURO_BUILD_PIPELINES=ON");
#endif
  } else {
    throw Usage("nxr-neuro package: error: argument action: invalid choice: '" + action +
                "' (choose from 'create', 'verify', 'show', 'register', 'status', 'select', 'index', 'participants-import', 'participants-export', 'split', 'join', 'migrate-selections', 'migrate-template-links', 'migrate-measurements', 'migrate-eigensolve', 'migrate-glue', 'migrate-template', 'origins', 'release', 'release-redistributable', 'templates', 'registration-create', 'template-create')");
  }
  return 0;
}
