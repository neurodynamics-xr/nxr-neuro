// nxr-pipelines — what a face asks (face.h). The command line's own calls (runner.h run, listing.h, io's catalogue and task API) made from a JSON
// description of the arguments, so the Python wheel and the MATLAB binding hold no logic of their own.
// THE FACE'S RUNS (run, import_subject, run_group): apart from the face's reads, so a program that reads through the face (the session) does not link the runner.
#include "nxr/io/subject_api.h"
#include "nxr/io/object_store.h"
#include "nxr/pipelines/face.h"

#include <algorithm>
#include <memory>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <complex>
#include <cstring>
#include <type_traits>
#include <set>
#include <sstream>

#include "nxr/io/entities.h"
#include "nxr/io.h"
#include "nxr/io/catalogue.h"
#include "nxr/grids/grid.h"
#include "nxr/io/errors.h"
#include "nxr/io/finder.h"
#include "nxr/io/npy.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/task/dataset.h"
#include "nxr/io/task/handle.h"
#include "nxr/io/task/task.h"
#include "nxr/io/default_subject.h"
#include "nxr/io/selection_store.h"
#include "nxr/grids/roll_up.h"
#include "nxr/grids/measures.h"
#include "nxr/pipelines/selection_bridge.h"
#include "nxr/core/quantity.h"
#include "nxr/pipelines/definition.h"
#include "nxr/pipelines/input.h"
#include "nxr/pipelines/listing.h"
#include "nxr/pipelines/meeg.h"
#include "nxr/pipelines/reading.h"
#include "nxr/pipelines/runner.h"
#include "nxr/pipelines/step_nodes.h"
#include "nxr/expression/type_json.h"
#include "nxr/linear_algebra/linear_operator.h"
#include "nxr/spectral_geometry/linear_forms.h"
#include "nxr/signal/spectral.h"

namespace nxr::pipelines::face {

using namespace nxr::io;
namespace fs = std::filesystem;
namespace g = nxr::pipelines::expression;

namespace {
[[noreturn]] void refuse(const std::string& m) { throw Error(code::invalid_argument, m); }
// the dataset a run works on, as the command line opens it (cli.h open_dataset): a catalogue's subject package, or a one-database dataset
DatasetWriter open_for(const fs::path& folder, const std::string& subject, bool lock) {
  OpenOptions o;
  o.lock = lock;
  if (is_catalogue_dataset(folder)) return open_subject_package(folder, subject, o);
  return open_writer(folder, o);
}
double seconds_since(const std::chrono::steady_clock::time_point& t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
}  // namespace

Json run(const fs::path& dataset, const std::string& subject, const RunRequest& rq, const Progress& progress) {
  const int given = (rq.from || rq.to ? 1 : 0) + (rq.all ? 1 : 0);
  const bool streams = g::streams_recording(g::load(rq.pipeline));         // a definition that reads no recording takes no time range
  if (given == 0 && streams) refuse("a time range is required: give from and to (seconds), or all for the whole recording");
  if (given > 0 && !streams) refuse(rq.pipeline + " reads no recording: it takes no time range (give neither from/to nor all)");
  if (given > 1) refuse("give one time range: from and to, or all");
  if ((rq.from.has_value()) != (rq.to.has_value())) refuse("from and to go together: give both");
  if (!rq.parameters.is_object()) refuse("the parameters are a set of names and values");
  const auto t0 = std::chrono::steady_clock::now();
  const Progress say = progress ? progress : Progress([](const Json&) {});
  task::Lease lease = task::open_writing(dataset.string(), subject);   // a handle's batch: its writer of the subject (a second writer would wait on the batch's transaction)
  DatasetWriter& ds = *lease;
  OpenSubjectOptions oo;
  oo.created_by = stamp();
  SubjectWriter sub = SubjectWriter::open(ds, subject, oo);
  Json runs = Json::array(), stored = Json::array();
  bool all_hit = true;
  {
    const g::Definition d = g::load(rq.pipeline);
    // a face that carries parameters only (the Python and MATLAB `run`) names a preset as the parameter `preset`: it is lifted out here, as the command line's --set NAME is
    Json params = rq.parameters;
    std::string preset = rq.preset;
    if (params.is_object() && params.contains("preset") && !d.parameters.contains("preset")) { preset = params["preset"].get<std::string>(); params.erase("preset"); }
    // likewise the run-wide `projectors` (the command line's --projectors): active | none | the projectors' names, a list or comma-separated text
    std::optional<std::string> projectors;
    if (params.is_object() && params.contains("projectors") && !d.parameters.contains("projectors")) {
      const Json& pj = params["projectors"];
      std::string t;
      if (pj.is_array()) { for (const auto& x : pj) { if (!x.is_string()) refuse("projectors: a list of the projectors' names (text)"); t += (t.empty() ? "" : ",") + x.get<std::string>(); } }
      else if (pj.is_string()) t = pj.get<std::string>();
      else refuse("projectors is active, none, or the projectors' names (a list or comma-separated text)");
      projectors = t;
      params.erase("projectors");
    }
    for (auto it = params.begin(); it != params.end(); ++it)
      if (!d.parameters.contains(it.key())) {
        std::string all;
        for (const auto& [k, _] : d.parameters.items()) all += (all.empty() ? "" : ", ") + k;
        refuse(d.name + " has no parameter '" + it.key() + "' (its parameters: " + (all.empty() ? "none" : all) + ")");
      }
    g::RunOptions o;
    o.requested_by = stamp();
    if (rq.from) { o.start = *rq.from; o.stop = *rq.to; }
    if (rq.all) o.chunks = "all";
    o.replace = rq.replace;
    o.preset = preset;
    if (projectors) o.projectors = projectors_from(*projectors);
    for (const Json& r : g::run(ds, sub, d, params, o, rq.dry_run, say)) {
      const bool hit = r.value("hit", false);
      all_hit = all_hit && hit;
      runs.push_back(Json{{"cache", r.contains("refused") ? "refused" : rq.dry_run ? "planned" : hit ? "hit" : "computed"}, {"info", r}});
      if (r.contains("stored"))
        for (const Json& s : r["stored"]) {   // the stored thing's own name: a statistic, a selection or a field by its record; a measurement by what it is over
          std::string name = s.value("statistic", s.value("selection", s.value("name", std::string())));
          if (name.empty()) name = s.value("output", "");
          stored.push_back(Json{{"output", s.value("output", "")}, {"name", name}, {"id", s.value("id", "")}, {"path", s.value("path", "")}});
        }
    }
  }
  return Json{{"pipeline", rq.pipeline}, {"subject", subject}, {"cache", all_hit ? "hit" : "computed"}, {"stored", stored}, {"runs", runs}, {"seconds", seconds_since(t0)}};
}

Json import_subject(const ImportSubjectRequest& rq, const Progress& progress) {
  const Progress say = progress ? progress : Progress([](const Json&) {});
  Json result = task::import_subject(task::ImportSubjectRequest{rq.protocol, rq.subject, rq.dataset, rq.resample, stamp()}, say).result;
  if (!rq.sensor_mesh) { result["sensor_meshes_skipped"] = "--no-sensor-mesh"; return result; }
  // the channels manifolds the import stored and the sensor types among their channels (read, then the subject closed before the runs open it)
  std::vector<std::pair<std::string, std::string>> todo;   // (channels manifold, sensor type)
  {
    DatasetWriter ds = open_for(rq.dataset, rq.subject, true);
    SubjectWriter sub = SubjectWriter::open(ds, rq.subject, OpenSubjectOptions{});
    task::Want points{.cls = task::Cls::manifold};
    points.type = "points";
    for (const task::Node& m : task::Subject::of(sub).find_all(points)) {
      const std::vector<std::string> types = channel_types_of(sub, m.id);
      if (types.empty()) continue;                                         // coils, head points: not channels
      const auto has = [&](std::initializer_list<const char*> names) {
        return std::any_of(types.begin(), types.end(), [&](const std::string& t) { return std::any_of(names.begin(), names.end(), [&](const char* n) { return t == n; }); });
      };
      if (has({"MEG", "MEG MAG", "MEG GRAD"})) todo.emplace_back(m.name, "MEG");
      if (has({"EEG"})) todo.emplace_back(m.name, "EEG");
    }
  }
  Json meshes = Json::array();
  if (!result.contains("skipped") || !result["skipped"].is_array()) result["skipped"] = Json::array();
  for (const auto& [channels, sensor_type] : todo) {
    const std::string what = "sensor mesh " + channels + " " + sensor_type;
    std::string reason;
    try {
      RunRequest run_request;
      run_request.pipeline = "sensor_mesh";
      run_request.parameters = Json{{"channels", channels}, {"sensor_type", sensor_type}};
      const Json r = run(rq.dataset, rq.subject, run_request, say);
      std::string surface;
      for (const Json& s : r.value("stored", Json::array())) if (s.value("output", std::string()) == "surface") surface = s.value("name", std::string());
      meshes.push_back(Json{{"channels", channels}, {"sensor_type", sensor_type}, {"surface", surface}});
      continue;
    } catch (const Error& e) {
      if (e.code() != code::invalid_argument && e.code() != code::not_found) throw;
      reason = e.what();
    } catch (const std::invalid_argument& e) {
      reason = e.what();
    }
    result["skipped"].push_back(Json{{"what", what}, {"reason", reason}});
    say(Json{{"stage", "skipped"}, {"what", what}, {"reason", reason}});
  }
  result["sensor_meshes"] = meshes;
  return result;
}

Json run_group(const fs::path& dataset, const GroupRunRequest& request, const Progress& progress) {
  GroupRunRequest rq = request;
  if (rq.subjects.empty() && !rq.where) refuse("a group run states its subjects (a list of names, a stored group's name, or a filter `where`): there is no default group");
  if (!rq.subjects.empty() && rq.where) refuse("a group run's subjects are a list (or a stored group) or a filter `where`, not both");
  if (!rq.parameters.is_object()) refuse("the parameters are a set of names and values");
  const auto t0 = std::chrono::steady_clock::now();
  const Progress say = progress ? progress : Progress([](const Json&) {});
  const g::Definition d = g::load(rq.pipeline);
  if (d.scope != "group") refuse(d.name + " is not a group definition (scope " + d.scope + "): `run` takes it on one subject");
  // HOW THE MEMBERS ARE CHOSEN: a filter resolves to its list now (stored as that list; a later run of the filter is a new group), one name that is no subject but a group stored in the
  // template is its members in order; otherwise the list as given
  Json chosen = Json{{"how", "subjects"}};
  if (rq.where) {
    if (!is_catalogue_dataset(dataset)) refuse("a filter (where) chooses among a catalogue's subjects; " + dataset.string() + " is a one-database dataset");
    SubjectSelection sel;
    sel.where = rq.where;
    const SelectedSubjects picked = select_subjects(dataset, sel);
    if (picked.members.empty()) refuse("the filter " + *rq.where + " chooses no subject");
    for (const auto& m : picked.members) rq.subjects.push_back(m.name);
    chosen = Json{{"how", "where"}, {"where", picked.filter_text}, {"filter_language_version", picked.filter_language_version}};
  } else if (rq.subjects.size() == 1) {
    const std::string one = rq.subjects.front();
    bool is_subject = false;
    std::string tpl_name;
    if (is_catalogue_dataset(dataset)) {
      const Catalogue cat = Catalogue::open(dataset);
      is_subject = cat.find(one).has_value();
      tpl_name = nxr::io::dataset_template(dataset).name;
    }
    if (!is_subject) {
      task::Lease lease = task::open_reader(dataset.string(), is_catalogue_dataset(dataset) ? std::optional<std::string>(tpl_name) : std::nullopt);
      DatasetWriter& ds = *lease;
      if (tpl_name.empty()) { const auto tpl = ds.template_(); if (tpl) tpl_name = text(*tpl, "name"); }
      if (!tpl_name.empty()) {
        SubjectWriter tsub = SubjectWriter::open(ds, tpl_name);
        if (const auto members = task::Subject::of(tsub).group_members(one)) {
          rq.subjects = *members;
          chosen = Json{{"how", "group"}, {"group", one}};
        }
      }
    }
  }
  if (rq.parameters.contains("where") && !d.parameters.contains("where")) rq.parameters.erase("where");
  if (rq.where && d.parameters.contains("where")) rq.parameters["where"] = *rq.where;
  if (d.parameters.contains("subjects")) rq.parameters["subjects"] = rq.subjects;
  OpenSubjectOptions oo;
  oo.created_by = stamp();
  // the members are opened to be read, the dataset's template to be written (format 56: the template holds the cohort); a catalogue dataset: each member's package and
  // the template's; a one-database dataset: its one writer
  std::vector<std::unique_ptr<DatasetWriter>> writers;
  std::vector<std::unique_ptr<SubjectWriter>> subjects;
  std::vector<g::GroupMember> members;
  DatasetWriter* group_ds = nullptr;
  std::string group_name;
  if (is_catalogue_dataset(dataset)) {
    group_name = nxr::io::dataset_template(dataset).name;   // none or two: refused
    writers.push_back(std::make_unique<DatasetWriter>(open_for(dataset, group_name, true)));
    group_ds = writers.back().get();
    const nxr::io::Catalogue cat = nxr::io::Catalogue::open(dataset);
    for (const auto& name : rq.subjects) {
      const auto e = cat.find(name);
      if (!e) refuse(name + ": no such subject in the dataset");
      if (e->kind != "subject") refuse(name + " is a " + e->kind + ", not a subject: a cohort holds subjects only");
      writers.push_back(std::make_unique<DatasetWriter>(open_for(dataset, name, false)));
      subjects.push_back(std::make_unique<SubjectWriter>(SubjectWriter::open(*writers.back(), name)));
      // the member as the run reads it: its package's own state (PackageRecord::state: a compute does not register a package again, so the catalogue's may lag)
      members.push_back(g::GroupMember{name, writers.back().get(), subjects.back().get(), e->subject_id, nxr::io::SubjectPackage::open(cat.package_path(*e)).record().state()});
    }
  } else {
    writers.push_back(std::make_unique<DatasetWriter>(open_for(dataset, rq.subjects.front(), true)));
    group_ds = writers.back().get();
    const auto tpl = group_ds->template_();
    if (!tpl) refuse("the dataset has no default subject: a group's results are stored in it");
    group_name = text(*tpl, "name");
    for (const auto& name : rq.subjects) {
      subjects.push_back(std::make_unique<SubjectWriter>(SubjectWriter::open(*group_ds, name)));
      members.push_back(g::GroupMember{name, group_ds, subjects.back().get(), subjects.back()->id(), std::string()});
    }
  }
  SubjectWriter group_sub = SubjectWriter::open(*group_ds, group_name, oo);
  g::RunOptions o;
  o.requested_by = stamp();
  o.replace = rq.replace;
  o.preset = rq.preset;
  Json runs = Json::array(), stored = Json::array();
  bool all_hit = true;
  for (const Json& r : g::run_group(*group_ds, group_sub, members, d, rq.parameters, o, rq.dry_run, say, chosen)) {
    const bool hit = r.value("hit", false);
    all_hit = all_hit && hit;
    runs.push_back(Json{{"cache", rq.dry_run ? "planned" : hit ? "hit" : "computed"}, {"info", r}});
    if (r.contains("stored"))
      for (const Json& s : r["stored"]) {   // the stored thing's own name: a statistic, a selection or a field by its record; a measurement by what it is over
          std::string name = s.value("statistic", s.value("selection", s.value("name", std::string())));
          if (name.empty()) name = s.value("output", "");
          stored.push_back(Json{{"output", s.value("output", "")}, {"name", name}, {"id", s.value("id", "")}, {"path", s.value("path", "")}});
        }
  }
  return Json{{"pipeline", rq.pipeline}, {"subjects", rq.subjects}, {"template", group_name}, {"cache", all_hit ? "hit" : "computed"}, {"stored", stored}, {"runs", runs}, {"seconds", seconds_since(t0)}};
}

}  // namespace nxr::pipelines::face
