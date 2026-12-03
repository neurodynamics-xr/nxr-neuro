// nxr-neuro import bids: a BIDS dataset into a dataset of subject packages (nxr/convert/bids.h):
//
//   nxr-neuro import bids --from DIR --dataset PATH [--subject LABEL ...] [--in-place] [--anonymize] [--no-participants] [--registered-by WHO]
//
// nxr-neuro import fif: an MNE object file (source space, covariance, forward solution, inverse operator, events, annotations, head-to-MRI transform) into a subject package (nxr/convert/fif_objects.h):
//
//   nxr-neuro import fif --from FILE --package PATH [--kind K] [--name N] [--acquisition A] [--channels SENSORS] [--recording REC] [--surface S] [--licence T --attribution T] [--anonymize]
//   nxr-neuro import transform --from FILE-trans.fif --package PATH [--name N] [--channels SENSORS]
//
// nxr-neuro import freesurfer: a FreeSurfer subject folder (surfaces in freesurfer-tkr, c_ras to scanner RAS, named annotations, overlays); import gifti: a GIFTI surface, maps or labels.
//
//   nxr-neuro import freesurfer --from SUBJECT_DIR --package PATH [--name N] [--surfaces white pial ...] [--annotations aparc ...] [--overlays thickness ...] [--orig FILE.mgz] [--anonymize]
//   nxr-neuro import gifti --from FILE --package PATH [--name N] [--surface S] [--parcellation NAME] [--unit U] [--anonymize]
//
// nxr-neuro import numpy: a NumPy array (.npy, or named members of an .npz) onto a manifold of a subject: numbers as a Field, a boolean array as a set Selection.
//
//   nxr-neuro import numpy --dataset D --subject S --from FILE --manifold M (--name N | --key KEY[=NAME] ...) [--unit U --kind K] [--value-type T] [--cell C] [--replace]
//
// nxr-neuro import regional-table / megqc: a table of regional values, or a meg-qc archive's session metrics, as measurements.
//
//   nxr-neuro import regional-table --dataset D --from FILE --parcellation P --subject-column C --region-column C (--subject S | --all-subjects) --value COLUMN:UNIT[:MEASURE] ... [--where COLUMN=VALUE ...] [--separator C | --query SQL | --member PATTERN] [--replace]
//   nxr-neuro import megqc --dataset D --subject S --from FILE --recording R [--session N] --unit METRIC=UNIT ... [--replace]
//
// nxr-neuro import nifti: a NIfTI volume into a subject package (nxr/convert/nifti_import.h).
//
//   nxr-neuro import nifti --from FILE --package PATH [--name N] [--parcellation NAME [--label-names FILE]] [--unit U] [--licence T --attribution T] [--anonymize]
//
// nxr-neuro import recording: a recording file (FIF, EDF/BDF, BrainVision, EEGLAB, CTF, KIT) copied into a subject package (docs/specs/2026-11-17-interoperability.md, 3.2).
//
//   nxr-neuro import recording --from FILE --package PATH [--name REC] [--acquisition NAME] [--format F] [--source-root DIR] [--licence T --attribution T] [--anonymize] [--in-place]
//
// The package is made first (`create package`). The recording is COPIED, block by block, never loaded whole (or, with --in-place, LINKED: the chunk service streams from the original file, whose path and SHA-256 the package records; a changed file is refused); the file's header fields are kept as the file has them unless
// --anonymize drops the identifying ones. The command parses, calls its library function (nxr/io/task/commands.h) and prints; io's importer (nxr/convert/recording.h) does the work. Progress and results are JSON lines.
#include "cli.h"

using namespace nxr::io;
using namespace cli;
namespace task = nxr::io::task;

namespace {
// the origin options every file importer takes
task::FileOrigin origin_of(const Args& a) {
  task::FileOrigin o;
  o.source_root = a.maybe("--source-root");
  o.licence = a.maybe("--licence");
  o.attribution = a.maybe("--attribution");
  o.anonymize = a.flag.count("--anonymize") > 0;
  return o;
}

int recording_command(const std::vector<std::string>& rest) {
  const Args a = parse("nxr-neuro import recording", rest, {"--from", "--package", "--name", "--acquisition", "--format", "--source-root", "--licence", "--attribution", "--montage"}, {"--anonymize", "--in-place"},
                       {"--from", "--package"});
  task::ImportRecordingRequest rq;
  rq.from = a.get("--from");
  rq.package = a.get("--package");
  rq.name = a.maybe("--name");
  rq.acquisition = a.maybe("--acquisition");
  rq.format = a.maybe("--format");
  rq.montage = a.maybe("--montage");
  rq.origin = origin_of(a);
  rq.in_place = a.flag.count("--in-place") > 0;
  emit_result(task::import_recording(rq, progress()).result);
  return 0;
}

// import fif / import transform: an MNE object file (nxr/convert/fif_objects.h)
int fif_command(const std::string& prog, const std::vector<std::string>& rest, bool transform) {
  if (transform) {
    const Args a = parse(prog, rest, {"--from", "--package", "--name", "--channels"}, {}, {"--from", "--package"});
    emit_result(task::import_transform({a.get("--from"), a.get("--package"), a.maybe("--name"), a.maybe("--channels")}, progress()).result);
    return 0;
  }
  const Args a = parse(prog, rest, {"--from", "--package", "--kind", "--name", "--acquisition", "--channels", "--recording", "--surface", "--source-root", "--licence", "--attribution"},
                       {"--anonymize"}, {"--from", "--package"});
  task::ImportFifRequest rq;
  rq.from = a.get("--from");
  rq.package = a.get("--package");
  rq.kind = a.maybe("--kind");
  rq.name = a.maybe("--name");
  rq.acquisition = a.maybe("--acquisition");
  rq.channels = a.maybe("--channels");
  rq.recording = a.maybe("--recording");
  rq.surface = a.maybe("--surface");
  rq.origin = origin_of(a);
  emit_result(task::import_fif(rq, progress()).result);
  return 0;
}

// import nifti: a NIfTI volume (a lattice in its voxel chart, its intensities or a named parcellation, the voxel-to-world transition)
int nifti_command(const std::vector<std::string>& rest) {
  const Args a = parse("nxr-neuro import nifti", rest, {"--from", "--package", "--name", "--kind", "--parcellation", "--label-names", "--field-kind", "--unit", "--source-root", "--licence", "--attribution"},
                       {"--anonymize"}, {"--from", "--package"});
  task::ImportNiftiRequest rq;
  rq.from = a.get("--from");
  rq.package = a.get("--package");
  rq.name = a.maybe("--name");
  rq.kind = a.maybe("--kind");
  rq.parcellation = a.maybe("--parcellation");
  rq.label_names = a.maybe("--label-names");
  rq.field_kind = a.maybe("--field-kind");
  rq.unit = a.maybe("--unit");
  rq.origin = origin_of(a);
  emit_result(task::import_nifti(rq, progress()).result);
  return 0;
}

// import freesurfer: a FreeSurfer subject folder (surfaces in freesurfer-tkr with c_ras to scanner RAS; named annotations; overlays)
int freesurfer_command(const std::vector<std::string>& rest) {
  const Args a = parse("nxr-neuro import freesurfer", rest, {"--from", "--package", "--name", "--orig", "--field-kind", "--source-root", "--licence", "--attribution"}, {"--anonymize"},
                       {"--from", "--package"}, 0, {"--surfaces", "--annotations", "--overlays"});
  task::ImportFreesurferRequest rq;
  rq.from = a.get("--from");
  rq.package = a.get("--package");
  rq.name = a.maybe("--name");
  rq.orig = a.maybe("--orig");
  rq.field_kind = a.maybe("--field-kind");
  rq.surfaces = maybe_values(a, "--surfaces");
  rq.annotations = maybe_values(a, "--annotations");
  rq.overlays = maybe_values(a, "--overlays");
  rq.origin = origin_of(a);
  emit_result(task::import_freesurfer(rq, progress()).result);
  return 0;
}

// import numpy: a .npy array, or named members of an .npz, onto a manifold of a subject (a field, or a boolean array as a set selection)
int numpy_command(const std::vector<std::string>& rest) {
  const Args a = parse("nxr-neuro import numpy", rest,
                       {"--dataset", "--subject", "--from", "--manifold", "--name", "--unit", "--kind", "--value-type", "--cell", "--description", "--source-root", "--licence", "--attribution"},
                       {"--replace"}, {"--dataset", "--subject", "--from", "--manifold"}, 0, {"--key"});
  task::ImportNumpyRequest rq;
  rq.dataset = a.get("--dataset");
  rq.subject = a.get("--subject");
  rq.from = a.get("--from");
  rq.manifold = a.get("--manifold");
  rq.name = a.maybe("--name");
  rq.key = values_of(a, "--key");
  rq.unit = a.maybe("--unit");
  rq.kind = a.maybe("--kind");
  if (const auto v = a.maybe("--value-type")) rq.value_type = *v;
  rq.cell = a.maybe("--cell");
  rq.description = a.maybe("--description");
  rq.origin = origin_of(a);
  rq.replace = a.flag.count("--replace") > 0;
  rq.created_by = stamp();
  emit_result(task::import_numpy(rq, progress()).result);
  return 0;
}

// import regional-table: a table of regional values as measurements on a parcellation
int regional_table_command(const std::vector<std::string>& rest) {
  const Args a = parse("nxr-neuro import regional-table", rest,
                       {"--dataset", "--from", "--parcellation", "--subject-column", "--region-column", "--subject", "--separator", "--query", "--member", "--source-root", "--licence", "--attribution"},
                       {"--all-subjects", "--replace"}, {"--dataset", "--from", "--parcellation", "--subject-column", "--region-column", "--value"}, 0, {"--value", "--where"});
  task::ImportRegionalTableRequest rq;
  rq.dataset = a.get("--dataset");
  rq.from = a.get("--from");
  rq.parcellation = a.get("--parcellation");
  rq.subject_column = a.get("--subject-column");
  rq.region_column = a.get("--region-column");
  rq.subject = a.maybe("--subject");
  rq.all_subjects = a.flag.count("--all-subjects") > 0;
  rq.value = values_of(a, "--value");
  rq.where = values_of(a, "--where");
  rq.separator = a.maybe("--separator");
  rq.query = a.maybe("--query");
  rq.member = a.maybe("--member");
  rq.origin = origin_of(a);
  rq.replace = a.flag.count("--replace") > 0;
  rq.created_by = stamp();
  emit_result(task::import_regional_table(rq, progress()).result);
  return 0;
}

// import subject-table: a table of one row a subject into the template: the subjects as a group, values as measurements over it, categories as partitions
int subject_table_command(const std::vector<std::string>& rest) {
  const Args a = parse("nxr-neuro import subject-table", rest,
                       {"--dataset", "--from", "--group", "--subject-column", "--separator", "--query", "--member", "--source-root", "--licence", "--attribution"},
                       {"--replace"}, {"--dataset", "--from", "--group", "--subject-column"}, 0, {"--value", "--partition"});
  task::ImportSubjectTableRequest rq;
  rq.dataset = a.get("--dataset");
  rq.from = a.get("--from");
  rq.group = a.get("--group");
  rq.subject_column = a.get("--subject-column");
  rq.value = values_of(a, "--value");
  rq.partition = values_of(a, "--partition");
  rq.separator = a.maybe("--separator");
  rq.query = a.maybe("--query");
  rq.member = a.maybe("--member");
  rq.origin = origin_of(a);
  rq.replace = a.flag.count("--replace") > 0;
  rq.created_by = stamp();
  emit_result(task::import_subject_table(rq, progress()).result);
  return 0;
}

// import megqc: a meg-qc archive's session metrics as measurements of a recording as a whole
int megqc_command(const std::vector<std::string>& rest) {
  const Args a = parse("nxr-neuro import megqc", rest, {"--dataset", "--subject", "--from", "--recording", "--session", "--source-root", "--licence", "--attribution"},
                       {"--replace"}, {"--dataset", "--subject", "--from", "--recording"}, 0, {"--unit"});
  task::ImportMegqcRequest rq;
  rq.dataset = a.get("--dataset");
  rq.subject = a.get("--subject");
  rq.from = a.get("--from");
  rq.recording = a.get("--recording");
  rq.session = a.maybe("--session");
  rq.unit = values_of(a, "--unit");
  rq.origin = origin_of(a);
  rq.replace = a.flag.count("--replace") > 0;
  rq.created_by = stamp();
  emit_result(task::import_megqc(rq, progress()).result);
  return 0;
}

// import gifti: a surface, maps or labels from a GIFTI file
int gifti_command(const std::vector<std::string>& rest) {
  const Args a = parse("nxr-neuro import gifti", rest, {"--from", "--package", "--name", "--kind", "--surface", "--parcellation", "--field-kind", "--unit", "--source-root", "--licence", "--attribution"},
                       {"--anonymize"}, {"--from", "--package"});
  task::ImportGiftiRequest rq;
  rq.from = a.get("--from");
  rq.package = a.get("--package");
  rq.name = a.maybe("--name");
  rq.kind = a.maybe("--kind");
  rq.surface = a.maybe("--surface");
  rq.parcellation = a.maybe("--parcellation");
  rq.field_kind = a.maybe("--field-kind");
  rq.unit = a.maybe("--unit");
  rq.origin = origin_of(a);
  emit_result(task::import_gifti(rq, progress()).result);
  return 0;
}

// import cifti: the cortical brain models of a dense CIFTI map on named surfaces of the package
int cifti_command(const std::vector<std::string>& rest) {
  const Args a = parse("nxr-neuro import cifti", rest, {"--from", "--package", "--name", "--left", "--right", "--parcellation", "--field-kind", "--unit", "--source-root", "--licence", "--attribution"},
                       {"--anonymize"}, {"--from", "--package"});
  task::ImportCiftiRequest rq;
  rq.from = a.get("--from");
  rq.package = a.get("--package");
  rq.name = a.maybe("--name");
  rq.left = a.maybe("--left");
  rq.right = a.maybe("--right");
  rq.parcellation = a.maybe("--parcellation");
  rq.field_kind = a.maybe("--field-kind");
  rq.unit = a.maybe("--unit");
  rq.origin = origin_of(a);
  emit_result(task::import_cifti(rq, progress()).result);
  return 0;
}

// create recording --synthetic: sine waves plus noise from a seed, written into a subject package through the recording importer
int synthetic_command(const std::vector<std::string>& rest) {
  const std::string prog = "nxr-neuro create recording";
  const Args a = parse(prog, rest, {"--package", "--name", "--acquisition", "--channels", "--sfreq", "--duration", "--seed", "--amplitude", "--noise"}, {"--synthetic"},
                       {"--package"}, 0, {"--frequency"});
  // refused before the numbers are read, as it always was (the library refuses it too, for the faces)
  if (!a.flag.count("--synthetic")) throw Usage(prog + ": error: say what to make: --synthetic (sine waves plus noise from a seed); a recording of a file is `import recording`");
  task::CreateRecordingRequest rq;
  rq.package = a.get("--package");
  rq.synthetic = true;
  auto num = [&](const char* k) -> std::optional<double> {
    const auto v = a.maybe(k);
    if (!v) return std::nullopt;
    try { std::size_t used = 0; const double x = std::stod(*v, &used); if (used != v->size()) throw std::invalid_argument(*v); return x; }
    catch (const std::exception&) { throw Usage(prog + ": error: argument " + k + ": '" + *v + "' is not a number"); }
  };
  rq.name = a.maybe("--name");
  rq.acquisition = a.maybe("--acquisition");
  if (const auto x = num("--channels")) rq.channels = static_cast<std::int64_t>(*x);
  rq.sfreq = num("--sfreq");
  rq.duration = num("--duration");
  rq.amplitude = num("--amplitude");
  rq.noise = num("--noise");
  if (const auto v = a.maybe("--seed")) {
    try { rq.seed = std::stoull(*v); } catch (const std::exception&) { throw Usage(prog + ": error: argument --seed: '" + *v + "' is not a whole number"); }
  }
  if (const auto it = a.multi.find("--frequency"); it != a.multi.end()) {
    rq.frequency.emplace();
    for (const auto& f : it->second) {
      try { rq.frequency->push_back(std::stod(f)); } catch (const std::exception&) { throw Usage(prog + ": error: argument --frequency: '" + f + "' is not a number"); }
    }
  }
  emit_result(call(prog, [&] { return task::create_recording(rq, progress()); }).result);
  return 0;
}

// import bids: a BIDS dataset (MEG, EEG, iEEG) into a new dataset of subject packages, with the participant variables
int bids_command(const std::vector<std::string>& rest) {
  const Args a = parse("nxr-neuro import bids", rest, {"--from", "--dataset", "--registered-by"}, {"--in-place", "--anonymize", "--no-participants"}, {"--from", "--dataset"}, 0, {"--subject"});
  task::ImportBidsRequest rq;
  rq.from = a.get("--from");
  rq.dataset = a.get("--dataset");
  rq.subject = values_of(a, "--subject");
  rq.in_place = a.flag.count("--in-place") > 0;
  rq.anonymize = a.flag.count("--anonymize") > 0;
  rq.no_participants = a.flag.count("--no-participants") > 0;
  rq.registered_by = a.maybe("--registered-by");
  rq.created_by = stamp();
  emit_result(task::import_bids(rq, progress()).result);
  return 0;
}
}  // namespace

int import_main(const std::vector<std::string>& argv) {
  if (argv.empty()) throw Usage("nxr-neuro import: error: the following arguments are required: what");
  const std::string what = argv[0];
  const std::vector<std::string> rest(argv.begin() + 1, argv.end());
  if (what == "recording") return recording_command(rest);
  if (what == "bids") return bids_command(rest);
  if (what == "fif") return fif_command("nxr-neuro import fif", rest, false);
  if (what == "transform") return fif_command("nxr-neuro import transform", rest, true);
  if (what == "nifti") return nifti_command(rest);
  if (what == "freesurfer") return freesurfer_command(rest);
  if (what == "gifti") return gifti_command(rest);
  if (what == "numpy") return numpy_command(rest);
  if (what == "regional-table") return regional_table_command(rest);
  if (what == "subject-table") return subject_table_command(rest);
  if (what == "megqc") return megqc_command(rest);
  if (what == "cifti") return cifti_command(rest);
  if (what == "synthetic") return synthetic_command(rest);
  throw Usage("nxr-neuro import: error: argument what: invalid choice: '" + what + "' (choose from 'recording', 'bids', 'fif', 'transform', 'nifti', 'freesurfer', 'gifti', 'numpy', 'regional-table', 'subject-table', 'megqc', 'cifti', 'synthetic')");
}
