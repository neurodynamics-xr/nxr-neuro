// The importers of recordings (nxr/convert/recording.h) on the readers' synthetic files: the copy equals what the reader reads; --anonymize drops identifying fields;
// the origin record is on every item; refusals. Nothing here is a real recording.
#include <unistd.h>

#include <cmath>
#include <algorithm>
#include <cstring>
#include <set>
#include <filesystem>
#include <fstream>

#include "check.h"
#include "nxr/bst/entities.h"
#include "nxr/io/layout.h"
#include "nxr/convert/recording.h"
#include "nxr/convert/sensor_frames.h"
#include "nxr/formats/byte_source.h"
#include "nxr/formats/fif_objects.h"
#include "nxr/io/array_reader.h"
#include "nxr/io/chunk_loop.h"
#include "nxr/io/subject_package.h"
#include "nxr/io/task/task.h"

using namespace nxr::io;
namespace fs = std::filesystem;
namespace cv = nxr::convert;

template <class F> static std::string code_of(F f) { try { f(); } catch (const Error& e) { return e.code(); } catch (const std::exception&) { return "other"; } return ""; }


// the coordinate system a manifold's positions are in (name, unit), or none when it has no geometry; the ends of a transition operator
static std::optional<Row> cs_of_manifold(const Database& db, const std::string& manifold_id) {
  return db.one("SELECT cs.name AS name, cs.unit AS unit FROM manifold m JOIN geometry g ON g.id = m.geometry_id JOIN coordinate_system cs ON cs.id = g.coordinate_system_id WHERE m.id = ?", {V(manifold_id)});
}
static std::string transition_end(const Database& db, const std::string& operator_id, const char* end) {
  const std::string col = std::string(end) + "_coordinate_system_id";
  const auto r = db.one("SELECT cs.name AS name FROM operator o JOIN coordinate_system cs ON cs.id = o." + col + " WHERE o.id = ?", {V(operator_id)});
  return r ? text(*r, "name") : std::string();
}

static const std::string data = std::string(NXR_IO_DATA_DIR) + "/../../formats/test/data/";

static Json import_into(const fs::path& pkg, const std::string& file, bool anonymize, const std::string& name = "rec") {
  CreatePackageOptions po;
  po.home_dataset = "demo";
  Json out;
  {
    DatasetWriter w = create_package(pkg, "S", po);
    SubjectWriter sub = SubjectWriter::open(w, "S");
    const std::string fmt = cv::format_of(file);
    auto reader = cv::open_recording(fmt, data + file);
    cv::RecordingImport opt;
    opt.name = name;
    opt.format = fmt;
    opt.source = file;
    opt.source_file = data + file;
    opt.anonymize = anonymize;
    out = cv::import_recording(w, sub, *reader, opt);
  }
  return out;
}

// the stored recording equals the reader's samples, block after block
static void check_copy(const fs::path& pkg, const std::string& file, const std::string& name = "rec") {
  SubjectPackage p = SubjectPackage::open(pkg);
  const task::Subject s = task::Subject::of(p);
  const task::Node rec = s.require({.cls = task::Cls::field, .name = name}, "the imported recording");
  CHECK(rec.path.has_value());
  const ArrayReader ar = ArrayReader::open(p.store(), *rec.path);
  auto reader = cv::open_recording(cv::format_of(file), data + file);
  const auto& h = reader->header();
  CHECK_EQ(static_cast<std::uint64_t>(ar.shape()[0]), static_cast<std::uint64_t>(h.channels.size()));
  CHECK_EQ(static_cast<std::uint64_t>(ar.shape()[1]), h.n_samples);
  const std::int64_t C = ar.shape()[0], T = ar.shape()[1];
  const std::vector<std::uint8_t> raw = ar.read({0, 0}, {C, T});
  std::vector<float> want(static_cast<std::size_t>(C * T));
  reader->read(0, static_cast<std::uint64_t>(T), 0, static_cast<std::size_t>(C), want.data());
  CHECK_EQ(raw.size(), want.size() * sizeof(float));
  CHECK(std::memcmp(raw.data(), want.data(), raw.size()) == 0);
}

int main() {
  const fs::path root = fs::temp_directory_path() / ("nxr_io_test_import_recording_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);

  // every format's synthetic file is copied as the reader reads it
  int n = 0;
  for (const char* f : {"edf_plain.edf", "bdf_plain.bdf", "bv_mux_i16.vhdr", "eeglab_fdt.set", "fif_basic_raw.fif", "fif_skip_raw.fif"}) {
    const fs::path pkg = root / ("p" + std::to_string(n++) + ".nxr.zarr");
    const Json out = import_into(pkg, f, false);
    CHECK(out.contains("origin"));
    CHECK_EQ(out["origin"]["schema"].get<std::string>(), std::string("nxr-origin/1"));
    check_copy(pkg, f);
    SubjectPackage p = SubjectPackage::open(pkg);
    CHECK(items_without_origin(p.db()).empty());                                  // an origin record on every item
    CHECK(p.verify().ok);
  }

  // --montage: the channels' names against a stored montage's labels, exactly; a recorded alias counts and is marked; the rest is listed unmatched, nothing guessed
  {
    const fs::path pkg = root / "montage.nxr.zarr";
    CreatePackageOptions po;
    po.home_dataset = "demo";
    const std::string mname = "eeg_test";
    {
    DatasetWriter w0 = create_package(pkg, "S", po);
    SubjectWriter sub = SubjectWriter::open(w0, "S");
    const std::string mpath = folder_for("points") + "/" + mname, mid = uuid7();
    const std::vector<float> pos = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    ManifoldSpec m;
    m.id = mid; m.name = mname; m.path = mpath; m.type = "points"; m.n_vertices = 3;
    m.topology = {"none", 0, 1, std::nullopt, {}};
    GeometrySpec g;
    g.form = "stored"; g.cs_key = "scs"; g.positions_path = mpath;
    m.geometry = g;
    m.populate = [&sub, mpath, pos, mid](Store&, const std::string&) { sub.write_array(mpath, view(pos, {3, 3}), {}, std::nullopt, "manifold", mid); };
    m.cols.json("producer_json", Json{{"aliases", Json{{"MAG000", "T7"}}}});
    sub.manifold(std::move(m));
    nxr::bst::LabellingOptions lo;
    lo.manifold_id = mid; lo.dictionary = mname + "_names"; lo.scope = "subject";
    nxr::bst::labelling(sub, mpath + "_names", {0, 1, 2}, {"EEG004", "eeg005", "T7"}, lo);   // "eeg005" differs in case from the file's EEG005: not a match
    sub.complete();
    }
    DatasetWriter w = open_package_writer(pkg);
    SubjectWriter sub = SubjectWriter::open(w, "S");
    auto reader = cv::open_recording("fif", data + "fif_basic_raw.fif");
    cv::RecordingImport opt;
    opt.name = "rec"; opt.format = "fif"; opt.source = "fif_basic_raw.fif"; opt.source_file = data + "fif_basic_raw.fif";
    opt.montage = mname;
    const Json out = cv::import_recording(w, sub, *reader, opt);
    CHECK_EQ(out["montage"]["matched"].get<int>(), 2);                                    // EEG004 by name, MAG000 by the alias
    CHECK_EQ(out["montage"]["unmatched"].size(), static_cast<std::size_t>(8));
    CHECK(std::find(out["montage"]["unmatched"].begin(), out["montage"]["unmatched"].end(), Json("EEG005")) != out["montage"]["unmatched"].end());
    opt.name = "rec2"; opt.montage = "no_such_montage";
    bool refused = false;
    try { auto r2 = cv::open_recording("fif", data + "fif_basic_raw.fif"); cv::import_recording(w, sub, *r2, opt); } catch (const Error&) { refused = true; }
    CHECK(refused);
  }

  // channel types with different or unknown units: Misc (mixed_unit_types' default) is accepted with no single unit, each channel's unit kept and the
  // type named in the producer's types_without_unit; any other type (EEG) is still refused
  {
    auto import_with = [&](const fs::path& pkg, const std::string& kind) {
      CreatePackageOptions po;
      po.home_dataset = "demo";
      DatasetWriter w = create_package(pkg, "S", po);
      SubjectWriter sub = SubjectWriter::open(w, "S");
      auto reader = cv::open_recording("edf", data + "edf_plain.edf");
      auto h = std::make_shared<nxr::formats::RecordingHeader>(reader->header());
      h->channels[0].kind = kind; h->channels[0].unit = "V";
      h->channels[1].kind = kind; h->channels[1].unit = "?";
      cv::RecordingImport opt;
      opt.name = "rec"; opt.format = "edf"; opt.source = "edf_plain.edf"; opt.source_file = data + "edf_plain.edf";
      opt.header = h;
      return cv::import_recording(w, sub, *reader, opt);
    };
    import_with(root / "misc_units.nxr.zarr", "misc");
    SubjectPackage p = SubjectPackage::open(root / "misc_units.nxr.zarr");
    const auto rec = task::Subject::of(p).require({.cls = task::Cls::field, .name = "rec"}, "rec");
    CHECK(rec.producer.contains("types_without_unit"));
    CHECK_EQ(rec.producer["types_without_unit"].size(), static_cast<std::size_t>(1));
    CHECK_EQ(rec.producer["types_without_unit"][0]["type"].get<std::string>(), std::string("Misc"));
    CHECK(rec.producer["types_without_unit"][0]["units"] == Json::array({"V", "?"}));
    CHECK(!rec.producer["types_without_unit"][0]["reason"].get<std::string>().empty());
    CHECK_EQ(rec.producer["channel_units"][0]["unit"].get<std::string>(), std::string("V"));    // each channel's own unit stays
    CHECK_EQ(rec.producer["channel_units"][1]["unit"].get<std::string>(), std::string("?"));
    CHECK(p.verify().ok);
    CHECK_EQ(code_of([&] { import_with(root / "eeg_units.nxr.zarr", "eeg"); }), std::string(code::invalid_argument));
    // the auxiliary physiology (ECG, EOG, EMG: no brain measure reads them) is accepted the same way: two ECG leads stating "V" and "?"
    import_with(root / "ecg_units.nxr.zarr", "ecg");
    SubjectPackage pe = SubjectPackage::open(root / "ecg_units.nxr.zarr");
    const auto re = task::Subject::of(pe).require({.cls = task::Cls::field, .name = "rec"}, "rec");
    CHECK_EQ(re.producer["types_without_unit"][0]["type"].get<std::string>(), std::string("ECG"));
    CHECK(pe.verify().ok);
    // a recording without mixed units records no types_without_unit
    CHECK(!import_into(root / "plain_units.nxr.zarr", "edf_plain.edf", false).contains("types_without_unit"));
  }

  // identifying header fields: kept as the file has them, dropped with --anonymize
  {
    const Json kept = import_into(root / "k.nxr.zarr", "edf_plain.edf", false);
    const Json anon = import_into(root / "a.nxr.zarr", "edf_plain.edf", true);
    SubjectPackage pk = SubjectPackage::open(root / "k.nxr.zarr"), pa = SubjectPackage::open(root / "a.nxr.zarr");
    const auto rec_k = task::Subject::of(pk).require({.cls = task::Cls::field, .name = "rec"}, "rec");
    const auto rec_a = task::Subject::of(pa).require({.cls = task::Cls::field, .name = "rec"}, "rec");
    CHECK(rec_k.producer["anonymized"] == false);
    CHECK(rec_a.producer["anonymized"] == true);
    bool any_k = false;
    for (auto it = rec_k.producer["header"].begin(); it != rec_k.producer["header"].end(); ++it) {
      const std::string k = it.key();
      if (k.find("patient") != std::string::npos || k.find("recording") != std::string::npos) any_k = true;
    }
    for (auto it = rec_a.producer["header"].begin(); it != rec_a.producer["header"].end(); ++it) {
      const std::string k = it.key();
      CHECK(k.find("patient") == std::string::npos && k.find("startdate") == std::string::npos);
    }
    CHECK(any_k);
    CHECK(rec_k.producer["header"].size() > rec_a.producer["header"].size());                 // something identifying was dropped
    check_copy(root / "a.nxr.zarr", "edf_plain.edf");                              // the samples are the same
  }

  // positions are in a TRUE coordinate system: a FIF file's MEG device positions and EEG head positions are carried into SCS by the file's dev_head_t and the
  // head -> SCS transform the digitised landmarks define, checked against MNE's own values (the golden: its dev_head_t and channel locations)
  {
    const fs::path pkg = root / "frames.nxr.zarr";
    import_into(pkg, "fif_basic_raw.fif", false);
    SubjectPackage p = SubjectPackage::open(pkg);
    const task::Subject s = task::Subject::of(p);
    const task::Node man = s.require({.cls = task::Cls::manifold, .name = "rec_channels"}, "the sensors");
    CHECK_EQ(text(*cs_of_manifold(p.db(), man.id), "name"), std::string("scs"));
    const task::Geometry g = s.geometry(man.id);
    CHECK(g.coordinate_unit.has_value() && *g.coordinate_unit == "m");
    const ArrayReader ar = ArrayReader::open(p.store(), *g.positions_path);
    const std::int64_t N = ar.shape()[0];
    const std::vector<std::uint8_t> raw = ar.read({0, 0}, {N, 3});
    std::vector<float> pos(static_cast<std::size_t>(N * 3));
    std::memcpy(pos.data(), raw.data(), raw.size());
    std::ifstream gf(std::string(NXR_IO_DATA_DIR) + "/../../formats/test/golden/fif_golden.json");
    const Json gold = Json::parse(gf)["cases"]["basic"]["info"];
    const Json& T = gold["dev_head_t"]["trans"];
    CHECK_EQ(static_cast<std::size_t>(N), gold["chs"].size());
    for (std::int64_t i = 0; i < N; ++i) {
      const Json& c = gold["chs"][static_cast<std::size_t>(i)];
      const Json& L = c["loc"];
      if (!L[0].is_number() || !L[1].is_number() || !L[2].is_number() || (L[0].get<double>() == 0 && L[1].get<double>() == 0 && L[2].get<double>() == 0)) continue;   // no position (the reader gives none)
      double v[3] = {c["loc"][0].get<double>(), c["loc"][1].get<double>(), c["loc"][2].get<double>()}, h[3];
      if (c["coord_frame"].get<int>() == 1)
        for (int r = 0; r < 3; ++r) h[r] = T[r][0].get<double>() * v[0] + T[r][1].get<double>() * v[1] + T[r][2].get<double>() * v[2] + T[r][3].get<double>();
      else
        for (int r = 0; r < 3; ++r) h[r] = v[r];
      // the golden's landmarks are LPA (-0.08, 0, 0), nasion (0, 0.1, 0), RPA (0.08, 0, 0): SCS = (head y, -head x, head z)
      const double want[3] = {h[1], -h[0], h[2]};
      for (int r = 0; r < 3; ++r) CHECK(std::fabs(pos[static_cast<std::size_t>(i * 3 + r)] - want[r]) < 1e-6);
    }
    // the systems and their transitions: device -> head -> SCS, each a transition operator
    std::set<std::string> names;
    for (const auto& o : s.find_all({.cls = task::Cls::operator_, .kind = "transition"})) names.insert(o.name);
    CHECK(names.count("rec_channels_device_to_head") == 1);
    CHECK(names.count("rec_channels_head_to_scs") == 1);
    // the digitisation: a points manifold in the head frame it was digitised in (LPA first, then the nasion, RPA, an HPI coil, an EEG point, an extra point)
    const task::Node hp = s.require({.cls = task::Cls::manifold, .name = "rec_channels_headpoints"}, "the head points");
    CHECK_EQ(*hp.n_vertices, std::int64_t(6));
    CHECK_EQ(text(*cs_of_manifold(p.db(), hp.id), "name"), std::string("head"));
    const ArrayReader hr = ArrayReader::open(p.store(), *s.geometry(hp.id).positions_path);
    const std::vector<std::uint8_t> hraw = hr.read({0, 0}, {6, 3});
    std::vector<float> hpos(18);
    std::memcpy(hpos.data(), hraw.data(), hraw.size());
    CHECK(std::fabs(hpos[0] + 0.08f) < 1e-6f && std::fabs(hpos[4] - 0.1f) < 1e-6f);
    CHECK(p.verify().ok);
  }
  // a FIF file's ctf_head_t is a transition operator CTF head -> head (the file's device -> head tag restated, in place, as the CTF head's: its from-code 1 -> 1004)
  {
    std::ifstream in(data + "fif_basic_raw.fif", std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const std::string head("\0\0\0\xDE\0\0\0\x23\0\0\0\x68", 12);           // a coordinate-transform tag: kind 222, type 35, 104 bytes
    std::size_t at = 0;
    for (bool done = false; !done && (at = bytes.find(head, at)) != std::string::npos; at += 12)
      if (bytes.compare(at + 16, 8, std::string("\0\0\0\x01\0\0\0\x04", 8)) == 0) { bytes[at + 18] = '\x03'; bytes[at + 19] = '\xEC'; done = true; }   // from 1 -> 1004
    CHECK(at != std::string::npos);
    std::ofstream(root / "ctf_t.fif", std::ios::binary) << bytes;
    import_into(root / "ctf_t.nxr.zarr", fs::relative(root / "ctf_t.fif", data).string(), false);
    SubjectPackage p = SubjectPackage::open(root / "ctf_t.nxr.zarr");
    CHECK(p.db().one("SELECT id FROM operator WHERE name = 'rec_channels_ctf_head_to_head' AND kind = 'transition'").has_value());
  }
  // an ACTIVE SSP projector is an operator; the import stores the samples AS RECORDED (bytes equal to the file's), and the chunk service applies the projector on load
  // (P x by default, x with projectors none); P is idempotent, so a load of samples that already carry it gives them back (no guard, no special case)
  {
    const fs::path pkg = root / "proj.nxr.zarr";
    import_into(pkg, "fif_nodate_activeproj_raw.fif", false);
    SubjectPackage p = SubjectPackage::open(pkg);
    const task::Subject s = task::Subject::of(p);
    const task::Node op = s.require({.cls = task::Cls::operator_, .name = "rec_channels_projector_1"}, "the projector");
    CHECK_EQ(*op.kind, std::string("projector"));
    const task::Node rec = s.require({.cls = task::Cls::field, .name = "rec"}, "the recording");
    CHECK(rec.producer["projectors"][0]["active"].get<bool>());
    const ArrayReader ar = ArrayReader::open(p.store(), *rec.path);
    const std::int64_t C = ar.shape()[0], T = ar.shape()[1];
    std::vector<float> got(static_cast<std::size_t>(C * T)), raw(static_cast<std::size_t>(C * T));
    const std::vector<std::uint8_t> bytes = ar.read({0, 0}, {C, T});
    std::memcpy(got.data(), bytes.data(), bytes.size());
    auto reader = cv::open_recording("fif", data + "fif_nodate_activeproj_raw.fif");
    reader->read(0, static_cast<std::uint64_t>(T), 0, static_cast<std::size_t>(C), raw.data());
    CHECK(got == raw);                                                         // stored as recorded
    const auto row = p.db().one("SELECT * FROM field WHERE name = 'rec' AND kind = 'recording'");
    CHECK(row.has_value());
    const double v[3] = {0.618984043598175, -0.7750996947288513, 0.1268039047718048};   // MNE's projector vector over EEG000..2 (the golden)
    const std::int64_t width = chunk_width(*row);
    const std::int64_t n0 = std::min<std::int64_t>(T, width);
    auto load = [&](Projectors o, Json* record) {
      ChunkSource src(p.store(), *rec.path, width, 1.0, 0.0);
      ProjectionOf pr = load_projection(p.db(), p.store(), *row, o);
      if (record) *record = pr.record;
      src.project(pr.projection, pr.record);
      Chunk c;
      src.read(0, c);
      return c;
    };
    Json on_rec, off_rec;
    const Chunk on = load(Projectors::active, &on_rec), off = load(Projectors::none, &off_rec);
    CHECK(on_rec["applied"] == Json::array({"rec_channels_projector_1"}));
    CHECK(off_rec["applied"].empty() && off_rec["option"] == "none");
    double worst = 0, scale = 0;
    for (std::int64_t t = 0; t < n0; ++t) {
      double d = 0;
      for (int c = 0; c < 3; ++c) d += v[c] * static_cast<double>(raw[static_cast<std::size_t>(c * T + t)]);
      for (int c = 0; c < 3; ++c) {
        const double want = static_cast<double>(raw[static_cast<std::size_t>(c * T + t)]) - v[c] * d;
        worst = std::max(worst, std::fabs(on.data[static_cast<std::size_t>(c * n0 + t)] - want));
        scale = std::max(scale, std::fabs(want));
      }
      for (std::int64_t c = 0; c < C; ++c) CHECK(off.data[static_cast<std::size_t>(c * n0 + t)] == static_cast<double>(raw[static_cast<std::size_t>(c * T + t)]));   // none: as recorded
      CHECK(on.data[static_cast<std::size_t>(3 * n0 + t)] == static_cast<double>(raw[static_cast<std::size_t>(3 * T + t)]));   // a channel P leaves alone
    }
    CHECK(worst < 1e-6 * scale);                                              // the golden vector against the file's float32 one
    // idempotent: P applied to P x gives P x back (to rounding)
    const ProjectionOf pr = load_projection(p.db(), p.store(), *row, Projectors::active);
    CHECK(pr.projection != nullptr);
    double twice = 0;
    for (std::int64_t t = 0; t < n0; ++t)
      for (std::int64_t r = 0; r < C; ++r) {
        double y = 0;
        for (std::int64_t l = 0; l < C; ++l) y += pr.projection->matrix[static_cast<std::size_t>(r * C + l)] * on.data[static_cast<std::size_t>(l * n0 + t)];
        twice = std::max(twice, std::fabs(y - on.data[static_cast<std::size_t>(r * n0 + t)]));
      }
    CHECK(twice < 1e-12 * scale);
  }
  // the CTF compensation of a FIF file: an operator on the channels (MEG rows, reference columns), at the grade the data are at
  {
    const fs::path pkg = root / "comp.nxr.zarr";
    import_into(pkg, "fif_comp_raw.fif", false);
    SubjectPackage p = SubjectPackage::open(pkg);
    const task::Subject s = task::Subject::of(p);
    const task::Node op = s.require({.cls = task::Cls::operator_, .name = "rec_channels_ctf_compensation"}, "the compensation");
    CHECK_EQ(*op.kind, std::string("ctf compensation"));
    CHECK_EQ(op.fact("nnz").get<std::int64_t>(), std::int64_t(4));
    const task::Node rec = s.require({.cls = task::Cls::field, .name = "rec"}, "the recording");
    CHECK_EQ(rec.producer["ctf_compensation"]["grade"]["current"].get<int>(), 3);
    // the coil definitions the channels refer to (the forward model's integration points are looked up by these names)
    const task::Node man = s.require({.cls = task::Cls::manifold, .name = "rec_channels"}, "the sensors");
    CHECK(man.producer["coil_definitions"]["coil_types"].size() == 2);
    CHECK(man.producer["coil_definitions"]["source"].get<std::string>().find("coil_def.dat") != std::string::npos);
    CHECK(p.verify().ok);
  }
  // an MNE head -> MRI transform becomes a transition operator from the head frame to freesurfer-tkr
  {
    const fs::path pkg = root / "trans.nxr.zarr";
    import_into(pkg, "fif_basic_raw.fif", false);
    {
      DatasetWriter w = open_package_writer(pkg);
      SubjectWriter sub = SubjectWriter::open(w, "S");
      const task::Node man = task::Subject::of(sub).require({.cls = task::Cls::manifold, .name = "rec_channels"}, "the sensors");
      nxr::formats::fif::File f(std::make_shared<nxr::formats::FileSource>(data + "fif_obj-trans.fif"));
      cv::import_head_mri_transition(sub, nxr::formats::fif::read_transform(f), "rec_head_to_mri", man.id);
    }
    SubjectPackage p = SubjectPackage::open(pkg);
    const task::Subject s = task::Subject::of(p);
    const task::Node t = s.require({.cls = task::Cls::operator_, .name = "rec_head_to_mri"}, "the head to MRI transition");
    CHECK_EQ(transition_end(p.db(), t.id, "from"), std::string("head"));
    CHECK_EQ(transition_end(p.db(), t.id, "to"), std::string("freesurfer-tkr"));
    CHECK(p.verify().ok);
  }
  // EEGLAB's and BrainVision's frames are their own, with no transition; an unstated unit is not metres
  for (const auto& [file, key] : {std::pair<const char*, const char*>{"eeglab_fdt.set", "eeglab"}, {"bv_mux_i16.vhdr", "brainvision-sphere"}}) {
    const fs::path pkg = root / (std::string("own_") + key + ".nxr.zarr");
    import_into(pkg, file, false);
    SubjectPackage p = SubjectPackage::open(pkg);
    const task::Subject s = task::Subject::of(p);
    const task::Node man = s.require({.cls = task::Cls::manifold, .name = "rec_channels"}, "the sensors");
    if (const auto cs = cs_of_manifold(p.db(), man.id)) {                       // a file with positions: its own system, of no known unit
      CHECK_EQ(text(*cs, "name"), std::string(key));
      CHECK(is_null(*cs, "unit"));
    }
    CHECK(s.find_all({.cls = task::Cls::operator_, .kind = "transition"}).empty());
    if (std::string(file) == "eeglab_fdt.set") {                                 // the file's ICA matrices are operators on the channels, not applied
      const task::Node un = s.require({.cls = task::Cls::operator_, .name = "rec_channels_ica_unmixing"}, "the ICA unmixing");
      CHECK_EQ(text(*p.db().one("SELECT kind FROM operator WHERE id = ?", {un.id}), "kind"), std::string("ica unmixing"));
      CHECK(p.db().one("SELECT id FROM operator WHERE name = 'rec_channels_ica_mixing'").has_value());
    }
  }
  // in place: the package links the file, holds no samples, and the chunk service reads the file's chunks equal to a copy's
  {
    const std::string f = "fif_basic_raw.fif";
    const fs::path pc = root / "ipc.nxr.zarr", pl = root / "ipl.nxr.zarr";
    for (const bool in_place : {false, true}) {
      CreatePackageOptions po;
      po.home_dataset = "demo";
      DatasetWriter w = create_package(in_place ? pl : pc, "S", po);
      SubjectWriter sub = SubjectWriter::open(w, "S");
      auto reader = cv::open_recording("fif", data + f);
      cv::RecordingImport opt;
      opt.name = "rec";
      opt.format = "fif";
      opt.source = f;
      opt.source_file = data + f;
      opt.in_place = in_place;
      cv::import_recording(w, sub, *reader, opt);
    }
    SubjectPackage a = SubjectPackage::open(pc), b = SubjectPackage::open(pl);
    CHECK(b.verify().ok);
    const task::Node ra = task::Subject::of(a).require({.cls = task::Cls::field, .name = "rec"}, "rec");
    const task::Node rb = task::Subject::of(b).require({.cls = task::Cls::field, .name = "rec"}, "rec");
    const Json link = cv::link_of(rb.producer);
    CHECK(link.is_object());
    CHECK_EQ(link["sha256"].get<std::string>().size(), static_cast<std::size_t>(64));
    CHECK(cv::link_of(ra.producer).is_null());
    const std::int64_t width = chunk_width(ra.fact("chunk_shape_json"));
    const ArrayReader arr = ArrayReader::open(b.store(), *rb.path);                // laid out (shape, type), holding no samples
    CHECK(arr.shape() == ArrayReader::open(a.store(), *ra.path).shape());
    {   // an inner chunk is a whole time tile (every channel), so a tile is one contiguous read
      const Json shape = ra.fact("chunk_shape_json");
      CHECK(shape.is_array() && shape[0] == ArrayReader::open(a.store(), *ra.path).shape()[0] && shape[1] == width);
    }
    const ChunkSource sa(a.store(), *ra.path, width, 1.0, 0.0), sl(b.store(), *rb.path, width, 1.0, 0.0, {}, std::nullopt, cv::open_linked(link));
    CHECK_EQ(sa.count(), sl.count());
    for (std::int64_t k = 0; k < sa.count(); ++k) {
      Chunk ca, cl;
      sa.read(k, ca);
      sl.read(k, cl);
      CHECK(ca.data == cl.data);
    }
  }

  // gap 12: an annotation that names a channel keeps its scope (a box on sensor x time): BrainVision's fifth marker names channel 2
  {
    const fs::path pkg = root / "scope.nxr.zarr";
    import_into(pkg, "bv_mux_i16.vhdr", false);
    SubjectPackage p = SubjectPackage::open(pkg);
    const auto ev = p.db().one("SELECT params_json FROM selection WHERE name = 'rec_events'");
    CHECK(ev.has_value());
    const Json params = Json::parse(text(*ev, "params_json"));
    CHECK(params.contains("channels"));
    CHECK_EQ(params["channels"].size(), static_cast<std::size_t>(1));
    CHECK_EQ(params["channels"].begin().value().size(), static_cast<std::size_t>(1));
    CHECK_EQ(params["channels"].begin().value()[0].get<int>(), 1);
  }

  // refusals
  CHECK_EQ(code_of([&] { cv::format_of("x.txt"); }), std::string(code::invalid_argument));
  CHECK(!code_of([&] { import_into(root / "e.nxr.zarr", "eeglab_epoched.set", false); }).empty());   // epoched: refused
  CHECK(!code_of([&] { import_into(root / "t.nxr.zarr", "edf_truncated.edf", false); }).empty());
  fs::remove_all(root);
  return nxrtest::finish("import_recording");
}
