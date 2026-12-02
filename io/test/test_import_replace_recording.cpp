// `import condition --replace-recording` (nxr::bst::replace_raw_timeseries): the samples of a raw recording already imported are read again from its BST-BIN file and rewritten in
// place, the recording's row, id, events, channel flags and every other node kept, the old samples moved aside, the replacement recorded in its provenance; the stored results
// computed from it are listed. Refused with nothing written: other channels, another shape, no note, an acquisition not imported. Synthetic: a protocol of one condition with a raw
// link of four EEG channels whose length is not a whole number of epochs (Brainstorm's layout, issue #276), written with matio.
// A RAW LINK TO AN EDF FILE (format EEG-EDF): the samples read from the EDF by the reader `import recording` uses, the channels, types, flags and events the
// protocol's; the protocol's EDF-typed annotation channel stored as zeros and recorded; a type whose channels state only "?" without a unit; refusals (another rate,
// a protocol channel the file lacks, an unknown format); --replace-recording of an EDF link.
#include <unistd.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>

extern "C" {
#include "matio.h"
}
#include "check.h"
#include "nxr/io.h"
#include "nxr/io/array_reader.h"
#include "nxr/io/subject_package.h"
#include "nxr/io/task/commands.h"

using namespace nxr::io;
namespace fs = std::filesystem;

namespace {
std::string thrown(const std::function<void()>& f) {
  try { f(); } catch (const task::Refused& e) { return std::string("refused: ") + e.what(); } catch (const Error& e) { return e.code() + std::string(": ") + e.what(); }
  return "";
}
bool has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }
matvar_t* numeric(const char* name, const std::vector<double>& row_major, size_t rows, size_t cols) {
  std::vector<double> col(row_major.size());
  for (size_t r = 0; r < rows; ++r) for (size_t c = 0; c < cols; ++c) col[c * rows + r] = row_major[r * cols + c];
  size_t d[2] = {rows, cols};
  return Mat_VarCreate(name, MAT_C_DOUBLE, MAT_T_DOUBLE, 2, d, col.data(), 0);
}
matvar_t* empty(const char* name) {
  size_t d[2] = {0, 0};
  return Mat_VarCreate(name, MAT_C_DOUBLE, MAT_T_DOUBLE, 2, d, nullptr, 0);
}
matvar_t* chars(const char* name, const std::string& s) {
  size_t d[2] = {1, s.size()};
  return Mat_VarCreate(name, MAT_C_CHAR, MAT_T_UINT8, 2, d, const_cast<char*>(s.data()), 0);
}
void write(mat_t* m, matvar_t* v) {
  Mat_VarWrite(m, v, MAT_COMPRESSION_NONE);
  Mat_VarFree(v);
}
matvar_t* record(const char* name, const std::vector<std::pair<const char*, matvar_t*>>& fields) {
  std::vector<const char*> names;
  for (const auto& f : fields) names.push_back(f.first);
  size_t one[2] = {1, 1};
  matvar_t* s = Mat_VarCreateStruct(name, 2, one, names.data(), static_cast<unsigned>(names.size()));
  for (const auto& f : fields) Mat_VarSetStructFieldByName(s, f.first, 0, f.second);
  return s;
}
// a Brainstorm cortex: two octahedra (12 vertices, metres)
void write_tess(const fs::path& p) {
  std::vector<double> v, faces;
  const std::vector<int> f = {0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5};
  for (const double cx : {-0.03, 0.03}) {
    const double r = 0.01;
    for (const double x : {cx + r, 0.0, 0.0, cx - r, 0.0, 0.0, cx, r, 0.0, cx, -r, 0.0, cx, 0.0, r, cx, 0.0, -r}) v.push_back(x);
  }
  for (int h = 0; h < 2; ++h) for (const int i : f) faces.push_back(i + 1 + 6 * h);
  fs::create_directories(p.parent_path());
  mat_t* m = Mat_CreateVer(p.string().c_str(), nullptr, MAT_FT_MAT5);
  write(m, numeric("Vertices", v, 12, 3));
  write(m, numeric("Faces", faces, 16, 3));
  write(m, chars("Comment", "cortex_synthetic"));
  Mat_Close(m);
}
// a subject image: a 4 x 4 x 4 uint8 Cube, its voxel size and its registration frames
void write_image(const fs::path& p) {
  std::vector<std::uint8_t> cube(64);   // an anatomical image is uint8, as Brainstorm stores one
  for (std::size_t i = 0; i < cube.size(); ++i) cube[i] = static_cast<std::uint8_t>(i % 7);
  size_t d[3] = {4, 4, 4};
  mat_t* m = Mat_CreateVer(p.string().c_str(), nullptr, MAT_FT_MAT5);
  write(m, Mat_VarCreate("Cube", MAT_C_UINT8, MAT_T_UINT8, 3, d, cube.data(), 0));
  write(m, numeric("Voxsize", {1, 1, 1}, 1, 3));
  write(m, chars("Comment", "MRI"));
  {   // the registration frames an import requires, as Brainstorm writes them: SCS with its landmarks (voxel units), NCS (identity axes, shifted so that the nasion is at +x, the left ear at +y, the right ear at -y, all three at z = 0)
    const char* fn[] = {"R", "T", "NAS", "LPA", "RPA"};
    size_t one[2] = {1, 1};
    matvar_t* sc = Mat_VarCreateStruct("SCS", 2, one, fn, 5);
    Mat_VarSetStructFieldByName(sc, "R", 0, numeric(nullptr, {1, 0, 0, 0, 1, 0, 0, 0, 1}, 3, 3));
    Mat_VarSetStructFieldByName(sc, "T", 0, numeric(nullptr, {0, -50, -2}, 3, 1));
    Mat_VarSetStructFieldByName(sc, "NAS", 0, numeric(nullptr, {50, 25, 2}, 1, 3));
    Mat_VarSetStructFieldByName(sc, "LPA", 0, numeric(nullptr, {2, 99, 2}, 1, 3));
    Mat_VarSetStructFieldByName(sc, "RPA", 0, numeric(nullptr, {2, 1, 2}, 1, 3));
    write(m, sc);
    const char* nf[] = {"R", "T"};
    matvar_t* nc = Mat_VarCreateStruct("NCS", 2, one, nf, 2);
    Mat_VarSetStructFieldByName(nc, "R", 0, numeric(nullptr, {1, 0, 0, 0, 1, 0, 0, 0, 1}, 3, 3));
    Mat_VarSetStructFieldByName(nc, "T", 0, numeric(nullptr, {-100, -120, -80}, 3, 1));
    write(m, nc);
  }
  Mat_Close(m);
}
constexpr std::int64_t kChannels = 4, kEpoch = 64, kHeader = 16;
// the channel file: four EEG channels named `names`
void write_channels(const fs::path& dir, const std::vector<std::string>& names) {
  mat_t* m = Mat_CreateVer((dir / "channel.mat").string().c_str(), nullptr, MAT_FT_MAT5);
  const char* fields[] = {"Name", "Type", "Loc", "Orient", "Weight", "Comment"};
  size_t d[2] = {1, names.size()};
  matvar_t* ch = Mat_VarCreateStruct("Channel", 2, d, fields, 6);
  for (size_t i = 0; i < names.size(); ++i) {
    Mat_VarSetStructFieldByName(ch, "Name", i, chars(nullptr, names[i]));
    Mat_VarSetStructFieldByName(ch, "Type", i, chars(nullptr, "EEG"));
    Mat_VarSetStructFieldByName(ch, "Loc", i, numeric(nullptr, {0.01 * double(i), 0.02, 0.08}, 3, 1));
    Mat_VarSetStructFieldByName(ch, "Orient", i, empty(nullptr));
    Mat_VarSetStructFieldByName(ch, "Weight", i, numeric(nullptr, {1.0}, 1, 1));
    Mat_VarSetStructFieldByName(ch, "Comment", i, chars(nullptr, ""));
  }
  write(m, ch);
  write(m, chars("Comment", "EEG"));
  Mat_Close(m);
}
// a channel file of the channels `names` with Brainstorm types `types`
void write_typed_channels(const fs::path& dir, const std::vector<std::string>& names, const std::vector<std::string>& types) {
  mat_t* m = Mat_CreateVer((dir / "channel.mat").string().c_str(), nullptr, MAT_FT_MAT5);
  const char* fields[] = {"Name", "Type", "Loc", "Orient", "Weight", "Comment"};
  size_t d[2] = {1, names.size()};
  matvar_t* ch = Mat_VarCreateStruct("Channel", 2, d, fields, 6);
  for (size_t i = 0; i < names.size(); ++i) {
    Mat_VarSetStructFieldByName(ch, "Name", i, chars(nullptr, names[i]));
    Mat_VarSetStructFieldByName(ch, "Type", i, chars(nullptr, types[i]));
    Mat_VarSetStructFieldByName(ch, "Loc", i, types[i] == "EEG" ? numeric(nullptr, {0.01 * double(i), 0.02, 0.08}, 3, 1) : empty(nullptr));
    Mat_VarSetStructFieldByName(ch, "Orient", i, empty(nullptr));
    Mat_VarSetStructFieldByName(ch, "Weight", i, empty(nullptr));
    Mat_VarSetStructFieldByName(ch, "Comment", i, chars(nullptr, ""));
  }
  write(m, ch);
  write(m, chars("Comment", "EEG"));
  Mat_Close(m);
}
// an EDF file: one-second records at `rate`, the signals `labels` in units `units`, digital = physical (gain 1), signal c's sample t = (c + 1) * 100 + t % 1000
void write_edf(const fs::path& p, const std::vector<std::string>& labels, const std::vector<std::string>& units, int rate, int records) {
  auto field = [](std::string v, std::size_t w) { v.resize(w, ' '); return v; };
  const std::size_t ns = labels.size();
  std::string h = field("0", 8) + field("X X X X", 80) + field("Startdate 01-JAN-2020 X X X", 80) + field("01.01.20", 8) + field("00.00.00", 8) +
                  field(std::to_string(256 * (ns + 1)), 8) + field("", 44) + field(std::to_string(records), 8) + field("1", 8) + field(std::to_string(ns), 4);
  auto each = [&](const std::function<std::string(std::size_t)>& f, std::size_t w) { for (std::size_t c = 0; c < ns; ++c) h += field(f(c), w); };
  each([&](std::size_t c) { return labels[c]; }, 16);
  each([](std::size_t) { return ""; }, 80);
  each([&](std::size_t c) { return units[c]; }, 8);
  each([](std::size_t) { return "-32768"; }, 8);
  each([](std::size_t) { return "32767"; }, 8);
  each([](std::size_t) { return "-32768"; }, 8);
  each([](std::size_t) { return "32767"; }, 8);
  each([](std::size_t) { return ""; }, 80);
  each([&](std::size_t) { return std::to_string(rate); }, 8);
  each([](std::size_t) { return ""; }, 32);
  std::ofstream f(p, std::ios::binary);
  f << h;
  for (int r = 0; r < records; ++r)
    for (std::size_t c = 0; c < ns; ++c)
      for (int t = 0; t < rate; ++t) {
        const std::int16_t v = static_cast<std::int16_t>((c + 1) * 100 + (r * rate + t) % 1000);
        f.write(reinterpret_cast<const char*>(&v), 2);
      }
}
// a raw link of Brainstorm format `format` to the file `file`: rate `sfreq`, `nsamples` samples, the flags `flags`, two events
void write_file_link(const fs::path& dir, const fs::path& file, const std::string& format, double sfreq, std::int64_t nsamples, const std::vector<double>& flags) {
  mat_t* m = Mat_CreateVer((dir / "data_0raw_rest.mat").string().c_str(), nullptr, MAT_FT_MAT5);
  matvar_t* prop = record(nullptr, {{"sfreq", numeric(nullptr, {sfreq}, 1, 1)}, {"times", numeric(nullptr, {0.0, double(nsamples - 1) / sfreq}, 1, 2)}});
  const char* ef[] = {"label", "color", "epochs", "times", "channels"};
  size_t two[2] = {1, 2};
  matvar_t* events = Mat_VarCreateStruct(nullptr, 2, two, ef, 5);
  const std::vector<std::pair<std::string, std::vector<double>>> ev = {{"stage/N2", {0.5, 1.0, 1.5}}, {"artifact", {2.0}}};
  for (size_t i = 0; i < ev.size(); ++i) {
    Mat_VarSetStructFieldByName(events, "label", i, chars(nullptr, ev[i].first));
    Mat_VarSetStructFieldByName(events, "color", i, numeric(nullptr, {1, 0, 0}, 1, 3));
    Mat_VarSetStructFieldByName(events, "epochs", i, numeric(nullptr, std::vector<double>(ev[i].second.size(), 1.0), 1, ev[i].second.size()));
    Mat_VarSetStructFieldByName(events, "times", i, numeric(nullptr, ev[i].second, 1, ev[i].second.size()));
    Mat_VarSetStructFieldByName(events, "channels", i, empty(nullptr));
  }
  write(m, record("F", {{"filename", chars(nullptr, file.string())}, {"format", chars(nullptr, format)}, {"device", chars(nullptr, "EDF")}, {"prop", prop}, {"events", events}}));
  write(m, numeric("ChannelFlag", flags, flags.size(), 1));
  write(m, chars("Comment", "Link to raw file"));
  Mat_Close(m);
}
float sample(std::int64_t c, std::int64_t t, float scale) { return scale * static_cast<float>((c + 1) * 1000 + t); }
// the raw link (data_0raw_rest.mat) and its binary rest.bst, laid out as Brainstorm lays it out: every channel's block kEpoch apart in every epoch, the last channel
// ending at its declared samples; `scale` sets the values
void write_raw(const fs::path& dir, std::int64_t nsamples, float scale) {
  const fs::path bst = dir / "rest.bst";
  {
    std::vector<float> data;
    for (std::int64_t e = 0; e * kEpoch < nsamples; ++e) {
      const std::int64_t len = std::min(kEpoch, nsamples - e * kEpoch);
      for (std::int64_t c = 0; c < kChannels; ++c) {
        for (std::int64_t t = 0; t < len; ++t) data.push_back(sample(c, e * kEpoch + t, scale));
        if (c + 1 < kChannels) for (std::int64_t t = len; t < kEpoch; ++t) data.push_back(0.0f);
      }
    }
    std::ofstream f(bst, std::ios::binary);
    f << std::string(static_cast<std::size_t>(kHeader), 'h');
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * 4));
  }
  mat_t* m = Mat_CreateVer((dir / "data_0raw_rest.mat").string().c_str(), nullptr, MAT_FT_MAT5);
  matvar_t* header = record(nullptr, {{"nchannels", numeric(nullptr, {double(kChannels)}, 1, 1)}, {"epochsize", numeric(nullptr, {double(kEpoch)}, 1, 1)},
                                      {"hdrsize", numeric(nullptr, {double(kHeader)}, 1, 1)}, {"nsamples", numeric(nullptr, {double(nsamples)}, 1, 1)}});
  matvar_t* prop = record(nullptr, {{"sfreq", numeric(nullptr, {100.0}, 1, 1)}, {"times", numeric(nullptr, {0.0, double(nsamples - 1) / 100.0}, 1, 2)}});
  matvar_t* events = record(nullptr, {{"label", chars(nullptr, "blink")}, {"color", numeric(nullptr, {1, 0, 0}, 1, 3)}, {"epochs", numeric(nullptr, {1, 1}, 1, 2)},
                                      {"times", numeric(nullptr, {0.5, 1.2}, 1, 2)}, {"channels", empty(nullptr)}});
  write(m, record("F", {{"filename", chars(nullptr, bst.string())}, {"format", chars(nullptr, "BST-BIN")}, {"device", chars(nullptr, "EEG")}, {"header", header}, {"prop", prop},
                        {"events", events}}));
  write(m, numeric("ChannelFlag", {1, 1, -1, 1}, 4, 1));
  write(m, chars("Comment", "Link to raw file"));
  Mat_Close(m);
}
struct Stored { std::string id, path; std::vector<float> samples; std::vector<float> envelope; Json producer; std::int64_t events = 0; };
Stored stored(const fs::path& package) {
  DatasetWriter w = open_package_writer(package);
  SubjectWriter sub = SubjectWriter::open(w, "S01");
  Stored s;
  const auto f = sub.db().one("SELECT * FROM field WHERE name = 'rest' AND kind = 'recording'");
  if (!f) return s;
  s.id = text(*f, "id");
  s.path = text(*f, "path");
  s.producer = Json::parse(opt_text(*f, "producer_json").value_or("{}"));
  auto floats = [&](const std::string& at) {
    const auto bytes = ArrayReader::open(sub.store(), at).read();
    std::vector<float> v(bytes.size() / 4);
    std::memcpy(v.data(), bytes.data(), bytes.size());
    return v;
  };
  s.samples = floats(s.path);
  s.envelope = floats(s.path + "_envelope");
  s.events = integer(*sub.db().one("SELECT count(*) AS n FROM selection WHERE of_field_id = ?", {s.id}), "n");
  return s;
}
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_import_replace_recording_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const fs::path P = root / "protocol";
  const fs::path raw = P / "data" / "S01" / "@rawrest";
  write_tess(P / "anat" / "@default_subject" / "tess_cortex_pial_low.mat");
  write_image(P / "anat" / "@default_subject" / "subjectimage_T1.mat");
  write_tess(P / "anat" / "S01" / "tess_cortex_pial_low.mat");
  fs::create_directories(raw);
  fs::create_directories(P / "data" / "S01" / "rest");
  const std::vector<std::string> names = {"Fz", "Cz", "Pz", "Oz"};
  write_channels(raw, names);
  const std::int64_t n = 150;   // 2 epochs of 64 and 22 samples: the last epoch is partial
  write_raw(raw, n, 1.0f);
  task::CreateDatasetRequest cd;
  cd.dataset = (root / "study").string();
  cd.created_by = "test";
  task::create_dataset(cd);
  task::ImportConditionRequest ic;
  ic.protocol = P.string();
  ic.subject = "S01";
  ic.condition = "rest";
  ic.dataset = (root / "study").string();
  ic.created_by = "test";
  task::import_condition(ic);
  const fs::path pkg = root / "study" / "S01.nxr.zarr";
  const Stored first = stored(pkg);
  CHECK(!first.id.empty());
  CHECK_EQ(first.samples.size(), std::size_t(kChannels * n));
  for (std::int64_t c = 0; c < kChannels; ++c)   // read at Brainstorm's layout, the last epoch's channels included
    CHECK(first.samples[c * n + n - 1] == sample(c, n - 1, 1.0f) && first.samples[c * n + 2 * kEpoch] == sample(c, 2 * kEpoch, 1.0f));
  {   // a stored result computed from the recording: its provenance names the recording (as a run's cache key does)
    DatasetWriter w = open_package_writer(pkg);
    SubjectWriter sub = SubjectWriter::open(w, "S01");
    const auto ch = sub.db().one("SELECT id FROM manifold WHERE type = 'points' AND n_vertices = 4");
    CHECK(ch.has_value());
    sub.compose([&] {
      std::vector<float> values = {1, 2, 3, 4};
      FieldSpec f;
      f.name = "rest_power";
      f.path = "sensor/rest_power";
      f.kind = "map";
      f.manifold_id = text(*ch, "id");
      f.data = view(values.data(), {4});
      f.cols.json("producer_json", Json{{"cache", Json{{"input", Json{{"inputs", Json{{"recording", first.id}}}}}}}});
      sub.field(std::move(f));
    });
  }

  // the file gives other samples (as the fixed reader gives a file the old one misread): the samples are replaced in place
  write_raw(raw, n, 2.0f);
  task::ImportConditionRequest rr = ic;
  rr.replace_recording = true;
  CHECK(has(thrown([&] { task::import_condition(rr); }), "--note"));   // why is required
  rr.note = "issue #276: the last epoch was read at the wrong stride";
  const Json res = task::import_condition(rr).result;
  const Json& rep = res["replaced"];
  CHECK_EQ(rep["name"].get<std::string>(), std::string("rest"));
  CHECK_EQ(rep["id"].get<std::string>(), first.id);
  CHECK_EQ(rep["layout"].get<std::string>(), std::string("epoch stride"));
  CHECK(rep["changed"].get<bool>());
  CHECK(rep["derived"].size() == 1 && rep["derived"][0]["name"] == "rest_power");
  CHECK(rep["from"]["samples"]["sha256"] != rep["to"]["samples"]["sha256"]);
  const Stored second = stored(pkg);
  CHECK_EQ(second.id, first.id);                   // the same row
  CHECK_EQ(second.path, first.path);
  CHECK_EQ(second.events, first.events);           // its events, flags, chunk and envelope tilings kept
  CHECK(second.samples.size() == first.samples.size());
  bool all = true;
  for (std::int64_t c = 0; c < kChannels; ++c) for (std::int64_t t = 0; t < n; ++t) all = all && second.samples[c * n + t] == sample(c, t, 2.0f);
  CHECK(all);
  CHECK(second.envelope.size() == first.envelope.size() && second.envelope[1] == 2.0f * first.envelope[1]);   // the envelope follows the samples
  {   // the provenance: what replaced what, when, why
    const Json& e = second.producer["replaced_samples"];
    CHECK(e.is_array() && e.size() == 1);
    CHECK_EQ(e[0]["note"].get<std::string>(), *rr.note);
    CHECK_EQ(e[0]["command"].get<std::string>(), std::string("import condition --replace-recording"));
    CHECK(e[0]["from"]["samples"] == rep["from"]["samples"] && e[0]["to"]["samples"] == rep["to"]["samples"]);
    CHECK(e[0].contains("utc") && e[0]["source"]["layout"] == "epoch stride" && e[0]["source"]["declared_samples"] == n);
    CHECK_EQ(second.producer["format"].get<std::string>(), std::string("BST-BIN"));   // the import's record stays
    // the old samples kept aside, never deleted
    DatasetWriter w = open_package_writer(pkg);
    SubjectWriter sub = SubjectWriter::open(w, "S01");
    const std::string aside = e[0]["from"]["moved_aside"].get<std::string>();
    const auto bytes = ArrayReader::open(sub.store(), aside).read();
    CHECK(bytes.size() == first.samples.size() * 4 && std::memcmp(bytes.data(), first.samples.data(), bytes.size()) == 0);
    CHECK(!sub.store().exists_prefix(first.path + "__replacing"));
  }
  CHECK(SubjectPackage::open(pkg).verify().ok);   // every digest and the content hash agree with the bytes

  // refused, nothing written: another length, other channels, an acquisition never imported
  write_raw(raw, n - 10, 3.0f);
  CHECK(has(thrown([&] { task::import_condition(rr); }), "only samples of the same shape are replaced"));
  write_raw(raw, n, 3.0f);
  write_channels(raw, {"Fz", "Cz", "Pz", "O1"});
  CHECK(has(thrown([&] { task::import_condition(rr); }), "differ from those the recording was imported with"));
  write_channels(raw, names);
  {   // a condition of the protocol never imported into the subject
    const fs::path raw2 = P / "data" / "S01" / "@rawother";
    fs::create_directories(raw2);
    write_channels(raw2, names);
    write_raw(raw2, n, 3.0f);
    task::ImportConditionRequest other = rr;
    other.condition = "other";
    CHECK(has(thrown([&] { task::import_condition(other); }), "nothing to replace"));
  }
  const Stored third = stored(pkg);
  CHECK(third.samples == second.samples && third.producer["replaced_samples"].size() == 1);
  // --note alone is refused
  task::ImportConditionRequest note_only = ic;
  note_only.note = "x";
  CHECK(has(thrown([&] { task::import_condition(note_only); }), "--note is kept only with --replace-recording"));

  // A RAW LINK TO AN EDF FILE: samples from the EDF (its reader, SI units), channels, types, flags and events from the protocol
  {
    const fs::path raw3 = P / "data" / "S02" / "@rawrest";
    write_tess(P / "anat" / "S02" / "tess_cortex_pial_low.mat");
    fs::create_directories(raw3);
    fs::create_directories(P / "data" / "S02" / "rest");
    const fs::path edf = raw3.parent_path() / "rest.edf";
    const int rate = 100, records = 3;
    const std::int64_t n3 = rate * records;
    write_edf(edf, {"Fz", "Cz", "ChEMG1", "ChEMG2"}, {"uV", "uV", "?", "?"}, rate, records);
    // the protocol lists the EDF annotation channel too (type EDF), which the reader gives no samples for
    write_typed_channels(raw3, {"Fz", "Cz", "ChEMG1", "ChEMG2", "Annotations"}, {"EEG", "EEG", "EMG", "EMG", "EDF"});
    write_file_link(raw3, edf, "EEG-EDF", rate, n3, {1, -1, 1, 1, 1});
    task::ImportConditionRequest e = ic;
    e.subject = "S02";
    task::import_condition(e);
    const fs::path pkg2 = root / "study" / "S02.nxr.zarr";
    DatasetWriter w = open_package_writer(pkg2);
    SubjectWriter sub = SubjectWriter::open(w, "S02");
    const auto f = sub.db().one("SELECT * FROM field WHERE name = 'rest' AND kind = 'recording'");
    CHECK(f.has_value());
    const auto bytes = ArrayReader::open(sub.store(), text(*f, "path")).read();
    std::vector<float> x(bytes.size() / 4);
    std::memcpy(x.data(), bytes.data(), bytes.size());
    CHECK_EQ(x.size(), std::size_t(5 * n3));
    bool ok = true;
    for (std::int64_t t = 0; t < n3; ++t) {
      for (int c = 0; c < 2; ++c) ok = ok && std::abs(x[c * n3 + t] - 1e-6f * float((c + 1) * 100 + t % 1000)) < 1e-9f;   // uV -> V
      for (int c = 2; c < 4; ++c) ok = ok && x[c * n3 + t] == float((c + 1) * 100 + t % 1000);                            // "?": as the file holds them
      ok = ok && x[4 * n3 + t] == 0.0f;                                                                                       // the annotation channel: zeros
    }
    CHECK(ok);
    const Json pr = Json::parse(opt_text(*f, "producer_json").value_or("{}"));
    CHECK_EQ(pr["format"].get<std::string>(), std::string("EEG-EDF"));
    CHECK_EQ(pr["reader"].get<std::string>(), std::string("edf"));
    CHECK(pr["channels_without_samples"]["channels"].size() == 1 && pr["channels_without_samples"]["channels"][0]["channel"] == "Annotations");
    CHECK(pr["types_without_unit"].size() == 1 && pr["types_without_unit"][0]["type"] == "EMG" && pr["types_without_unit"][0]["units"] == Json::array({"?"}));
    CHECK(pr["types_without_unit"][0]["reason"].get<std::string>().rfind("unknown unit", 0) == 0);
    CHECK_EQ(pr["channel_units"][0]["file_unit"].get<std::string>(), std::string("uV"));
    CHECK_EQ(pr["channel_units"][2]["unit"].get<std::string>(), std::string("?"));
    CHECK_EQ(integer(*sub.db().one("SELECT count(*) AS n FROM selection WHERE of_field_id = ?", {text(*f, "id")}), "n") > 0, true);   // the link's events
    // the channels: the protocol's types; the unit family: V for EEG, none for EMG (unknown) and the annotation channel
    const auto ch = sub.db().one("SELECT id FROM manifold WHERE type = 'points' AND n_vertices = 5");
    CHECK(ch.has_value());
    std::set<std::string> types, units;
    for (const auto& r : sub.db().all("SELECT s.name AS fam, de.name AS level FROM selection s JOIN dictionary_entry de ON de.dictionary_id = s.dictionary_id WHERE s.manifold_id = ? AND s.name IN ('type', 'unit')",
                                      {text(*ch, "id")}))
      (text(r, "fam") == "type" ? types : units).insert(text(r, "level"));
    CHECK(types == std::set<std::string>({"EEG", "EMG", "EDF"}));
    CHECK(units == std::set<std::string>({"V", ""}));
  }
  {   // --replace-recording reads the EDF again: the same samples, unchanged
    task::ImportConditionRequest er = ic;
    er.subject = "S02";
    er.replace_recording = true;
    er.note = "the EDF read again";
    const Json r = task::import_condition(er).result;
    CHECK(!r["replaced"]["changed"].get<bool>());
    CHECK(r["replaced"]["layout"].is_null());
  }
  {   // refused: another rate, a protocol channel (not an annotation type) the file lacks, an unknown format
    const fs::path raw4 = P / "data" / "S03" / "@rawrest";
    write_tess(P / "anat" / "S03" / "tess_cortex_pial_low.mat");
    fs::create_directories(raw4);
    fs::create_directories(P / "data" / "S03" / "rest");
    const fs::path edf = raw4.parent_path() / "rest.edf";
    write_edf(edf, {"Fz", "Cz"}, {"uV", "uV"}, 100, 2);
    task::ImportConditionRequest e = ic;
    e.subject = "S03";
    write_typed_channels(raw4, {"Fz", "Cz"}, {"EEG", "EEG"});
    write_file_link(raw4, edf, "EEG-EDF", 200, 400, {1, 1});
    CHECK(has(thrown([&] { task::import_condition(e); }), "Hz, the link at"));
    write_file_link(raw4, edf, "EEG-EDF", 100, 200, {1, 1, 1});
    write_typed_channels(raw4, {"Fz", "Cz", "Pz"}, {"EEG", "EEG", "EEG"});
    CHECK(has(thrown([&] { task::import_condition(e); }), "are not in"));
    write_typed_channels(raw4, {"Fz", "Cz"}, {"EEG", "EEG"});
    write_file_link(raw4, edf, "EEG-NOSUCH", 100, 200, {1, 1});
    CHECK(has(thrown([&] { task::import_condition(e); }), "is not supported"));
  }
  return nxrtest::finish("test_import_replace_recording");
}
