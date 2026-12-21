// `read <class>` and `add <class>` (docs/specs/2026-11-19-io-service.md, section 4): each read verb's result and its .npy files; each add verb stores, and the read that
// follows gives the same arrays back (byte for byte where the stored dtype is the input's); the refusals (no time range, a length that does not fit, an unknown manifold, a name
// used without --replace); a reader leaves every file of the dataset as it was. Synthetic data only (face::synthetic_dataset).
#include <cmath>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>

#include "check.h"
#include "nxr/io.h"
#include "nxr/io/npy.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/measures.h"
#include "nxr/io/task/handle.h"
#include "nxr/io/task/task.h"
#include "nxr/linear_algebra/linear_operator.h"
#include "nxr/pipelines/face.h"

using namespace nxr::io;
namespace face = nxr::pipelines::face;
namespace fs = std::filesystem;

namespace {
std::string bytes_of(const fs::path& f) { std::ifstream in(f, std::ios::binary); return std::string(std::istreambuf_iterator<char>(in), {}); }
std::map<std::string, std::string> tree(const fs::path& folder) {
  std::map<std::string, std::string> out;
  for (const auto& e : fs::recursive_directory_iterator(folder)) if (e.is_regular_file()) out[fs::relative(e.path(), folder).string()] = bytes_of(e.path());
  return out;
}
// what a call throws: "refused: <message>", "<code>: <message>", or "" when it returns
std::string thrown(const std::function<void()>& f) {
  try { f(); } catch (const task::Refused& e) { return std::string("refused: ") + e.what(); } catch (const Error& e) { return e.code() + std::string(": ") + e.what(); }
  return "";
}
bool has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }
template <class T>
std::vector<std::uint8_t> raw(const std::vector<T>& v) {
  std::vector<std::uint8_t> b(v.size() * sizeof(T));
  if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
  return b;
}
template <class T>
fs::path npy(const fs::path& file, const std::string& dtype, const std::vector<std::int64_t>& shape, const std::vector<T>& v) {
  write_npy(file, dtype, shape, raw(v));
  return file;
}
const task::CommandArray& array_named(const task::CommandResult& r, const std::string& name) {
  for (const auto& a : r.arrays) if (a.name == name) return a;
  static task::CommandArray none;
  std::printf("  no array '%s'\n", name.c_str());
  return none;
}
int exit_of(const std::string& command) {
  const int s = std::system(command.c_str());
  return WIFEXITED(s) ? WEXITSTATUS(s) : -1;
}
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_read_add_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root / "in");
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const fs::path folder = face::synthetic_dataset(root, "demo", "S1", "rest", 3, 100.0, 40.0);
  const std::string D = folder.string();
  auto rq = [&](const std::string& name) { face::ReadNodeRequest r; r.dataset = D; r.subject = "S1"; r.name = name; return r; };

  // ---- read <class> on what the dataset holds; nothing is written
  const auto before = tree(folder);
  {
    face::ReadNodeRequest r = rq("rest");
    CHECK(has(thrown([&] { face::read_field(r); }), "refused: 'rest' is a time-resolved field: a time range is required"));
    r.from = 0.0;
    r.to = 1.0;
    const task::CommandResult f = face::read_field(r);
    CHECK_EQ(f.result["class"].get<std::string>(), std::string("field"));
    CHECK(!f.result["manifold_id"].is_null());                       // the field names its manifold and its cells (#155)
    CHECK_EQ(f.result["cell"].get<std::string>(), std::string("0"));
    CHECK_EQ(f.result["time"].get<std::string>(), std::string("rest_time"));
    CHECK_EQ(f.arrays.size(), std::size_t(1));
    CHECK(f.arrays[0].shape == (std::vector<std::int64_t>{3, 100}));
    CHECK_EQ(f.arrays[0].dtype, std::string("float32"));
    r.from.reset();
    r.to.reset();
    r.all = true;
    r.rows = {2, 0};
    r.out = (root / "rest.npy").string();
    const task::CommandResult all = face::read_field(r);
    CHECK(all.arrays[0].shape == (std::vector<std::int64_t>{2, 4000}));
    const NpyFile back = NpyFile::open(root / "rest.npy");            // the .npy file holds the same array
    CHECK(back.shape() == all.arrays[0].shape);
    CHECK(raw(back.all<float>()) == all.arrays[0].bytes);
    CHECK_EQ(all.result["files"]["values"].get<std::string>(), (root / "rest.npy").string());
    r.all = false;
    r.rows.clear();
    r.out.reset();
    r.shape_only = true;                                              // the description alone needs no range
    CHECK(face::read_field(r).arrays.empty());
  }
  {
    const task::CommandResult m = face::read_manifold(rq("sensors"));
    CHECK(array_named(m, "positions").shape == (std::vector<std::int64_t>{3, 3}));
    CHECK_EQ(m.result["coordinate_system"]["name"].get<std::string>(), std::string("scs"));   // the manifold's coordinate system (#155)
    CHECK_EQ(m.result["coordinate_system"]["space"].get<std::string>(), std::string("head"));
    CHECK_EQ(m.result["names"].size(), std::size_t(3));
    face::ReadNodeRequest fam = rq("sensors");
    fam.family = "quality";
    CHECK(array_named(face::read_manifold(fam), "codes").shape == (std::vector<std::int64_t>{3}));
    face::ReadNodeRequest sp = rq("rest_bad_segments");
    sp.out = (root / "bad.npy").string();
    const task::CommandResult s = face::read_selection(sp);
    CHECK_EQ(s.result["type"].get<std::string>(), std::string("spans"));
    CHECK(fs::exists(root / "bad.start.npy") && fs::exists(root / "bad.stop.npy") && fs::exists(root / "bad.code.npy"));
    CHECK(has(thrown([&] { face::read_field(rq("sensors")); }), "it is a manifold (read manifold)"));
    CHECK(has(thrown([&] { face::read_statistic(rq("nothing")); }), "no_such_row"));
    face::ReadNodeRequest wrong = rq("sensors");
    wrong.all = true;
    CHECK(has(thrown([&] { face::read_manifold(wrong); }), "refused: a time range"));
  }
  CHECK(tree(folder) == before);                                      // readers leave every file byte for byte

  // ---- add <class>, then read it back
  const std::string by = face::stamp();
  auto base = [&](auto& r, const std::string& name) { r.dataset = D; r.subject = "S1"; r.name = name; r.created_by = by; };
  {
    task::AddFieldRequest f;
    base(f, "w");
    f.manifold = "sensors";
    f.values = npy(root / "in" / "w.npy", "float32", {3}, std::vector<float>{0.5f, -1.25f, 3.0f}).string();
    f.unit = "mm";
    f.description = "a test map";
    const task::CommandResult a = task::add_field(f);
    CHECK_EQ(a.result["class"].get<std::string>(), std::string("field"));
    const task::CommandResult r = face::read_field(rq("w"));
    CHECK_EQ(r.arrays.at(0).dtype, std::string("float32"));          // precision follows the input
    CHECK(r.arrays.at(0).bytes == raw(std::vector<float>{0.5f, -1.25f, 3.0f}));
    CHECK_EQ(r.result["manifold"].get<std::string>(), std::string("sensors"));
    const std::string producer = r.result["producer"].dump();       // the producer names the command and the input file, never its path
    CHECK(has(producer, "add field") && has(producer, "\"w.npy\"") && !has(producer, root.string()));
    CHECK(has(thrown([&] { task::add_field(f); }), "already_exists"));   // a name used is refused without --replace
    f.replace = true;
    CHECK(!task::add_field(f).result["replaced"].get<std::string>().empty());   // moved aside, never deleted
    task::AddFieldRequest bad = f;
    bad.name = "w4";
    bad.values = npy(root / "in" / "w4.npy", "float64", {4}, std::vector<double>{1, 2, 3, 4}).string();
    const std::string why = thrown([&] { task::add_field(bad); });
    CHECK(has(why, "refused: --values w4.npy is [4]") && has(why, "is [3]"));
    bad.manifold = "nowhere";
    CHECK(has(thrown([&] { task::add_field(bad); }), "no manifold named 'nowhere'"));
  }
  {
    task::AddLineRequest l;
    base(l, "epoch_time");
    l.n = 50;
    l.spacing = 0.01;
    l.unit = "s";
    task::add_line(l);
    CHECK(has(thrown([&] { task::add_line(l); }), "already_exists"));
    task::AddLineRequest fl;
    base(fl, "freq");
    fl.n = 4;
    fl.spacing = 1.0;
    fl.origin = 1.0;
    fl.unit = "Hz";
    fl.dimension = "frequency";
    task::add_line(fl);
    std::vector<double> series(3 * 50);
    for (std::size_t i = 0; i < series.size(); ++i) series[i] = 0.25 * static_cast<double>(i);
    task::AddFieldRequest f;
    base(f, "series");
    f.manifold = "sensors";
    f.time = "epoch_time";
    f.values = npy(root / "in" / "series.npy", "float64", {3, 50}, series).string();
    task::add_field(f);
    face::ReadNodeRequest r = rq("series");
    CHECK(has(thrown([&] { face::read_field(r); }), "a time range is required"));
    r.all = true;
    const task::CommandResult back = face::read_field(r);
    CHECK_EQ(back.arrays.at(0).dtype, std::string("float64"));
    CHECK(back.arrays.at(0).bytes == raw(series));
    // a time-resolved field with a value type's components ([rows x samples x 2], complex) is read back whole, as it was added
    std::vector<double> band(3 * 50 * 2);
    for (std::size_t i = 0; i < band.size(); ++i) band[i] = 0.5 * static_cast<double>(i) - 7.0;
    task::AddFieldRequest c;
    base(c, "band");
    c.manifold = "sensors";
    c.time = "epoch_time";
    c.value_type = "complex";
    c.values = npy(root / "in" / "band.npy", "float64", {3, 50, 2}, band).string();
    task::add_field(c);
    face::ReadNodeRequest rc = rq("band");
    rc.all = true;
    const task::CommandResult cb = face::read_field(rc);
    CHECK(cb.arrays.at(0).shape == (std::vector<std::int64_t>{3, 50, 2}));
    CHECK(cb.arrays.at(0).bytes == raw(band));
    rc.all = false;
    rc.from = 0.1;
    rc.to = 0.2;
    rc.rows = {2};
    const task::CommandResult part = face::read_field(rc);   // a time range and a row: the components follow their samples
    CHECK(part.arrays.at(0).shape == (std::vector<std::int64_t>{1, 10, 2}));
    CHECK(part.arrays.at(0).bytes == raw(std::vector<double>(band.begin() + (2 * 50 + 10) * 2, band.begin() + (2 * 50 + 20) * 2)));
  }
  {
    task::AddSelectionRequest s;
    base(s, "parts");
    s.manifold = "sensors";
    s.type = "partition";
    s.members = npy(root / "in" / "parts.npy", "int32", {3}, std::vector<std::int32_t>{0, 1, 0}).string();
    s.entries = {"left", "right"};
    CHECK_EQ(task::add_selection(s).result["members"].get<std::int64_t>(), std::int64_t(2));
    const task::CommandResult back = face::read_selection(rq("parts"));
    CHECK(array_named(back, "values").bytes == raw(std::vector<std::int32_t>{0, 1, 0}));
    CHECK_EQ(back.result["dictionary"].size(), std::size_t(2));
    task::AddSelectionRequest sp;
    base(sp, "marks");
    sp.manifold = "epoch_time";
    sp.type = "spans";
    sp.spans = npy(root / "in" / "marks.npy", "float64", {2, 3}, std::vector<double>{0.05, 0.10, 0, 0.2, 0.35, 1}).string();
    task::add_selection(sp);
    const task::CommandResult spans = face::read_selection(rq("marks"));
    CHECK(array_named(spans, "start").bytes == raw(std::vector<double>{0.05, 0.2}));
    CHECK(array_named(spans, "stop").bytes == raw(std::vector<double>{0.10, 0.35}));
    CHECK(array_named(spans, "code").bytes == raw(std::vector<std::int64_t>{0, 1}));
    task::AddSelectionRequest pick;
    base(pick, "pick");
    pick.manifold = "sensors";
    pick.type = "indices";
    pick.indices = npy(root / "in" / "pick.npy", "int32", {2}, std::vector<std::int32_t>{2, 0}).string();
    task::add_selection(pick);
    CHECK_EQ(face::read_selection(rq("pick")).arrays.size(), std::size_t(1));
    pick.name = "pick5";
    pick.indices = npy(root / "in" / "pick5.npy", "int32", {1}, std::vector<std::int32_t>{5}).string();
    CHECK(has(thrown([&] { task::add_selection(pick); }), "element 5 is not one of the 3"));

    {   // a roll-up along a product's factor NAMED by its stored selection (#304: a name was never found; only the place worked)
      auto run = [&](const std::string& pipeline, const Json& parameters, bool all = true) { face::RunRequest r; r.pipeline = pipeline; r.parameters = parameters; r.all = all; return face::run(folder, "S1", r); };
      run("select_bands", Json{{"rule", "frequency"}, {"bands", Json::array({"2-4 Hz", "5-7 Hz", "8-12 Hz"})}, {"names", Json::array({"d", "t", "a"})}, {"name", "b3"}}, false);
      run("select_time_grid", Json{{"recording", "rest"}, {"rule", "tiles"}, {"duration", "1 s"}, {"name", "rest seconds"}});
      run("select_product", Json{{"recording", "rest"}, {"time_grid", "rest seconds"}, {"band_set", "b3"}, {"kernels", "bands"}, {"name", "seconds x bands"}});
      const std::int64_t members = [&] {
        task::Lease lease = task::open_reader(D, std::string("S1"));
        SubjectWriter sub = SubjectWriter::open(*lease, "S1");
        return task::Subject::of(sub).by_id_or_name(task::Cls::selection, "seconds x bands")->n_members.value_or(0);
      }();
      std::printf("  seconds x bands: %lld members\n", static_cast<long long>(members));
      task::AddMeasurementsRequest c;
      c.dataset = D; c.subject = "S1"; c.created_by = by; c.selection = "seconds x bands";
      c.declare = {R"J({"name": "tile_count", "merge": "sum", "description": "one a member"})J"};
      c.measure = {"tile_count=" + npy(root / "in" / "ones.npy", "float64", {members}, std::vector<double>(static_cast<std::size_t>(members), 1.0)).string()};
      task::add_measurements(c);
      auto along = [&](const std::string& factor) {
        face::MeasurementQuery q;
        q.selection = "seconds x bands"; q.measure = "tile_count"; q.to = "whole"; q.factor = factor;
        return face::measurement_query(folder, "S1", q);
      };
      std::string why;
      Json by_name;
      try { by_name = along("rest seconds"); } catch (const std::exception& e) { why = e.what(); }
      if (!why.empty()) std::printf("  along 'rest seconds' refused: %s\n", why.c_str());
      CHECK(why.empty() && !by_name.is_null() && by_name == along("0"));
      if (why.empty()) CHECK(by_name["members"] == 3 && by_name["values"]["data"] == Json::array({members / 3.0, members / 3.0, members / 3.0}));   // the time tiles summed, a band each
      std::string none;
      try { along("no such factor"); } catch (const std::exception& e) { none = e.what(); }
      CHECK(none.find("'rest seconds'") != std::string::npos && none.find("'b3'") != std::string::npos);
    }
    task::AddMeasurementsRequest m;
    m.dataset = D; m.subject = "S1"; m.created_by = by;
    m.selection = "parts";
    m.field = "w";
    m.measure = {"mean=" + npy(root / "in" / "mean.npy", "float64", {2}, std::vector<double>{1.5, -2.0}).string()};
    task::add_measurements(m);
    face::ReadNodeRequest mr = rq("parts");
    mr.measure = "mean";
    mr.field = "w";
    CHECK(array_named(face::read_selection(mr), "value").bytes == raw(std::vector<double>{1.5, -2.0}));
    CHECK(face::read_selection(mr).result.value("array_backed", false));   // one value a member is ONE array a measure, never a row a value (2026-11-29)
    CHECK(has(thrown([&] { task::add_measurements(m); }), "already_exists"));
    m.replace = true;
    task::add_measurements(m);
    m.measure = {"max=" + npy(root / "in" / "max3.npy", "float64", {3}, std::vector<double>{1, 2, 3}).string()};
    CHECK(has(thrown([&] { task::add_measurements(m); }), "is [3]; the values of 'parts' are [2]"));
    // AN ARRAY A MEMBER ([members x rows]): stored as the pipelines store theirs, [rows x members x components], one row naming the array
    task::AddMeasurementsRequest am;
    am.dataset = D; am.subject = "S1"; am.created_by = by;
    am.selection = "parts";
    am.measure = {"map=" + npy(root / "in" / "map0.npy", "float64", {2, 3}, std::vector<double>{1, 2, 3, 10, 20, 30}).string()};
    CHECK(has(thrown([&] { task::add_measurements(am); }), "give --field"));
    am.field = "w";
    am.measure = {"map=" + npy(root / "in" / "map.npy", "float64", {2, 3}, std::vector<double>{1, 2, 3, 10, 20, 30}).string()};
    task::add_measurements(am);
    {
      task::Lease lease = task::open_reader(D, std::string("S1"));
      SubjectWriter sub = SubjectWriter::open(*lease, "S1");
      const auto sel = task::Subject::of(sub).by_id_or_name(task::Cls::selection, "parts");
      const auto w = task::Subject::of(sub).by_id_or_name(task::Cls::field, "w");
      const MeasurementValues mv = measurement_values(sub, sel->id, w->id, std::nullopt, std::nullopt, "map");   // io's reader: the stored layout, as the pipelines' measurements are read
      CHECK(mv.array_backed && mv.rows == 3 && mv.members == 2);
      const std::vector<double>& stored = mv.values;
      CHECK(stored == (std::vector<double>{1, 10, 2, 20, 3, 30}));                 // [rows x members]: row r, member m at (r * 2 + m)
    }
    {   // read back, member first [members x rows], as it was given
      face::ReadNodeRequest mr2 = rq("parts");
      mr2.measure = "map";
      mr2.field = "w";
      const task::CommandResult got = face::read_selection(mr2);
      CHECK(array_named(got, "values").bytes == raw(std::vector<double>{1, 2, 3, 10, 20, 30}));
      CHECK(got.result["array_backed"] == true && got.result["values_a_member"] == 3);
    }
    CHECK(has(thrown([&] { task::add_measurements(am); }), "already_exists"));
    {   // --rows-on: the rows a member are checked against the manifold's vertices (#332: 2 rows on the 3 sensors were stored)
      task::AddMeasurementsRequest ro = am;
      ro.rows_on = "sensors";
      ro.declare = {R"J({"name": "spread", "merge": "none", "description": "a value a sensor"})J"};
      ro.measure = {"spread=" + npy(root / "in" / "map_rows2.npy", "float64", {2, 2}, std::vector<double>{1, 2, 3, 4}).string()};
      CHECK(has(thrown([&] { task::add_measurements(ro); }), "has 2 rows a member; --rows-on sensors has 3 vertices"));
      ro.measure = {"spread=" + npy(root / "in" / "map_rows3.npy", "float64", {2, 3}, std::vector<double>{1, 2, 3, 4, 5, 6}).string()};
      task::add_measurements(ro);
    }
    am.measure = {"bad=" + npy(root / "in" / "bad.npy", "float64", {3, 2}, std::vector<double>{1, 2, 3, 4, 5, 6}).string()};
    CHECK(has(thrown([&] { task::add_measurements(am); }), "the values of 'parts' are [2]"));
    // DELETE ONE MEASURE (`delete subject --node measurement:SELECTION:MEASURE`): its rows and the arrays only they name; the selection and its other measures stay
    {
      auto del = [&](const std::string& node, std::optional<std::string> of_field = std::nullopt) {
        task::DeleteSubjectRequest q; q.dataset = D; q.subject = "S1"; q.node = node; q.of_field = of_field; q.created_by = by; return task::delete_subject(q); };
      CHECK(has(thrown([&] { del("measurement:parts:nope"); }), "holds no rows of the measure 'nope'"));
      CHECK(has(thrown([&] { del("measurement:nosuch:map"); }), "holds no selection named 'nosuch'"));
      CHECK(has(thrown([&] { del("measurement:parts:map", std::string("nosuchfield")); }), "holds no field"));
      CHECK(has(thrown([&] { del("selection:parts", std::string("w")); }), "go with --node measurement:"));
      const task::CommandResult gone = del("measurement:parts:map", std::string("w"));
      CHECK(gone.result["rows"] == 1 && gone.result["class"] == "measurement");
      CHECK(!gone.result["arrays_removed"].empty());
      face::ReadNodeRequest mm = rq("parts"); mm.measure = "map"; mm.field = "w";
      CHECK(!thrown([&] { face::read_selection(mm); }).empty() || face::read_selection(mm).result["rows"] == 0);   // the measure is gone: refused, or no rows (as a measure not yet committed reads)
      face::ReadNodeRequest kept = rq("parts"); kept.measure = "mean"; kept.field = "w";
      CHECK(array_named(face::read_selection(kept), "value").bytes == raw(std::vector<double>{1.5, -2.0}));   // the other measure stays, and reads
      CHECK(thrown([&] { face::read_selection(rq("parts")); }).empty());               // the selection stays
      am.measure = {"map=" + (root / "in" / "map.npy").string()};
      CHECK(thrown([&] { task::add_measurements(am); }).empty());                     // stored again under the same key: nothing of it was left behind
    }
  }
  {
    task::AddStatisticRequest st;
    base(st, "psd");
    st.measure = "power_density";
    st.method = "welch";
    st.axes = {"channel:sensors", "frequency:freq"};
    st.of_field = "rest";
    std::vector<float> v(12);
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = 0.5f * static_cast<float>(i);
    st.values = npy(root / "in" / "psd.npy", "float32", {3, 4}, v).string();
    task::add_statistic(st);
    const task::CommandResult back = face::read_statistic(rq("psd"));
    CHECK_EQ(back.arrays.at(0).dtype, std::string("float32"));
    CHECK(back.arrays.at(0).bytes == raw(v));
  }
  {
    // ONE value (no axis): a scalar of shape []; a complex statistic (value type complex, its [re, im] pairs) read back with its value type; an axis along a PICK; a set's members refused
    task::AddStatisticRequest one;
    base(one, "threshold");
    one.measure = "power"; one.method = "mean";
    one.values = npy(root / "in" / "one.npy", "float64", {}, std::vector<double>{3.5}).string();
    task::add_statistic(one);
    const task::CommandResult b1 = face::read_statistic(rq("threshold"));
    CHECK(b1.arrays.at(0).shape.empty() && b1.result["axes"].empty());
    task::AddStatisticRequest bad = one;
    bad.name = "two";
    bad.values = npy(root / "in" / "two.npy", "float64", {2}, std::vector<double>{1, 2}).string();
    CHECK(has(thrown([&] { task::add_statistic(bad); }), "ONE scalar value"));
    task::AddStatisticRequest cx;
    base(cx, "cross");
    cx.measure = "power"; cx.method = "mean"; cx.value_type = "complex";
    cx.axes = {"channel:sensors"};
    cx.values = npy(root / "in" / "cx.npy", "float32", {3, 2}, std::vector<float>{1, 2, 3, 4, 5, 6}).string();
    task::add_statistic(cx);
    CHECK_EQ(face::read_statistic(rq("cross")).result["value_type"].get<std::string>(), std::string("complex"));
    task::AddSelectionRequest pk;
    base(pk, "sites");
    pk.manifold = "sensors"; pk.type = "indices";
    pk.indices = npy(root / "in" / "sites.npy", "int32", {2}, std::vector<std::int32_t>{2, 0}).string();
    task::add_selection(pk);
    task::AddStatisticRequest along;
    base(along, "at sites");
    along.measure = "power"; along.method = "mean";
    along.axes = {"site:selection=sites"};
    along.values = npy(root / "in" / "along.npy", "float64", {2}, std::vector<double>{7, 8}).string();
    task::add_statistic(along);
    const task::CommandResult b2 = face::read_statistic(rq("at sites"));
    CHECK(b2.result["axes"][0].contains("selection_id"));
    along.name = "at parts";
    along.axes = {"part:selection=parts"};
    CHECK(has(thrown([&] { task::add_statistic(along); }), "add measurements --selection parts"));
  }
  {
    // a PHASE line (radians, one cycle, a cycle's topology) and a PARAMETER line (bins), both in the `line` folder
    task::AddLineRequest ph;
    base(ph, "phase");
    ph.n = 8; ph.spacing = 2 * M_PI / 8; ph.unit = "rad"; ph.dimension = "phase";
    const task::CommandResult made = task::add_line(ph);
    CHECK_EQ(made.result["path"].get<std::string>(), std::string("line/phase"));
    task::AddLineRequest half = ph;
    half.name = "half"; half.spacing = M_PI / 8;
    CHECK(has(thrown([&] { task::add_line(half); }), "one cycle"));
    task::AddLineRequest bins;
    base(bins, "deciles");
    bins.n = 10; bins.spacing = 0.1; bins.origin = 0.05; bins.unit = "1"; bins.dimension = "decile";
    CHECK_EQ(task::add_line(bins).result["path"].get<std::string>(), std::string("line/deciles"));
  }
  {
    task::AddOperatorRequest o;
    base(o, "mix");
    o.from_manifold = "sensors";
    o.to_manifold = "sensors";
    const std::vector<double> dense = {1, 0, 0, 0, 2, 0, 0.5, 0, 3};
    o.values = npy(root / "in" / "mix.npy", "float64", {3, 3}, dense).string();
    task::add_operator(o);
    CHECK(face::read_operator(rq("mix")).arrays.at(0).bytes == raw(dense));
    task::AddOperatorRequest sp;
    base(sp, "sparse");
    sp.from_manifold = "sensors";
    sp.to_manifold = "sensors";
    sp.data = npy(root / "in" / "d.npy", "float64", {2}, std::vector<double>{4.0, 5.0}).string();
    sp.indices = npy(root / "in" / "i.npy", "int32", {2}, std::vector<std::int32_t>{0, 2}).string();
    sp.indptr = npy(root / "in" / "p.npy", "int32", {4}, std::vector<std::int32_t>{0, 1, 1, 2}).string();
    task::add_operator(sp);
    face::ReadNodeRequest r = rq("sparse");
    r.out = (root / "sparse.npy").string();
    const task::CommandResult back = face::read_operator(r);
    CHECK(array_named(back, "data").bytes == raw(std::vector<double>{4.0, 5.0}));
    CHECK(array_named(back, "indices").bytes == raw(std::vector<std::int32_t>{0, 2}));
    CHECK(NpyFile::open(root / "sparse.indptr.npy").all<std::int64_t>() == (std::vector<std::int64_t>{0, 1, 1, 2}));
    // THE STORED OPERATOR AS AN OPERATOR OF COMPUTE (face::linear, the classes' Operator.linear()): applied to the identity it gives back the stored matrix, [to x from]
    {
      const nxr::operators::LinearOperator mix = face::linear(rq("mix"));
      const Eigen::MatrixXcd I = Eigen::MatrixXcd::Identity(3, 3);
      Eigen::MatrixXd want(3, 3);
      want << 1, 0, 0, 0, 2, 0, 0.5, 0, 3;
      CHECK((mix.apply(I).real() - want).norm() == 0.0);
      CHECK_EQ(mix.form().name(), std::string("dense"));
      CHECK_EQ(mix.domain().manifold, std::string("sensors"));
      CHECK(nxr::operators::dotTest(mix).passed);
      const nxr::operators::LinearOperator sp = face::linear(rq("sparse"));
      CHECK_EQ(sp.form().name(), std::string("sparse"));
      const Eigen::MatrixXd got = sp.apply(Eigen::MatrixXcd::Identity(sp.domain().size, sp.domain().size)).real();
      CHECK(got(0, 0) == 4.0 && got(2, 2) == 5.0 && got.cwiseAbs().sum() == 9.0);
    }
    sp.name = "sparse_bad";
    sp.indptr = npy(root / "in" / "p3.npy", "int32", {3}, std::vector<std::int32_t>{0, 1, 2}).string();
    CHECK(has(thrown([&] { task::add_operator(sp); }), "has 3 offsets"));
  }
  {
    task::AddPointsRequest p;
    base(p, "electrodes");
    const std::vector<double> pos = {0, 0, 1, 0, 1, 0, 1, 0, 0, 0.5, 0.5, 0.5};
    p.positions = npy(root / "in" / "pos.npy", "float64", {4, 3}, pos).string();
    task::add_points(p);
    CHECK(array_named(face::read_manifold(rq("electrodes")), "positions").bytes == raw(pos));
    task::AddSurfaceRequest s;
    s.dataset = D; s.subject = "S1"; s.created_by = by;
    s.name = "tetra";
    s.vertices = npy(root / "in" / "v.npy", "float64", {4, 3}, pos).string();
    s.faces = npy(root / "in" / "f.npy", "int32", {4, 3}, std::vector<std::int32_t>{0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3}).string();
    s.no_primary = true;
    CHECK_EQ(task::add_surface(s).result["n_vertices"].get<std::int64_t>(), std::int64_t(4));
    const task::CommandResult m = face::read_manifold(rq("tetra"));
    CHECK(array_named(m, "cells_2").shape == (std::vector<std::int64_t>{4, 3}));
    CHECK(has(thrown([&] { task::AddSurfaceRequest no = s; no.name.reset(); task::add_surface(no); }), "named by --name"));
  }

  {   // arrays IN MEMORY (ArrayInput::memory): the same results as the files, the producer recording the name given; a size that does not match its bytes is refused
    auto mem = [&](const std::string& name, const std::string& dtype, const std::vector<std::int64_t>& shape, auto v) { return task::ArrayInput::memory(name, dtype, shape, raw(v)); };
    task::AddFieldRequest f;
    base(f, "mem_w");
    f.manifold = "sensors";
    f.values = mem("values.npy", "float32", {3}, std::vector<float>{0.5f, -1.25f, 3.0f});
    task::add_field(f);
    const task::CommandResult r = face::read_field(rq("mem_w"));
    CHECK(r.arrays.at(0).bytes == raw(std::vector<float>{0.5f, -1.25f, 3.0f}) && r.arrays.at(0).dtype == "float32");
    CHECK(has(r.result["producer"].dump(), "\"values.npy\""));
    f.name = "mem_bad";
    f.values = task::ArrayInput::memory("values.npy", "float64", {3}, raw(std::vector<float>{1, 2, 3}));
    CHECK(has(thrown([&] { task::add_field(f); }), "values.npy: 12 bytes are not 3 values of float64"));
    f.values = mem("values.npy", "float64", {4}, std::vector<double>{1, 2, 3, 4});
    CHECK(has(thrown([&] { task::add_field(f); }), "--values values.npy is [4]"));
    task::AddSelectionRequest s;
    base(s, "mem_parts");
    s.manifold = "sensors";
    s.type = "partition";
    s.members = mem("members.npy", "int64", {3}, std::vector<std::int64_t>{0, 1, 0});
    s.entries = {"left", "right"};
    task::add_selection(s);
    CHECK(array_named(face::read_selection(rq("mem_parts")), "values").bytes == raw(std::vector<std::int32_t>{0, 1, 0}));
    task::AddMeasurementsRequest m;
    m.dataset = D; m.subject = "S1"; m.created_by = by;
    m.selection = "mem_parts";
    m.field = "mem_w";
    m.measure_arrays = {{"mean", mem("mean.npy", "float64", {2}, std::vector<double>{4.5, 3.5})}};
    task::add_measurements(m);
    face::ReadNodeRequest mr = rq("mem_parts");
    mr.measure = "mean";
    mr.field = "mem_w";
    CHECK(array_named(face::read_selection(mr), "value").bytes == raw(std::vector<double>{4.5, 3.5}));
    task::AddOperatorRequest o;
    base(o, "mem_mix");
    o.from_manifold = "sensors";
    o.to_manifold = "sensors";
    o.values = mem("values.npy", "float64", {3, 3}, std::vector<double>{1, 0, 0, 0, 2, 0, 0.5, 0, 3});
    task::add_operator(o);
    task::AddPointsRequest p;
    base(p, "mem_electrodes");
    p.positions = mem("positions.npy", "float64", {2, 3}, std::vector<double>{0, 0, 1, 0, 1, 0});
    task::add_points(p);
    task::AddSurfaceRequest sf;
    sf.dataset = D; sf.subject = "S1"; sf.created_by = by;
    sf.name = "mem_tetra";
    sf.no_primary = true;
    sf.vertices = mem("vertices.npy", "float64", {4, 3}, std::vector<double>{0, 0, 1, 0, 1, 0, 1, 0, 0, 0.5, 0.5, 0.5});
    sf.faces = mem("faces.npy", "int32", {4, 3}, std::vector<std::int32_t>{0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3});
    CHECK_EQ(task::add_surface(sf).result["n_vertices"].get<std::int64_t>(), std::int64_t(4));
  }

  {   // a HANDLE (#166): a read handle keeps the subject's database open across calls (the same reader), sees what is stored meanwhile, takes no lock; a write handle holds the writer
      // lock until closed (another process's write is refused) while its own commands borrow it; a closed handle refuses
    task::Handle reading(D, task::Handle::Mode::read, by);
    {
      task::HandleScope use(&reading);
      task::Lease a = task::open_reader(D, "S1"), b = task::open_reader(D, "S1");
      CHECK(&*a == &*b);                                                                   // one open reader, not one a call
      CHECK(reading.lock_file().empty());
      const task::CommandResult first = face::read_field(rq("w"));
      CHECK(first.arrays.at(0).bytes == face::read_field(rq("w")).arrays.at(0).bytes);
    }
    task::AddLineRequest late;
    base(late, "stored_between");
    late.n = 5;
    late.spacing = 1.0;
    late.unit = "s";
    task::add_line(late);                                                                  // another call, no handle, while the handle's reader is open
    {
      task::HandleScope use(&reading);
      CHECK_EQ(face::read_manifold(rq("stored_between")).result["class"].get<std::string>(), std::string("manifold"));
    }
    task::Handle writing(D, task::Handle::Mode::write, by);
    CHECK(!writing.lock_file().empty());
    {
      task::HandleScope use(&writing);
      task::AddLineRequest l;
      base(l, "through_the_handle");
      l.n = 3;
      l.spacing = 1.0;
      l.unit = "s";
      task::add_line(l);                                                                   // borrows the lock the handle holds
      CHECK_EQ(face::read_manifold(rq("through_the_handle")).result["class"].get<std::string>(), std::string("manifold"));
    }
    task::AddLineRequest other;
    base(other, "from_outside");
    other.n = 3;
    other.spacing = 1.0;
    other.unit = "s";
    CHECK(has(thrown([&] { task::add_line(other); }), "writer_lock_held"));                // no handle: the lock is held by the write handle
    writing.close();
    writing.close();                                                                       // twice is not an error
    task::add_line(other);                                                                 // released
    CHECK(has(thrown([&] { task::HandleScope use(&writing); }), "is closed"));
    reading.close();
    CHECK(has(thrown([&] { task::HandleScope use(&reading); }), "is closed"));
  }

#ifdef NXR_TEST_CLI
  {   // the command line: the same functions, a refusal is a usage error (exit 2), and a field written with --out comes back from add field as the same file
    const std::string cli = std::string(NXR_TEST_CLI) + " ", ds = " --dataset " + D + " --subject S1 ", quiet = " > /dev/null 2>&1";
    CHECK_EQ(exit_of(cli + "read field" + ds + "--name rest" + quiet), 2);
    const fs::path w = root / "in" / "w.npy", back = root / "cli_back.npy";
    CHECK_EQ(exit_of(cli + "add field" + ds + "--name cli_w --manifold sensors --values " + w.string() + quiet), 0);
    CHECK_EQ(exit_of(cli + "add field" + ds + "--name cli_w --manifold sensors --values " + w.string() + quiet), 1);
    CHECK_EQ(exit_of(cli + "read field" + ds + "--name cli_w --out " + back.string() + quiet), 0);
    CHECK(bytes_of(back) == bytes_of(w));
    CHECK_EQ(exit_of(cli + "add line" + ds + "--name cli_line --n 10 --spacing 0.1 --unit s" + quiet), 0);
    CHECK_EQ(exit_of(cli + "add surface" + ds + "--coordinate-system scs --name cli_tetra --no-primary --vertices " + (root / "in" / "v.npy").string() + " --faces " + (root / "in" / "f.npy").string() + quiet), 0);
    CHECK_EQ(exit_of(cli + "read manifold" + ds + "--name cli_tetra --out " + (root / "tetra.npy").string() + quiet), 0);
    CHECK(fs::exists(root / "tetra.positions.npy") && fs::exists(root / "tetra.cells_2.npy"));
  }
#endif
  return nxrtest::finish("test_read_add");
}
