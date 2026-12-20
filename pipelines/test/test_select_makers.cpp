// The selection MAKER definitions on a synthetic two-hemisphere brain (never a real dataset; spec docs/specs/2026-11-17-consolidation.md section 1):
//   - `select_dyadic_surface` (rule subject): the grid's finest tile is a QUANTITY; "parts N" resolves to level log2(N) exactly, any other power of two is refused with the reason, a bare number (a level
//     index) is refused; the grid is stored once as `<surface> tiles` and a rerun is a cache hit
//   - `select_bands` (rule levels): one span of the Eigenvalue line per level of the grid, contiguous octaves of lambda
//   - `select_time_grid` rules windows and segments from a `duration`; `select_dyadic_surface` rule transfer as `<surface> tiles transfer` beside the subject's own grid; `select_bands` rule frequency with
//     no surface, on a dataset whose template has no Frequency line
//   - `glue` makes the glued surface as a manifold of its own, with its map and its bridge selection
#include <unistd.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>

#include "brain_helpers.h"
#include "check.h"
#include "hemispheres.h"
#include "make_grids.h"
#include "nxr/io/frequency.h"
#include "nxr/io/spatial_bands.h"
#include "nxr/io/task/task.h"
#include "run_definition.h"

using namespace nxr::io;
using namespace nxr::pipelines;
namespace fs = std::filesystem;
namespace tk = nxr::io::task;

namespace {
template <class F> std::string code_of(F f) { try { f(); } catch (const Error& e) { return e.code(); } return ""; }
}  // namespace

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_select_makers_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const Brain b = brain(3, false);
  DatasetWriter ds = create_dataset(root, "demo");
  {
    SubjectWriter def = SubjectWriter::create(ds, "default_template", [] { SubjectOptions o; o.kind = "template"; return o; }());
    def.compose([&] { nxr::io::ensure_frequency(def); ensure_eigenvalue(def); });
  }
  {
    SubjectWriter sub = SubjectWriter::create(ds, "S1");
    // the Desikan-Killiany atlas with its medial wall (code 0, `unassigned`): the caps facing each other, which the glue's bridge replaces
    std::vector<std::int32_t> dk(static_cast<std::size_t>(b.n), 1);
    for (int i = 0; i < b.n; ++i) if (std::abs(b.P[static_cast<std::size_t>(3 * i + 1)]) < 0.6) dk[static_cast<std::size_t>(i)] = 0;
    sub.compose([&] {
      SurfaceOptions so; so.name = "cortex"; so.sphere = b.Sph;
      so.atlases.push_back(AtlasMember{"Desikan-Killiany", dk, {"unassigned", "cortex"}, {{{0, 0, 0}}, {{200, 200, 200}}}});
      so.atlases.push_back(nxrtest::structures_of(b.P, b.F));   // the hemispheres, as Brainstorm's Structures (the glue reads them)
      add_surface(sub, so, b.P, b.F);
    });
  }
  SubjectWriter sub = SubjectWriter::open(ds, "S1");
  nxrtest::run_definition(ds, sub, "surface_frames", Json{{"surface", "cortex"}});

  // the grid: a quantity, never a level index
  CHECK(!nxrtest::make_tiles(ds, sub, "parts 8", std::string("cortex")).empty());
  const auto ts = tk::Subject::of(sub);
  const auto grid = ts.find({.cls = tk::Cls::selection, .name = "cortex tiles", .type = "ladder"});
  CHECK(grid.has_value());
  CHECK(grid->n_members.value_or(0) == 4);                                   // levels 0..3: parts 8 per hemisphere is level 3 (2^3)
  CHECK(code_of([&] { nxrtest::make_tiles(ds, sub, "parts 6", std::string("cortex"), true); }) == "invalid_argument");   // parts are exact powers of two
  CHECK(code_of([&] { nxrtest::make_tiles(ds, sub, "3", std::string("cortex"), true); }) == "invalid_argument");           // a bare number is a level index: refused (the index chart is explicit: "index:3")
  const std::string id0 = grid->id;
  nxrtest::make_tiles(ds, sub, "parts 8", std::string("cortex"));                // a rerun: a cache hit, the same grid
  CHECK(ts.find({.cls = tk::Cls::selection, .name = "cortex tiles", .type = "ladder"})->id == id0);

  // the band set of the grid's levels, on the Eigenvalue line
  CHECK(!nxrtest::make_spatial_bands(ds, sub, "cortex").empty());
  const auto bank = ts.find({.cls = tk::Cls::selection, .name = "cortex spatial bands", .type = "spans"});
  CHECK(bank && bank->n_members.value_or(0) == grid->n_members.value_or(-1));

  // the glued cortex: its own manifold, its map to the original (-1 on the bridge) and the bridge as a labelled selection
  nxrtest::run_definition(ds, sub, "glue", Json{{"surface", "cortex"}});
  const auto glued = ts.find({.cls = tk::Cls::manifold, .name = "cortex_glued", .type = "surface"});
  const auto bridge = ts.find({.cls = tk::Cls::selection, .name = "cortex_glued_hemispheres"});   // the hemispheres labelling carries the bridge as an entry (no bridge selection since the glue's result became selections)
  CHECK(glued.has_value() && bridge.has_value());
  CHECK(glued->n_vertices.value_or(0) > 0);


  // THE PRODUCT with COUPLED LEVELS (`select_product`, `couple`): a surface factor's level from a stated scale (parts per hemisphere), a time factor's from a frequency band, in closed form; the product records each
  // factor's level and snapped quantity, and the stored selection has the surface level's tiles x the band's time tiles members
  {
    const int M = 2, T = 4096;
    const double sfreq = 250.0;
    std::vector<float> xf(static_cast<std::size_t>(M) * T, 0.0f);
    sub.compose([&] {
      const std::string cid = uuid7();
      std::vector<float> pos(static_cast<std::size_t>(M) * 3, 0.1f);
      ManifoldSpec m;
      m.id = cid; m.name = "sensors"; m.path = "sensor/sensors"; m.type = "points"; m.n_vertices = M;
      m.topology = {"none", 0, 1, std::nullopt, {}};
      GeometrySpec gs; gs.form = "stored"; gs.cs_key = "scs"; gs.positions_path = "sensor/sensors"; m.geometry = gs;
      m.populate = [&](nxr::io::Store&, const std::string&) { sub.write_array("sensor/sensors", view(pos, {M, 3}), {}, std::nullopt, "manifold", cid); };
      sub.manifold(std::move(m));
      ManifoldSpec tm;
      tm.name = "rest_time"; tm.path = "time/rest_time"; tm.type = "line"; tm.n_vertices = T;
      tm.topology = {"lattice", 1, 1, std::nullopt, {}};
      tm.cols.set("n_edges", T - 1);
      GeometrySpec tg; tg.form = "closed_form"; tg.cs_key = "clock";
      DimensionSpec dm; dm.name = "time"; dm.n_vertices = T; dm.spacing = 1.0 / sfreq; dm.origin = 0.0; dm.unit = "s";
      tg.dimensions.push_back(dm); tm.geometry = tg;
      const std::string tid = sub.manifold(std::move(tm));
      const std::string prod = sub.product({cid, tid});
      FieldSpec rec;
      rec.name = "rest"; rec.path = tk::Subject::of(sub).node_path(prod, "rest"); rec.kind = "recording"; rec.manifold_id = prod;
      rec.data = view(xf, {M, T}); rec.array.chunks = Shape{M, std::int64_t(4096)}; rec.array.compress = false; rec.cols.set("unit", "A");
      sub.field(std::move(rec));
    });
    // rules windows and segments take the window or segment as `duration`, as the definition passes it (the node read `window` and `segment`, so every duration was refused); a null step is the window
    nxrtest::make_time_grids(ds, sub, "windows", Json{{"duration", "2 s"}});
    const auto win = ts.find({.cls = tk::Cls::selection, .name = "rest time grid windows 2 s step 2 s"});
    CHECK(win.has_value() && win->n_members.value_or(0) == 8);                          // 2 s at 250 Hz snaps to 512 samples: 4096 / 512 windows, no overlap
    nxrtest::make_time_grids(ds, sub, "windows", Json{{"duration", "2 s"}, {"step", "1 s"}});
    const auto win2 = ts.find({.cls = tk::Cls::selection, .name = "rest time grid windows 2 s step 1 s"});
    CHECK(win2.has_value() && win2->n_members.value_or(0) == 15);                       // a step of 256 samples: (4096 - 512) / 256 + 1
    nxrtest::make_time_grids(ds, sub, "segments", Json{{"duration", "2 s"}});
    const auto seg = ts.find({.cls = tk::Cls::selection, .name = "rest time grid segments 2 s overlap 0.5"});
    CHECK(seg.has_value() && seg->n_members.value_or(0) > 1);
    nxrtest::make_time_grids(ds, sub, "band", Json{{"band", "8-16 Hz"}});               // the band's time tiles (the Studio's fitLevelOf), named by their rule
    const auto tl = ts.find({.cls = tk::Cls::selection, .name = "rest time grid band 8-16 Hz"});
    CHECK(tl.has_value());
    nxrtest::run_definition(ds, sub, "select_product", Json{{"recording", "rest"}, {"surface", "cortex"}, {"time_grid", "rest time grid band 8-16 Hz"},
                                                               {"couple", Json::array({Json{{"factor", 0}, {"scale", "parts 4"}}})}});
    const auto pr = ts.find({.cls = tk::Cls::selection, .name = "rest cortex product"});
    CHECK(pr.has_value());
    if (pr) {
      const Json f = pr->params["product"];                                               // io's record of the factors: [{selection, members, level?}]
      CHECK(f.size() == 2 && f[0]["level"] == 2 && f[0]["members"] == 8);                 // parts 4 per hemisphere: level 2, 4 tiles a piece, two pieces
      CHECK(!f[1].contains("level") && f[1]["members"] == 32);                            // the band's tiles: 4096 samples in tiles of 128 (4 cycles of 12 Hz at 250 Hz, a power of two)
      CHECK(pr->params["radices"] == Json::array({8, 32}) && pr->params["factors_snapped"][0]["snapped"]["parts_per_hemisphere"] == 4);
    }
    // A BAND SET AS A FACTOR (`kernels: bands`, #331): band x tile and band x window are ONE selection each, the band set last; a stored band couples a time factor BY NAME
    nxrtest::run_definition(ds, sub, "select_bands", Json{{"rule", "frequency"}, {"bands", Json::array({"2-4 Hz", "5-7 Hz", "8-12 Hz"})}, {"names", Json::array({"d", "t", "a"})}, {"name", "b3"}});
    nxrtest::run_definition(ds, sub, "select_product", Json{{"tiles", "cortex tiles L2"}, {"band_set", "b3"}, {"kernels", "bands"}, {"name", "tiles x bands"}});
    const auto tb = ts.find({.cls = tk::Cls::selection, .name = "tiles x bands"});
    CHECK(tb.has_value() && tb->n_members.value_or(0) == 8 * 3);
    nxrtest::run_definition(ds, sub, "select_product", Json{{"recording", "rest"}, {"time_grid", "rest time grid windows 2 s step 2 s"}, {"band_set", "b3"}, {"kernels", "bands"}, {"name", "windows x bands"}});
    const auto wb = ts.find({.cls = tk::Cls::selection, .name = "windows x bands"});
    CHECK(wb.has_value() && wb->n_members.value_or(0) == 8 * 3);
    // a stored band couples a factor BY NAME (its members' names are handed with the stored set): the band "a" is found; a single time grid has no levels to set, which io refuses with that reason
    std::string why;
    try {
      nxrtest::run_definition(ds, sub, "select_product", Json{{"recording", "rest"}, {"surface", "cortex"}, {"tiles", "cortex tiles L2"}, {"time_grid", "rest time grid band 8-16 Hz"}, {"band_set", "b3"},
                                                                 {"couple", Json::array({Json{{"factor", 1}, {"band", "a"}}})}, {"name", "coupled"}});
    } catch (const std::exception& e) { why = e.what(); }
    CHECK(why.find("not a member") == std::string::npos && why.find("ladder") != std::string::npos);
  }

  // A BOX KERNEL SET x A PARTITION (`select_kernel_product`, #337): box, linear chart, absolute width, three centres on a frequency line, times a 3-member partition of the surface,
  // is one selection of 9 members (it failed with a JSON type error: a box member records no width in Hz where the product's factor read one)
  {
    std::vector<std::int32_t> thirds(static_cast<std::size_t>(b.n));
    for (int i = 0; i < b.n; ++i) { const double x = b.P[static_cast<std::size_t>(3 * i)]; thirds[static_cast<std::size_t>(i)] = x < -0.3 ? 0 : (x < 0.3 ? 1 : 2); }
    sub.compose([&] {
      ManifoldSpec fl;
      fl.name = "FL"; fl.path = "spectrum/FL"; fl.type = "line"; fl.n_vertices = 120;
      fl.topology = {"lattice", 1, 1, std::nullopt, {}};
      fl.cols.set("n_edges", 119);
      GeometrySpec fg; fg.form = "closed_form"; fg.cs_key = "frequency";
      DimensionSpec dm; dm.name = "frequency"; dm.n_vertices = 120; dm.spacing = 0.5; dm.origin = 0.0; dm.unit = "Hz";
      fg.dimensions.push_back(dm); fl.geometry = fg;
      sub.manifold(std::move(fl));
      DictionarySpec dsp; dsp.name = "thirds"; dsp.names = {"left", "middle", "right"};
      const DictionaryResult dict = sub.dictionary(dsp);
      SelectionSpec sel; sel.name = "thirds"; sel.path = "source/thirds"; sel.type = "set"; sel.manifold_id = tk::Subject::of(sub).find({.cls = tk::Cls::manifold, .name = "cortex", .type = "surface"})->id;
      sel.data = view(thirds, {static_cast<std::int64_t>(b.n)});
      sel.cols.set("dictionary_id", dict.id).set("cell", "0");
      sub.selection(sel);
    });
    nxrtest::run_definition(ds, sub, "select_kernels", Json{{"line", "FL"}, {"quantity", "frequency"}, {"profile", "box"}, {"chart", "linear"}, {"width_rule", "absolute"}, {"width", 4.0},
                                                           {"gain", 1.0}, {"centres", Json::array({3.0, 6.0, 10.0})}, {"name", "boxes"}});
    std::string why;
    try { nxrtest::run_definition(ds, sub, "select_kernel_product", Json{{"factors", 2}, {"first", "boxes"}, {"second", "thirds"}, {"name", "boxes x thirds"}}); }
    catch (const std::exception& e) { why = e.what(); }
    if (!why.empty()) std::printf("  boxes x thirds refused: %s\n", why.c_str());
    const auto bt = ts.find({.cls = tk::Cls::selection, .name = "boxes x thirds"});
    CHECK(why.empty() && bt.has_value() && bt->n_members.value_or(0) == 3 * 3);
  }

  // rule transfer: the group tree carried onto the subject is stored as `<surface> tiles transfer`, BESIDE the subject's own `cortex tiles` (both were `<surface> tiles`, so the older grid blocked the other)
  {
    SubjectWriter tpl = SubjectWriter::open(ds, "default_template");
    tpl.compose([&] { SurfaceOptions so; so.name = "cortex"; so.sphere = b.Sph; add_surface(tpl, so, b.P, b.F); });
    nxr::pipelines::run_shipped(ds, tpl, "select_dyadic_surface", Json{{"surface", "cortex"}, {"rule", "group"}, {"finest", "parts 8"}}, false);
  }
  nxr::pipelines::run_shipped(ds, sub, "select_dyadic_surface", Json{{"surface", "cortex"}, {"rule", "transfer"}}, false);
  const auto own = ts.find({.cls = tk::Cls::selection, .name = "cortex tiles", .type = "ladder"});
  const auto carried = ts.find({.cls = tk::Cls::selection, .name = "cortex tiles transfer", .type = "ladder"});
  CHECK(own.has_value() && own->id == id0);                                          // the subject's own grid untouched
  CHECK(carried.has_value() && carried->id != id0 && carried->n_members.value_or(0) == 4);   // the template's levels 0..3
  nxr::pipelines::run_shipped(ds, sub, "select_dyadic_surface", Json{{"surface", "cortex"}, {"rule", "transfer"}}, false);   // a rerun: a cache hit
  CHECK(ts.find({.cls = tk::Cls::selection, .name = "cortex tiles transfer", .type = "ladder"})->id == carried->id);
  // `select_bands --rule levels | parts` on a NAMED grid (the parameter `grid`): the subject's own grid named; a carried group tree records neither its piece area nor its levels' bands: refused, saying so
  nxrtest::run_definition(ds, sub, "select_bands", Json{{"rule", "levels"}, {"surface", "cortex"}, {"grid", "cortex tiles"}, {"name", "own levels"}});
  const auto lv = ts.find({.cls = tk::Cls::selection, .name = "own levels", .type = "spans"});
  CHECK(lv.has_value() && lv->n_members.value_or(0) == 4);
  nxrtest::run_definition(ds, sub, "select_bands", Json{{"rule", "parts"}, {"surface", "cortex"}, {"grid", "cortex tiles"}, {"bands", Json::array({"parts 2", "parts 8"})}, {"name", "own parts"}});
  const auto pt = ts.find({.cls = tk::Cls::selection, .name = "own parts", .type = "spans"});
  CHECK(pt.has_value() && pt->n_members.value_or(0) == 2);
  std::string carried_why;
  try { nxrtest::run_definition(ds, sub, "select_bands", Json{{"rule", "levels"}, {"surface", "cortex"}, {"grid", "cortex tiles transfer"}, {"name", "carried levels"}}); }
  catch (const std::exception& e) { carried_why = e.what(); }
  CHECK(carried_why.find("piece area") != std::string::npos);

  // rule frequency needs no surface (the optional `grid` input relates to the absent `surface`: it is absent too), and a dataset whose template holds no Frequency line gets the line in the subject
  {
    DatasetWriter bare = create_dataset(root / "bare", "bare");
    { SubjectWriter t = SubjectWriter::create(bare, "T", [] { SubjectOptions o; o.kind = "template"; return o; }()); }
    SubjectWriter s1 = SubjectWriter::create(bare, "S1");
    const Json rhythms = Json{{"rule", "frequency"}, {"bands", Json::array({"1-4 Hz", "4-7 Hz", "7-13 Hz"})}, {"name", "rhythms"}};
    nxr::pipelines::run_shipped(bare, s1, "select_bands", rhythms, false);
    const auto bs = tk::Subject::of(s1);
    const auto set = bs.find({.cls = tk::Cls::selection, .name = "rhythms", .type = "spans"});
    CHECK(set.has_value() && set->n_members.value_or(0) == 3);
    const auto line = bs.find({.cls = tk::Cls::manifold, .name = "Frequency", .type = "line"});
    CHECK(line.has_value() && line->n_vertices.value_or(0) == 1001);
    nxr::pipelines::run_shipped(bare, s1, "select_bands", rhythms, false);          // a rerun: the same set on the same line
    CHECK(bs.find({.cls = tk::Cls::selection, .name = "rhythms", .type = "spans"})->id == set->id);
  }

  std::printf("test_select_makers: ok\n");
  return 0;
}
