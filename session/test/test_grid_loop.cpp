// THE SESSION RUNS A STEP OVER THE PIECES OF A PARTITION SELECTION OF A LINE (#491): the worked example, exact.
//   A recording on sensors x a line (two sensors, 1000 cells): x0(t) = cos(0.3 t) + 0.001 t, x1(t) = sin(0.11 t). The partition: pieces of 256 cells (4, the
//   last 232) taking in 8 cells from each neighbour (io classes::Selection::pieces). Each step's memory is stated so that two pieces make a batch.
//   step 1  L-F02 convolveRows, zero-phase taps h = [0.5, 0.2, 0.05] (K = 2 <= 8), per piece (`cells`): each piece's own cells equal, to the last bit, the
//           taps convolved over the whole line at once (convolveRows over the whole line: the same sums in the same order)
//   step 2  L-ME10 secondMoment over the same partition, summed (`sum`): S = sum over the cells of y y^T (sums of squares and the cross-sum) equals Y^T Y of
//           the whole filtered line to 1e-12 (the batches' order of the additions)
//   refusals: a step over pieces whose signature cuts nothing; a step whose signature runs over pieces without a partition; a field whose slowest axis is
//   another line; taps reaching past the overlap; a piece larger than the memory stated
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "nxr/io/classes/classes.h"
#include "nxr/io/uuid.h"
#include "dispatch.h"
#include "nxr/session/describe.h"
#include "nxr/signal/filters_fir.h"

namespace cl = nxr::io::classes;
using nxr::io::Json;
using namespace nxr::session;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {

bool refused_with(const std::function<void()>& f, const std::string& words) {
  try {
    f();
  } catch (const std::exception& e) {
    const bool found = std::string(e.what()).find(words) != std::string::npos;
    std::printf("  refused: %s\n", e.what());
    if (!found) std::printf("  (wanted \"%s\")\n", words.c_str());
    return found;
  }
  std::printf("  not refused (wanted \"%s\")\n", words.c_str());
  return false;
}

template <class T>
std::vector<T> values_of(const cl::ArraySource& a) {
  const auto bytes = a.read();
  std::vector<T> out(bytes.size() / sizeof(T));
  std::memcpy(out.data(), bytes.data(), bytes.size());
  return out;
}

}  // namespace

int main() {
  const std::int64_t T = 1000, C = 2, width = 256, overlap = 8;
  const auto line = cl::Manifold::line(T, 1.0 / 250, "s", 0, "time", "time");
  std::vector<double> positions{0, 0, 0, 1, 0, 0};
  const auto sensors = cl::Manifold::points(cl::memory_source(positions, {C, 3}), "two sensors");
  std::vector<double> x(T * C);   // [T x C], the sensors fastest: the line is the slowest axis
  for (std::int64_t t = 0; t < T; ++t) {
    x[t * C] = std::cos(0.3 * t) + 0.001 * t;
    x[t * C + 1] = std::sin(0.11 * t);
  }
  const auto recording = cl::Field::made(cl::product({sensors, line}), cl::memory_source(x, {T * C}), "recording", "scalar", "V");
  const auto partition = cl::Selection::pieces(line, width, overlap, "pieces of 256");
  {
    const auto p = partition->pieces();
    CHECK(p && p->width == width && p->overlap == overlap && p->count == 4 && p->cells == T && p->line == line->id());
    const auto own = values_of<double>(*partition->array("values"));
    CHECK(own.size() == 8 && own[6] == 768.0 / 250 && own[7] == 1000.0 / 250);   // the last piece's own span [768, 1000) cells, in seconds
  }
  const std::vector<double> h{0.5, 0.2, 0.05};
  const std::int64_t two_pieces_filter = 2 * 16 * (width + 2 * overlap) * C, two_pieces_moment = 2 * 8 * (width + 2 * overlap) * C;
  const std::string filtered_id = nxr::io::uuid7(), moment_id = nxr::io::uuid7();
  const auto composition = [&](Json taps, std::int64_t filter_memory) {
    Composition c;
    c.fields = {recording};
    c.objects = {partition};
    Step filter;
    filter.operation = "L-F02";
    filter.function = "convolveRows";
    filter.inputs = {{"x", recording->id()}};
    filter.params = Json{{"taps", taps}};
    filter.outputs = {{"filtered", filtered_id}};
    filter.over = partition->id();
    filter.memory = filter_memory;
    Step moment;
    moment.operation = "L-ME10";
    moment.function = "secondMoment";
    moment.inputs = {{"x", filtered_id}};
    moment.outputs = {{"moment", moment_id}};
    moment.over = partition->id();
    moment.memory = two_pieces_moment;
    c.steps = {filter, moment};
    c.held = {filtered_id, moment_id};
    return c;
  };
  Json record;
  const auto held = execute(composition(Json(h), two_pieces_filter), &record);
  const auto filtered = std::dynamic_pointer_cast<cl::Field>(held.at(filtered_id));
  const auto moment = std::dynamic_pointer_cast<cl::Field>(held.at(moment_id));
  CHECK(filtered && moment);
  for (const auto& stage : record.at("stages")) {
    CHECK(stage.contains("pieces") && stage["pieces"]["pieces"] == 4 && stage["pieces"]["batch"] == 2 && stage["pieces"]["batches"] == 2);
    std::printf("  stage %s: %s\n", stage.value("operation", std::string()).c_str(), stage.value("pieces", Json()).dump().c_str());
  }
  // THE ONE-SHOT ANSWER: the taps over the whole line at once
  std::vector<float> rows(static_cast<std::size_t>(C * T));
  for (std::int64_t t = 0; t < T; ++t)
    for (std::int64_t c = 0; c < C; ++c) rows[static_cast<std::size_t>(c * T + t)] = static_cast<float>(x[static_cast<std::size_t>(t * C + c)]);
  const std::vector<float> one_shot = nxr::spectral::convolveRows(rows.data(), C, T, std::vector<float>(h.begin(), h.end()), 0, T);
  const auto y = values_of<float>(*filtered->array("values"));
  CHECK(static_cast<std::int64_t>(y.size()) == T * C);
  for (std::int64_t k = 0; k < 4; ++k) {   // piece by piece: each piece's own cells, to the last bit
    std::int64_t differ = 0;
    for (std::int64_t t = k * width; t < std::min((k + 1) * width, T); ++t)
      for (std::int64_t c = 0; c < C; ++c) differ += y[static_cast<std::size_t>(t * C + c)] != one_shot[static_cast<std::size_t>(c * T + t)];
    std::printf("  piece %lld: %lld values differ from the one-shot filter\n", static_cast<long long>(k), static_cast<long long>(differ));
    CHECK(differ == 0);
  }
  // THE SUMMED OUTPUT: S = Y^T Y over the whole line
  double S[2][2] = {{0, 0}, {0, 0}};
  for (std::int64_t t = 0; t < T; ++t)
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b) S[a][b] += static_cast<double>(one_shot[static_cast<std::size_t>(a * T + t)]) * static_cast<double>(one_shot[static_cast<std::size_t>(b * T + t)]);
  const auto s = values_of<double>(*moment->array("values"));
  CHECK(s.size() == 4);
  double worst = 0;
  for (int a = 0; a < 2; ++a)
    for (int b = 0; b < 2; ++b) worst = std::max(worst, std::abs(s[static_cast<std::size_t>(a + 2 * b)] - S[a][b]) / std::abs(S[0][0]));
  std::printf("  second moment: [[%.12g, %.12g], [%.12g, %.12g]]; one shot [[%.12g, %.12g], [%.12g, %.12g]]; largest relative difference %.2e\n", s[0], s[2], s[1], s[3], S[0][0],
              S[0][1], S[1][0], S[1][1], worst);
  CHECK(worst < 1e-12);
  CHECK(moment->property("unit") == Json("V^2"));

  // lane loop-wiring-2: STOPPED AND RESUMED: a stop asked for stops the filter after its first batch (what it gathered kept); the same composition run
  // again resumes at its second batch and gives the uninterrupted run's values, to the last bit
  {
    nxr::session::dispatch::request_stop();
    CHECK(refused_with([&] { (void)execute(composition(Json(h), two_pieces_filter)); }, "stopped after 1 of 2 batches"));
    CHECK(nxr::session::dispatch::stopped_runs() == 1);
    Json again;
    const auto resumed = execute(composition(Json(h), two_pieces_filter), &again);
    CHECK(nxr::session::dispatch::stopped_runs() == 0);
    const auto y_resumed = values_of<float>(*std::dynamic_pointer_cast<cl::Field>(resumed.at(filtered_id))->array("values"));
    const auto s_resumed = values_of<double>(*std::dynamic_pointer_cast<cl::Field>(resumed.at(moment_id))->array("values"));
    CHECK(y_resumed == y && s_resumed == s);
    CHECK(again.at("stages")[0]["pieces"].value("resumed_after", 0) == 1 && again.at("stages")[0]["pieces"]["batches"] == 2);
    std::printf("  stopped after one batch and resumed: %s; values equal to the uninterrupted run's: %s\n", again.at("stages")[0]["pieces"].dump().c_str(),
                y_resumed == y && s_resumed == s ? "yes" : "no");
    nxr::session::dispatch::request_stop();
    CHECK(refused_with([&] { (void)execute(composition(Json(h), two_pieces_filter)); }, "stopped"));
    nxr::session::dispatch::discard_stopped();
    CHECK(nxr::session::dispatch::stopped_runs() == 0);
  }

  // REFUSALS
  CHECK(refused_with([&] { (void)execute(composition(Json(h), 100)); }, "one piece needs"));
  CHECK(refused_with([&] { (void)execute(composition(Json::array({0.4, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05, 0.02, 0.02}), two_pieces_filter)); }, "the taps reach 9 cells"));
  {
    Composition c = composition(Json(h), two_pieces_filter);
    c.steps[0].over.clear();
    CHECK(refused_with([&] { (void)check_fits(c); }, "name the partition"));
  }
  {
    Composition c;
    c.objects = {partition, line};
    Step delta;
    delta.operation = "L-C04";
    delta.function = "delta_field";
    delta.inputs = {{"manifold", line->id()}};
    delta.params = Json{{"cell", 3}};
    delta.over = partition->id();
    c.steps = {delta};
    CHECK(refused_with([&] { (void)check_fits(c); }, "does not run over pieces"));
  }
  {
    std::vector<double> swapped(T * C, 1.0);   // a field on line x sensors: its slowest axis is the sensors
    const auto other = cl::Field::made(cl::product({line, sensors}), cl::memory_source(swapped, {T * C}), "line first", "scalar", "V");
    Composition c = composition(Json(h), two_pieces_filter);
    c.fields = {other};
    c.steps[0].inputs = {{"x", other->id()}};
    CHECK(refused_with([&] { (void)check_fits(c); }, "slowest axis is not the partition's line"));
  }
  {   // A STEP READS AND GIVES SELECTIONS (L-S06 intersection_of): two picks of the line's cells, {1, 3, 5, 7} and {3, 4, 5}, share {3, 5}
    const auto a = cl::Selection::cells(line, cl::memory_source(std::vector<std::int64_t>{1, 3, 5, 7}, {4}), 0, "odd");
    const auto b = cl::Selection::cells(line, cl::memory_source(std::vector<std::int64_t>{3, 4, 5}, {3}), 0, "middle");
    Composition c;
    c.objects = {a, b};
    Step both;
    both.operation = "L-S06";
    both.function = "intersection_of";
    both.inputs = {{"a", a->id()}, {"b", b->id()}};
    const std::string id = nxr::io::uuid7();
    both.outputs = {{"intersection", id}};
    c.steps = {both};
    const auto fits = check_fits(c);
    CHECK(fits.size() == 1 && fits[0].value("class", std::string()) == "selection");
    const auto out = execute(c);
    const auto picked = std::dynamic_pointer_cast<cl::Selection>(out.at(id));
    CHECK(picked && picked->row().value("type", std::string()) == "indices" && picked->name() == "odd and middle");
    if (picked) CHECK((values_of<std::int64_t>(*picked->array("values")) == std::vector<std::int64_t>{3, 5}));
    const auto other = cl::Selection::cells(sensors, cl::memory_source(std::vector<std::int64_t>{0}, {1}), 0, "a sensor");
    c.objects = {a, other};
    c.steps[0].inputs["b"] = other->id();
    CHECK(refused_with([&] { (void)check_fits(c); }, "selects on"));
  }
  {   // lane loop-wiring: L-B01 then L-B02 over the pieces of one partition (a composition, no face). Exact attributes and batch independence:
      //   (a) the made frequency line: transform / 2 + 1 cells, rate / transform apart; (c) the spectrum keeps its partition (io partition_of), and a step
      //   over another partition is refused; (d) the coefficients' line left to the run: ceil(T / D) cells, D / rate apart; (e) the bank kept between
      //   batches: one piece a batch gives, to the last bit, what every piece in one batch gives; the coefficients laid out as the product's cells [T/D C x B]
    const std::int64_t chunk = 256, lead = 128, transform = 512, D = 2, bins = transform / 2 + 1, bands = 2;
    const auto chunks = cl::Selection::pieces(line, chunk, lead, "chunks");
    const auto other = cl::Selection::pieces(line, 128, 64, "other chunks");
    const std::int64_t analysis_piece = C * (8 * bins + 32 * chunk * bands);   // the signature's piece_bytes
    const auto analysis_of = [&](std::int64_t memory, const std::shared_ptr<cl::Selection>& over, const std::string& spectrum_id, const std::string& coefficients_id) {
      Composition c;
      c.fields = {recording};
      c.objects = {chunks, other};
      Step spectrum;
      spectrum.operation = "L-B01";
      spectrum.function = "chunkSpectraOfPieces";
      spectrum.inputs = {{"field", recording->id()}};
      spectrum.params = Json{{"samples_a_chunk", chunk}, {"overlap_samples", lead}, {"transform_samples", transform}};
      spectrum.outputs = {{"spectrum", spectrum_id}};
      spectrum.over = chunks->id();
      Step analysis;
      analysis.operation = "L-B02";
      analysis.function = "bandCoefficientsOfPieces";
      analysis.inputs = {{"spectrum", spectrum_id}};
      analysis.params = Json{{"bands", Json::array({Json::array({8.0, 12.0}), Json::array({30.0, 50.0})})}, {"shape", "morlet"}, {"decimation", D}};
      analysis.outputs = {{"coefficients", coefficients_id}};
      analysis.over = over->id();
      analysis.memory = memory;
      c.steps = {spectrum, analysis};
      c.held = {spectrum_id, coefficients_id};
      return c;
    };
    const std::string spectrum_one = nxr::io::uuid7(), spectrum_all = nxr::io::uuid7(), coefficients_one = nxr::io::uuid7(), coefficients_all = nxr::io::uuid7();
    Json one_record, all_record;
    const auto one = execute(analysis_of(analysis_piece, chunks, spectrum_one, coefficients_one), &one_record);
    const auto all = execute(analysis_of(4 * analysis_piece, chunks, spectrum_all, coefficients_all), &all_record);
    const auto spectrum = std::dynamic_pointer_cast<cl::Field>(all.at(spectrum_all));
    const auto z_one = std::dynamic_pointer_cast<cl::Field>(one.at(coefficients_one)), z_all = std::dynamic_pointer_cast<cl::Field>(all.at(coefficients_all));
    CHECK(spectrum && z_one && z_all);
    if (spectrum && z_one && z_all) {
      const auto frequency = cl::factor(std::get<std::shared_ptr<cl::Manifold>>(spectrum->relation("manifold"))).at(2);
      CHECK(frequency->property("n_vertices") == Json(bins) && frequency->property("spacing") == Json(250.0 / transform) && frequency->property("unit") == Json("Hz"));
      const auto kept = cl::partition_of(*spectrum->array("values"));
      CHECK(kept && kept->id() == chunks->id());
      const auto grid = cl::factor(std::get<std::shared_ptr<cl::Manifold>>(z_all->relation("manifold"))).at(1);
      CHECK(grid->property("n_vertices") == Json((T + D - 1) / D) && std::abs(grid->property("spacing").get<double>() - D / 250.0) < 1e-15);
      CHECK((z_all->array("values")->shape() == std::vector<std::int64_t>{(T + D - 1) / D * C, bands}));
      const auto a = values_of<std::complex<double>>(*z_one->array("values")), b = values_of<std::complex<double>>(*z_all->array("values"));
      std::int64_t differ = 0;
      for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) differ += a[i] != b[i];
      CHECK(a.size() == b.size() && differ == 0);
      std::printf("  L-B01 then L-B02 over the chunks: %lld bins %.6g Hz apart; %lld coefficient cells %.6g s apart; a piece a batch (%s) against every piece in one (%s): %lld values differ\n",
                  static_cast<long long>(bins), 250.0 / transform, static_cast<long long>((T + D - 1) / D), D / 250.0, one_record.at("stages").at(1).value("pieces", Json()).dump().c_str(),
                  all_record.at("stages").at(1).value("pieces", Json()).dump().c_str(), static_cast<long long>(differ));
      CHECK(one_record.at("stages").at(1).at("pieces").at("batches") == 4 && all_record.at("stages").at(1).at("pieces").at("batches") == 1);
    }
    CHECK(refused_with([&] { (void)check_fits(analysis_of(4 * analysis_piece, other, nxr::io::uuid7(), nxr::io::uuid7())); }, "was made over the partition"));
  }
  if (failures == 0) std::printf("PASS test_grid_loop\n");
  else std::printf("FAIL test_grid_loop (%d)\n", failures);
  return failures == 0 ? 0 : 1;
}
