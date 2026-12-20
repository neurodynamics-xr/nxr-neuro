// A FACTORED field in the subject package (layout `factored`: a cross-spectrum kept as its draws, right draws and weights, never as its dense values),
// on synthetic data: the writer stores each part under the field's path and records where each lives (`parts_json`); read back through the classes, a
// part is read by region and the field's values are the region read that sums the weighted draws, C(x, y, f) = sum_t w_t l_t(x, f) conj(l_t(y, f)).
// The refusals: no draws, a part of another name, weights that are not float64, values and parts together.
#include <unistd.h>

#include <complex>
#include <cstring>
#include <filesystem>

#include "check.h"
#include "nxr/io/catalogue.h"
#include "nxr/io/finder.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"

using namespace nxr::io;
using namespace nxr::io::classes;
namespace fs = std::filesystem;

namespace {
template <class F> std::string code_of(F f) { try { f(); } catch (const Error& e) { return e.code(); } return ""; }
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_factored_field_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string ds = (root / "demo").string(), by = "test_factored_field";
  task::create_dataset({.dataset = ds, .created_by = by});
  task::create_subject({.dataset = ds, .name = "S1", .created_by = by});
  {
    task::AddPointsRequest r; r.dataset = ds; r.subject = "S1"; r.name = "sensors"; r.created_by = by;
    const std::vector<double> p = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    std::vector<std::uint8_t> bytes(p.size() * sizeof(double));
    std::memcpy(bytes.data(), p.data(), bytes.size());
    r.positions = task::ArrayInput::memory("positions.npy", "float64", {3, 3}, std::move(bytes));
    task::add_points(r);
  }
  // draws [T x F x n] complex as float32 [.., 2]: T = 2 chunks, F = 2 bins, n = 3 sensors; weights [T] float64
  const std::int64_t T = 2, F = 2, n = 3;
  std::vector<float> draws(static_cast<std::size_t>(T * F * n * 2));
  for (std::size_t k = 0; k < draws.size(); ++k) draws[k] = static_cast<float>((k * 7 % 11) - 5) * 0.25f;
  const std::vector<double> weights = {0.5, 2.0};
  std::string fid;
  {
    DatasetWriter w = open_subject_package(ds, "S1");
    SubjectWriter sub = SubjectWriter::open(w, "S1");
    const std::string sensors_id = text(*sub.db().one("SELECT id FROM manifold WHERE name = 'sensors'"), "id");
    auto spec = [&] {
      FieldSpec f; f.name = "cross"; f.path = "sensors/cross"; f.kind = "cross-spectrum"; f.manifold_id = sensors_id; f.value_type = "complex";
      return f;
    };
    // the refusals
    { FieldSpec f = spec(); f.factored = SparseArrays{{{"weights", view(weights, {T})}}}; CHECK(code_of([&] { sub.field(std::move(f)); }) != ""); }
    { FieldSpec f = spec(); f.factored = SparseArrays{{{"draws", view(draws, {T, F, n, 2})}, {"left", view(draws, {T, F, n, 2})}}}; CHECK(code_of([&] { sub.field(std::move(f)); }) != ""); }
    { const std::vector<float> w32 = {1, 1}; FieldSpec f = spec(); f.factored = SparseArrays{{{"draws", view(draws, {T, F, n, 2})}, {"weights", view(w32, {T})}}}; CHECK(code_of([&] { sub.field(std::move(f)); }) != ""); }
    { FieldSpec f = spec(); f.data = view(draws, {T, F, n, 2}); f.factored = SparseArrays{{{"draws", view(draws, {T, F, n, 2})}}}; CHECK(code_of([&] { sub.field(std::move(f)); }) != ""); }
    sub.compose([&] {
      FieldSpec f = spec();
      f.factored = SparseArrays{{{"weights", view(weights, {T})}, {"draws", view(draws, {T, F, n, 2})}}};
      fid = sub.field(std::move(f));
    });
    const auto row = sub.db().read("field", fid);
    CHECK(row && text(*row, "layout") == "factored" && text(*row, "data_type") == "float32");
    const Json parts = Json::parse(text(*row, "parts_json"));
    CHECK(parts == (Json{{"draws", "sensors/cross/draws"}, {"weights", "sensors/cross/weights"}}));
    CHECK(!allow_factored_layout(sub.db()));   // a package made now allows it: nothing to relax
    w.close();
  }
  // read back through the classes: the parts by name, a part by region, the values as the sum over the weighted draws of a region
  auto s = Dataset::open(ds)->subject("S1");
  auto cross = s->field("cross");
  CHECK(cross && cross->id() == fid && cross->stored());
  CHECK(cross->property("layout") == "factored");
  CHECK(cross->property("parts") == (Json{{"draws", "sensors/cross/draws"}, {"weights", "sensors/cross/weights"}}));   // where each part lives: an attribute
  CHECK(code_of([&] { cross->array("right_draws"); }) == std::string(code::not_found));   // Hermitian: no right draws stored
  auto at = [&](std::int64_t t, std::int64_t f, std::int64_t x) {
    const std::size_t k = static_cast<std::size_t>(((t * F + f) * n + x) * 2);
    return std::complex<double>(draws[k], draws[k + 1]);
  };
  {
    const auto part = cross->array("draws");   // complex64 [T x F x n]
    CHECK(part->shape() == (std::vector<std::int64_t>{T, F, n}) && part->dtype() == "complex64");
    const auto bytes = part->read({1, 1, 0}, {2, 2, n});   // the last chunk's last bin
    CHECK(bytes.size() == static_cast<std::size_t>(8 * n));
    for (std::int64_t x = 0; x < n; ++x) {
      std::complex<float> c;
      std::memcpy(&c, bytes.data() + 8 * x, 8);
      CHECK(std::complex<double>(c) == at(1, 1, x));
    }
  }
  {
    const auto values = cross->array("values");
    CHECK(values->shape() == (std::vector<std::int64_t>{n * n * F}) && values->dtype() == "complex128");
    const std::int64_t first = n * n, last = 2 * n * n;   // the second bin's cells
    const auto bytes = values->read({first}, {last});
    CHECK(bytes.size() == static_cast<std::size_t>(16 * (last - first)));
    double worst = 0;
    for (std::int64_t k = first; k < last; ++k) {
      const std::int64_t x = k % n, y = (k / n) % n, f = k / (n * n);
      std::complex<double> want = 0;
      for (std::int64_t t = 0; t < T; ++t) want += weights[static_cast<std::size_t>(t)] * at(t, f, x) * std::conj(at(t, f, y));
      std::complex<double> got;
      std::memcpy(&got, bytes.data() + 16 * (k - first), 16);
      worst = std::max(worst, std::abs(got - want));
    }
    CHECK(worst < 1e-12);
  }
  // A PACKAGE MADE BEFORE the factored layout (its field table's layout list without it, no parts column, the field view without it; made here by putting
  // the older text back on a package with no field yet): the writer relaxes it in place on its first factored field, noted in meta, the user_version unchanged
  {
    const std::string older = (root / "older").string();
    task::create_dataset({.dataset = older, .created_by = by});
    task::create_subject({.dataset = older, .name = "S1", .created_by = by});
    task::AddLineRequest line; line.dataset = older; line.subject = "S1"; line.name = "bins"; line.n = n; line.spacing = 1; line.unit = "s"; line.created_by = by;
    task::add_line(line);
    DatasetWriter w = open_subject_package(older, "S1");
    SubjectWriter sub = SubjectWriter::open(w, "S1");
    Database& db = sub.db();
    CHECK(integer(*db.one("SELECT COUNT(*) AS n FROM field"), "n") == 0);
    std::string table = text(*db.one("SELECT sql FROM sqlite_master WHERE name = 'field'"), "sql");
    std::string view = text(*db.one("SELECT sql FROM sqlite_master WHERE name = 'field_attributes'"), "sql");
    auto cut = [](std::string& t, const std::string& from, const std::string& to, bool keep_to) {
      const auto a = t.find(from), b = t.find(to, a);
      CHECK(a != std::string::npos && b != std::string::npos);
      t.erase(a, b - a + (keep_to ? 0 : to.size()));
    };
    cut(table, "  parts_json", "  UNIQUE (subject_id, path)", true);
    cut(table, ",\n  CHECK ((layout = 'factored')", "IS NOT NULL))", false);
    cut(table, ", 'factored'", "'factored'", false);
    cut(view, " 'parts_json', f.parts_json,", "f.parts_json,", false);
    const std::int64_t v = integer(*db.one("PRAGMA schema_version"), "schema_version");
    db.with_writable_schema([&] {
      db.execute("UPDATE sqlite_master SET sql = ? WHERE type = 'table' AND name = 'field'", {V(table)});
      db.execute("UPDATE sqlite_master SET sql = ? WHERE type = 'view' AND name = 'field_attributes'", {V(view)});
      db.execute("PRAGMA schema_version = " + std::to_string(v + 1));
    });
    CHECK(text(*db.one("PRAGMA quick_check"), "quick_check") == "ok");
    w.close();
  }
  {
    const std::string older = (root / "older").string();
    DatasetWriter w = open_subject_package(older, "S1");
    SubjectWriter sub = SubjectWriter::open(w, "S1");
    Database& db = sub.db();
    CHECK(text(*db.one("SELECT sql FROM sqlite_master WHERE name = 'field'"), "sql").find("'factored'") == std::string::npos);
    const std::int64_t version = integer(*db.one("PRAGMA user_version"), "user_version");
    const std::string bins_id = text(*db.one("SELECT id FROM manifold WHERE name = 'bins'"), "id");
    std::string id;
    sub.compose([&] {
      FieldSpec f; f.name = "cross"; f.path = "bins/cross"; f.kind = "cross-spectrum"; f.manifold_id = bins_id; f.value_type = "complex";
      f.factored = SparseArrays{{{"draws", view(draws, {T, F, n, 2})}}};
      id = sub.field(std::move(f));
    });
    const auto row = db.read("field", id);
    CHECK(row && text(*row, "layout") == "factored" && Json::parse(text(*row, "parts_json")) == (Json{{"draws", "bins/cross/draws"}}));
    const auto note = db.one("SELECT value FROM meta WHERE key = 'layout:factored'");
    CHECK(note && text(*note, "value").find("allowed in place") != std::string::npos);
    CHECK(integer(*db.one("PRAGMA user_version"), "user_version") == version);
    CHECK(text(*db.one("PRAGMA quick_check"), "quick_check") == "ok");
    CHECK(text(*db.one("SELECT attributes FROM field_attributes WHERE id = ?", {V(id)}), "attributes").find("\"parts_json\"") != std::string::npos);
    CHECK(!allow_factored_layout(db));   // once: nothing left to relax
    // THE EARLIER KIND IS NEVER READ: a statistic of the name a field input asks for (chunk spectra as an earlier version stored them) is not found as the field; the
    // refusal names it, so the caller makes it again. The factored field itself is found by its name.
    const std::vector<double> old_values = {1.0, 2.0};
    sub.compose([&] {
      StatisticSpec st;
      st.name = "old_spectra"; st.measure = "power_density"; st.method = "welch"; st.detached = true;
      st.axes = Json::array({Json{{"name", "frequency"}, {"size", 2}, {"values", Json::array({0.0, 1.0})}, {"unit", "Hz"}}});
      st.data = view(old_values, {2});
      sub.statistic(st);
    });
    std::string why;
    try { finder::resolve(db, sub.id(), Json{{"spectra", Json{{"field", "any"}, {"where", Json{{"name", "old_spectra"}}}}}}, Json::object()); } catch (const Error& e) { why = e.what(); }
    std::printf("  a field input naming a statistic of the earlier kind: %s\n", why.substr(0, 300).c_str());
    CHECK(why.find("stored as a statistic") != std::string::npos);
    const auto found = finder::resolve(db, sub.id(), Json{{"spectra", Json{{"field", "any"}, {"where", Json{{"name", "cross"}}}}}}, Json::object());
    CHECK(found.size() == 1 && found.front().count("spectra") && found.front().at("spectra").row);
    w.close();
  }
  return nxrtest::finish("test_factored_field");
}
