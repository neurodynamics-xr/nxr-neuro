// PLAN-TIME CHECKS FROM ATTRIBUTES: the geometry steps refuse from their inputs' rows (no array read), and a dry run reports what each output IS and whether it is stored.
//   - the surface's row records its pieces (measured when it is added): a one-piece sphere and a surface of two spheres
//   - intrinsic, and eigenmodes (its triangulation made first), on two pieces: refused at plan with the reason; a run that executes throws it
//   - glue on one piece: refused; frames carried from a template, and the dyadic grid carried onto the group tree, with no registered sphere: refused
//   - intrinsic on one piece: typed outputs (the triangulation a new manifold with the surface's counts; d0 0 -> 1, star1 1 -> 1*, on the triangulation; fields on its cells)
//   - eigenmodes on one piece with no triangulation stored: the triangulation planned first (its maker's plan), the eigenvectors 0 -> 0+1+2 on it
//   - found vs to make: after `run intrinsic`, its outputs are found with their ids and eigenmodes plans no maker
#include <unistd.h>

#include <filesystem>

#include "check.h"
#include "mesh_helpers.h"
#include "nxr/io.h"
#include "nxr/io/finder.h"
#include "nxr/io/task/task.h"
#include "nxr/pipelines/definition.h"
#include "nxr/pipelines/runner.h"
#include "hemispheres.h"
#include "run_definition.h"

using namespace nxr::io;
namespace g = nxr::pipelines::expression;
namespace fs = std::filesystem;

namespace {
const Json* output(const Json& report, const std::string& port) {
  if (!report.contains("outputs")) return nullptr;
  for (const Json& o : report["outputs"]) if (o.value("port", std::string()) == port) return &o;
  return nullptr;
}
bool refused_with(const std::vector<Json>& r, const std::string& words) {
  const bool ok = r.size() == 1 && r[0].contains("refused") && r[0]["refused"].get<std::string>().find(words) != std::string::npos;
  if (!ok) std::printf("  expected a refusal with '%s', got %s\n", words.c_str(), r.empty() ? "nothing" : r[0].dump().substr(0, 400).c_str());
  return ok;
}
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_plan_attributes_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};

  std::vector<double> U;
  std::vector<std::int32_t> F;
  icosphere(1, U, F);
  const std::int64_t nv = static_cast<std::int64_t>(U.size() / 3), nf = static_cast<std::int64_t>(F.size() / 3);
  std::vector<double> P = U;                                                // two spheres, 3 apart
  for (std::int64_t i = 0; i < nv; ++i) { P.push_back(U[3 * i] + 3.0); P.push_back(U[3 * i + 1]); P.push_back(U[3 * i + 2]); }
  std::vector<std::int32_t> FF = F;
  for (const std::int32_t f : F) FF.push_back(f + static_cast<std::int32_t>(nv));

  DatasetWriter ds = create_dataset(root, "demo");
  {
    SubjectWriter a = SubjectWriter::create(ds, "S1");
    a.compose([&] {
      SurfaceOptions one{.name = "ball", .primary = false};
      one.atlases.push_back(nxrtest::structures_of(U, F));
      add_surface(a, one, U, F);
      SurfaceOptions two{.name = "pair", .primary = false};
      two.atlases.push_back(nxrtest::structures_of(P, FF));
      add_surface(a, two, P, FF);
    });
  }
  SubjectWriter s = SubjectWriter::open(ds, "S1");
  g::RunOptions o;
  auto dry = [&](const std::string& name, const Json& set) { return g::run(ds, s, g::load(name), set, o, true); };

  // the rows record the pieces and closedness, measured when the surfaces were added: what a plan reads (io's finder, the Manifold class's attributes)
  auto facts = [&](const std::string& name) {
    const task::Subject subject = task::Subject::of(s);
    task::Want w{.cls = task::Cls::manifold};
    w.name = name;
    const finder::Value v = subject.describe(*subject.find(w));
    return v.manifold_facts[v.manifolds.at(0)];
  };
  CHECK(facts("ball")["n_components"] == 1 && facts("ball")["closed"] == true && facts("ball")["n_faces"] == nf);
  CHECK(facts("pair")["n_components"] == 2);

  // REFUSED AT PLAN, from the rows
  CHECK(refused_with(dry("intrinsic", Json{{"surface", "pair"}}), "pair is 2 pieces"));
  CHECK(refused_with(dry("eigenmodes", Json{{"surface", "pair"}, {"modes", 10}}), "made first by `intrinsic`, which refuses: steps: before[0] geometry.intrinsic: pair is 2 pieces"));
  CHECK(refused_with(dry("glue", Json{{"surface", "ball"}, {"hemispheres", "Structures"}}), "two pieces"));
  CHECK(refused_with(dry("surface_frames", Json{{"surface", "ball"}, {"template", "S1"}}), "ball_sphere"));
  CHECK(refused_with(dry("select_dyadic_surface", Json{{"surface", "ball"}, {"rule", "transfer"}}), "ball_sphere"));
  {   // a run that executes keeps the exception
    bool threw = false;
    try { nxrtest::run_definition(ds, s, "intrinsic", Json{{"surface", "pair"}}); } catch (const std::exception& e) { threw = std::string(e.what()).find("2 pieces") != std::string::npos; }
    CHECK(threw);
  }

  // TYPED OUTPUTS: intrinsic on one piece, nothing stored yet
  {
    const auto r = dry("intrinsic", Json{{"surface", "ball"}});
    CHECK(r.size() == 1 && !r[0].contains("refused"));
    const Json* t = output(r[0], "triangulation");
    CHECK(t && (*t)["class"] == "manifold" && (*t)["name"] == "ball_intrinsic" && (*t)["n_vertices"] == nv && (*t)["n_faces"] == nf && (*t)["found"] == false);
    const Json* d0 = output(r[0], "d0");
    CHECK(d0 && (*d0)["class"] == "operator" && (*d0)["from_manifold"] == "ball_intrinsic" && (*d0)["to_manifold"] == "ball_intrinsic" && (*d0)["from_cells"] == "0" && (*d0)["to_cells"] == "1" &&
          (*d0)["value_type"] == "scalar" && (*d0)["found"] == false && (*d0)["id"].is_null());
    const Json* star1 = output(r[0], "star1");
    CHECK(star1 && (*star1)["from_cells"] == "1" && (*star1)["to_cells"] == "1*");
    const Json* length = output(r[0], "length");
    CHECK(length && (*length)["class"] == "field" && (*length)["manifold"] == "ball_intrinsic" && (*length)["cells"] == "1" && (*length)["value_type"] == "scalar");
    CHECK(r[0]["plan"].get<std::string>().find("cells 0 → 1") != std::string::npos);   // the text plan says the cells too
    if (d0) std::printf("  intrinsic d0 planned: %s\n", d0->dump().c_str());
  }

  // MADE_BY PLANNED: eigenmodes on the ball, its triangulation not stored
  {
    const auto r = dry("eigenmodes", Json{{"surface", "ball"}, {"modes", 10}});
    if (!r.empty() && r[0].contains("refused")) std::printf("  refused: %s\n", r[0]["refused"].dump().c_str());
    CHECK(r.size() == 1 && !r[0].contains("refused"));
    CHECK(r[0].contains("made_first") && r[0]["made_first"].size() == 1 && r[0]["made_first"][0]["pipeline"] == "intrinsic" && r[0]["made_first"][0]["input"] == "intrinsic");
    const Json* ev = output(r[0], "eigenvectors");
    CHECK(ev && (*ev)["class"] == "operator" && (*ev)["from_manifold"] == "hodgeDirac__ball" && (*ev)["to_manifold"] == "ball_intrinsic" && (*ev)["from_cells"] == "0" && (*ev)["to_cells"] == "0+1+2" &&
          (*ev)["found"] == false);
    const Json* modes = output(r[0], "modes");
    CHECK(modes && (*modes)["class"] == "manifold" && (*modes)["kind"] == "points" && (*modes)["name"] == "hodgeDirac__ball");
    if (ev) std::printf("  eigenmodes eigenvectors planned: %s\n", ev->dump().c_str());
  }

  // FOUND vs TO MAKE: the triangulation made, then planned again
  nxrtest::run_definition(ds, s, "intrinsic", Json{{"surface", "ball"}});
  {
    SubjectWriter again = SubjectWriter::open(ds, "S1");
    const auto r = g::run(ds, again, g::load("intrinsic"), Json{{"surface", "ball"}}, o, true);
    int found = 0, total = 0;
    for (const Json& x : r.at(0)["outputs"]) { ++total; if (x["found"] == true && x["id"].is_string()) ++found; }
    CHECK(total == 11 && found == total);
    const auto e = g::run(ds, again, g::load("eigenmodes"), Json{{"surface", "ball"}, {"modes", 10}}, o, true);
    CHECK(e.size() == 1 && !e[0].contains("refused") && !e[0].contains("made_first") && e[0]["inputs"].contains("intrinsic"));
    const Json* ev = output(e[0], "eigenvectors");
    CHECK(ev && (*ev)["found"] == false && (*ev)["to_manifold"] == "ball_intrinsic");
  }
  return nxrtest::finish("test_plan_attributes");
}
