// THE EIGENSOLVE VERB (eigen_solve): the library's thin caller of the definition eigensolve.yaml. Apart from the solve itself (eigen.cpp), so a program that solves
// (the session's make) does not link the runner.
#include "nxr/pipelines/eigen.h"
#include "nxr/io/subject_reads.h"
#include "nxr/pipelines/cache.h"
#include "nxr/pipelines/run_shipped.h"
#include "nxr/pipelines/input.h"

#include <chrono>

namespace nxr::pipelines {

using namespace nxr::io;
namespace fs = std::filesystem;

// THE VERB IS A DEFINITION NOW (pipelines/definitions/eigensolve.yaml, the step `hodge_dirac` in eigen_steps.cpp): this is the library's thin caller of it (the spatial bands make missing
// eigenmodes, `dataset create --modes` makes the default subject's): a cortex of two pieces is glued first by the definition `glue` (the glued surface is a manifold of its own, named as the input), then runs the definition as `nxr-neuro run eigensolve` does (the same plan, run,
// store, cache and --replace) and reads the stored package back for its caller.
EigenSolveResult eigen_solve(DatasetWriter& ds, SubjectWriter& sub, const EigenSolveOptions& opt, const std::function<void(const Json&)>& progress) {
  if (opt.modes < 2) throw Error(code::invalid_argument, "eigen_solve: modes must be at least 2");
  const auto t0 = std::chrono::steady_clock::now();
  const SurfaceInput in = read_surface(sub, opt.surface);
  const std::int64_t V = in.n_vertices();
  const int pieces = connected_pieces(in.faces, V);
  if (pieces > 2)
    throw Error(code::unsupported, in.name + " is " + std::to_string(pieces) + " pieces: the Hodge–Dirac solve takes a surface of one closed piece, or two (a cortex's hemispheres, glued by anatomy)");
  const bool glue = pieces == 2;
  std::string solved = in.name;
  if (glue) {
    run_shipped(ds, sub, "glue", Json{{"surface", in.name}}, false, progress);     // the glued surface, its map and its bridge: stored once, found by name
    solved = in.name + "_glued";
  }
  const SolveMethod& sm = opt.method;
  // the intrinsic triangulation first, by its own definition (stored once, found by name; its options are the method's)
  run_shipped(ds, sub, "intrinsic", Json{{"surface", solved}, {"mollify", sm.mollify}, {"flip_eps", sm.flip_eps}}, opt.replace, progress);
  const nxr::geometry::HodgeSolveOptions dflt;
  Json set = Json{{"surface", solved}, {"modes", opt.modes},
                  {"shift", sm.solve.shift == nxr::geometry::HodgeShift::Absolute ? "absolute" : "relative"}, {"slice", sm.solve.slice}, {"normalize", sm.solve.normalize}};
  if (sm.solve.sigma != dflt.sigma) set["sigma"] = sm.solve.sigma;       // a default stays unset, as on the command line: the same run, the same cache key
  if (sm.star1_floor) set["star1_floor"] = *sm.star1_floor;
  const std::vector<Json> reports = run_shipped(ds, sub, "eigensolve", set, opt.replace, progress);
  if (reports.empty()) throw Error(code::no_such_row, "eigen_solve: the run made no report");
  const Json& rep = reports.front();

  // the stored eigensolve, by name: mu, the kinds, the 0-form rows of the eigenvectors and the vertex potentials (a coexact mode's stream function derived from its 2-form rows)
  const std::string stem = glue ? "hodgeDirac__" + solved : (in.primary ? "hodgeDirac" : "hodgeDirac__" + in.name);
  const StoredEigensolve e = stored_eigensolve(sub, stem);
  EigenSolveResult r;
  r.hit = rep.value("hit", false);
  HodgeDirac& h = r.modes;
  h.mu = e.mu;
  h.kind = e.kind;
  const std::vector<float> rows0 = stored_eigensolve_rows(sub, e, 0, e.V);   // float32, whatever the store's precision
  h.eigenvectors.assign(rows0.begin(), rows0.end());
  const std::vector<double> potentials = stored_vertex_potentials(sub, e, read_surface(sub, text(e.surface, "name")));
  r.vertex_potentials.assign(potentials.begin(), potentials.end());     // drawn in float32
  for (auto k : h.kind) (k == 0 ? h.n_exact : h.n_coexact)++;
  const std::int64_t K = h.n_modes();
  if (K < 1) throw Error(code::invalid_argument, in.name + ": the stored eigensolve has no modes");
  h.n_vertices = e.V;
  r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  r.info = Json{{"axis", text(e.line, "path")}, {"surface", in.name}, {"glued", glue}, {"rows", h.n_vertices}, {"moved_aside", Json()}, {"n_modes", K}, {"n_exact", h.n_exact}, {"n_coexact", h.n_coexact},
                {"mu", Json::array({h.mu.front(), h.mu.back()})}, {"of", V}, {"replaced", opt.replace && !r.hit}, {"operator_id", text(e.eigenvectors, "id")}, {"cache", r.hit ? "hit" : "miss"}, {"run", rep}};
  return r;
}

}  // namespace nxr::pipelines
