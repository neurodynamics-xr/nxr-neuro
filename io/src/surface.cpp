// nxr.convert.winding, nxr.convert.mesh_health and nxr.convert.surface.add_surface (a mesh file's way in).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <set>

#include "nxr/io/layout.h"
#include "nxr/io/surface.h"
#include "nxr/io/selection_store.h"

#include "nxr/geometry/mesh_checks.h"

namespace nxr::io {

std::vector<std::int32_t> canonicalize_winding(const std::vector<double>& v, const std::vector<std::int32_t>& faces, std::vector<std::int64_t>* flipped) {
  return nxr::geometry::wound_outward(v, faces, flipped);   // compute's (geometry/mesh_checks.h, library L-M46)
}

bool MeshHealth::fatal() const {
  return non_manifold_edges || duplicate_faces || degenerate_faces || isolated_vertices || inconsistent_winding_edges;
}

Json MeshHealth::as_attrs() const {
  return Json{{"n_vertices", n_vertices}, {"n_faces", n_faces}, {"non_manifold_edges", non_manifold_edges}, {"duplicate_faces", duplicate_faces},
              {"degenerate_faces", degenerate_faces}, {"isolated_vertices", isolated_vertices}, {"boundary_edges", boundary_edges},
              {"inconsistent_winding_edges", inconsistent_winding_edges}};
}

std::string MeshHealth::summary() const {
  std::vector<std::string> bits;
  if (non_manifold_edges) bits.push_back(std::to_string(non_manifold_edges) + " non-manifold edge(s) (>2 incident faces)");
  if (inconsistent_winding_edges) bits.push_back(std::to_string(inconsistent_winding_edges) + " edge(s) with inconsistent winding (two faces traverse the same directed edge)");
  if (duplicate_faces) bits.push_back(std::to_string(duplicate_faces) + " duplicate face(s)");
  if (degenerate_faces) bits.push_back(std::to_string(degenerate_faces) + " degenerate face(s) (zero area)");
  if (isolated_vertices) bits.push_back(std::to_string(isolated_vertices) + " isolated vertex/vertices");
  if (boundary_edges) bits.push_back(std::to_string(boundary_edges) + " boundary edge(s)");
  std::string out;
  for (const auto& b : bits) out += (out.empty() ? "" : "; ") + b;
  return out.empty() ? "clean" : out;
}

MeshHealth check_mesh(const std::vector<double>& v, const std::vector<std::int32_t>& f) {
  const nxr::geometry::MeshDefects d = nxr::geometry::mesh_defects(v, f);   // compute's (geometry/mesh_checks.h, library L-M46)
  MeshHealth h;
  h.n_vertices = d.vertices;
  h.n_faces = d.faces;
  h.non_manifold_edges = d.non_manifold_edges;
  h.duplicate_faces = d.duplicate_faces;
  h.degenerate_faces = d.degenerate_faces;
  h.isolated_vertices = d.isolated_vertices;
  h.boundary_edges = d.boundary_edges;
  h.inconsistent_winding_edges = d.inconsistent_winding_edges;
  return h;
}

namespace {
// the face-connected pieces of a mesh (a vertex in no face is no piece): compute's
int face_pieces(const std::vector<std::int32_t>& f, std::int64_t nv) { return nxr::geometry::face_connected_pieces(f, nv); }
bool has_primary(SubjectWriter& sub) {
  return integer(*sub.db().one("SELECT count(*) AS n FROM manifold WHERE subject_id = ? AND type = 'surface' AND is_primary = 1", {sub.id()}), "n") > 0;
}

// WARN about a fatal surface and let the import proceed (register D56); `NXR_STRICT_MESH=1` restores the refusal for a primary surface
void require_healthy(const MeshHealth& h, const std::string& surface, bool primary) {
  if (!h.fatal()) return;
  const std::string detail = h.summary();
  const char* strict = std::getenv("NXR_STRICT_MESH");
  if (!primary || !(strict && std::string(strict) == "1")) {
    std::cerr << "UserWarning: " << (primary ? "primary" : "display") << " surface '" << surface << "' is not a clean manifold (" << detail
              << ") — exported anyway; operators built from this mesh may be wrong until it is repaired upstream.\n";
    return;
  }
  throw Error(code::invalid_argument, "primary surface '" + surface + "' is not a clean manifold: " + detail +
                                          ". geometry-central refuses a non-manifold mesh when it builds the halfedge structure and ABORTS THE PROCESS (SIGABRT) rather than raising, "
                                          "so this store would abort any consumer that builds its halfedge mesh. Repair the surface in Brainstorm (remove the offending faces, then any "
                                          "vertex left isolated, renumbering faces and scouts) and recompute the head model and inverse on the repaired mesh; the converter mirrors "
                                          "anatomy and does not transform it.");
}
}  // namespace

namespace {
// THE SURFACE'S EDGES [E x 2] (tail, tip): the distinct vertex pairs its faces span, each from its lower vertex to its higher, in lexicographic order (the one rule
// of the repository's own tables: nxr::geometry's frames, levels, glue). Stored with the faces as the surface's rank-1 cells, as a complex's are, so a step that reads
// the manifold's named edges reads them (#426); its count is the f-vector's `n_edges`.
std::vector<std::int32_t> surface_edges(const std::vector<std::int32_t>& faces) { return nxr::geometry::distinct_edges(faces); }   // compute's (geometry/mesh_checks.h)
}  // namespace

SurfaceInfo add_surface(SubjectWriter& sub, const SurfaceOptions& opt, const std::vector<double>& vertices, const std::vector<std::int32_t>& faces_in) {
  const std::string& name = opt.name;
  const std::string folder = folder_for("surface", name);
  const std::string path = folder + "/" + name;
  for (const char* table : {"manifold", "field", "operator", "selection"})
    if (sub.find(table, path)) throw Error(code::invalid_argument, name + ": a " + table + " already occupies " + path + " — remove it first");
  std::vector<std::int64_t> flipped;
  const std::vector<std::int32_t> faces = canonicalize_winding(vertices, faces_in, &flipped);
  const MeshHealth health = check_mesh(vertices, faces);  // BEFORE anything is written
  require_healthy(health, name, opt.primary);
  const std::int64_t nv = static_cast<std::int64_t>(vertices.size() / 3), nf = static_cast<std::int64_t>(faces.size() / 3);
  const std::string stamp = now_utc(false);

  ManifoldSpec m;
  m.name = name;
  m.id = opt.id;
  m.path = path;
  m.type = "surface";
  m.n_vertices = nv;
  // its pieces and whether it is closed, MEASURED here (a plan refuses from them, reading no array): the hemispheres named, else the face-connected pieces counted
  m.topology = {"simplicial", 2, opt.hemispheres.empty() ? face_pieces(faces, nv) : static_cast<int>(opt.hemispheres.size()), std::string("ccw-outward"), {{1, path + "/edges"}, {2, path + "/faces"}}};
  m.topology.closed = health.boundary_edges == 0 && health.non_manifold_edges == 0;
  GeometrySpec g;
  g.form = "stored";
  g.cs_key = opt.cs_key;
  g.positions_path = path + "/vertices";
  m.geometry = g;
  Json producer = Json::object();
  producer["mesh_health"] = health.as_attrs();
  if (!flipped.empty()) producer["flipped"] = flipped;
  if (opt.producer) for (auto it = opt.producer->begin(); it != opt.producer->end(); ++it) producer[it.key()] = it.value();
  const std::optional<ManifoldGrid> grid = grid_for("surface", vertices, faces, name, path, producer);   // THE GRID belongs to the manifold: made with it
  const bool primary = opt.primary && folder == folder_for("surface", "cortex") && !has_primary(sub);
  const std::vector<std::int32_t> edges = surface_edges(faces);
  const std::int64_t ne = static_cast<std::int64_t>(edges.size() / 2);
  m.cols.set("n_faces", nf).set("n_edges", ne).set("is_primary", primary ? 1 : 0);   // its f-vector, so an operator on its 1-forms or 2-forms is checked against its counts (#400)
  if (opt.comment) m.cols.set("comment", *opt.comment); else m.cols.null("comment");
  if (opt.source) m.cols.set("source", *opt.source); else m.cols.null("source");
  m.cols.json("producer_json", producer);
  m.extent = extent_of(vertices.data(), nv, 3, faces.data(), nf);
  m.created_utc = stamp;
  m.populate = [&](Store&, const std::string&) {
    sub.write_array(path + "/vertices", view(vertices, {nv, 3}));
    sub.write_array(path + "/edges", view(edges, {ne, 2}));
    sub.write_array(path + "/faces", view(faces, {nf, 3}));
    if (grid) write_grid(sub, path, *grid);
  };
  SurfaceInfo info;
  info.id = sub.manifold(std::move(m));
  const std::string topology_id = text(*sub.db().read("manifold", info.id), "topology_id");

  // THE HEMISPHERES: components of the cortex, each its own simplicial manifold over the union's arrays
  for (std::size_t k = 0; k < opt.hemispheres.size(); ++k) {
    const Hemisphere& h = opt.hemispheres[k];
    std::int64_t inside = 0;
    for (std::int64_t i = 0; i < nf; ++i) {
      bool in = true;
      for (int c = 0; c < 3; ++c) in = in && faces[3 * i + c] >= h.first && faces[3 * i + c] < h.first + h.count;
      inside += in ? 1 : 0;
    }
    ManifoldSpec hm;
    hm.name = name + "_" + std::to_string(k + 1);
    hm.path = path + "_" + std::to_string(k + 1);
    hm.type = "surface";
    hm.n_vertices = h.count;
    hm.topology = {"simplicial", 2, 1, std::nullopt, {{2, path + "/faces"}}};
    GeometrySpec hg;
    hg.form = "stored";
    hg.cs_key = opt.cs_key;
    hg.positions_path = path + "/vertices";
    hm.geometry = hg;
    {   // the component's extent: its own vertices and the faces wholly inside them
      std::vector<std::int32_t> own;
      for (std::int64_t i = 0; i < nf; ++i)
        if (faces[3 * i] >= h.first && faces[3 * i] < h.first + h.count && faces[3 * i + 1] >= h.first && faces[3 * i + 1] < h.first + h.count && faces[3 * i + 2] >= h.first && faces[3 * i + 2] < h.first + h.count)
          own.insert(own.end(), {faces[3 * i], faces[3 * i + 1], faces[3 * i + 2]});
      hm.extent = extent_of(vertices.data() + 3 * h.first, h.count, 3, own.data(), static_cast<std::int64_t>(own.size() / 3), h.first);
    }
    hm.cols.set("n_faces", inside).set("label", h.label).set("component_of_id", info.id).set("component_ordinal", static_cast<std::int64_t>(k)).set("from_index", h.first);
    sub.manifold(std::move(hm));
  }

  // THE SAME MESH ON A SPHERE: a second manifold (different positions are a different metric) of the SAME topology
  const bool has_reg = opt.sphere_cols > 0 && !opt.sphere.empty() && static_cast<std::int64_t>(opt.sphere.size()) == nv * opt.sphere_cols;
  if (has_reg) {
    const std::string sp = path + "_sphere";
    ManifoldSpec sm;
    sm.name = name + "_sphere";
    sm.path = sp;
    sm.type = "surface";
    sm.n_vertices = nv;
    sm.topology_id = topology_id;
    GeometrySpec sg;
    sg.form = "stored";
    sg.cs_key = "freesurfer-sphere";
    sg.positions_path = sp + "/vertices";
    sm.geometry = sg;
    sm.cols.set("n_faces", nf).set("source", opt.sphere_source);
    if (opt.sphere_cols == 3) sm.extent = extent_of(opt.sphere.data(), nv, 3, faces.data(), nf);
    sm.populate = [&, sp](Store&, const std::string&) {
      sub.write_array(sp + "/vertices", view(opt.sphere, {nv, opt.sphere_cols}));
      sub.write_array(sp + "/faces", view(faces, {nf, 3}));
    };
    sub.manifold(std::move(sm));
  }

  // THE PARCELLATIONS ARE ONE SET (O9): each atlas a member partition, its codes the app-wide dictionary's
  if (!opt.atlases.empty()) {
    const std::string set_path = path + "_atlases";
    std::string families;
    for (std::size_t k = 0; k < opt.atlases.size(); ++k) families += (k ? ", " : "") + opt.atlases[k].family;
    selection::Description family;
    family.type = selection::Type::set;
    selection::Placement sp;
    sp.name = set_path.substr(set_path.rfind('/') + 1);
    sp.path = set_path;
    sp.manifold_id = info.id;
    sp.n_members = static_cast<std::int64_t>(opt.atlases.size());
    sp.description = opt.atlases_description ? *opt.atlases_description : "the cortical parcellations \xe2\x80\x94 " + families;
    const std::string set_id = selection::save(sub, family, sp).id;
    for (std::size_t k = 0; k < opt.atlases.size(); ++k) {
      const AtlasMember& a = opt.atlases[k];
      DictionarySpec d;
      d.name = a.family;
      d.scope = "app";
      d.names = a.levels;
      for (const auto& c : a.colors) d.colors.push_back(c);
      const DictionaryResult dr = sub.dictionary(d);
      std::vector<std::int32_t> codes(a.codes.size());
      for (std::size_t i = 0; i < codes.size(); ++i) {
        const auto lvl = static_cast<std::size_t>(a.codes[i]);
        codes[i] = dr.codes.empty() ? a.codes[i] : static_cast<std::int32_t>(dr.codes.at(lvl));
      }
      // an IRREGULAR family (an atlas: regions of arbitrary shape, no levels): a member number per vertex, each member's label (the app dictionary's code) beside it
      selection::Placement mp;
      mp.name = a.family;
      mp.path = set_path + "/" + a.family;
      mp.manifold_id = info.id;
      mp.dictionary_id = dr.id;
      mp.description = a.family + " \xe2\x80\x94 one level per element";
      mp.cols.set("member_of_id", set_id).set("member_ordinal", static_cast<std::int64_t>(k));
      selection::save(sub, selection::set_from_labels(codes), mp);
    }
  }

  info.name = name;
  info.folder = folder;
  info.n_vertices = nv;
  info.n_faces = nf;
  info.registration = has_reg;
  info.hemispheres = static_cast<std::int64_t>(opt.hemispheres.size());
  info.atlases = static_cast<std::int64_t>(opt.atlases.size());
  info.flipped = flipped;
  info.mesh_health = health.as_attrs();
  return info;
}

}  // namespace nxr::io
