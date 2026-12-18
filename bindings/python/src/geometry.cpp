// nxr::geometry for Python: the surface as data. `geometry_surfaceArrays` makes it once (the intrinsic Delaunay triangulation is the expensive step) and
// returns the library's SurfaceArrays as a dict of NumPy arrays; every surface function takes that dict back and rebuilds SurfaceArrays from it. Nothing is
// kept between calls: no handle, no cache. A face: arguments and results converted, the library called, no maths.
//
//   surface = {"positions": float64 [nV, 3], "faces": int32 [nF, 3] (0-based),
//              "triangulation": {"options": {...}, "record": {...}, "mass", "inputEdgeLength", "edgeLength", "signpost", "vertexAngleSum",
//                                "halfedgeVectorInVertex": float64 [n],
//                                "halfedgeNext", "halfedgeVertex", "halfedgeFace", "vertexHalfedge", "faceHalfedge": int64 [n] (geometry-central's ids),
//                                "boundaryLoops": int}}
#include <nanobind/eigen/dense.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "nxr/geometry/frames.h"
#include "nxr/geometry/homology.h"
#include "nxr/geometry/geodesics.h"
#include "nxr/geometry/mesh.h"
#include "nxr/geometry/transport.h"
#include "surface.h"
#include "nxr/formats/geometry.h"
#include "nxr/geometry/lattice.h"
#include "nxr/geometry/surface_measures.h"
#include "nxr/geometry/surface_repair.h"
#include "nxr/geometry/volume_registration.h"

namespace nxrpy {

namespace {

nb::dict surface_arrays(const Array2<double>& vertices, const Array2<int32_t>& faces, bool intrinsic_delaunay, double mollify, double flip_eps,
                        const std::string& surface, const std::string& isolated_vertices) {
  if (vertices.shape(1) != 3 || faces.shape(1) != 3) throw std::invalid_argument("vertices and faces are [n, 3]");
  if (isolated_vertices != "refuse" && isolated_vertices != "drop")
    throw std::invalid_argument("isolated_vertices is 'refuse' or 'drop', not " + isolated_vertices);
  // vertices in no face: each is a point of its own (it counts in b0) and no operator is defined on it. `refuse` (the default) says which; `drop` builds the arrays on the
  // vertices that belong to a face, renumbered, and states what was set aside: `vertexMap` (the input index of each vertex kept) and `isolatedVertices` (the input indices left out)
  const std::vector<std::int32_t> none = nxr::geometry::homology::verticesInNoFace(std::vector<std::int32_t>(faces.data(), faces.data() + faces.shape(0) * 3),
                                                                                      static_cast<std::int64_t>(vertices.shape(0)));
  if (!none.empty() && isolated_vertices == "refuse") {
    std::string first;
    for (std::size_t k = 0; k < none.size() && k < 5; ++k) first += (k ? ", " : "") + std::to_string(none[k]);
    throw std::invalid_argument(std::to_string(none.size()) + " vertices belong to no face (" + first + (none.size() > 5 ? ", ..." : "") +
                                "): pass isolated_vertices='drop' to build the arrays on the others and keep their indices");
  }
  if (!none.empty()) {
    const std::size_t total = vertices.shape(0), kept = total - none.size();
    std::vector<std::int32_t> renumber(total, -1), vertex_map;
    vertex_map.reserve(kept);
    std::vector<bool> isolated(total, false);
    for (const std::int32_t v : none) isolated[static_cast<std::size_t>(v)] = true;
    for (std::size_t v = 0; v < total; ++v)
      if (!isolated[v]) { renumber[v] = static_cast<std::int32_t>(vertex_map.size()); vertex_map.push_back(static_cast<std::int32_t>(v)); }
    std::vector<double> positions(3 * kept);
    for (std::size_t k = 0; k < kept; ++k)
      for (int a = 0; a < 3; ++a) positions[3 * k + static_cast<std::size_t>(a)] = vertices.data()[3 * static_cast<std::size_t>(vertex_map[k]) + static_cast<std::size_t>(a)];
    std::vector<std::int32_t> renumbered(faces.data(), faces.data() + faces.shape(0) * 3);
    for (auto& v : renumbered) v = renumber[static_cast<std::size_t>(v)];
    geom::DelaunayOptions delaunay;
    delaunay.mollify = mollify;
    delaunay.flipEps = flip_eps;
    geom::IntrinsicOptions options = geom::intrinsicOptions(intrinsic_delaunay, delaunay);
    options.surface = surface;
    geom::SurfaceArrays s;
    {
      nb::gil_scoped_release release;
      s = geom::surfaceArrays(positions.data(), static_cast<int>(kept), renumbered.data(), static_cast<int>(faces.shape(0)), options);
    }
    nb::dict out = surface_out(std::move(s));
    out["vertexMap"] = own_array(std::move(vertex_map), {kept});
    std::vector<std::int32_t> left_out = none;
    out["isolatedVertices"] = own_array(std::move(left_out), {none.size()});
    return out;
  }
  geom::DelaunayOptions delaunay;
  delaunay.mollify = mollify;
  delaunay.flipEps = flip_eps;
  geom::IntrinsicOptions options = geom::intrinsicOptions(intrinsic_delaunay, delaunay);
  options.surface = surface;
  geom::SurfaceArrays s;
  {
    nb::gil_scoped_release release;
    s = geom::surfaceArrays(vertices.data(), static_cast<int>(vertices.shape(0)), faces.data(), static_cast<int>(faces.shape(0)), options);
  }
  return surface_out(std::move(s));
}

// the outward unit vertex normals [V, 3] of a mesh (nxr::geometry::vertexNormals: geometry-central's, corner-angle weighted; the intrinsic complex's `normals`,
// whose tangent plane the sharp is in, and the forward models' `normals: corner_angle`)
Eigen::MatrixXd vertex_normals(const Array2<double>& vertices, const Array2<int32_t>& faces) {
  if (vertices.shape(1) != 3 || faces.shape(1) != 3) throw std::invalid_argument("vertices and faces are [n, 3]");
  nb::gil_scoped_release release;
  return nxr::geometry::vertexNormals(vertices.data(), static_cast<int>(vertices.shape(0)), faces.data(), static_cast<int>(faces.shape(0)));
}

nb::dict complex_of(const nb::dict& surface) {
  const geom::SurfaceArrays s = surface_in(surface);
  geom::IntrinsicSurface::Complex c;
  {
    nb::gil_scoped_release release;
    geom::IntrinsicSurface rebuilt(s);
    c = rebuilt.complex();
  }
  nb::dict out;
  out["faces"] = rows_out(std::move(c.faces), 3);
  out["edges"] = rows_out(std::move(c.edges), 2);
  out["faceEdges"] = rows_out(std::move(c.faceEdges), 3);
  out["length"] = vec_out(std::move(c.length));
  out["angle"] = rows_out(std::move(c.angle), 3);
  out["angleSum"] = vec_out(std::move(c.angleSum));
  out["reference"] = vec_out(std::move(c.reference));
  return out;
}

nb::dict mesh_topology(const nb::dict& surface) {
  const geom::SurfaceArrays s = surface_in(surface);
  geom::MeshTopology t;
  {
    nb::gil_scoped_release release;
    t = geom::meshTopology(s);
  }
  auto longs = [](std::vector<long> v) { std::vector<int64_t> o(v.begin(), v.end()); return vec_out(std::move(o)); };
  auto flags = [](const std::vector<char>& v) { std::vector<uint8_t> o(v.begin(), v.end()); return vec_out(std::move(o)); };
  nb::dict out;
  out["nV"] = t.nV; out["nE"] = t.nE; out["nF"] = t.nF; out["nH"] = t.nH; out["nC"] = t.nC;
  out["vertexHalfedge"] = longs(t.vertexHalfedge); out["edgeHalfedge"] = longs(t.edgeHalfedge);
  out["faceHalfedge"] = longs(t.faceHalfedge); out["cornerHalfedge"] = longs(t.cornerHalfedge);
  out["heTwin"] = longs(t.heTwin); out["heNext"] = longs(t.heNext); out["heVertex"] = longs(t.heVertex);
  out["heEdge"] = longs(t.heEdge); out["heFace"] = longs(t.heFace); out["heCorner"] = longs(t.heCorner);
  out["heOrientation"] = flags(t.heOrientation); out["heIsInterior"] = flags(t.heIsInterior);
  return out;
}

int euler_characteristic(const nb::dict& surface) { return geom::eulerCharacteristic(surface_in(surface)); }

template <class Frames>
nb::dict frames_out(const Frames& f) {
  nb::dict out;
  out["e1"] = f.e1; out["e2"] = f.e2; out["normals"] = f.normals;
  return out;
}

nb::dict vertex_frames(const nb::dict& surface) {
  const geom::SurfaceArrays s = surface_in(surface);
  geom::VertexFrames f;
  {
    nb::gil_scoped_release release;
    f = geom::vertexFrames(s);
  }
  return frames_out(f);
}

nb::dict face_frames(const nb::dict& surface) {
  const geom::SurfaceArrays s = surface_in(surface);
  geom::FaceFrames f;
  {
    nb::gil_scoped_release release;
    f = geom::frames(s);
  }
  return frames_out(f);
}

geom::HeatMesh heat_mesh(const std::string& m) {
  if (m == "intrinsic") return geom::HeatMesh::Intrinsic;
  if (m == "input") return geom::HeatMesh::Input;
  throw std::invalid_argument("mesh '" + m + "' is not one of intrinsic, input");
}

Eigen::MatrixXd heat(const nb::dict& surface, const std::vector<std::vector<int>>& source_sets, double t_coef, const std::string& mesh) {
  const geom::SurfaceArrays s = surface_in(surface);
  const geom::HeatMesh hm = heat_mesh(mesh);
  nb::gil_scoped_release release;
  return geom::heat(s, source_sets, t_coef, hm);
}

namespace tr = nxr::geometry::transport;

tr::LogMapStrategy log_map_strategy(const std::string& s) {
  if (s == "affine_local") return tr::LogMapStrategy::AffineLocal;
  if (s == "affine_adaptive") return tr::LogMapStrategy::AffineAdaptive;
  if (s == "vector_heat") return tr::LogMapStrategy::VectorHeat;
  throw std::invalid_argument("strategy '" + s + "' is not one of affine_local, affine_adaptive, vector_heat");
}

// Sources: vertices (`sources`), or points of input faces (`faces` and `barycentrics` [n, 3]); one kind per call.
nb::list log_map(const nb::dict& surface, const std::vector<int>& sources, const std::vector<int>& faces, const Eigen::MatrixXd& barycentrics,
                 const std::string& strategy, double t_coef) {
  const geom::SurfaceArrays s = surface_in(surface);
  const tr::LogMapStrategy st = log_map_strategy(strategy);
  if (!sources.empty() && !faces.empty()) throw std::invalid_argument("logMap: the sources are vertices or face points, not both");
  if (static_cast<size_t>(barycentrics.rows()) != faces.size() || (!faces.empty() && barycentrics.cols() != 3))
    throw std::invalid_argument("logMap: one row of three barycentric weights per face");
  nb::list out;
  if (faces.empty()) {
    std::vector<tr::LogMapResult> rs;
    {
      nb::gil_scoped_release release;
      rs = tr::logMap(s, sources, st, t_coef);   // the batch form: one solver for every source
    }
    for (auto& r : rs) {
      nb::dict d;
      d["logCoords"] = std::move(r.logCoords);
      d["sourceE1"] = Eigen::VectorXd(r.sourceE1);
      d["sourceE2"] = Eigen::VectorXd(r.sourceE2);
      out.append(d);
    }
    return out;
  }
  std::vector<tr::FacePoint> pts(faces.size());
  for (size_t i = 0; i < faces.size(); ++i) {
    pts[i].face = faces[i];
    for (int k = 0; k < 3; ++k) pts[i].barycentric[k] = barycentrics(static_cast<Eigen::Index>(i), k);
  }
  std::vector<tr::FaceLogMapResult> rs;
  {
    nb::gil_scoped_release release;
    rs = tr::logMap(s, pts, st, t_coef);
  }
  for (auto& r : rs) {
    nb::dict d;
    d["logCoords"] = std::move(r.logCoords);
    d["sourceE1"] = Eigen::VectorXd(r.sourceE1);
    d["sourceE2"] = Eigen::VectorXd(r.sourceE2);
    d["sourceNormal"] = Eigen::VectorXd(r.sourceNormal);
    d["sourcePoint"] = Eigen::VectorXd(r.sourcePoint);
    out.append(d);
  }
  return out;
}


// ── volumes and surface measures (nxr/geometry/lattice.h, volume_registration.h, surface_measures.h) ──
std::array<std::int64_t, 3> counts3(const std::vector<std::int64_t>& c) {
  if (c.size() != 3) throw std::invalid_argument("a lattice has three counts");
  return {c[0], c[1], c[2]};
}
std::vector<double> flat(const Array1<double>& a) { return std::vector<double>(a.data(), a.data() + a.shape(0)); }
std::vector<double> flat(const Array2<double>& a) { return std::vector<double>(a.data(), a.data() + a.shape(0) * a.shape(1)); }
std::vector<std::int32_t> flat(const Array2<int32_t>& a) { return std::vector<std::int32_t>(a.data(), a.data() + a.shape(0) * a.shape(1)); }
std::array<double, 16> affine16(const Array2<double>& a) {
  if (a.shape(0) != 4 || a.shape(1) != 4) throw std::invalid_argument("an affine is [4, 4]");
  std::array<double, 16> m{};
  std::copy(a.data(), a.data() + 16, m.begin());
  return m;
}
nb::object affine_out(const std::array<double, 16>& m) { return own_array(std::vector<double>(m.begin(), m.end()), {4, 4}); }
namespace la = nxr::geometry::lattice;
la::Interpolation interpolation_of(const std::string& s) {
  if (s == "trilinear") return la::Interpolation::trilinear;
  if (s == "nearest") return la::Interpolation::nearest;
  throw std::invalid_argument("interpolation is trilinear or nearest, not " + s);
}
la::Outside outside_of(const std::string& s) {
  if (s == "border") return la::Outside::border;
  if (s == "fill") return la::Outside::fill;
  throw std::invalid_argument("outside is border or fill, not " + s);
}

nb::object lattice_sample(const Array1<double>& values, const std::vector<std::int64_t>& counts, const Array2<double>& points, const std::string& interpolation,
                          const std::string& outside, double fill) {
  if (points.shape(1) != 3) throw std::invalid_argument("points are [m, 3]");
  std::vector<double> out;
  { nb::gil_scoped_release release; out = la::sample(flat(values), counts3(counts), flat(points), interpolation_of(interpolation), outside_of(outside), fill); }
  return own_array(std::move(out), {out.size()});
}

nb::object lattice_resample(const Array1<double>& values, const std::vector<std::int64_t>& counts, const std::vector<std::int64_t>& target, const Array2<double>& target_to_source,
                            const std::string& interpolation, const std::string& outside, double fill) {
  const auto m = counts3(target);
  std::vector<double> out;
  { nb::gil_scoped_release release; out = la::resample(flat(values), counts3(counts), m, affine16(target_to_source), interpolation_of(interpolation), outside_of(outside), fill); }
  return own_array(std::move(out), {static_cast<size_t>(m[0]), static_cast<size_t>(m[1]), static_cast<size_t>(m[2])});
}

nb::object lattice_head(const Array1<double>& values, const std::vector<std::int64_t>& counts, double level) {
  const auto c = counts3(counts);
  std::vector<bool> head;
  { nb::gil_scoped_release release; head = la::head(flat(values), c, level); }
  std::vector<std::uint8_t> out(head.begin(), head.end());
  return own_array(std::move(out), {static_cast<size_t>(c[0]), static_cast<size_t>(c[1]), static_cast<size_t>(c[2])});
}

nb::dict register_affine(const Array1<double>& moving, const std::vector<std::int64_t>& moving_counts, const Array2<double>& moving_to_mm, const Array1<double>& templ,
                         const std::vector<std::int64_t>& template_counts, const Array2<double>& template_to_mm, const Array1<std::uint8_t>& brain,
                         const std::vector<int>& levels, const std::vector<int>& iterations, double learning_rate, double foreground,
                         const std::vector<double>& start_pitches, const std::vector<double>& start_rises, double head_level, double max_cut) {
  nxr::geometry::Volume m{flat(moving), counts3(moving_counts), affine16(moving_to_mm)}, t{flat(templ), counts3(template_counts), affine16(template_to_mm)};
  std::vector<bool> b(brain.data(), brain.data() + brain.shape(0));
  nxr::geometry::AffineOptions o;
  o.levels = levels; o.iterations = iterations; o.learning_rate = learning_rate; o.foreground = foreground;
  o.start_pitches = start_pitches; o.start_rises = start_rises; o.head_level = head_level; o.max_cut = max_cut;
  nxr::geometry::AffineResult r;
  { nb::gil_scoped_release release; r = nxr::geometry::registerAffine(m, t, b, o); }
  nb::dict out;
  out["template_to_moving"] = affine_out(r.template_to_moving);
  out["loss"] = r.loss; out["start_pitch"] = r.start_pitch; out["start_rise"] = r.start_rise; out["cut_fraction"] = r.cut_fraction;
  return out;
}

nb::object sample_millimetres(const Array1<double>& values, const std::vector<std::int64_t>& counts, const Array2<double>& voxel_to_mm, const Array2<double>& points,
                              const std::string& interpolation, const std::string& outside, double fill) {
  if (points.shape(1) != 3) throw std::invalid_argument("points are [m, 3]");
  std::vector<double> out;
  {
    nb::gil_scoped_release release;
    out = la::sampleMillimetres(flat(values), counts3(counts), affine16(voxel_to_mm), flat(points), interpolation_of(interpolation), outside_of(outside), fill);
  }
  return own_array(std::move(out), {out.size()});
}

nb::dict sample_with_gradient(const Array1<double>& values, const std::vector<std::int64_t>& counts, const Array2<double>& voxel_to_mm, const Array2<double>& points,
                              const std::string& outside, double fill) {
  if (points.shape(1) != 3) throw std::invalid_argument("points are [m, 3]");
  la::ValuesAndGradient r;
  { nb::gil_scoped_release release; r = la::sampleWithGradient(flat(values), counts3(counts), affine16(voxel_to_mm), flat(points), outside_of(outside), fill); }
  nb::dict out;
  const size_t m = r.values.size();
  out["values"] = own_array(std::move(r.values), {m});
  out["gradient"] = own_array(std::move(r.gradient), {m, 3});
  return out;
}

namespace hom = nxr::geometry::homology;
nb::dict homology_out(const hom::Betti& betti, const std::string& method) {
  nb::dict out;
  out["betti"] = own_array(std::vector<std::int64_t>(betti.begin(), betti.end()), {betti.size()});
  out["euler_characteristic"] = hom::eulerCharacteristicOf(betti);
  out["method"] = method;
  return out;
}

// the Betti numbers of a triangle mesh given by its faces over `n_vertices` (a vertex in no face is a point of its own and counts in b0), by the library's route
nb::dict homology_of_triangles(const Array2<int32_t>& faces, std::int64_t n_vertices) {
  if (faces.shape(1) != 3) throw std::invalid_argument("faces are [n, 3]");
  hom::Homology h;
  { nb::gil_scoped_release release; h = hom::bettiOfTriangleMesh(flat(faces), n_vertices); }
  return homology_out(h.betti, h.method);
}

// a binary mask of a lattice as the closed cubes of its voxels
nb::dict homology_of_mask(const Array1<std::uint8_t>& mask, const std::vector<std::int64_t>& counts) {
  const auto c = counts3(counts);
  hom::Betti betti;
  {
    nb::gil_scoped_release release;
    betti = hom::bettiOfVoxelMask(std::vector<std::uint8_t>(mask.data(), mask.data() + mask.shape(0)), c);
  }
  return homology_out(betti, "voxel set");
}

namespace sm = nxr::geometry::surface_measures;
void check3(const Array2<double>& a, const Array2<int32_t>& f) {
  if (a.shape(1) != 3 || f.shape(1) != 3) throw std::invalid_argument("positions and faces are [n, 3]");
}

nb::object signed_distance_grid(const Array2<double>& positions, const Array2<int32_t>& faces, const std::vector<std::int64_t>& counts, const Array2<double>& voxel_to_mm,
                                std::int64_t batch) {
  check3(positions, faces);
  const auto c = counts3(counts);
  std::vector<double> out;
  { nb::gil_scoped_release release; out = sm::signedDistanceGrid(flat(positions), flat(faces), c, affine16(voxel_to_mm), batch); }
  return own_array(std::move(out), {static_cast<size_t>(c[0]), static_cast<size_t>(c[1]), static_cast<size_t>(c[2])});
}

nb::dict closest_points(const Array2<double>& positions, const Array2<int32_t>& faces, const Array2<double>& query) {
  check3(positions, faces);
  if (query.shape(1) != 3) throw std::invalid_argument("query points are [m, 3]");
  sm::Closest c;
  { nb::gil_scoped_release release; c = sm::closestPoints(flat(positions), flat(faces), flat(query)); }
  const size_t m = c.distance.size();
  nb::dict out;
  out["distance"] = own_array(std::move(c.distance), {m});
  out["point"] = own_array(std::move(c.point), {m, 3});
  out["face"] = own_array(std::move(c.face), {m});
  out["normal"] = own_array(std::move(c.normal), {m, 3});
  return out;
}

nb::object thickness_of(const Array2<double>& white, const Array2<double>& pial, const Array2<int32_t>& faces, double cap) {
  check3(white, faces);
  check3(pial, faces);
  std::vector<double> t;
  { nb::gil_scoped_release release; t = sm::thickness(flat(white), flat(pial), flat(faces), cap); }
  return own_array(std::move(t), {t.size()});
}

nb::object outside_of_surface(const Array2<double>& points, const Array2<double>& positions, const Array2<int32_t>& faces) {
  check3(positions, faces);
  std::vector<std::uint8_t> o;
  { nb::gil_scoped_release release; o = sm::outside(flat(points), flat(positions), flat(faces)); }
  return own_array(std::move(o), {o.size()});
}

nb::object self_intersections(const Array2<double>& positions, const Array2<int32_t>& faces) {
  check3(positions, faces);
  std::vector<std::uint8_t> o;
  { nb::gil_scoped_release release; o = sm::selfIntersections(flat(positions), flat(faces)); }
  return own_array(std::move(o), {o.size()});
}

nb::dict surface_distance(const Array2<double>& a, const Array2<int32_t>& af, const Array2<double>& b, const Array2<int32_t>& bf, std::int64_t points, std::uint64_t seed) {
  check3(a, af);
  check3(b, bf);
  sm::SurfaceDistance d;
  { nb::gil_scoped_release release; d = sm::surfaceDistance(flat(a), flat(af), flat(b), flat(bf), points, seed); }
  nb::dict out;
  out["assd"] = d.assd;
  out["hd90"] = d.hd90;
  return out;
}

namespace sr = nxr::geometry::surface_repair;
nb::dict remove_self_intersections(const Array2<double>& positions, const Array2<int32_t>& faces, std::int64_t max_rounds) {
  check3(positions, faces);
  sr::Untangled u;
  { nb::gil_scoped_release release; u = sr::removeSelfIntersections(flat(positions), flat(faces), max_rounds); }
  const size_t n = u.positions.size() / 3;
  nb::dict out;
  out["positions"] = own_array(std::move(u.positions), {n, 3});
  out["rounds"] = u.rounds;
  out["crossing_before"] = u.crossingBefore;
  out["crossing_after"] = u.crossingAfter;
  out["moved"] = u.moved;
  return out;
}

nb::dict repair_white_pial(const Array2<double>& white, const Array2<double>& pial, const Array2<int32_t>& faces, double gap, std::int64_t max_rounds,
                           std::int64_t max_passes, const std::vector<double>& smoothing_times, std::int64_t smoothing_rings) {
  check3(white, faces);
  check3(pial, faces);
  sr::Smoothing smoothing;
  smoothing.times = smoothing_times;
  smoothing.rings = smoothing_rings;
  sr::RepairedPair r;
  { nb::gil_scoped_release release; r = sr::repairWhitePial(flat(white), flat(pial), flat(faces), gap, max_rounds, max_passes, smoothing); }
  const size_t n = r.white.size() / 3;
  nb::list passes;
  for (const auto& p : r.passes) {
    nb::dict d;
    d["white_crossing"] = p.whiteCrossing;
    d["pial_crossing"] = p.pialCrossing;
    d["white_outside"] = p.whiteOutside;
    d["pial_inside"] = p.pialInside;
    passes.append(d);
  }
  nb::dict out;
  out["white"] = own_array(std::move(r.white), {n, 3});
  out["pial"] = own_array(std::move(r.pial), {n, 3});
  out["passes"] = passes;
  out["white_crossing_after"] = r.whiteCrossingAfter;
  out["pial_crossing_after"] = r.pialCrossingAfter;
  out["white_outside_after"] = r.whiteOutsideAfter;
  out["pial_inside_after"] = r.pialInsideAfter;
  out["white_pial_crossing_before"] = r.betweenCrossingBefore;
  out["white_pial_crossing_after"] = r.betweenCrossingAfter;
  out["smoothing_time"] = r.smoothingTime;
  out["smoothed_vertices"] = r.smoothedVertices;
  return out;
}

nb::object scs_from_landmarks(const std::vector<double>& nas, const std::vector<double>& lpa, const std::vector<double>& rpa) {
  if (nas.size() != 3 || lpa.size() != 3 || rpa.size() != 3) throw std::invalid_argument("each landmark is three coordinates");
  const auto m = nxr::formats::geom::scs_from_landmarks({nas[0], nas[1], nas[2]}, {lpa[0], lpa[1], lpa[2]}, {rpa[0], rpa[1], rpa[2]});
  return affine_out(m);
}

}  // namespace

void bind_geometry(nb::module_& m) {
  using nb::arg;
  m.def("geometry_surfaceArrays", &surface_arrays, arg("vertices"), arg("faces"), arg("intrinsic_delaunay"), arg("mollify"), arg("flip_eps"), arg("surface"), arg("isolated_vertices"));
  m.def("geometry_complex", &complex_of, arg("surface"));
  m.def("geometry_meshTopology", &mesh_topology, arg("surface"));
  m.def("geometry_eulerCharacteristic", &euler_characteristic, arg("surface"));
  m.def("geometry_vertexFrames", &vertex_frames, arg("surface"));
  m.def("geometry_vertexNormals", &vertex_normals, arg("vertices"), arg("faces"));
  m.def("geometry_frames", &face_frames, arg("surface"));
  m.def("geometry_logMap", &log_map, arg("surface"), arg("sources"), arg("faces"), arg("barycentrics"), arg("strategy"), arg("t_coef"));
  m.def("geometry_heat", &heat, arg("surface"), arg("source_sets"), arg("t_coef"), arg("mesh"));
  m.def("geometry_sample", &lattice_sample, arg("values"), arg("counts"), arg("points"), arg("interpolation"), arg("outside"), arg("fill"));
  m.def("geometry_resample", &lattice_resample, arg("values"), arg("counts"), arg("target_counts"), arg("target_to_source"), arg("interpolation"), arg("outside"), arg("fill"));
  m.def("geometry_head", &lattice_head, arg("values"), arg("counts"), arg("level"));
  m.def("geometry_registerAffine", &register_affine, arg("moving"), arg("moving_counts"), arg("moving_to_mm"), arg("template"), arg("template_counts"),
        arg("template_to_mm"), arg("brain"), arg("levels"), arg("iterations"), arg("learning_rate"), arg("foreground"), arg("start_pitches"), arg("start_rises"),
        arg("head_level"), arg("max_cut"));
  m.def("geometry_closestPoints", &closest_points, arg("positions"), arg("faces"), arg("query"));
  m.def("geometry_thickness", &thickness_of, arg("white"), arg("pial"), arg("faces"), arg("cap"));
  m.def("geometry_outside", &outside_of_surface, arg("points"), arg("positions"), arg("faces"));
  m.def("geometry_selfIntersections", &self_intersections, arg("positions"), arg("faces"));
  m.def("geometry_surfaceDistance", &surface_distance, arg("a_positions"), arg("a_faces"), arg("b_positions"), arg("b_faces"), arg("points"), arg("seed"));
  m.def("geometry_removeSelfIntersections", &remove_self_intersections, arg("positions"), arg("faces"), arg("max_rounds"));
  m.def("geometry_repairWhitePial", &repair_white_pial, arg("white"), arg("pial"), arg("faces"), arg("gap"), arg("max_rounds"), arg("max_passes"), arg("smoothing_times"),
        arg("smoothing_rings"));
  m.def("geometry_sampleMillimetres", &sample_millimetres, arg("values"), arg("counts"), arg("voxel_to_mm"), arg("points"), arg("interpolation"), arg("outside"), arg("fill"));
  m.def("geometry_sampleWithGradient", &sample_with_gradient, arg("values"), arg("counts"), arg("voxel_to_mm"), arg("points"), arg("outside"), arg("fill"));
  m.def("geometry_bettiOfTriangleMesh", &homology_of_triangles, arg("faces"), arg("n_vertices"));
  m.def("geometry_bettiOfVoxelMask", &homology_of_mask, arg("mask"), arg("counts"));
  m.def("geometry_signedDistanceGrid", &signed_distance_grid, arg("positions"), arg("faces"), arg("counts"), arg("voxel_to_mm"), arg("batch"));
  m.def("geometry_scsFromLandmarks", &scs_from_landmarks, arg("nas"), arg("lpa"), arg("rpa"));
}

}  // namespace nxrpy
