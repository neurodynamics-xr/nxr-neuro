// A SURFACE PLACED FROM A POSITIONS FIELD (the face `restrict_to_mesh` on the generic route, compute/src/geometry/surface_operation_implementations.cpp; L-M14, a restriction to a block of rows). Synthetic only.
// A package holds four meshes of four vertices each and one manifold of their sixteen vertices, whose blocks the package states OUT OF the meshes' name order
// (mesh_d, mesh_b, mesh_a, mesh_c), and a positions field [16 x 3] in mm on that manifold, each block's rows its mesh's positions moved by a known offset. For every
// mesh the operation gives a surface whose positions are exactly the field's rows of its block, whose faces are the mesh's own, whose frame is the manifold's and whose unit
// is the field's. Refused: a mesh the package states no block for, a field with no unit, a field that is not [vertices x 3], an object that is not a surface.
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>

#include "nxr/io/array_writer.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/templates.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
namespace fs = std::filesystem;
using Json = nxr::io::Json;
using namespace nxr::session;
using namespace nxr::io;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
const char* kMeshes[] = {"mesh_a", "mesh_b", "mesh_c", "mesh_d", "mesh_e"};   // mesh_e: a surface of the package with no block
const std::vector<std::string> kOrder = {"mesh_d", "mesh_b", "mesh_a", "mesh_c"};   // the blocks, out of name order
const std::int64_t kN = 4;

// a mesh's own positions: a unit square lifted by its index (so no two meshes share positions)
std::vector<double> square(int index) { const double z = index; return {0, 0, z, 1, 0, z, 1, 1, z, 0, 1, z}; }
const std::vector<std::int32_t> kFaces = {0, 1, 2, 0, 2, 3};
int index_of(const std::string& mesh) { return mesh.back() - 'a'; }

std::vector<double> doubles(const cl::ArraySource& s) {
  const auto b = s.read();
  std::vector<double> v(b.size() / sizeof(double));
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}
std::vector<std::int32_t> ints(const cl::ArraySource& s) {
  const auto b = s.read();
  std::vector<std::int32_t> v(b.size() / sizeof(std::int32_t));
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}

fs::path make_package(const fs::path& at) {
  CreatePackageOptions po;
  po.home_dataset = "models-work";
  po.subject.kind = "model";
  DatasetWriter w = create_package(at, "blocks", po);
  static std::vector<std::vector<double>> squares;
  static std::vector<double> model, placed, flat;
  squares.clear();
  for (int k = 0; k < 5; ++k) squares.push_back(square(k));
  {
    SubjectWriter sub = SubjectWriter::open(w, "blocks");
    for (int k = 0; k < 5; ++k) {
      const std::string mesh = kMeshes[k], path = "source/" + mesh;
      ManifoldSpec t;
      t.name = mesh; t.path = path; t.type = "surface"; t.n_vertices = kN;
      t.topology = {"simplicial", 2, 1, std::string("ccw-outward"), {{2, path + "/faces"}}};
      GeometrySpec g; g.form = "stored"; g.cs_key = "scs"; g.positions_path = path + "/vertices";
      t.geometry = g;
      t.populate = [&sub, path, k](Store&, const std::string&) { sub.write_array(path + "/vertices", view(squares[k], {kN, 3})); sub.write_array(path + "/faces", view(kFaces, {2, 3})); };
      sub.manifold(t);
    }
    // the model's manifold: the four blocks' vertices in the stated order, its faces each block's own moved to its rows
    model.clear(); placed.clear(); flat.clear();
    std::vector<std::int32_t> faces;
    for (std::size_t b = 0; b < kOrder.size(); ++b) {
      const auto own = squares[index_of(kOrder[b])];
      model.insert(model.end(), own.begin(), own.end());
      for (std::size_t c = 0; c < own.size(); ++c) placed.push_back(own[c] + 10.0 * (b + 1));   // the placed positions: each block moved by its own offset
      for (const auto f : kFaces) faces.push_back(f + static_cast<std::int32_t>(kN * b));
    }
    static std::vector<std::int32_t> model_faces;
    model_faces = faces;
    ManifoldSpec m;
    m.name = "model"; m.path = "source/model"; m.type = "surface"; m.n_vertices = kN * 4;
    m.topology = {"simplicial", 2, 4, std::string("ccw-outward"), {{2, "source/model/faces"}}};
    GeometrySpec mg; mg.form = "stored"; mg.cs_key = "scs"; mg.positions_path = "source/model/vertices";
    m.geometry = mg;
    m.populate = [&sub](Store&, const std::string&) { sub.write_array("source/model/vertices", view(model, {16, 3})); sub.write_array("source/model/faces", view(model_faces, {8, 3})); };
    const std::string manifold = sub.manifold(m);
    FieldSpec fs; fs.name = "placed"; fs.path = "source/placed"; fs.kind = "map"; fs.value_type = "vector3"; fs.manifold_id = manifold; fs.data = view(placed, {16, 3});
    fs.cols.set("unit", "mm");
    sub.field(fs);
    FieldSpec bare; bare.name = "unitless"; bare.path = "source/unitless"; bare.kind = "map"; bare.value_type = "vector3"; bare.manifold_id = manifold; bare.data = view(placed, {16, 3});
    sub.field(bare);
    for (int k = 0; k < 16; ++k) flat.push_back(k);
    FieldSpec scalar; scalar.name = "scalar"; scalar.path = "source/scalar"; scalar.kind = "map"; scalar.manifold_id = manifold; scalar.data = view(flat, {16});
    scalar.cols.set("unit", "mm");
    sub.field(scalar);
    sub.complete();
  }
  w.close();
  std::vector<VertexBlock> blocks;
  for (std::size_t b = 0; b < kOrder.size(); ++b) blocks.push_back({kOrder[b], static_cast<std::int64_t>(kN * b), kN});
  record_vertex_blocks(at, "model", blocks);
  return at;
}
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_restrict_to_mesh_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const fs::path package = make_package(root / "blocks.nxr.zarr");

  Session session;
  const Operation opened = session.run("open_subject", {{"dataset", package.string()}, {"subject", "blocks"}});
  CHECK(opened.applied());
  if (!opened.applied()) { std::printf("  %s\n", opened.result.c_str()); std::printf("FAILED: %d\n", ++failures); return 1; }
  const auto subject = cl::Dataset::open(package)->subject("blocks");
  const auto placed = subject->field("placed");
  const auto all = doubles(*placed->array("values"));

  for (int k = 0; k < 4; ++k) {
    const auto mesh = subject->manifold(kMeshes[k]);
    const Operation op = session.run("restrict_to_mesh", {{"positions", placed->id()}, {"mesh", mesh->id()}});
    CHECK(op.applied());
    if (!op.applied()) { std::printf("  %s: %s\n", kMeshes[k], op.result.c_str()); continue; }
    const auto surface = std::dynamic_pointer_cast<cl::Manifold>(session.object(op.arguments["made"]["surface"].get<std::string>()));
    CHECK(surface && surface->kind() == std::optional<std::string>("surface"));
    if (!surface) continue;
    const std::int64_t block = std::find(kOrder.begin(), kOrder.end(), std::string(kMeshes[k])) - kOrder.begin();
    const auto got = doubles(*surface->array("positions"));
    CHECK(surface->array("positions")->shape() == std::vector<std::int64_t>({kN, 3}));
    bool same = got.size() == static_cast<std::size_t>(3 * kN);
    for (std::size_t c = 0; same && c < got.size(); ++c) same = got[c] == all[static_cast<std::size_t>(3 * kN * block) + c];
    CHECK(same);   // the field's rows of the mesh's block, exactly
    CHECK(ints(*surface->array("faces")) == kFaces);   // the mesh's own faces
    const Json cs = surface->property("coordinate_system");
    const Json frame = mesh->property("coordinate_system");
    CHECK(cs.is_object() && cs.value("unit", "") == "mm" && frame.is_object() && cs.value("name", "") == frame.value("name", "?"));
    if (k == 0) std::printf("  placed %s from block %lld: frame %s\n", kMeshes[k], static_cast<long long>(block), cs.dump().c_str());
    // the same operation again: the same id (the derivation of the same inputs)
    const Operation again = session.run("restrict_to_mesh", {{"positions", placed->id()}, {"mesh", mesh->id()}});
    CHECK(again.applied() && again.arguments["made"]["surface"] == op.arguments["made"]["surface"]);
  }

  const auto refused = [&](const Json& a, const char* part) {
    const Operation op = session.run("restrict_to_mesh", a);
    const bool ok = !op.applied() && op.result.find(part) != std::string::npos;
    if (!ok) std::printf("  expected a refusal with \"%s\": %s\n", part, op.result.c_str());
    return ok;
  };
  CHECK(refused({{"positions", placed->id()}, {"mesh", subject->manifold("mesh_e")->id()}}, "no block"));
  CHECK(refused({{"positions", subject->field("unitless")->id()}, {"mesh", subject->manifold("mesh_a")->id()}}, "no unit"));
  CHECK(refused({{"positions", subject->field("scalar")->id()}, {"mesh", subject->manifold("mesh_a")->id()}}, "[vertices x 3]"));
  CHECK(refused({{"positions", placed->id()}, {"mesh", placed->id()}}, "surface"));

  std::printf(failures ? "FAILED: %d\n" : "ok\n", failures);
  return failures ? 1 : 0;
}
