// A stored manifold's Betti numbers (nxr/io/classes/manifold_homology.h).
#include "nxr/io/classes/manifold_homology.h"

#include <cstring>
#include <stdexcept>
#include <string>

#include "nxr/core/kunneth.h"
#include "nxr/geometry/homology.h"
#include "nxr/io/errors.h"

namespace nxr::io::classes {

namespace {

using Betti = geometry::homology::Betti;

// an array's values, read whole once: 32-bit (int32 or int64) or 64-bit (the same) integers
std::vector<std::int32_t> ints_of(const ArraySource& src) {
  const auto bytes = src.read();
  std::vector<std::int32_t> out(static_cast<std::size_t>(src.size()));
  const std::string dt = src.dtype();
  for (std::size_t k = 0; k < out.size(); ++k) {
    if (dt == "int32") std::memcpy(&out[k], bytes.data() + 4 * k, 4);
    else if (dt == "int64") { std::int64_t v; std::memcpy(&v, bytes.data() + 8 * k, 8); out[k] = static_cast<std::int32_t>(v); }
    else if (dt == "float64") { double v; std::memcpy(&v, bytes.data() + 8 * k, 8); out[k] = static_cast<std::int32_t>(v); }
    else if (dt == "float32") { float v; std::memcpy(&v, bytes.data() + 4 * k, 4); out[k] = static_cast<std::int32_t>(v); }
    else throw std::invalid_argument("indices of dtype " + dt + " where int32, int64, float32 or float64 are read");
  }
  return out;
}
std::vector<std::int64_t> int64s_of(const ArraySource& src) {
  const auto bytes = src.read();
  std::vector<std::int64_t> out(static_cast<std::size_t>(src.size()));
  const std::string dt = src.dtype();
  for (std::size_t k = 0; k < out.size(); ++k) {
    if (dt == "int64") std::memcpy(&out[k], bytes.data() + 8 * k, 8);
    else if (dt == "int32") { std::int32_t v; std::memcpy(&v, bytes.data() + 4 * k, 4); out[k] = v; }
    else throw std::invalid_argument("indices of dtype " + dt + " where int32 or int64 are read");
  }
  return out;
}

std::shared_ptr<const ArraySource> array_if(const std::shared_ptr<Manifold>& manifold, const char* name) {
  try {
    return manifold->array(name);
  } catch (const io::Error&) {
    return nullptr;   // no such array
  }
}

Betti homology_of(const std::shared_ptr<Manifold>& manifold, const std::shared_ptr<Operator>& boundary) {
  const std::string who = "homology: '" + manifold->name() + "'";
  if (const Json rows = manifold->property("betti"); rows.is_array()) return rows.get<Betti>();
  if (const auto by = manifold->made_by()) {
    if (boundary) throw std::invalid_argument(who + " is a product: its factors' numbers are multiplied, no boundary operator is read");
    std::vector<Betti> factors;
    for (const auto& f : by->of) factors.push_back(homology_of(f, nullptr));
    return nxr::core::kunneth(factors);
  }
  geometry::homology::TopologyArrays topology;
  const auto kind = manifold->kind();
  if (!kind) throw std::invalid_argument(who + " states no kind");
  topology.kind = *kind;
  const Json n_vertices = manifold->property("n_vertices");
  if (!n_vertices.is_number_integer()) throw std::invalid_argument(who + " does not record its count of vertices");
  topology.nVertices = n_vertices.get<std::int64_t>();
  try {
    if (*kind == "volume" && is_lattice_volume(*manifold)) {
      const Json shape = manifold->property("shape");
      if (!shape.is_array() || shape.size() != 3) throw std::invalid_argument(who + " (a volume) states no shape");
      topology.regularLattice = true;
    } else if (*kind == "surface") {
      topology.intrinsic = manifold->property("intrinsic") == Json(true);
      if (const auto edges = array_if(manifold, "edges")) topology.edges = ints_of(*edges);
      if (const auto faces = array_if(manifold, "faces")) topology.faces = ints_of(*faces);
      topology.faceCount = manifold->cells(2).value_or(-1);
      if (boundary) {
        const Related from_related = boundary->relation("from_manifold"), to_related = boundary->relation("to_manifold");
        const auto from = std::get_if<std::shared_ptr<Manifold>>(&from_related);
        const auto to = std::get_if<std::shared_ptr<Manifold>>(&to_related);
        if (!from || !to || !*from || !*to || (*from)->id() != manifold->id() || (*to)->id() != manifold->id())
          throw std::invalid_argument(who + ": `boundary` (" + boundary->name() + ") is not an operator on it");
        const auto indptr = boundary->array("indptr"), indices = boundary->array("indices");
        if (!indptr || !indices) throw std::invalid_argument(who + ": `boundary` (" + boundary->name() + ") is not a sparse operator of cells 1 to cells 2");
        geometry::homology::TopologyArrays::Boundary b;
        b.pointer = int64s_of(*indptr);
        b.indices = ints_of(*indices);
        b.rows = boundary->property("n_rows").is_number_integer() ? boundary->property("n_rows").get<std::int64_t>() : -1;
        b.columns = boundary->property("n_cols").is_number_integer() ? boundary->property("n_cols").get<std::int64_t>() : -1;
        topology.boundary = std::move(b);
      }
    } else if (*kind == "volume") {
      if (boundary) throw std::invalid_argument(who + " (" + *kind + ") takes no boundary operator");
      if (const auto volumes = array_if(manifold, "volumes")) topology.volumes = ints_of(*volumes);
    } else if (*kind == "graph") {
      if (boundary) throw std::invalid_argument(who + " (" + *kind + ") takes no boundary operator");
      if (const auto edges = array_if(manifold, "edges")) topology.edges = ints_of(*edges);
    } else if (boundary) {
      throw std::invalid_argument(who + " (" + *kind + ") takes no boundary operator");
    }
  } catch (const std::invalid_argument& e) {
    const std::string why = e.what();
    throw std::invalid_argument(why.rfind("homology:", 0) == 0 && why.find(who) == std::string::npos ? who + ": " + why.substr(10) : why);
  }
  return geometry::homology::bettiOfTopology(topology, who);
}

}  // namespace

std::vector<std::int64_t> betti_of(const std::shared_ptr<Manifold>& manifold, const std::shared_ptr<Operator>& boundary) { return homology_of(manifold, boundary); }

std::optional<std::vector<std::int64_t>> betti_if_found(const std::shared_ptr<Manifold>& manifold) {
  try {
    return homology_of(manifold, nullptr);
  } catch (const std::invalid_argument&) {
    return std::nullopt;   // no homology claimed
  }
}

void keep_homology_if_found(const std::shared_ptr<Manifold>& manifold) {
  if (!manifold->property("betti").is_null()) return;
  if (const auto betti = betti_if_found(manifold)) manifold->keep_homology(*betti);
}

}  // namespace nxr::io::classes
