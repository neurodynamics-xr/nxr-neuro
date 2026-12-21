// A stored manifold's Betti numbers (nxr/io/classes/manifold_homology.h).
#include "nxr/io/classes/manifold_homology.h"

#include <algorithm>
#include <array>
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

std::vector<std::int64_t> betti_of_mask(const std::shared_ptr<Field>& field, double threshold) {
  const std::string op = "homology: ";
  if (!field) throw std::invalid_argument(op + "`field` is a field on a volume");
  const Related related = field->relation("manifold");
  const auto on = std::get_if<std::shared_ptr<Manifold>>(&related);
  if (!on || !*on || !is_lattice_volume(**on))
    throw std::invalid_argument(op + "`field` (" + field->name() + ") lies on " + (on && *on ? "'" + (*on)->name() + "', which is no volume" : std::string("no volume")));
  const Json shape = (*on)->property("shape");
  if (!shape.is_array() || shape.size() != 3) throw std::invalid_argument(op + "the volume '" + (*on)->name() + "' states no shape");
  const std::array<std::int64_t, 3> counts{shape[0].get<std::int64_t>(), shape[1].get<std::int64_t>(), shape[2].get<std::int64_t>()};
  const std::int64_t cells = counts[0] * counts[1] * counts[2];
  const auto values = field->array("values");
  if (!values || values->size() != cells)
    throw std::invalid_argument(op + "`field` (" + field->name() + ") has " + std::to_string(values ? values->size() : 0) + " values, one channel on the " + std::to_string(cells) + " voxels is read");
  const auto extent = values->shape();
  std::vector<std::uint8_t> mask;
  mask.reserve(static_cast<std::size_t>(cells));
  const std::int64_t per_row = extent.empty() ? 1 : std::max<std::int64_t>(1, cells / std::max<std::int64_t>(1, extent.front()));
  const std::int64_t rows_per_slab = std::max<std::int64_t>(1, (std::int64_t{1} << 22) / per_row);
  const std::string dtype = values->dtype();
  for (std::int64_t row = 0; row < extent.front(); row += rows_per_slab) {
    std::vector<std::int64_t> start(extent.size(), 0), stop = extent;
    start[0] = row;
    stop[0] = std::min(extent.front(), row + rows_per_slab);
    const auto bytes = values->read(start, stop);
    const std::int64_t n = (stop[0] - start[0]) * per_row;
    std::vector<double> slab(static_cast<std::size_t>(n));
    for (std::int64_t k = 0; k < n; ++k) {
      double v;
      if (dtype == "float64") std::memcpy(&v, bytes.data() + 8 * k, 8);
      else if (dtype == "float32") { float f; std::memcpy(&f, bytes.data() + 4 * k, 4); v = f; }
      else if (dtype == "int32") { std::int32_t i; std::memcpy(&i, bytes.data() + 4 * k, 4); v = i; }
      else if (dtype == "int64") { std::int64_t i; std::memcpy(&i, bytes.data() + 8 * k, 8); v = static_cast<double>(i); }
      else if (dtype == "uint8") v = bytes[static_cast<std::size_t>(k)];
      else throw std::invalid_argument(op + "values of dtype " + dtype + " where float32, float64, int32, int64 or uint8 are read");
      slab[static_cast<std::size_t>(k)] = v;
    }
    geometry::homology::appendMaskAbove(slab.data(), n, threshold, mask);
  }
  return geometry::homology::bettiOfVoxelMask(mask, counts);
}

}  // namespace nxr::io::classes
