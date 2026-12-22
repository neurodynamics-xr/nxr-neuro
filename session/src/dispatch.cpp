// THE GENERIC DISPATCH (dispatch.h): an implementation run as a step from its entry of the description, and a composition whose steps give objects run in
// order on the C++ engine. Nothing here knows an operation: what is read, stated and made comes from the description's entry (the plan of description.cpp,
// made from the library's signatures and the objects' attributes).
#include "dispatch.h"
#include "nxr/session/stored_composition.h"   // lane route-inputs-2: detached_lattice

#include <algorithm>
#include <atomic>
#include <mutex>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
#include "nxr/anatomy/operation_implementations.h"
#include "nxr/exterior_calculus/operation_implementations.h"
#include "nxr/geometry/operation_implementations.h"
#include "nxr/io/chunk_loop.h"
#include "nxr/io/identity.h"
#include "nxr/io/uuid.h"
#include "nxr/linear_algebra/expression.h"
#include "nxr/grids/operation_implementations.h"
#include "nxr/meeg/sensors/operation_implementations.h"
#include "nxr/signal/operation_implementations.h"
#include "nxr/spectral_geometry/operation_implementations.h"
#include "nxr/statistics/operation_implementations.h"

namespace nxr::session::dispatch {

namespace cl = nxr::io::classes;
namespace ops = nxr::operators;
using io::Json;

void bind_implementations() {
  nxr::geometry::bindGeometryImplementations();
  nxr::geometry::bindExteriorCalculusImplementations();
  nxr::spectral::bindSpectralGeometryImplementations();
  nxr::spectral::bindSignalImplementations();
  nxr::statistics::bindStatisticsImplementations();
  nxr::grid::bindGridImplementations();
  nxr::meeg::bindSensorImplementations();
  nxr::meeg::bindSensorSelectionImplementations();   // lane route-inputs
  nxr::geometry::bindSurfaceImplementations();         // lane route-inputs
  nxr::geometry::bindHomologyImplementations();        // lane route-inputs-2
  nxr::geometry::bindVolumeImplementations();          // lane route-inputs-2
  nxr::geometry::bindAnatomyImplementations();
}

namespace {

std::atomic<std::int64_t> bytes_read_total{0};   // lane loop-wiring-2: every byte the route read from a source not in memory, and every region read

// lane loop-wiring-2: what a step over pieces holds between batches, kept when it is stopped (dispatch.h, Stopped)
struct GatheredRows {
  std::string dtype;
  std::vector<std::int64_t> rest;   // the shape after the piece (or cell) axis; a sum's whole shape
  std::int64_t rows = 0;
  std::vector<std::uint8_t> bytes;
};
struct PiecesProgress {
  std::int64_t next = 0, batches = 0;
  std::map<std::string, GatheredRows> gathered;
  ops::OperationArrays kept;
};
std::atomic<bool> stop_requested{false};
std::mutex stopped_mutex;
std::map<std::string, PiecesProgress>& stopped_steps() {
  static std::map<std::string, PiecesProgress> held;
  return held;
}


}  // namespace

void request_stop() { stop_requested = true; }   // lane loop-wiring-2
void discard_stopped() {
  std::lock_guard<std::mutex> lock(stopped_mutex);
  stopped_steps().clear();
}
std::size_t stopped_runs() {
  std::lock_guard<std::mutex> lock(stopped_mutex);
  return stopped_steps().size();
}
std::int64_t bytes_read() { return bytes_read_total.load(); }

namespace {

// an array source as the implementation reads it: in place when it is in memory, else read once whole
ops::OperationArray array_of(const std::shared_ptr<const cl::ArraySource>& src) {
  ops::OperationArray a;
  a.dtype = src->dtype();
  a.shape = src->shape();
  if (src->in_memory() && src->data()) {
    a.owner = src;
    a.data = src->data();
    return a;
  }
  std::vector<std::int64_t> start(a.shape.size(), 0);
  auto bytes = std::make_shared<std::vector<std::uint8_t>>(src->read(start, a.shape));
  bytes_read_total += static_cast<std::int64_t>(bytes->size());   // lane loop-wiring-2
  a.data = bytes->data();
  a.owner = std::move(bytes);
  return a;
}

// lane loop-wiring-2: AN ARRAY READ BY REGION (OperationObject::regions): its dtype and shape, no values; each region the implementation asks for read from the
// source once (counted: dispatch::bytes_read, and the step's record)
ops::OperationArray regions_of(const std::shared_ptr<const cl::ArraySource>& src) {
  ops::OperationArray a;
  a.dtype = src->dtype();
  a.shape = src->shape();
  const std::string dtype = a.dtype;
  a.region = [src, dtype](const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) {
    auto bytes = std::make_shared<std::vector<std::uint8_t>>(src->read(start, stop));
    bytes_read_total += static_cast<std::int64_t>(bytes->size());
    ops::OperationArray out;
    out.dtype = dtype;
    for (std::size_t k = 0; k < start.size(); ++k) out.shape.push_back(stop[k] - start[k]);
    out.data = bytes->data();
    out.owner = std::move(bytes);
    return out;
  };
  return a;
}

// an array the implementation gave, as a source of the object it makes (no copy: the source holds the array's owner)
std::shared_ptr<const cl::ArraySource> source_of(const ops::OperationArray& a) { return cl::memory_source(a.owner, a.data, a.dtype, a.shape); }

// a parameter of the description as the implementation reads it, by its declared kind (an attribute the plan stated: numbers, a missing count NaN)
ops::OperationValue value_of(const Json& v, const std::string& kind) {
  if (kind == "flag") return v.get<bool>();
  if (kind == "text" || kind == "label") return v.get<std::string>();
  if (kind == "texts" || kind == "formulas") return v.get<std::vector<std::string>>();
  if (kind == "frame") return v.is_object() ? v.value("name", std::string()) : v.get<std::string>();
  if (kind == "flags") {
    std::vector<double> flags;
    for (const auto& e : v) flags.push_back(e.get<bool>() ? 1.0 : 0.0);
    return flags;
  }
  if (kind == "named") return v.get<std::map<std::string, double>>();
  if (kind == "intervals") {   // lane loop-wiring: [lo, hi] pairs as the numbers lo0, hi0, lo1, ...
    std::vector<double> flat;
    for (const auto& pair : v) flat.insert(flat.end(), {pair[0].get<double>(), pair[1].get<double>()});
    return flat;
  }
  if (v.is_array() && std::any_of(v.begin(), v.end(), [](const Json& e) { return e.is_string(); }) &&
      std::all_of(v.begin(), v.end(), [](const Json& e) { return e.is_string() || e.is_null(); })) {   // lane loop-wiring: an attribute's texts (a null: "")
    std::vector<std::string> texts;
    for (const auto& e : v) texts.push_back(e.is_string() ? e.get<std::string>() : std::string());
    return texts;
  }
  if (kind == "records" || (kind.empty() && v.is_array() && !v.empty() && std::all_of(v.begin(), v.end(), [](const Json& e) { return e.is_object(); }))) {   // lane route-inputs: an attribute stated as records (vertex blocks)
    ops::OperationRecords records;
    for (const auto& r : v) {
      std::map<std::string, ops::OperationEntry> record;
      for (const auto& [key, x] : r.items()) {
        if (x.is_boolean()) record[key] = x.get<bool>();
        else if (x.is_number()) record[key] = x.get<double>();
        else if (x.is_string()) record[key] = x.get<std::string>();
        else if (x.is_object()) record[key] = x.get<std::map<std::string, double>>();
        else record[key] = x.get<std::vector<double>>();
      }
      records.push_back(std::move(record));
    }
    return records;
  }
  if (v.is_number()) return v.get<double>();
  if (v.is_boolean()) return v.get<bool>();
  if (v.is_string()) return v.get<std::string>();
  if (v.is_array() && !v.empty() && std::all_of(v.begin(), v.end(), [](const Json& e) { return e.is_string(); })) return v.get<std::vector<std::string>>();   // lane route-inputs: a read's names
  if (v.is_array()) {
    std::vector<double> numbers;
    for (const auto& e : v) numbers.push_back(e.is_number() ? e.get<double>() : std::numeric_limits<double>::quiet_NaN());
    return numbers;
  }
  if (v.is_object()) return v.get<std::map<std::string, double>>();
  throw std::invalid_argument("a parameter of no kind: " + v.dump());
}

template <class T>
std::shared_ptr<T> as(const std::map<std::string, std::shared_ptr<cl::Instance>>& objects, const std::string& id, const char* what) {
  const auto it = objects.find(id);
  auto out = it == objects.end() ? nullptr : std::dynamic_pointer_cast<T>(it->second);
  if (!out) throw std::invalid_argument(std::string("the ") + what + " '" + id + "' is not an object of the run");
  return out;
}

std::vector<int> ranks_in_key(const std::string& key) {
  std::vector<int> ranks;
  for (const char c : key)
    if (c >= '0' && c <= '3') ranks.push_back(c - '0');
  return ranks;
}

// the bytes of one value of a dtype the implementations read and give
std::int64_t value_bytes(const std::string& dtype, const std::string& where) {
  if (dtype == "float64" || dtype == "int64" || dtype == "complex64") return 8;
  if (dtype == "float32" || dtype == "int32") return 4;
  if (dtype == "complex128") return 16;
  if (dtype == "int8" || dtype == "uint8" || dtype == "bool") return 1;
  if (dtype == "int16" || dtype == "uint16") return 2;
  throw std::invalid_argument(where + "an array of dtype '" + dtype + "' is not read over pieces");
}

// an array that owns its bytes (moved in)
ops::OperationArray owned(std::string dtype, std::vector<std::int64_t> shape, std::vector<std::uint8_t> bytes) {
  ops::OperationArray a;
  a.dtype = std::move(dtype);
  a.shape = std::move(shape);
  auto held = std::make_shared<std::vector<std::uint8_t>>(std::move(bytes));
  a.data = held->data();
  a.owner = std::move(held);
  return a;
}

// `into` += `batch`, value by value, of one real or complex dtype (a summed output's batches added in batch order)
void add_into(std::vector<std::uint8_t>& into, const ops::OperationArray& batch, const std::string& where) {
  const auto add = [&](auto zero) {
    using T = decltype(zero);
    T* out = reinterpret_cast<T*>(into.data());
    const T* in = static_cast<const T*>(batch.data);
    const std::int64_t n = batch.size();
    for (std::int64_t i = 0; i < n; ++i) out[i] += in[i];
  };
  if (batch.dtype == "float64") add(double());
  else if (batch.dtype == "float32") add(float());
  else if (batch.dtype == "complex128") add(std::complex<double>());
  else if (batch.dtype == "complex64") add(std::complex<float>());
  else if (batch.dtype == "int64") add(std::int64_t());
  else throw std::invalid_argument(where + "a summed array of dtype '" + batch.dtype + "' is not added");
}

// A STEP RUN OVER THE PIECES OF A PARTITION (the entry's `over`, planned by description.cpp from OperationSignature::pieces): the batches in order (the only
// serialisation), each ONE call of the implementation on its pieces: the cut field's cells of the batch read as one region (io's read_line_cells), laid out
// a piece a row with its overlap (zeros outside the line); per-piece reads ("each") handed their rows; what it gives gathered (cells, each) or added (sum)
// by each made object's `pieces`; an array of no piece kind the first batch's, the same in every batch. Nothing here knows the operation.
ops::OperationArrays run_over_pieces(const Json& entry, const ops::ArrayCallable& callable, const ops::OperationArrays& reads,
                                     const std::map<std::string, std::shared_ptr<const cl::ArraySource>>& sources, const ops::OperationParameters& parameters,
                                     const std::string& where, Json* record, const ops::ArrayCallable* finish) {
  const Json& over = entry.at("over");
  const std::int64_t width = over.at("width"), overlap = over.at("overlap"), count = over.at("count"), cells = over.at("cells");
  std::int64_t batch = over.at("batch").is_number() ? over.at("batch").get<std::int64_t>() : 0;
  if (batch < 1) {   // not sized when planned: the engine's statement now
    std::int64_t memory = 0;
    for (const auto& engine : engines())
      if (engine.name == "C++" && engine.memory) memory = engine.memory();
    if (memory <= 0) throw std::invalid_argument(where + "no memory is stated for the step over pieces, by the step or by its engine");
    batch = memory / over.at("piece_bytes").get<std::int64_t>();
    if (batch < 1) throw std::invalid_argument(where + "one piece needs " + over.at("piece_bytes").dump() + " bytes; the device holds " + std::to_string(memory));
    batch = std::min(batch, count);
  }
  const bool cuts = over.value("cuts", true);   // lane loop-wiring: a step over a per-piece read cuts no line
  const std::string cut = over.at("role").get<std::string>() + "/values";
  const auto source = cuts ? sources.at(cut) : nullptr;
  const auto shape = cuts ? source->shape() : std::vector<std::int64_t>{cells};
  const std::int64_t size_of_value = cuts ? value_bytes(source->dtype(), where) : 1;
  if (shape.empty() || shape[0] % cells != 0)
    throw std::invalid_argument(where + "its '" + over.at("role").get<std::string>() + "' holds " + (shape.empty() ? std::string("no axis") : std::to_string(shape[0])) +
                                " rows, not the line's " + std::to_string(cells) + " cells as its slowest axis");
  std::int64_t per_cell = shape[0] / cells;   // values a cell of the line
  for (std::size_t a = 1; a < shape.size(); ++a) per_cell *= shape[a];
  const std::int64_t span = overlap + width + overlap, cell_bytes = per_cell * size_of_value;
  std::map<std::string, std::string> folded;   // lane loop-wiring: "role/" of a per-piece output laid out as a product's cells
  for (const auto& made : entry.at("gives"))
    if (made.value("fold", false)) folded[made.at("role").get<std::string>() + "/"] = "fold";
  ops::OperationArrays kept;   // lane loop-wiring: what the implementation keeps between batches (role "kept"), handed back to every later batch
  const std::string progress_key = entry.dump();   // lane loop-wiring-2: a stopped run of this very step resumes from what it held
  std::int64_t first_piece = 0, resumed_after = 0;
  std::map<std::string, std::string> kind_of;   // "role/array" prefix -> cells | each | sum
  for (const auto& made : entry.at("gives"))
    if (made.contains("pieces")) kind_of[made.at("role").get<std::string>() + "/"] = made.at("pieces");
  kind_of["sum/"] = "sum";   // lane loop-wiring-2: the batches' sums a finish reads (no object)
  const auto kind_of_key = [&](const std::string& key) {
    const auto it = kind_of.find(key.substr(0, key.find('/') + 1));
    return it == kind_of.end() ? std::string() : it->second;
  };
  using Gathered = GatheredRows;
  std::map<std::string, Gathered> gathered;
  std::int64_t batches = 0;
  {   // lane loop-wiring-2: resume
    std::lock_guard<std::mutex> lock(stopped_mutex);
    if (const auto it = stopped_steps().find(progress_key); it != stopped_steps().end()) {
      gathered = std::move(it->second.gathered);
      kept = std::move(it->second.kept);
      first_piece = it->second.next;
      batches = resumed_after = it->second.batches;
      stopped_steps().erase(it);
    }
  }
  for (std::int64_t k0 = first_piece; k0 < count; k0 += batch, ++batches) {
    if (k0 > first_piece && stop_requested.exchange(false)) {   // lane loop-wiring-2: stopped at a batch boundary: what is held is kept to resume
      std::lock_guard<std::mutex> lock(stopped_mutex);
      stopped_steps()[progress_key] = PiecesProgress{k0, batches, std::move(gathered), std::move(kept)};
      throw Stopped(where + "stopped after " + std::to_string(batches) + " of " + std::to_string((count + batch - 1) / batch) + " batches (" + std::to_string(k0) + " of " +
                    std::to_string(count) + " pieces): the same run resumes there");
    }
    const std::int64_t k1 = std::min(k0 + batch, count), b = k1 - k0;
    // THE CUT FIELD'S CELLS OF THE BATCH: one region of the line, then a piece a row with its overlap
    const std::int64_t first = k0 * width - overlap, region_first = std::max<std::int64_t>(first, 0);
    const std::vector<std::uint8_t> region = cuts ? io::read_line_cells(*source, cells, first, k1 * width + overlap) : std::vector<std::uint8_t>();
    std::vector<std::uint8_t> laid(cuts ? static_cast<std::size_t>(b * span * cell_bytes) : 0, 0);
    std::vector<std::int64_t> index(b), left(b), own(b), right(b);
    for (std::int64_t j = 0; j < b; ++j) {
      const std::int64_t k = k0 + j, start = k * width, stop = std::min(start + width, cells);
      const std::int64_t from = std::max<std::int64_t>(start - overlap, 0), to = std::min(stop + overlap, cells);
      index[j] = k, left[j] = start - from, own[j] = stop - start, right[j] = to - stop;
      if (cuts) std::memcpy(laid.data() + static_cast<std::size_t>((j * span + (from - (start - overlap))) * cell_bytes), region.data() + static_cast<std::size_t>((from - region_first) * cell_bytes),
                  static_cast<std::size_t>((to - from) * cell_bytes));
    }
    ops::OperationArrays batch_reads = reads;
    std::vector<std::int64_t> laid_shape{b, span};
    if (per_cell > 1) laid_shape.push_back(per_cell);
    if (cuts) batch_reads[cut] = owned(source->dtype(), laid_shape, std::move(laid));
    for (const auto& [key, array] : kept) batch_reads[key] = array;
    batch_reads["pieces/index"] = ops::OperationArray::of(std::move(index), {b});
    batch_reads["pieces/left"] = ops::OperationArray::of(std::move(left), {b});
    batch_reads["pieces/own"] = ops::OperationArray::of(std::vector<std::int64_t>(own), {b});
    batch_reads["pieces/right"] = ops::OperationArray::of(std::move(right), {b});
    for (const auto& key : over.at("each")) {   // a per-piece array: its rows of the batch, in place
      for (auto& [name, array] : batch_reads) {
        if (name.rfind(key.get<std::string>() + "/", 0) != 0) continue;
        const auto& whole = reads.at(name);
        if (whole.shape.empty() || whole.shape[0] != count) throw std::invalid_argument(where + "its per-piece '" + name + "' holds " + (whole.shape.empty() ? std::string("no axis") : std::to_string(whole.shape[0])) + " entries for " + std::to_string(count) + " pieces");
        const std::int64_t row_bytes = whole.size() / count * value_bytes(whole.dtype, where);
        array.shape[0] = b;
        array.data = static_cast<const std::uint8_t*>(whole.data) + k0 * row_bytes;
      }
    }
    const ops::OperationArrays given = callable.call(batch_reads, parameters);
    for (const auto& [key, array] : given) {
      if (key.rfind("kept/", 0) == 0) {   // kept between batches: no object
        kept[key] = array;
        continue;
      }
      const std::string kind = kind_of_key(key);
      const std::int64_t bytes_one = value_bytes(array.dtype, where);
      auto& g = gathered[key];
      if (kind == "sum") {
        if (g.bytes.empty()) {
          g.dtype = array.dtype, g.rest = array.shape;
          g.bytes.assign(static_cast<const std::uint8_t*>(array.data), static_cast<const std::uint8_t*>(array.data) + array.size() * bytes_one);
        } else {
          if (array.shape != g.rest || array.dtype != g.dtype) throw std::invalid_argument(where + "its summed '" + key + "' has another shape in another batch");
          add_into(g.bytes, array, where);
        }
        continue;
      }
      if (kind.empty()) {   // the same in every batch
        const auto* data = static_cast<const std::uint8_t*>(array.data);
        if (g.bytes.empty() && batches == 0) {
          g.dtype = array.dtype, g.rest = array.shape;
          g.bytes.assign(data, data + array.size() * bytes_one);
        } else if (array.shape != g.rest || std::memcmp(g.bytes.data(), data, g.bytes.size()) != 0) {
          throw std::invalid_argument(where + "its '" + key + "' is neither per piece nor summed, yet differs between batches");
        }
        continue;
      }
      if (array.shape.empty() || array.shape[0] != b) throw std::invalid_argument(where + "its per-piece '" + key + "' does not hold one entry a piece of the batch (" + std::to_string(b) + ")");
      std::vector<std::int64_t> rest(array.shape.begin() + 1, array.shape.end());
      if (kind == "cells") {
        if (rest.empty()) throw std::invalid_argument(where + "its per-piece '" + key + "' holds no cells a piece");
        const std::int64_t m = rest[0];
        std::int64_t row = bytes_one;
        for (std::size_t a = 1; a < rest.size(); ++a) row *= rest[a];
        if (g.bytes.empty() && g.rows == 0) g.dtype = array.dtype, g.rest = std::vector<std::int64_t>(rest.begin() + 1, rest.end());
        for (std::int64_t j = 0; j < b; ++j) {
          const std::int64_t kept = (own[static_cast<std::size_t>(j)] * m + width - 1) / width;   // the piece's own cells at the output's spacing
          const auto* from = static_cast<const std::uint8_t*>(array.data) + j * m * row;
          g.bytes.insert(g.bytes.end(), from, from + kept * row);
          g.rows += kept;
        }
      } else {   // each
        if (g.rows == 0) g.dtype = array.dtype, g.rest = rest;
        const auto* from = static_cast<const std::uint8_t*>(array.data);
        g.bytes.insert(g.bytes.end(), from, from + array.size() * bytes_one);
        g.rows += b;
      }
    }
  }
  ops::OperationArrays out;
  for (auto& [key, g] : gathered) {
    const std::string kind = kind_of_key(key);
    std::vector<std::int64_t> shape = g.rest;
    if (kind == "cells" || kind == "each") shape.insert(shape.begin(), g.rows);
    if (kind == "cells" && shape.size() > 1 && folded.count(key.substr(0, key.find('/') + 1))) {   // the line's cells x the other factors' cells: the product's cells, the line slowest
      shape[1] *= shape[0];
      shape.erase(shape.begin());
    }
    out[key] = owned(g.dtype, std::move(shape), std::move(g.bytes));
  }
  if (finish) {   // lane loop-wiring-2: THE FINISH, once, on the summed arrays: it gives the arrays of what the step makes
    ops::OperationArrays finish_reads = reads;
    if (cuts) finish_reads.erase(cut);
    for (const auto& [key, array] : kept) finish_reads[key] = array;
    for (auto it = out.begin(); it != out.end();) {
      if (it->first.rfind("sum/", 0) == 0) {
        finish_reads[it->first] = it->second;
        it = out.erase(it);
      } else {
        ++it;
      }
    }
    for (auto& [key, array] : finish->call(finish_reads, parameters)) out[key] = std::move(array);
  }
  if (record) *record = Json{{"partition", over.at("partition")}, {"pieces", count}, {"batch", batch}, {"batches", batches}, {"piece_bytes", over.at("piece_bytes")}, {"memory", over.value("memory", Json())}};
  if (record && resumed_after > 0) (*record)["resumed_after"] = resumed_after;   // lane loop-wiring-2
  return out;
}

}  // namespace

Json run_operation(const Json& entry, std::map<std::string, std::shared_ptr<cl::Instance>>& objects, Json* pieces_record) {
  bind_implementations();
  const std::string id = entry.at("operation"), function = entry.at("function");
  const std::string where = id + " " + function + ": ";
  const auto* d = ops::findOperation(id);
  const auto* signature = ops::findSignature(id, function);
  if (!d || !signature) throw std::invalid_argument(where + "no implementation of the library runs as a step");
  const ops::ArrayCallable* callable = nullptr;
  for (const auto& r : d->realisations)
    if (r.engine == "C++" && r.function == function && r.callable) callable = dynamic_cast<const ops::ArrayCallable*>(r.callable.get());
  if (!callable) throw std::invalid_argument(where + "no callable is bound on the C++ engine");
  // THE ARRAYS IT READS, each from its object, in place
  ops::OperationArrays reads;
  std::map<std::string, std::shared_ptr<const cl::ArraySource>> read_sources;
  std::set<std::string> optional;   // parts of a field an earlier step made, given only when its implementation gave them: read when present
  for (const auto& k : entry.value("optional_arrays", Json::array())) optional.insert(k.get<std::string>());
  std::set<std::string> by_region;   // lane loop-wiring-2: the arrays read by region
  for (const auto& k : entry.value("regions", Json::array())) by_region.insert(k.get<std::string>());
  for (const auto& [key, array_id] : entry.at("arrays").items()) {
    const std::string role = key.substr(0, key.find('/')), name = key.substr(key.find('/') + 1);
    const auto object = std::dynamic_pointer_cast<cl::Node>(objects.at(entry.at("reads").at(role).get<std::string>()));
    if (!object) throw std::invalid_argument(where + "its '" + role + "' is no manifold, field or operator");
    std::shared_ptr<const cl::ArraySource> src;
    if (const auto field = std::dynamic_pointer_cast<cl::Field>(object); field && name != "values") {   // a part of values kept as their parts (the plan listed it)
      for (const auto& [part, source] : field->array("values")->parts())
        if (part == name) src = source;
    } else if (const auto manifold = std::dynamic_pointer_cast<cl::Manifold>(object); manifold && name == "coordinates") {   // lane route-products-2: a line's points
      std::string why;
      src = line_coordinates(*manifold, why);
    } else {
      src = std::dynamic_pointer_cast<cl::Field>(object) ? object->array("values") : object->array(name);
    }
    if (!src && optional.count(key)) continue;
    if (!src) throw std::invalid_argument(where + "its '" + role + "' holds no array '" + name + "'");
    read_sources[key] = src;
    if (entry.contains("over") && entry.at("over").value("cuts", true) && key == entry.at("over").at("role").get<std::string>() + "/values") continue;   // the cut field: read a batch at a time, never whole
    if (by_region.count(key)) {   // lane loop-wiring-2: read by region, never whole
      reads[key] = regions_of(src);
      continue;
    }
    reads[key] = array_of(src);
  }
  // ATTRIBUTES LEFT TO THE RUN: a count of cells an earlier step's made object did not know when planned (null) is read now from the object itself
  Json stated = entry.at("params");
  for (const auto& [role, id] : entry.at("reads").items()) {
    const std::string key = role + "_cells";
    if (!stated.contains(key) || !stated[key].is_array()) continue;
    bool left = false;
    for (const auto& c : stated[key]) left = left || c.is_null();
    if (!left) continue;
    auto object = objects.at(id.get<std::string>());
    std::shared_ptr<cl::Manifold> m = std::dynamic_pointer_cast<cl::Manifold>(object);
    if (const auto f = std::dynamic_pointer_cast<cl::Field>(object)) m = std::get<std::shared_ptr<cl::Manifold>>(f->relation("manifold"));
    if (!m) continue;
    for (int r = 0; r < 4; ++r)
      if (const auto c = m->cells(r); c && stated[key][static_cast<std::size_t>(r)].is_null()) stated[key][static_cast<std::size_t>(r)] = *c;
  }
  // lane route-inputs: NAMES LEFT TO THE RUN: a read whose names an earlier step's implementation gave, stated now from the object itself
  for (const auto& key : entry.value("names_at_run", Json::array())) {
    const auto object = objects.at(entry.at("reads").at(key.get<std::string>()).get<std::string>());
    const Json names = object->property("names");
    if (!names.is_array() || names.empty()) throw std::invalid_argument(where + "it reads the names of its '" + key.get<std::string>() + "', which states none");
    stated[key.get<std::string>() + "_names"] = names;
  }
  ops::OperationParameters parameters;
  for (const auto& [name, value] : stated.items()) {
    if (value.is_null()) continue;   // not stated: the implementation's own rule
    std::string kind;
    for (const auto& q : signature->parameters)
      if (q.name == name) kind = q.kind;
    parameters[name] = value_of(value, kind);
  }
  const ops::ArrayCallable* finish = nullptr;   // lane loop-wiring-2: the finish of a step over pieces, a realisation of the same row
  if (entry.contains("over") && entry.at("over").contains("finish")) {
    for (const auto& r : d->realisations)
      if (r.engine == "C++" && r.function == entry.at("over").at("finish").get<std::string>() && r.callable) finish = dynamic_cast<const ops::ArrayCallable*>(r.callable.get());
    if (!finish) throw std::invalid_argument(where + "no callable of its finish '" + entry.at("over").at("finish").get<std::string>() + "' is bound on the C++ engine");
  }
  const ops::OperationArrays gives = entry.contains("over") ? run_over_pieces(entry, *callable, reads, read_sources, parameters, where, pieces_record, finish) : callable->call(reads, parameters);
  const auto given = [&](const std::string& role, const std::string& name) {
    const auto it = gives.find(role + "/" + name);
    if (it == gives.end()) throw std::invalid_argument(where + "the implementation gave no array '" + role + "/" + name + "'");
    return source_of(it->second);
  };
  // a made object's record, from the arrays the implementation gave ("key=array", "key{a,b,c[3]}=array"); an array not given leaves its key out
  const auto record_of = [&](const Json& entries, const std::string& role) {
    Json record = Json::object();
    for (const auto& entry_text : entries) {
      const std::string text = entry_text.get<std::string>();
      const auto eq = text.find('='), brace = text.find('{');
      const std::string key = text.substr(0, std::min(eq, brace)), array = role + "/" + text.substr(eq + 1);
      // lane route-inputs: A RECORD OF THE STATED PARAMETERS: "key=@parameter" (its stated value), "key{a,b,c|text}=@" (an object of stated parameters, `text` for
      // one left unstated), "key='text'" (a text): how the object was made (its producer), not only arrays
      if (eq != std::string::npos && eq + 1 < text.size() && (text[eq + 1] == '@' || text[eq + 1] == '\'')) {
        const std::string rest = text.substr(eq + 1);
        if (rest[0] == '\'') {
          record[key] = rest.substr(1, rest.size() >= 2 && rest.back() == '\'' ? rest.size() - 2 : std::string::npos);
        } else if (brace == std::string::npos || brace > eq) {
          if (const Json v = stated.value(rest.substr(1), Json()); !v.is_null()) record[key] = v;
        } else {
          Json object = Json::object();
          const std::string inner = text.substr(brace + 1, text.find('}') - brace - 1);
          for (std::size_t from = 0; from <= inner.size();) {
            const std::size_t comma = std::min(inner.find(',', from), inner.size());
            const std::string part = inner.substr(from, comma - from), name = part.substr(0, part.find('|'));
            const Json v = stated.value(name, Json());
            if (!v.is_null()) object[name] = v;
            else if (part.find('|') != std::string::npos) object[name] = part.substr(part.find('|') + 1);
            from = comma + 1;
          }
          record[key] = object;
        }
        continue;
      }
      const auto it = gives.find(array);
      if (it == gives.end()) continue;
      if ((brace == std::string::npos || brace > eq) && it->second.dtype.rfind("int", 0) == 0) {   // lane route-inputs-2: whole numbers stay whole; "key[]": always a list
        const std::vector<std::int64_t> whole = ops::integersOf(it->second, array);
        const bool list = key.size() > 2 && key.compare(key.size() - 2, 2, "[]") == 0;
        record[list ? key.substr(0, key.size() - 2) : key] = whole.size() == 1 && !list ? Json(whole[0]) : Json(whole);
        continue;
      }
      const std::vector<double> values = ops::realsOf(it->second, array);
      if (brace == std::string::npos || brace > eq) {
        const bool list = key.size() > 2 && key.compare(key.size() - 2, 2, "[]") == 0;   // lane route-inputs-2: "key[]": always a list
        record[list ? key.substr(0, key.size() - 2) : key] = values.size() == 1 && !list ? Json(values[0]) : Json(values);
        continue;
      }
      Json object = Json::object();
      std::size_t at = 0;
      const std::string inner = text.substr(brace + 1, text.find('}') - brace - 1);
      for (std::size_t from = 0; from <= inner.size();) {
        const std::size_t comma = std::min(inner.find(',', from), inner.size());
        std::string part = inner.substr(from, comma - from);
        const auto open = part.find('[');
        const std::size_t width = open == std::string::npos ? 1 : static_cast<std::size_t>(std::stoi(part.substr(open + 1)));
        if (open != std::string::npos) part = part.substr(0, open);
        if (at + width > values.size()) throw std::invalid_argument(where + "the array '" + array + "' holds " + std::to_string(values.size()) + " values; its record reads more");
        object[part] = open == std::string::npos ? Json(values[at])
                                                 : Json(std::vector<double>(values.begin() + static_cast<std::ptrdiff_t>(at), values.begin() + static_cast<std::ptrdiff_t>(at + width)));
        at += width;
        from = comma + 1;
      }
      record[key] = object;
    }
    return record;
  };
  // lane route-inputs: a made labelling's or selection's names given by its implementation (`labels_from`: the text array <role>/<array>), else the plan's
  const auto labels_given = [&](const Json& made) {
    if (!made.contains("labels_from")) return made.value("labels", Json::array()).get<std::vector<std::string>>();
    const std::string array = made.at("role").get<std::string>() + "/" + made.at("labels_from").get<std::string>();
    const auto it = gives.find(array);
    if (it == gives.end()) throw std::invalid_argument(where + "the implementation gave no texts '" + array + "' (the names of its codes)");
    return ops::textsOfArray(it->second, array);
  };
  // WHAT IT GIVES, in the signature's order, by the ids and attributes the plan gave them
  std::map<std::string, std::shared_ptr<cl::Manifold>> derived;   // lane route-products: the made manifolds io derives from what the step reads (made again here: io's ids)
  for (const auto& made : entry.at("gives"))
    if (made.value("io", false)) {
      derived = io_derived_manifolds(*signature, entry.at("reads"), entry.at("params"), [&](const std::string& id) { return objects.count(id) ? objects.at(id) : nullptr; });
      break;
    }
  for (const auto& made : entry.at("gives")) {
    const std::string role = made.at("role"), kind = made.at("class"), made_id = made.at("id"), name = made.at("name");
    Json record = record_of(made.value("record", Json::array()), role);
    if (made.contains("record_attributes")) record.update(made.at("record_attributes"));   // lane route-products: entries read from the step's objects' attributes when planned
    std::shared_ptr<cl::Instance> object;
    if (made.value("io", false)) {   // lane route-products: io's own manifold, with the id the plan took from io
      const auto it = derived.find(role);
      if (it == derived.end() || it->second->id() != made_id)
        throw std::invalid_argument(where + "its " + role + " is io's '" + (it == derived.end() ? std::string("none") : it->second->id()) + "', not the planned '" + made_id + "'");
      objects[made_id] = it->second;
      continue;
    }
    if (kind == "manifold") {
      std::map<std::string, std::shared_ptr<const cl::ArraySource>> arrays;
      for (const auto& [array_name, from] : made.at("arrays").items())
        arrays[array_name] = from.contains("read") ? read_sources.at(from.at("read").get<std::string>()) : given(role, array_name);
      const Json frame = made.at("frame");
      if (made.at("kind") == "surface") {
        object = cl::Manifold::surface(arrays.at("positions"), arrays.at("faces"), name, nullptr, Json(), frame, made_id, arrays.count("edges") ? arrays.at("edges") : nullptr,
                                       record.value("sphere", Json()), made.at("intrinsic").get<bool>());
      } else if (made.at("kind") == "points") {
        object = cl::Manifold::points(arrays.at("positions"), name, frame, made_id);
      } else if (made.at("kind") == "volume") {   // a tetrahedral mesh
        object = cl::Manifold::tetrahedral(arrays.at("positions"), arrays.at("volumes"), name, frame, made_id);
      } else if (made.at("kind") == "lattice") {   // a lattice of the planned shape, placed by its transform
        std::vector<std::int64_t> shape;
        for (const auto& n : made.at("shape")) shape.push_back(n.get<std::int64_t>());
        std::vector<double> voxel_to_mm;
        if (arrays.count("voxel_to_mm")) voxel_to_mm = ops::realsOf(array_of(arrays.at("voxel_to_mm")), role + "/voxel_to_mm");
        object = cl::Manifold::volume(shape, voxel_to_mm, {"i", "j", "k"}, name, frame, made_id);
      } else if (made.at("kind") == "line") {   // lane loop-wiring: a closed-form line, its count, spacing and origin known when planned or given now
        const Json& line = made.at("line");
        const auto number = [&](const char* what) -> double {
          const Json& v = line.at(what);
          if (v.is_number()) return v.get<double>();
          if (v.is_object() && v.contains("array")) {
            const std::string key = role + "/" + v.at("array").get<std::string>();
            const auto it = gives.find(key);
            if (it == gives.end()) throw std::invalid_argument(where + "the implementation gave no array '" + key + "' (its line's " + what + ")");
            std::vector<double> values;
            if (it->second.dtype.rfind("int", 0) == 0)
              for (const auto v : ops::integersOf(it->second, key)) values.push_back(static_cast<double>(v));
            else
              values = ops::realsOf(it->second, key);
            if (values.size() != 1) throw std::invalid_argument(where + "its line's " + what + " '" + key + "' is one number, not " + std::to_string(values.size()));
            return values[0];
          }
          throw std::invalid_argument(where + "its line's " + what + " (" + v.dump() + ") is known neither when planned nor from the implementation");
        };
        const double count = number("count");
        if (!(count >= 1) || std::floor(count) != count) throw std::invalid_argument(where + "its line '" + role + "' would have " + std::to_string(count) + " cells");
        object = cl::Manifold::line_named(static_cast<std::int64_t>(count), number("spacing"), line.value("unit", std::string()), number("origin"), name,
                                          line.value("dimension", std::string("time")), made_id);
      } else {
        throw std::invalid_argument(where + "a manifold of kind '" + made.at("kind").get<std::string>() + "' is not built yet");
      }
      if (const std::string homology = made.value("homology", std::string()); !homology.empty())   // its Betti numbers, as the implementation gave them
        if (const auto it = gives.find(role + "/" + homology); it != gives.end())
          std::static_pointer_cast<cl::Manifold>(object)->keep_homology(ops::integersOf(it->second, role + "/" + homology));
    } else if (kind == "field") {
      if (!objects.count(made.at("on").get<std::string>()) && made.contains("on_factors")) {   // a product the plan named: made again from its factors (the same factors, the same product)
        std::vector<std::shared_ptr<cl::Manifold>> factors;
        for (const auto& f : made.at("on_factors")) factors.push_back(as<cl::Manifold>(objects, f.get<std::string>(), "manifold"));
        auto product = cl::product(factors);
        if (made.value("on_made", false) && product->id() != made.at("on").get<std::string>())   // a product of made factors: io derives the id the plan named
          throw std::invalid_argument(where + "the product of its " + role + "'s factors is '" + product->id() + "', not the planned '" + made.at("on").get<std::string>() + "'");
        objects[made.at("on").get<std::string>()] = std::move(product);
      }
      const auto on = as<cl::Manifold>(objects, made.at("on"), "manifold");
      const std::vector<int> ranks = ranks_in_key(made.at("cell"));
      const std::string unit = made.value("unit", std::string());
      std::shared_ptr<const cl::ArraySource> values;
      const Json declared = made.value("arrays", Json::array({"values"}));
      if (declared.size() == 1 && declared[0] == "values") {
        values = given(role, "values");
      } else {   // VALUES KEPT AS THEIR PARTS (a factored layout: draws, and right draws and weights when given; "name?": when the implementation gave it)
        const auto part = [&](const std::string& name) -> std::shared_ptr<const cl::ArraySource> {
          return gives.count(role + "/" + name) ? source_of(gives.at(role + "/" + name)) : nullptr;
        };
        if (made.contains("partition"))   // lane loop-wiring: one draw a piece of the partition it was made over, kept with it
          values = cl::factored_source(given(role, "draws"), part("right_draws"), part("weights"), as<cl::Selection>(objects, made.at("partition"), "partition"), part("members"));
        else if (const auto members = part("members"))   // lane loop-wiring-2: one cross-spectrum a member
          values = cl::factored_source(given(role, "draws"), part("right_draws"), part("weights"), nullptr, members);
        else
          values = cl::factored_source(given(role, "draws"), part("right_draws"), part("weights"));
      }
      std::string value = made.at("value");
      if (made.contains("complex_when") && !reads.count(made.at("complex_when").get<std::string>())) value = "scalar";   // the part that makes it complex is absent
      if (value == "labelling") object = cl::Field::labelling(on, values, labels_given(made), ranks.at(0), name, made_id);
      else if (ranks.size() > 1) object = cl::Field::stacked(on, values, ranks, name, "scalar", unit, made_id);
      else object = cl::Field::made(on, values, name, value, unit, made_id, ranks.at(0));
    } else if (kind == "selection") {   // a made selection: the cells picked, or spans on a line with the names of their codes
      const auto on = as<cl::Manifold>(objects, made.at("on"), "manifold");
      if (made.at("kind") == "spans") object = cl::Selection::spans(on, given(role, "values"), labels_given(made), name, made_id);
      else object = cl::Selection::cells(on, given(role, "values"), ranks_in_key(made.at("cell")).at(0), name, made_id);
    } else {
      const auto from = as<cl::Manifold>(objects, made.at("from"), "manifold");
      auto to = as<cl::Manifold>(objects, made.at("to"), "manifold");
      if (from->holder() && to->holder() && from->holder() != to->holder()) to = detached_lattice(to);   // lane route-inputs-2: io keeps an operator's ends in one subject: a lattice of another read as made (its id kept)
      const std::string from_cell = made.at("from_cell"), to_cell = made.at("to_cell");
      if (made.at("layout") == "transition")   // lane route-inputs-2: points of `from` to points of `to` by one affine [3 x 4]; its record its parameters, `producer` what its numbers mean
        object = cl::Operator::transition(from, to, given(role, "values"), record, record_of(made.value("producer", Json::array()), role), name, made_id);
      else if (made.at("layout") == "function") object = cl::Operator::function(made.at("form"), from, to, record, {}, name, from_cell, to_cell, made_id);   // no array: its record is its parameters
      else if (made.at("layout") == "dense") object = cl::Operator::made(from, to, given(role, "values"), name, from_cell, to_cell, "scalar", made_id, record.empty() ? Json() : record);
      else object = cl::Operator::csr(from, to, given(role, "data"), given(role, "indices"), given(role, "indptr"), name, from_cell, to_cell, "scalar", made_id);
    }
    objects[made_id] = std::move(object);
  }
  if (!entry.contains("answer")) return Json();
  Json answer = record_of(entry.at("answer"), "answer");
  if (entry.contains("answer_text"))
    for (const auto& [key, text] : entry.at("answer_text").items()) answer[key] = text;
  return answer;
}

std::map<std::string, std::shared_ptr<cl::Instance>> execute_staged(const Composition& composition, Json* record) {
  const auto started = std::chrono::steady_clock::now();
  // every made object's id fixed first, so the description and the run name the same objects
  Composition c = composition;
  for (auto& s : c.steps) {
    if (s.operation.empty()) {
      if (s.output.empty()) s.output = io::uuid7();
      continue;
    }
    const auto* d = ops::findOperation(s.operation);
    const ops::OperationSignature* signature = !d ? nullptr : signature_named(s);
    if (signature)
      for (const auto& [made, role] : made_roles(*signature, s))
        if (s.outputs[role].empty() && !io_derived(*made)) s.outputs[role] = io::uuid7();   // a manifold io derives takes io's id when planned
  }
  const Description description = describe(c);   // the plan: refused here, before anything runs, when a step does not fit
  const Json& document = description.document;

  std::map<std::string, std::shared_ptr<cl::Instance>> objects;
  for (const auto& f : c.fields) objects[f->id()] = f;
  for (const auto& o : c.objects) {
    objects[o->id()] = o;
    if (const auto sel = std::dynamic_pointer_cast<cl::Selection>(o)) {   // the manifold a selection selects on: a step makes on it
      const cl::Related related = sel->relation("manifold");
      if (const auto m = std::get_if<std::shared_ptr<cl::Manifold>>(&related); m && *m) objects.emplace((*m)->id(), *m);
    }
    if (const auto op = std::dynamic_pointer_cast<cl::Operator>(o))   // the manifolds an operator acts between: a step reads or makes on them
      for (const char* end : {"from_manifold", "to_manifold"}) {
        const cl::Related related = op->relation(end);
        if (const auto m = std::get_if<std::shared_ptr<cl::Manifold>>(&related); m && *m) objects.emplace((*m)->id(), *m);
      }
  }
  for (const auto& s : c.steps)
    if (s.op) objects[s.op->id()] = s.op;
  for (const auto& f : c.fields) {
    const auto m = std::get<std::shared_ptr<cl::Manifold>>(f->relation("manifold"));
    objects.emplace(m->id(), m);
    if (m->made_by())   // a product: its factors too (a step reads or makes on a factor)
      for (const auto& factor : cl::factor(m)) objects.emplace(factor->id(), factor);
  }
  std::map<std::size_t, Json> operation_of;
  for (const auto& entry : document.at("operations")) operation_of[entry.at("step").get<std::size_t>()] = entry;
  std::set<std::string> held;
  for (const auto& h : document.at("held")) held.insert(h.get<std::string>());
  // the objects each step reads, so a field step's output is kept when a later step reads it
  const auto read_after = [&](std::size_t from, const std::string& id) {
    for (std::size_t k = from; k < c.steps.size(); ++k) {
      for (const auto& [role, ref] : c.steps[k].inputs)
        if (ref == id) return true;
      if (c.steps[k].operator_id == id || c.steps[k].on == id) return true;
    }
    return false;
  };
  Json stages = Json::array();
  for (std::size_t i = 0; i < c.steps.size();) {
    const auto stage_started = std::chrono::steady_clock::now();
    if (!c.steps[i].operation.empty()) {
      Json pieces;
      const std::int64_t bytes_before = bytes_read();   // lane loop-wiring-2: the bytes this step reads (in one thread's run)
      const Json answer = run_operation(operation_of.at(i), objects, &pieces);
      if (record) {
        stages.push_back(Json{{"operation", c.steps[i].operation}, {"function", operation_of.at(i).at("function")}, {"step", i},
                              {"seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_started).count()}, {"bytes_read", bytes_read() - bytes_before}});
        if (!answer.is_null()) stages.back()["answer"] = answer;
        if (!pieces.is_null()) stages.back()["pieces"] = pieces;
      }
      ++i;
      continue;
    }
    // THE FIELD STEPS UNTIL THE NEXT IMPLEMENTATION: one composition of Operators on fields, composed first and run by the C++ engine
    Composition run;
    std::set<std::string> made_here, given_here;
    std::size_t j = i;
    for (; j < c.steps.size() && c.steps[j].operation.empty(); ++j) {
      const Step& s = c.steps[j];
      std::shared_ptr<cl::Operator> op = s.op;
      if (!op && !s.operator_id.empty()) op = as<cl::Operator>(objects, s.operator_id, "operator");
      if (!op) {
        const auto on = as<cl::Manifold>(objects, s.on, "manifold");
        op = cl::Operator::function(s.form, on, on, s.params, {}, s.name.empty() ? s.form : s.name, "0", "0");
      }
      for (const auto& [role, ref] : s.inputs)
        if (!made_here.count(ref) && given_here.insert(ref).second) run.fields.push_back(as<cl::Field>(objects, ref, "field"));
      run.steps.push_back(Step{op, s.inputs, s.output, s.name});
      made_here.insert(s.output);
    }
    for (std::size_t k = i; k < j; ++k)
      if (held.count(c.steps[k].output) || read_after(j, c.steps[k].output)) run.held.push_back(c.steps[k].output);
    if (!run.held.empty()) {
      Json part;
      for (auto& [id, object] : nxr::session::execute(run, record ? &part : nullptr)) objects[id] = std::move(object);
      if (record) stages.push_back(Json{{"fields", j - i}, {"run", part}, {"seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_started).count()}});
    }
    i = j;
  }
  if (record) *record = Json{{"stages", stages}, {"seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()}};
  std::map<std::string, std::shared_ptr<cl::Instance>> out;
  for (const auto& id : held) out[id] = objects.at(id);
  return out;
}

namespace {
// whether a made object's `when` holds: the parameter is stated (no "="), or its stated value equals the text after "="
bool when_holds(const ops::OperationSignature& signature, const ops::OperationObject& made, const Step& step) {
  if (made.when.empty()) return true;
  if (made.when[0] == '+') return step.inputs.count(made.when.substr(1)) || step.inputs.count(made.when.substr(1) + "_0");   // the step reads the object `role` (a list: its first entry)
  if (made.when[0] == '!') {   // lane loop-wiring: the step leaves the parameter unstated
    ops::OperationObject stated_form = made;
    stated_form.when = made.when.substr(1);
    return !when_holds(signature, stated_form, step);
  }
  const auto eq = made.when.find('=');
  const std::string name = made.when.substr(0, eq);
  bool declared = false;
  for (const auto& q : signature.parameters) declared = declared || q.name == name;
  if (!declared) throw std::invalid_argument(signature.function + ": the condition '" + made.when + "' of its '" + made.role + "' names no parameter it takes");
  const Json stated = stated_parameters(signature, step.params, step.operation + " " + signature.function + ": ");
  const Json& value = stated.contains(name) ? stated[name] : Json();
  if (value.is_null()) return false;
  if (eq == std::string::npos) return true;
  const std::string want = made.when.substr(eq + 1);
  return value.is_string() ? value.get<std::string>() == want : value.dump() == want;
}
}  // namespace

bool gives_object(const ops::OperationSignature& signature, const ops::OperationObject& made, const Step& step) {
  if (!when_holds(signature, made, step)) return false;
  if (!made.count.empty()) return true;   // a list: its entries are made (its count may be 0)
  if (!made.optional) return true;
  if (const auto named = step.outputs.find(made.role); named != step.outputs.end() && !named->second.empty()) return true;
  for (const auto& r : signature.reads)
    if (r.role == made.role) return !step.inputs.count(made.role);
  return false;
}

namespace {

// the entries of a list role a step names: role_0, role_1, ... in order (stopping at the first gap)
std::vector<std::string> list_entries(const std::string& role, const std::map<std::string, std::string>& named) {
  std::vector<std::string> out;
  for (std::size_t k = 0;; ++k) {
    const auto it = named.find(role + "_" + std::to_string(k));
    if (it == named.end()) return out;
    out.push_back(it->second);
  }
}

// a list's count, a formula of the stated whole parameters and the read lists' lengths (<role>_count)
std::int64_t list_count(const ops::OperationSignature& signature, const ops::OperationObject& made, const Step& step, const std::string& where) {
  std::map<std::string, double> numbers;
  for (const auto& r : signature.reads)
    if (!r.count.empty()) numbers[r.role + "_count"] = static_cast<double>(list_entries(r.role, step.inputs).size());
  const Json params = stated_parameters(signature, step.params, where);
  for (const auto& q : signature.parameters)
    if (q.kind == "whole" && params.contains(q.name) && params[q.name].is_number()) numbers[q.name] = params[q.name].get<double>();
  const auto e = ops::Expression::parse(made.count);
  std::vector<const double*> columns;
  for (const auto& v : e.variables()) {
    if (!numbers.count(v))
      throw std::invalid_argument(where + "the count of its list '" + made.role + "' (" + made.count + ") reads '" + v + "', which is neither a whole parameter stated nor a read list's length");
    columns.push_back(&numbers.at(v));
  }
  double n = 0;
  e.evaluate(columns, 1, &n);
  if (!(n >= 0) || std::floor(n) != n) throw std::invalid_argument(where + "its list '" + made.role + "' would hold " + std::to_string(n) + " objects (" + made.count + ")");
  return static_cast<std::int64_t>(n);
}

}  // namespace

std::vector<std::pair<const ops::OperationObject*, std::string>> made_roles(const ops::OperationSignature& signature, const Step& step) {
  const std::string where = step.operation + " " + signature.function + ": ";
  std::vector<std::pair<const ops::OperationObject*, std::string>> out;
  for (const auto& g : signature.gives) {
    if (!gives_object(signature, g, step)) continue;
    if (g.count.empty()) {
      out.emplace_back(&g, g.role);
      continue;
    }
    const std::int64_t n = list_count(signature, g, step, where);
    for (std::int64_t k = 0; k < n; ++k) out.emplace_back(&g, g.role + "_" + std::to_string(k));
  }
  return out;
}

// ── lane route-products: MADE MANIFOLDS IO DERIVES (io_derived_manifolds) ──
bool io_derived(const ops::OperationObject& made) { return made.object == "manifold" && (made.kind == "slice" || made.kind == "factor"); }

// lane route-products-2: a line's coordinates as an array (dispatch.h)
std::shared_ptr<const cl::ArraySource> line_coordinates(const cl::Manifold& manifold, std::string& why) {
  if (manifold.kind() == std::optional<std::string>("line")) {
    const Json n = manifold.property("n_vertices"), spacing = manifold.property("spacing"), origin = manifold.property("origin");
    if (n.is_number_integer() && spacing.is_number()) {
      const std::int64_t count = n.get<std::int64_t>();
      const double step = spacing.get<double>(), first = origin.is_number() ? origin.get<double>() : 0.0;
      std::vector<double> values(static_cast<std::size_t>(count));
      for (std::int64_t k = 0; k < count; ++k) values[static_cast<std::size_t>(k)] = first + static_cast<double>(k) * step;
      return cl::memory_source(std::move(values), {count});
    }
  }
  if (manifold.kind() == std::optional<std::string>("points"))
    if (const auto positions = manifold.array("positions"); positions && (positions->shape().size() == 1 || (positions->shape().size() == 2 && positions->shape()[1] == 1)))
      return positions;
  why = "is no line and no points of one coordinate";
  return nullptr;
}

std::map<std::string, std::shared_ptr<cl::Manifold>> io_derived_manifolds(const ops::OperationSignature& signature, const Json& reads, const Json& params,
                                                                           const ObjectLookup& object) {
  const std::string where = signature.function + ": ";
  std::map<std::string, std::shared_ptr<cl::Manifold>> out;
  const auto manifold_of_role = [&](const std::string& role) -> std::shared_ptr<cl::Manifold> {
    if (const auto it = out.find(role); it != out.end()) return it->second;
    if (!reads.contains(role) || !reads[role].is_string()) throw std::invalid_argument(where + "its '" + role + "' is no manifold it reads or made before");
    const std::string id = reads[role];
    if (!object) throw std::invalid_argument(where + "its made manifolds are io's, derived from the manifold '" + id + "' it reads: name the objects of this copy");
    const auto m = std::dynamic_pointer_cast<cl::Manifold>(object(id));
    if (!m) throw std::invalid_argument(where + "`" + role + "` is a manifold of this copy; '" + id + "' is none");
    return m;
  };
  for (const auto& g : signature.gives) {
    if (!io_derived(g)) continue;
    try {
      if (g.kind == "slice") {   // a volume's slice: the lattice's cells with `axis` at voxel `index` (io's Manifold::slice; its id io's, from the volume, the axis, the index)
        const auto volume = manifold_of_role(g.on);
        if (!cl::is_lattice_volume(*volume)) throw std::invalid_argument(where + "`" + g.on + "` is a volume manifold (a lattice), not '" + volume->name() + "'");
        if (!params.contains("axis") || !params["axis"].is_string() || !params.contains("index") || !params["index"].is_number_integer())
          throw std::invalid_argument(where + "a slice is made at the stated `axis` (a text) and `index` (a whole number)");
        out[g.role] = cl::Manifold::slice(volume, params["axis"].get<std::string>(), params["index"].get<std::int64_t>());
      } else {   // a factor of a product: `on` "role.N"
        const auto dot = g.on.rfind('.');
        if (dot == std::string::npos) throw std::invalid_argument(where + "its '" + g.role + "' names a factor as role.N, not '" + g.on + "'");
        const auto product = manifold_of_role(g.on.substr(0, dot));
        const std::size_t n = static_cast<std::size_t>(std::stoul(g.on.substr(dot + 1)));
        const auto factors = product->made_by() ? cl::factor(product) : std::vector<std::shared_ptr<cl::Manifold>>{};
        if (n >= factors.size()) throw std::invalid_argument(where + "'" + product->name() + "' is no product of more than " + std::to_string(n) + " factors (" + g.on + ")");
        out[g.role] = factors[n];
      }
    } catch (const io::Error& e) {
      throw std::invalid_argument(where + e.what());
    }
  }
  return out;
}

Json made_ids(const ops::OperationSignature& signature, const Step& step) { return made_ids(signature, step, ObjectLookup()); }

Json made_ids(const ops::OperationSignature& signature, const Step& step, const ObjectLookup& object) {
  const std::string where = step.operation + " " + signature.function + ": ";
  for (const auto& [key, value] : step.params.items()) {
    bool declared = false;
    for (const auto& q : signature.parameters) declared = declared || q.name == key;
    if (!declared) throw std::invalid_argument(where + "it takes no parameter '" + key + "'");
  }
  Json stated = stated_parameters(signature, step.params, where);
  for (const auto& q : signature.parameters)
    if (q.kind == "label") stated.erase(q.name);   // what names a made object, never how it is made
  io::Inputs inputs;
  for (const auto& r : signature.reads) {
    if (r.count.empty()) {
      if (const auto it = step.inputs.find(r.role); it != step.inputs.end()) inputs[r.role] = {it->second};
    } else if (auto entries = list_entries(r.role, step.inputs); !entries.empty()) {
      inputs[r.role] = std::move(entries);
    }
  }
  if (!step.over.empty()) inputs["over"] = {step.over};   // the partition a step runs over is part of how its objects are made
  const std::string derivation = io::derivation_id(step.operation, inputs, stated, signature.function + " 1");
  Json ids = Json::object();
  bool derived_by_io = false;
  for (const auto& [made, role] : made_roles(signature, step)) {
    ids[role] = io::made_id(derivation, role);
    derived_by_io = derived_by_io || io_derived(*made);
  }
  if (derived_by_io) {   // lane route-products: a made manifold io derives keeps io's id
    Json reads = Json::object();
    for (const auto& [role, id] : step.inputs) reads[role] = id;
    for (const auto& [role, manifold] : io_derived_manifolds(signature, reads, stated, object)) ids[role] = manifold->id();
  }
  return ids;
}

const ops::OperationSignature* signature_named(const Step& step) {
  const auto* d = ops::findOperation(step.operation);
  if (!d) return nullptr;
  if (!step.function.empty()) return ops::findSignature(step.operation, step.function);
  if (d->signatures.size() == 1) return &d->signatures[0];
  // SEVERAL IMPLEMENTATIONS AND NONE NAMED: the one whose every read that is neither optional nor derived the step names (a list by its first entry), when one alone does
  const ops::OperationSignature* found = nullptr;
  for (const auto& g : d->signatures) {
    if (g.pieces.empty() != step.over.empty()) continue;   // lane route-products-2: one run over pieces fits a step naming a partition (`over`), another one not
    bool fits = true;
    for (const auto& r : g.reads) {
      if (r.optional || (r.object == "manifold" && !r.on.empty())) continue;
      fits = fits && step.inputs.count(r.count.empty() ? r.role : r.role + "_0");
    }
    if (!fits) continue;
    if (found) return nullptr;
    found = &g;
  }
  return found;
}

const ops::OperationSignature& signature_of(const Step& step) {
  bind_implementations();
  const ops::OperationSignature* signature = signature_named(step);
  if (!signature) throw std::invalid_argument(step.operation + " " + step.function + ": no implementation of the library runs as a step");
  return *signature;
}

namespace {

// THE FACES' NAMES, read from the library rows: each (row, signature, face) that declares a face's name
struct FaceRow {
  const ops::OperationDeclaration* row;
  const ops::OperationSignature* signature;
  const ops::OperationFace* face;
};

std::vector<FaceRow> rows_named(const std::string& name) {
  std::vector<FaceRow> out;
  for (const auto& d : ops::operationLibrary())
    for (const auto& g : d.signatures)
      for (const auto& f : g.faces)
        if (f.name == name) out.push_back({&d, &g, &f});
  return out;
}

}  // namespace

bool is_face_name(const std::string& name) { return !rows_named(name).empty(); }

std::vector<std::string> face_names() {
  std::set<std::string> names;
  for (const auto& d : ops::operationLibrary())
    for (const auto& g : d.signatures)
      for (const auto& f : g.faces) names.insert(f.name);
  return {names.begin(), names.end()};
}

Step face_step(const std::string& name, const Json& arguments) {
  const std::vector<FaceRow> rows = rows_named(name);
  if (rows.empty()) throw std::invalid_argument(name + ": no library row runs under this name");
  // the row: the one, or the one whose selector's key the arguments name
  const FaceRow* chosen = rows.size() == 1 && rows[0].face->selector.empty() ? &rows[0] : nullptr;
  std::string selector, key;
  bool by_text = false;
  // lane route-inputs-2: A SELECTOR BY ARGUMENT PRESENCE ("+argument"): the first row whose argument the arguments name, else the row with no selector
  if (!chosen && std::any_of(rows.begin(), rows.end(), [](const FaceRow& r) { return !r.face->selector.empty() && r.face->selector[0] == '+'; })) {
    std::string named;
    for (const auto& r : rows) {
      const std::string& sel = r.face->selector;
      if (sel.empty() || sel[0] != '+') continue;
      named += (named.empty() ? "`" : " or `") + sel.substr(1) + "`";
      if (!chosen && arguments.contains(sel.substr(1)) && !arguments.at(sel.substr(1)).is_null()) chosen = &r;
    }
    if (!chosen)
      for (const auto& r : rows)
        if (r.face->selector.empty()) chosen = &r;
    if (!chosen) throw std::invalid_argument(name + ": name " + named + " (what it reads decides which implementation runs)");
  }
  if (!chosen) {
    selector = rows[0].face->selector.substr(0, rows[0].face->selector.find('='));
    std::string keys;
    for (const auto& r : rows) keys += (keys.empty() ? "" : " or ") + r.face->selector.substr(r.face->selector.find('=') + 1);
    const Json selected = arguments.value(selector, Json());
    by_text = selected.is_string();   // a text names the implementation (direction: "forward"); an object of one key also states its parameters
    if (!by_text && (!selected.is_object() || selected.size() != 1)) throw std::invalid_argument(name + ": `" + selector + "` is one of " + keys + ", as {\"<key>\": {its parameters}}, or the key as a text");
    key = by_text ? selected.get<std::string>() : selected.begin().key();
    for (const auto& r : rows)
      if (r.face->selector == selector + "=" + key) chosen = &r;
    if (!chosen) throw std::invalid_argument(name + ": `" + selector + "` is " + keys + ", not '" + key + "'");
    if (!by_text && !selected.begin().value().is_object()) throw std::invalid_argument(name + ": the " + selector + " '" + key + "' takes its parameters as an object");
  }
  const ops::OperationSignature& signature = *chosen->signature;
  Step step;
  step.operation = chosen->row->id;
  step.function = signature.function;
  Json params = Json::object();
  bool name_is_parameter = false;
  for (const auto& q : signature.parameters) name_is_parameter = name_is_parameter || q.name == "name";
  for (const auto& [argument, value] : arguments.items()) {
    if (argument == "made" || argument == selector) continue;
    if ((argument == "over" || argument == "memory") && !signature.pieces.empty()) {   // the partition a step over pieces runs over, and the bytes it may hold
      if (argument == "over") {
        if (!value.is_string()) throw std::invalid_argument(name + ": `over` is the id of a partition of a line into pieces");
        step.over = value.get<std::string>();
      } else {
        if (!value.is_number_integer() || value.get<std::int64_t>() < 1) throw std::invalid_argument(name + ": `memory` is a whole number of bytes of at least 1");
        step.memory = value.get<std::int64_t>();
      }
      continue;
    }
    if (argument == "name" && !name_is_parameter) {   // the stem of the made objects' names
      if (value.is_string()) step.name = value.get<std::string>();
      continue;
    }
    std::string role = argument;
    for (const auto& [older, renamed] : chosen->face->renames)
      if (older == argument) role = renamed;
    const ops::OperationObject* read = nullptr;
    for (const auto& r : signature.reads)
      if (r.role == role) read = &r;
    if (!read) {
      params[argument] = value;
      continue;
    }
    if (value.is_null()) continue;
    if (!read->count.empty()) {   // a list: its ids, in order, as role_0, role_1, ...
      if (!value.is_array() || value.empty()) throw std::invalid_argument(name + ": `" + argument + "` is a list of object ids");
      for (std::size_t k = 0; k < value.size(); ++k) {
        if (!value[k].is_string()) throw std::invalid_argument(name + ": `" + argument + "` holds object ids, not " + value[k].dump());
        step.inputs[role + "_" + std::to_string(k)] = value[k].get<std::string>();
      }
      continue;
    }
    if (!value.is_string()) throw std::invalid_argument(name + ": `" + argument + "` is an object's id, not " + value.dump());
    step.inputs[role] = value.get<std::string>();
  }
  if (!key.empty() && !by_text)
    for (const auto& [k, v] : arguments.at(selector).begin().value().items()) params[k] = v;
  for (const auto& [path, role] : chosen->face->lifts) {   // an object id inside a record: lifted into the list read `role`, the entry its index
    const std::string parameter = path.substr(0, path.find('.')), entry = path.substr(path.find('.') + 1);
    if (!params.contains(parameter) || !params[parameter].is_array()) continue;
    std::size_t next = 0;
    while (step.inputs.count(role + "_" + std::to_string(next))) ++next;
    for (auto& record : params[parameter]) {
      if (!record.is_object() || !record.contains(entry)) continue;
      if (!record[entry].is_string()) throw std::invalid_argument(name + ": `" + parameter + "` entry `" + entry + "` is an object's id, not " + record[entry].dump());
      step.inputs[role + "_" + std::to_string(next)] = record[entry].get<std::string>();
      record[entry] = next++;
    }
  }
  step.params = params;
  if (arguments.contains("made") && arguments["made"].is_object())
    for (const auto& [role, id] : arguments["made"].items())
      if (id.is_string()) step.outputs[role] = id.get<std::string>();
  return step;
}

Json face_ids(const std::string& name, const Json& arguments, const ObjectLookup& object) {
  Json given = arguments;
  given.erase("made");
  const Step step = face_step(name, given);
  const auto& signature = signature_of(step);
  for (const auto& r : signature.reads)   // an object it reads and that has no default is named
    if (!r.optional && (r.object != "manifold" || r.on.empty()) && (r.count.empty() ? !step.inputs.count(r.role) : !step.inputs.count(r.role + "_0")))
      throw std::invalid_argument(name + ": `" + r.role + "` names the " + r.object + " it reads (it has no default)");
  if (signature.answer.empty() && !signature.gives.empty() && made_roles(signature, step).empty())
    throw std::invalid_argument(name + ": nothing to make: none of the objects it makes follows an object it is given (" + signature.function + ")");
  return made_ids(signature, step, object);
}

std::vector<std::string> face_roles(const std::string& name, const Json& arguments) {
  Json given = arguments;
  given.erase("made");
  const Step step = face_step(name, given);
  std::vector<std::string> roles;
  for (const auto& [made, role] : made_roles(signature_of(step), step)) roles.push_back(role);
  return roles;
}

namespace {

// lane loop-wiring: THE PARTITION A FACE'S STEP RUNS OVER when its arguments name none (`over`): the partition a per-piece read was made over (io
// partition_of), or the one the face makes from its arguments (OperationFace::pieces_line, pieces_width, pieces_overlap), its id derived from the line, the
// width and the overlap (L-S04, a grid of a line). Null when the signature runs over no pieces or the face says neither.
std::shared_ptr<cl::Selection> face_partition(const std::string& name, const Step& step, const std::function<std::shared_ptr<cl::Instance>(const std::string&)>& object) {
  const ops::OperationSignature& signature = signature_of(step);
  if (signature.pieces.empty() || !step.over.empty()) return nullptr;
  for (const auto& r : signature.reads)
    if (r.role == signature.pieces && r.pieces == "each") {   // a per-piece read: the partition it keeps
      const auto it = step.inputs.find(r.role);
      const auto field = it == step.inputs.end() ? nullptr : std::dynamic_pointer_cast<cl::Field>(object(it->second));
      const auto values = field ? field->array("values") : nullptr;
      const auto partition = values ? cl::partition_of(*values) : nullptr;
      if (!partition)
        throw std::invalid_argument(name + ": its per-piece `" + r.role + "`" + (field ? " (" + field->name() + ")" : std::string()) +
                                    " was made over no partition into pieces (a field made one draw a piece by a step over pieces keeps its partition)");
      return partition;
    }
  const ops::OperationFace* face = nullptr;
  for (const auto& row : rows_named(name))
    if (row.row->id == step.operation && row.signature->function == step.function) face = row.face;
  if (!face || face->pieces_line.empty()) return nullptr;
  // the line: "role", "role.on" or "role.on.N"
  const std::string spec = face->pieces_line, role = spec.substr(0, spec.find('.'));
  const auto read = step.inputs.find(role);
  if (read == step.inputs.end()) throw std::invalid_argument(name + ": its pieces lie on the line of `" + role + "`, not given");
  auto held = object(read->second);
  std::shared_ptr<cl::Manifold> line = std::dynamic_pointer_cast<cl::Manifold>(held);
  if (spec.find(".on") != std::string::npos) {
    const auto field = std::dynamic_pointer_cast<cl::Field>(held);
    if (!field) throw std::invalid_argument(name + ": `" + role + "` is no field (its pieces lie on the line it lies on)");
    line = std::get<std::shared_ptr<cl::Manifold>>(field->relation("manifold"));
    if (const auto dot = spec.find(".on."); dot != std::string::npos) {
      const std::size_t n = static_cast<std::size_t>(std::stoul(spec.substr(dot + 4)));
      const auto factors = line && line->made_by() ? cl::factor(line) : std::vector<std::shared_ptr<cl::Manifold>>{};
      if (n >= factors.size())
        throw std::invalid_argument(name + ": `" + role + "` (" + field->name() + ") does not lie on a product of more than " + std::to_string(n) + " factors (its pieces lie on factor " + std::to_string(n) + ")");
      line = factors[n];
    }
  }
  const Json params = stated_parameters(signature, step.params, name + ": ");
  const auto evaluate = [&](const std::string& formula, const char* what) {
    const auto e = ops::Expression::parse(formula);
    std::map<std::string, double> numbers;
    std::vector<const double*> columns;
    for (const auto& v : e.variables()) {
      if (!params.contains(v) || !params[v].is_number()) throw std::invalid_argument(name + ": the pieces' " + what + " (" + formula + ") read '" + v + "', which is no number stated");
      numbers[v] = params[v].get<double>();
      columns.push_back(&numbers.at(v));
    }
    double value = 0;
    e.evaluate(columns, 1, &value);
    if (!(value >= 0) || std::floor(value) != value) throw std::invalid_argument(name + ": the pieces' " + what + " (" + formula + ") is " + std::to_string(value) + ", not a whole number of cells");
    return static_cast<std::int64_t>(value);
  };
  const std::int64_t width = evaluate(face->pieces_width, "width"), overlap = face->pieces_overlap.empty() ? 0 : evaluate(face->pieces_overlap, "overlap");
  if (!line) throw std::invalid_argument(name + ": its pieces lie on no line");
  const std::string id = io::made_id(io::derivation_id("L-S04", io::Inputs{{"line", {line->id()}}}, Json{{"width", width}, {"overlap", overlap}}, "pieces 1"), "partition");
  if (const auto known = std::dynamic_pointer_cast<cl::Selection>(object(id))) return known;   // made before (this copy holds it)
  try {
    return cl::Selection::pieces(line, width, overlap, line->name() + ": pieces of " + std::to_string(width), id);
  } catch (const std::exception& e) {
    throw std::invalid_argument(name + ": " + e.what());
  }
}

}  // namespace

static FaceRun run_face_step(const std::string& name, const Json& arguments, const std::function<std::shared_ptr<cl::Instance>(const std::string&)>& object) {
  Json named = arguments;
  if (!named.contains("made") || !named["made"].is_object() || named["made"].empty()) named["made"] = face_ids(name, arguments, object);
  Step step = face_step(name, named);
  std::shared_ptr<cl::Selection> made_partition;   // lane loop-wiring: a partition the face made, held with what it makes
  if (const auto partition = face_partition(name, step, object)) {
    step.over = partition->id();
    bool kept_by_a_read = false;   // the partition a per-piece read keeps (found again below), or one the face made
    for (const auto& [role, id] : step.inputs)
      if (const auto f = std::dynamic_pointer_cast<cl::Field>(object(id)))
        if (const auto values = f->array("values"))
          if (const auto kept = cl::partition_of(*values); kept && kept->id() == partition->id()) kept_by_a_read = true;
    if (!kept_by_a_read && !object(partition->id())) made_partition = partition;
  }
  Composition c;
  if (made_partition) c.objects.push_back(made_partition);
  for (const auto& [role, id] : step.inputs) {
    auto o = object(id);
    if (!o) {   // lane route-inputs-2: named by the class the signature reads under the role
      std::string what = "object";
      for (const auto& r : signature_of(step).reads)
        if (r.role == role || (!r.count.empty() && role.rfind(r.role + "_", 0) == 0)) what = r.object;
      throw std::invalid_argument(name + ": no " + what + " " + id + " (its " + role + ") in this copy");
    }
    if (const auto f = std::dynamic_pointer_cast<cl::Field>(o)) c.fields.push_back(f);
    else c.objects.push_back(std::move(o));
  }
  if (!step.over.empty() && !made_partition) {
    auto partition = object(step.over);
    if (!partition) {   // lane loop-wiring: the partition a per-piece read keeps, held by the field itself
      for (const auto& [role, id] : step.inputs)
        if (const auto f = std::dynamic_pointer_cast<cl::Field>(object(id)))
          if (const auto values = f->array("values"))
            if (const auto kept = cl::partition_of(*values); kept && kept->id() == step.over) partition = kept;
    }
    if (!partition) throw std::invalid_argument(name + ": no object " + step.over + " (its partition, `over`) in this copy");
    c.objects.push_back(std::move(partition));
  }
  c.steps.push_back(step);
  for (const auto& [role, id] : step.outputs) c.held.push_back(id);
  FaceRun out;
  Json record;
  auto objects = nxr::session::execute(c, &record);   // lane loop-wiring: through execute, so the engines are registered (the memory plan of a step over pieces reads theirs)
  for (const auto& [made, role] : made_roles(signature_of(step), step)) {   // in the order of the signature's gives, as a node's outputs are its roles in order
    const auto named = step.outputs.find(role);
    const auto it = named == step.outputs.end() ? objects.end() : objects.find(named->second);
    if (it != objects.end()) out.made.push_back(std::move(it->second));
  }
  if (made_partition) out.made.push_back(made_partition);   // lane loop-wiring: the partition the face made, held beside what it made
  for (const auto& stage : record.at("stages"))
    if (stage.contains("answer")) out.answer = stage.at("answer");
  return out;
}


// lane route-inputs-2: AN ANSWER FROM WHAT THE READS STATE (OperationSignature::answered_by), or null when one of its entries is not stated
namespace {
Json answer_from_reads(const ops::OperationSignature& signature, const Step& step, const std::function<std::shared_ptr<cl::Instance>(const std::string&)>& object) {
  Json answer = Json::object();
  for (const auto& entry : signature.answered_by) {
    const auto eq = entry.find("=@"), dot = entry.find('.', eq);
    if (eq == std::string::npos || dot == std::string::npos) throw std::logic_error(signature.function + ": its answered_by entry '" + entry + "' is not key=@role.attribute");
    const auto read = step.inputs.find(entry.substr(eq + 2, dot - eq - 2));
    const auto o = read == step.inputs.end() ? nullptr : object(read->second);
    if (!o) return Json();
    Json value;
    try {
      value = o->property(entry.substr(dot + 1));
    } catch (const std::exception&) {
      return Json();   // a class that states no such attribute
    }
    if (value.is_null()) return Json();
    answer[entry.substr(0, eq)] = value;
  }
  return answer;
}
// the argument of a face's call that names the read `role` (a face's renames read backwards)
std::string argument_of_role(const std::string& name, const Step& step, const std::string& role) {
  for (const auto& row : rows_named(name))
    if (row.row->id == step.operation && row.signature->function == step.function)
      for (const auto& [older, renamed] : row.face->renames)
        if (renamed == role) return older;
  return role;
}
}  // namespace

FaceRun run_face(const std::string& name, const Json& arguments, const std::function<std::shared_ptr<cl::Instance>(const std::string&)>& object) {
  return run_face(name, arguments, object, Keeper());
}

FaceRun run_face(const std::string& name, const Json& arguments, const std::function<std::shared_ptr<cl::Instance>(const std::string&)>& object, const Keeper& keep) {
  Json given = arguments;
  given.erase("made");
  const Step step = face_step(name, given);
  const ops::OperationSignature& signature = signature_of(step);
  if (!signature.answered_by.empty()) {
    if (Json answer = answer_from_reads(signature, step, object); !answer.is_null()) return FaceRun{{}, std::move(answer)};   // its rows answer: nothing runs
    if (!signature.by_factors.empty() && step.inputs.count(signature.by_factors))
      if (const auto product = std::dynamic_pointer_cast<cl::Manifold>(object(step.inputs.at(signature.by_factors))); product && product->made_by()) {
        const std::string argument = argument_of_role(name, step, signature.by_factors);
        const auto by = product->made_by();   // held: a range-for over a temporary's member reads freed memory
        for (const auto& factor : by->of) {   // each factor first, keeping what it keeps; then the product's from its factors'
          Json on_factor = given;
          on_factor[argument] = factor->id();
          const auto find = [&](const std::string& id) -> std::shared_ptr<cl::Instance> { return id == factor->id() ? factor : object(id); };
          (void)run_face(name, on_factor, find, keep);
        }
        if (Json answer = answer_from_reads(signature, step, object); !answer.is_null()) return FaceRun{{}, std::move(answer)};
        throw std::invalid_argument(name + ": the product " + product->name() + " states no " + signature.answered_by.front().substr(0, signature.answered_by.front().find('=')) +
                                    " from its factors' (nothing kept on them)");
      }
  }
  FaceRun out = run_face_step(name, arguments, object);
  if (keep)
    for (const auto& entry : signature.keeps) {   // "role.attribute=key": the answer's entry kept on the read object
      const auto dot = entry.find('.'), eq = entry.find('=');
      if (dot == std::string::npos || eq == std::string::npos || eq < dot) throw std::logic_error(signature.function + ": its keeps entry '" + entry + "' is not role.attribute=key");
      const auto read = step.inputs.find(entry.substr(0, dot));
      const std::string key = entry.substr(eq + 1);
      if (read == step.inputs.end() || !out.answer.is_object() || !out.answer.contains(key)) continue;
      keep(object(read->second), entry.substr(dot + 1, eq - dot - 1), out.answer.at(key));
    }
  return out;
}

}  // namespace nxr::session::dispatch
