// `keep object`: the store as the writer (task/commands.h, KeepObjectRequest).
#include <filesystem>

#include "nxr/io/errors.h"
#include "nxr/io/object_store.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/task/handle.h"
#include "nxr/io/task/task.h"
#include "nxr/io/types.h"
#include "nxr/io/writer.h"

namespace nxr::io::task {

namespace fs = std::filesystem;

CommandResult keep_object(const KeepObjectRequest& rq, const Progress& progress) {
  if (rq.records.empty() || rq.id.empty() || rq.name.empty()) throw Refused("keep object: an object is kept with its id, its name and its record");
  if (rq.records.back().id() != rq.id) throw Refused("keep object: the last record is the object's own (" + rq.id + "), not " + rq.records.back().id());
  Lease lease = open_writing(rq.dataset, rq.subject, progress);
  DatasetWriter& ds = *lease;
  OpenSubjectOptions oo;
  oo.created_by = rq.created_by;
  SubjectWriter sub = SubjectWriter::open(ds, rq.subject, oo);
  const fs::path file = ds.root() / "store.sqlite";
  if (!fs::exists(file)) throw Refused(ds.root().string() + ": no object store (convert it first: nxr-neuro migrate store --package " + ds.root().string() + ")");
  std::vector<ObjectRecord> records = rq.records;
  ObjectRecord& own = records.back();
  Json written = Json::array();
  for (auto& a : own.arrays) {   // its arrays first: a record never names bytes that are not there
    if (a.value("layout", std::string()) == "analytic") continue;
    if (rq.state == StoredState::recipe) {   // A RECIPE: no array written; its row says where the array would be and what it would hold, nothing about a file
      const std::string part = a.value("part", std::string());
      a["path"] = "objects/" + rq.id + "/" + part;
      if (const auto in = rq.arrays.find(part); in != rq.arrays.end()) {
        a["dtype"] = in->second.dtype;
        a["shape"] = in->second.shape;
      }
      for (const char* about_a_file : {"chunks", "codecs", "fill_value"}) a.erase(about_a_file);
      continue;
    }
    const std::string part = a.value("part", std::string());
    const auto in = rq.arrays.find(part);
    if (in == rq.arrays.end()) throw Refused("keep object '" + rq.name + "': no values for its array '" + part + "'");
    if (!in->second.in_memory) throw Refused("keep object '" + rq.name + "': its array '" + part + "' is handed over in memory");
    const std::string path = "objects/" + rq.id + "/" + part;
    const ArrayMeta meta = sub.write_array(path, ArrayView{in->second.bytes.data(), dtype_from_string(in->second.dtype), in->second.shape});
    a["path"] = path;
    a["dtype"] = in->second.dtype;
    a["shape"] = in->second.shape;
    // ITS LAYOUT ON THE ROW (#438): the inner chunk, and in `codecs` everything else its zarr.json states (the codec chain, the chunk grid, the key separator, the
    // data type), so a reader makes the array from the row and opens no zarr.json; the zarr.json stays the array's file for every other Zarr reader
    a["chunks"] = meta.chunks;
    a["codecs"] = Json{{"codecs", meta.codecs}, {"chunk_grid", meta.grid}, {"chunk_key_separator", meta.separator}, {"data_type", meta.data_type}};
    a["fill_value"] = meta.fill_value;
    written.push_back(path);
  }
  ObjectStore store = ObjectStore::open(file);
  // what it names with arrays in memory must be kept already (kept earlier in the same run: its rows there, its arrays written): never rows naming no bytes
  for (std::size_t k = 0; k + 1 < records.size(); ++k)
    for (const auto& a : records[k].arrays)
      if (a.value("path", std::string()).rfind("memory:", 0) == 0 && !store.object(records[k].id()))
        throw Refused("keep object '" + rq.name + "': it names an object with arrays the store does not hold (" + records[k].id() + "): store that one first");
  for (std::size_t k = 0; k + 1 < records.size(); ++k) store.keep(records[k]);
  store.keep(own, rq.state);
  store.set_ref(RefScope{sub.id(), ""}, rq.name, rq.id);
  store.close();
  CommandResult out;
  out.result = Json{{"stored", "object"}, {"name", rq.name}, {"id", rq.id}, {"arrays", written}, {"state", text(rq.state)}};
  return out;
}

CommandResult keep_homology(const KeepHomologyRequest& rq, const Progress& progress) {
  if (rq.manifold.empty() || rq.betti.empty()) throw Refused("keep homology: a manifold's Betti numbers are kept with its id and one number a rank");
  Lease lease = open_writing(rq.dataset, rq.subject, progress);
  DatasetWriter& ds = *lease;
  const fs::path file = ds.root() / "store.sqlite";
  if (!fs::exists(file)) throw Refused(ds.root().string() + ": no object store (convert it first: nxr-neuro migrate store --package " + ds.root().string() + ")");
  ObjectStore store = ObjectStore::open(file);
  const auto kept = store.object(rq.manifold);
  if (!kept || kept->cls != "manifold") throw Refused("keep homology: " + rq.manifold + " is no manifold of the store");
  store.keep_homology(rq.manifold, rq.betti);
  store.close();
  CommandResult out;
  out.result = Json{{"kept", "homology"}, {"manifold", rq.manifold}, {"betti", rq.betti}};
  return out;
}

}  // namespace nxr::io::task
