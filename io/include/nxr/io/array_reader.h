// nxr-io — read a Zarr v3 array exactly as nxr writes it: one chunk or a regular grid, optionally `sharding_indexed`
// (an inner chunk is read through the shard's index, only those a region touches); codecs bytes · blosc · zstd · gzip ·
// crc32c. A missing chunk is the fill value only when it was never written: one the store's
// record holds (Store::recorded) is an error; with no record to tell, the fill is warned and noted (unrecorded_fills). Values come back as raw little-endian bytes in C order.
#pragma once
#include <cstdint>
#include <string>
#include <memory>
#include <vector>

#include <nlohmann/json.hpp>

#include "nxr/io/store.h"
#include "nxr/io/types.h"

namespace nxr::io {

// The arrays (store keys) this process filled a missing chunk of with no record saying it was never written, and how many such fills there were.
// A unit notes them in its outputs' producer_json.
std::vector<std::string> unrecorded_fills();
std::uint64_t unrecorded_fill_count();
// How many arrays this process has opened for reading (every array read opens one): what a check that reads metadata only counts.
std::uint64_t arrays_opened();

class ArrayReader {
 public:
  // Open the array whose `zarr.json` is at `<key>/zarr.json` in `store` (the store must outlive the reader). Throws ZarrIOError / ZarrFormatError.
  static ArrayReader open(const Store& store, const std::string& key);
  // The array at `key` as `zarr_json` describes it (the document its zarr.json holds, made from the package's array row): no zarr.json is read, only chunks.
  static ArrayReader open_described(const Store& store, const std::string& key, const nlohmann::json& zarr_json);
  // The same, the reader keeping the store alive (a store made for this one array).
  static ArrayReader open(std::shared_ptr<const Store> store, const std::string& key);
  ArrayReader(ArrayReader&&) noexcept;
  ArrayReader& operator=(ArrayReader&&) noexcept;
  ~ArrayReader();

  const std::vector<std::int64_t>& shape() const;
  DType dtype() const;
  std::size_t itemsize() const;

  // The whole array.
  std::vector<std::uint8_t> read() const;
  // The region [start, stop) along every axis (clipped to the shape is an error: stop <= shape).
  std::vector<std::uint8_t> read(const std::vector<std::int64_t>& start,
                                 const std::vector<std::int64_t>& stop) const;

 private:
  struct Impl;
  explicit ArrayReader(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace nxr::io
