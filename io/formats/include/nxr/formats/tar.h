// tar archives (POSIX.1-2001 ustar, with pax extended headers and GNU long names), plain or gzip-compressed (.tar.gz, .tgz: found from the bytes, 1f 8b): the regular
// members' names and bytes. Pure: bytes in. The whole archive is held (inflated) in memory, under a size cap (a bomb guard); every header's checksum is checked; links, devices
// and folders are not members (never followed). A truncated archive or a bad checksum is code::format.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace nxr::formats::tar {

struct Member {
  std::string name;                // as stored, `/` separated (the pax `path`, a GNU long name, or prefix/name)
  std::uint64_t offset = 0, size = 0;
};

class Archive {
 public:
  // `bytes`: the archive as read from its file; gzip-compressed bytes are inflated first (at most `max_size` bytes once inflated)
  static Archive from_bytes(const std::vector<unsigned char>& bytes, std::uint64_t max_size = std::uint64_t(1) << 33);
  static Archive open_file(const std::string& path, std::uint64_t max_size = std::uint64_t(1) << 33);
  const std::vector<Member>& members() const { return members_; }
  std::vector<unsigned char> read(const Member& m) const;

 private:
  std::vector<unsigned char> data_;
  std::vector<Member> members_;
};

// A ustar archive of regular files (names under 100 bytes), uncompressed: for tests and exporters.
std::vector<unsigned char> write(const std::vector<std::pair<std::string, std::vector<unsigned char>>>& files);

}  // namespace nxr::formats::tar
