// nxr-io — A DATASET OPENED ONCE (docs/specs/2026-11-19-io-service.md, rule 6, 6.1; issue #166): what `nxr_neuro.open(dataset, mode)` and `nxr.open(dataset, mode)` hold.
//
//   task::Handle h("/data/cohort", task::Handle::Mode::write, "nxr-neuro 0.1");   // write: the dataset's writer lock is taken now and held until close()
//   { task::HandleScope use(&h);  task::add_field(request); task::read_field(...); }   // the commands called inside borrow the handle
//
// What a handle keeps between calls:
// - A READER (the commands that only read: `read <class>`, `list recordings | kernels | results`, `show subject`, `query measurements`, ...) opens the subject's database ONCE,
//   read-only (#144: it never migrates, recovers or locks), and keeps it open across calls (`open_reader`). Opened lazily, one for each subject.
// - A WRITE command opens its own database for the length of its unit and closes it: a subject package's record and content hash are finished when its writer closes, so a
//   write is never left half-finished between calls. A write handle's commands borrow the lock the handle holds (io's handshake NXR_WRITER_LOCK_HELD), so another process's
//   write is refused (`writer_lock_held`) until `close()`. In a BATCH (`begin_batch`, below) the write commands share one writer a subject and one transaction instead.
// - A read handle takes no lock.
// A command called with no handle opens and closes what it needs, as before. A handle only applies to commands on ITS dataset (the same folder). A handle is used by one
// call at a time (a scope holds its mutex).
#pragma once
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "nxr/io/task/commands.h"
#include "nxr/io/writer.h"

namespace nxr::io::task {

class Lease;

class Handle {
 public:
  enum class Mode { read, write };
  /** open a handle on `dataset` (a catalogue, or a one-database dataset); `write` takes its writer lock (`writer_lock_held` when another live writer holds it) */
  Handle(const std::string& dataset, Mode mode, const std::string& program);
  Handle(const Handle&) = delete;
  Handle& operator=(const Handle&) = delete;
  ~Handle();

  const std::string& dataset() const;
  Mode mode() const;
  bool closed() const;
  /** a write handle's lock file (empty for a read handle) */
  std::string lock_file() const;
  /** close the open readers and release the writer lock; every later call through the handle is refused. Closing twice is not an error. A batch still open is ended
   *  (`end_batch`) first. */
  void close();

  // A BATCH OF WRITES (a write handle only). Closing a subject package's writer refreshes its record: its content hash, computed from every row the package holds, and the
  // catalogue's entry. That cost grows with the package, and a command that opens and closes its own writer pays it on every call. Between `begin_batch()` and
  // `end_batch()`, every write command through the handle works in its subject's ONE writer, opened on first use and kept open, inside ONE transaction (each command's
  // unit is a savepoint of it, so a refused command rolls back alone); the read commands through the handle read that writer, so they see what the batch wrote.
  // `end_batch()` commits the transaction once and closes each writer once: one commit, one record, one content hash, one catalogue update a subject. Another process
  // sees nothing of the batch until then. `abort_batch()` rolls every row of the batch back and closes the writers (the arrays already written are left as keys no row
  // names, as after any write that fails between its bytes and its row; a later write of the same path replaces them).
  void begin_batch();
  /** commit the batch and close its writers (the first failure is thrown after every writer is closed); not batching: nothing to do */
  void end_batch();
  /** roll the batch back and close its writers (never throws); not batching: nothing to do */
  void abort_batch() noexcept;
  bool batching() const;

 private:
  friend class HandleScope;
  friend class Lease;
  friend std::optional<std::string> current_handle_token(const std::string&);
  friend Lease open_reader(const std::string&, const std::optional<std::string>&, const Progress&);
  friend Lease open_writing(const std::string&, const std::optional<std::string>&, const Progress&);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/** While alive, the commands called on this thread work through the handle (its dataset only). A null handle is no handle. Refuses a closed handle (`Refused`). */
class HandleScope {
 public:
  explicit HandleScope(Handle* handle);
  HandleScope(const HandleScope&) = delete;
  HandleScope& operator=(const HandleScope&) = delete;
  ~HandleScope();

 private:
  struct State;
  std::unique_ptr<State> s_;
};

/** A token naming the handle the commands of this thread work through on `dataset` (none: no handle, or a handle of another dataset): what a write in pieces records as its owner (commands.h `PieceOptions`). */
std::optional<std::string> current_handle_token(const std::string& dataset);

/** An opened dataset a command works on: its own (closed with the lease), or a handle's (kept open). Use `*lease` as the DatasetWriter. */
class Lease {
 public:
  explicit Lease(DatasetWriter own) : own_(std::move(own)), ref_(&*own_) {}
  explicit Lease(DatasetWriter* borrowed) : ref_(borrowed) {}
  Lease(Lease&& o) noexcept : own_(std::move(o.own_)), ref_(own_ ? &*own_ : o.ref_) {}
  Lease& operator=(Lease&&) = delete;
  DatasetWriter& operator*() { return *ref_; }
  DatasetWriter* operator->() { return ref_; }

 private:
  std::optional<DatasetWriter> own_;
  DatasetWriter* ref_;
};

/** The dataset a READ-ONLY command works on: a catalogue's subject package (found through the catalogue; `subject` required), or a one-database dataset (store formats 50 to 52),
 *  opened read-only, no lock, no recovery. Through a handle on `folder`, the handle's open reader (opened on first use); otherwise a reader of its own. */
Lease open_reader(const std::string& folder, const std::optional<std::string>& subject, const Progress& progress = {});

/** The dataset a WRITE command works on (opened to write, as `open_dataset` opens it): through a handle on `folder` with a batch open, the batch's writer of that subject
 *  (opened on first use, its transaction begun); otherwise a writer of its own, closed with the lease. */
Lease open_writing(const std::string& folder, const std::optional<std::string>& subject, const Progress& progress = {});

}  // namespace nxr::io::task
