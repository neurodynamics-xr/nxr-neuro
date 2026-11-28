// A dataset opened once (nxr/io/task/handle.h; issue #166): the open readers a handle keeps, the writer lock a write handle holds and lends to its commands.
#include "nxr/io/task/handle.h"

#include <unistd.h>

#include <cstdlib>
#include <map>
#include <mutex>
#include <random>

#include "commands_open.h"
#include "pieces.h"
#include "nxr/io/writer_lock.h"

namespace nxr::io::task {

namespace fs = std::filesystem;

namespace {
thread_local Handle* current = nullptr;   // the handle the commands of this thread work through (set by a HandleScope)

std::string canonical(const std::string& p) {
  std::error_code ec;
  const fs::path c = fs::weakly_canonical(p, ec);
  return ec ? p : c.string();
}
}  // namespace

struct Handle::Impl {
  std::string token;                     // names this handle (the owner of the writes in pieces it begins)
  std::string dataset, where, program;   // `where`: the dataset's canonical path (what a command's folder is compared with)
  Mode mode = Mode::read;
  bool closed = false;
  WriterLock lock;
  std::mutex busy;                       // held by a HandleScope: one call at a time
  std::optional<bool> catalogue;
  std::map<std::string, std::unique_ptr<DatasetWriter>> readers;   // by subject (a catalogue) and templates; the one-database dataset: one
  bool batching = false;
  std::map<std::string, std::unique_ptr<DatasetWriter>> writers;   // a batch's: by subject as the readers, each inside its open transaction

  std::string key_of(const std::string& folder, const std::optional<std::string>& subject) {
    if (!catalogue) catalogue = is_catalogue_dataset(folder);
    return *catalogue ? subject.value_or("") : std::string();
  }
  // every batch writer closed: committed (`commit`) or rolled back; the first failure returned
  std::exception_ptr finish_batch(bool commit) noexcept {
    std::exception_ptr failed;
    for (auto& [key, w] : writers) {
      try {
        if (commit) w->db().tx_commit(); else w->db().tx_rollback();
      } catch (...) {   // a failed COMMIT has rolled the transaction back already
        if (!failed) failed = std::current_exception();
      }
      try { w->close(); } catch (...) { if (!failed) failed = std::current_exception(); }
    }
    writers.clear();
    batching = false;
    return failed;
  }
};

Handle::Handle(const std::string& dataset, Mode mode, const std::string& program) : impl_(std::make_unique<Impl>()) {
  impl_->dataset = dataset;
  impl_->where = canonical(dataset);
  impl_->program = program;
  impl_->mode = mode;
  {
    static std::mt19937_64 rng{std::random_device{}()};
    static const char* hex = "0123456789abcdef";
    for (int i = 0; i < 16; ++i) impl_->token.push_back(hex[rng() & 15]);
  }
  if (mode == Mode::write) {
    impl_->lock = acquire_writer_lock(dataset, program);
    pieces::discard_orphans(dataset);   // the lock is ours: the unfinished writes of handles whose process is gone are rolled back, as the rows pending are
  }
}
Handle::~Handle() { try { close(); } catch (...) {} }
const std::string& Handle::dataset() const { return impl_->dataset; }
Handle::Mode Handle::mode() const { return impl_->mode; }
bool Handle::closed() const { return impl_->closed; }
std::string Handle::lock_file() const { return impl_->lock ? impl_->lock.file().string() : std::string(); }
void Handle::close() {
  if (impl_->closed) return;
  std::exception_ptr failed = impl_->batching ? impl_->finish_batch(true) : nullptr;
  impl_->closed = true;
  impl_->readers.clear();   // the databases first, the lock after them
  pieces::discard_owned(impl_->dataset, impl_->token);   // the writes in pieces this handle began and did not commit are rolled back
  if (impl_->lock) impl_->lock.release();
  if (failed) std::rethrow_exception(failed);
}

void Handle::begin_batch() {
  Impl& i = *impl_;
  if (i.closed) throw Refused("the handle of " + i.dataset + " is closed: open it again", true);
  if (i.mode != Mode::write) throw Refused("a batch of writes needs a write handle (open the dataset with mode write)", true);
  if (i.batching) throw Refused("a batch is already open on this handle: end it first", true);
  std::lock_guard<std::mutex> turn(i.busy);
  i.batching = true;
}
void Handle::end_batch() {
  if (!impl_->batching) return;
  std::lock_guard<std::mutex> turn(impl_->busy);
  if (auto failed = impl_->finish_batch(true)) std::rethrow_exception(failed);
}
void Handle::abort_batch() noexcept {
  if (!impl_->batching) return;
  std::lock_guard<std::mutex> turn(impl_->busy);
  (void)impl_->finish_batch(false);
}
bool Handle::batching() const { return impl_->batching; }

struct HandleScope::State {
  Handle* handle = nullptr;
  Handle* previous = nullptr;
  std::unique_lock<std::mutex> turn;
  bool lent = false;                      // the writer lock lent through the environment
  std::optional<std::string> env_before;
};

HandleScope::HandleScope(Handle* handle) : s_(std::make_unique<State>()) {
  if (!handle) return;
  Handle::Impl& i = *handle->impl_;
  if (i.closed)
    throw Refused("the handle of " + i.dataset + " is closed" + (i.mode == Handle::Mode::write ? " (its writer lock released)" : "") + ": open it again", true);
  s_->turn = std::unique_lock<std::mutex>(i.busy);
  s_->handle = handle;
  s_->previous = current;
  current = handle;
  if (i.lock) {   // the commands borrow the lock the handle holds
    if (const char* e = std::getenv(kWriterLockEnv)) s_->env_before = e;
    // the pid the lock file names (this process's: in WebAssembly under Node, the host's process.pid, not Emscripten's stand-in)
    long long pid = ::getpid();
    if (const auto h = read_writer_lock(i.lock.file().parent_path()); h && h->contains("pid") && (*h)["pid"].is_number_integer()) pid = (*h)["pid"].get<long long>();
    const std::string held = i.lock.file().string() + ":" + std::to_string(pid);
    ::setenv(kWriterLockEnv, held.c_str(), 1);
    s_->lent = true;
  }
}
HandleScope::~HandleScope() {
  if (!s_ || !s_->handle) return;
  current = s_->previous;
  if (s_->lent) {
    if (s_->env_before) ::setenv(kWriterLockEnv, s_->env_before->c_str(), 1);
    else ::unsetenv(kWriterLockEnv);
  }
}

std::optional<std::string> current_handle_token(const std::string& dataset) {
  return current && !current->impl_->closed && canonical(dataset) == current->impl_->where ? std::optional<std::string>(current->impl_->token) : std::nullopt;
}

Lease open_reader(const std::string& folder, const std::optional<std::string>& subject, const Progress& progress) {
  using namespace commands_detail;
  Handle* h = current;
  if (h && !h->impl_->closed && canonical(folder) == h->impl_->where) {
    Handle::Impl& i = *h->impl_;
    const std::string key = i.key_of(folder, subject);
    if (const auto b = i.writers.find(key); b != i.writers.end()) return Lease(b->second.get());   // a batch's writer: what the batch wrote is read
    const auto it = i.readers.find(key);
    if (it != i.readers.end()) return Lease(it->second.get());
    auto w = std::make_unique<DatasetWriter>(open_dataset(folder, subject, reader(), progress));
    DatasetWriter* p = w.get();
    i.readers.emplace(key, std::move(w));
    return Lease(p);
  }
  return Lease(open_dataset(folder, subject, reader(), progress));
}

Lease open_writing(const std::string& folder, const std::optional<std::string>& subject, const Progress& progress) {
  using namespace commands_detail;
  Handle* h = current;
  if (h && !h->impl_->closed && h->impl_->batching && canonical(folder) == h->impl_->where) {
    Handle::Impl& i = *h->impl_;
    const std::string key = i.key_of(folder, subject);
    if (const auto it = i.writers.find(key); it != i.writers.end()) return Lease(it->second.get());
    i.readers.erase(key);   // the subject is read through its batch writer from now on
    auto w = std::make_unique<DatasetWriter>(open_dataset(folder, subject, OpenOptions{}, progress));
    w->db().tx_begin();     // the batch's ONE transaction: each command's unit is a savepoint of it
    DatasetWriter* p = w.get();
    i.writers.emplace(key, std::move(w));
    return Lease(p);
  }
  return Lease(open_dataset(folder, subject, OpenOptions{}, progress));
}

}  // namespace nxr::io::task
