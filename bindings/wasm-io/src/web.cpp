// The browser module's own part (web.mjs): what src/binding.cpp gives the Node module and src/core.cpp needs, plus THE GRANTED FOLDERS.
// A folder the user grants (File System Access) or the origin-private file system is mounted at /granted/<name> (js/granted.lib.js: Emscripten's OPFS
// backend, each call suspending WebAssembly while the browser's promise settles, JSPI). io then reads and writes it through its own paths, as on a disk: the
// dataset's catalogue, the subject packages' SQLite databases and shards, the writer lock. The functions that reach it are bound `async` (they return a
// Promise in JavaScript); the session's other calls stay synchronous.
#include <emscripten/bind.h>
#include <emscripten/wasmfs.h>

#include <map>
#include <memory>
#include <string>

#include "nxr/io/task/commands.h"
#include "nxr/io/task/handle.h"

namespace {
using emscripten::val;
namespace task = nxr::io::task;

std::map<int, std::unique_ptr<task::Handle>>& handles() {
  static std::map<int, std::unique_ptr<task::Handle>> h;
  return h;
}
int next_handle = 1;

// a refusal as a JavaScript error carrying the library's code (js/core.mjs makes it an NxrError)
template <class F>
val guarded(F&& f) {
  std::string message, code;
  try {
    return f();
  } catch (const task::Refused& e) {
    message = e.what(); code = "refused";
  } catch (const std::exception& e) {
    message = e.what(); code = "internal";
  }
  val err = val::global("Error").new_(message);
  err.set("code", code);
  err.throw_();
  return val::undefined();
}

// /granted, once: its entries are the folders js/web.mjs registers (Module.nxrGranted)
val mount_granted() {
  static bool mounted = false;
  return guarded([&] {
    if (!mounted && wasmfs_create_directory("/granted", 0777, wasmfs_create_opfs_backend()) != 0) throw std::runtime_error("the granted folders could not be mounted at /granted");
    mounted = true;
    return val("/granted");
  });
}

const char* const kProgram = "nxr-neuro web " NXR_NEURO_VERSION;

val create_dataset(const std::string& folder) {
  return guarded([&] {
    task::CreateDatasetRequest rq;
    rq.dataset = folder;
    rq.created_by = kProgram;
    return val(task::create_dataset(rq).result.dump());
  });
}

val create_subject(const std::string& folder, const std::string& name) {
  return guarded([&] {
    task::CreateSubjectRequest rq;
    rq.dataset = folder;
    rq.name = name;
    rq.created_by = kProgram;
    return val(task::create_subject(rq).result.dump());
  });
}

// a dataset opened once (task/handle.h): 'write' takes its writer lock now and holds it until closed
val open_handle(const std::string& folder, const std::string& mode) {
  return guarded([&] {
    if (mode != "read" && mode != "write") throw task::Refused("mode is 'read' or 'write' (got '" + mode + "')", true);
    const int id = next_handle++;
    handles()[id] = std::make_unique<task::Handle>(folder, mode == "write" ? task::Handle::Mode::write : task::Handle::Mode::read, kProgram);
    return val(id);
  });
}

val close_handle(int id) {
  return guarded([&] {
    const auto it = handles().find(id);
    if (it != handles().end()) { it->second->close(); handles().erase(it); }
    return val::undefined();
  });
}
}  // namespace

namespace nxr_wasm {
task::Handle* handle_of(int id) {
  if (id == 0) return nullptr;
  const auto it = handles().find(id);
  if (it == handles().end()) throw task::Refused("the handle is closed: open it again", true);
  return it->second.get();
}
}  // namespace nxr_wasm

EMSCRIPTEN_BINDINGS(nxr_neuro_web) {
  emscripten::function("nxrVersion", +[] { return std::string(NXR_NEURO_VERSION); });
  emscripten::function("mount_granted", &mount_granted, emscripten::async());
  emscripten::function("create_dataset_io", &create_dataset, emscripten::async());
  emscripten::function("create_subject_io", &create_subject, emscripten::async());
  emscripten::function("open_handle_io", &open_handle, emscripten::async());
  emscripten::function("close_handle_io", &close_handle, emscripten::async());
}
