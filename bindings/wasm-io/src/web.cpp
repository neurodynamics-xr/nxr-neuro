// The browser module's own part (web.mjs): what src/binding.cpp gives the Node module and src/core.cpp needs, without the commands or a disk.
// No dataset is opened here, so there is no handle: a session made sequencer orders its operations and stores nothing.
#include <emscripten/bind.h>

#include <string>

#include "nxr/io/task/handle.h"
#include "nxr/io/task/commands.h"

namespace nxr_wasm {
nxr::io::task::Handle* handle_of(int id) {
  if (id == 0) return nullptr;
  throw nxr::io::task::Refused("the browser module opens no dataset, so it holds no handle: storing from a browser is not built yet", true);
}
}  // namespace nxr_wasm

EMSCRIPTEN_BINDINGS(nxr_neuro_web) { emscripten::function("nxrVersion", +[] { return std::string(NXR_NEURO_VERSION); }); }
