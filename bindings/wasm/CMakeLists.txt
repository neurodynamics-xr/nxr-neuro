# ── nxr-compute-wasm — WebAssembly binding for browser apps ──────────
#
# Compiled via Emscripten using emcmake / emmake. Produces:
#   build_wasm/nxr_compute.js     — ES-module factory function
#   build_wasm/nxr_compute.wasm   — WebAssembly binary
#
# Usage from JS:
#   import createNxrComputeModule from './nxr_compute.js'
#   const nxr-compute = await createNxrComputeModule()
#   const surface = nxr-compute['geometry.surfaceArrays'](verts, faces)   // the surface as data; every function is `<toolbox>.<function>`
#
# This target only builds when CMake is configured with the
# Emscripten toolchain (i.e. via emcmake). It links the nxr-compute
# static library — *not* cxf-io, since file I/O is a JS-side
# concern in the browser.

if(NOT EMSCRIPTEN)
    message(WARNING "nxr-compute-wasm: EMSCRIPTEN not defined — skipping target. "
                    "Build with: emcmake cmake -B build_wasm && emmake make -C build_wasm")
    return()
endif()

add_executable(nxr_compute_wasm src/nxr_compute_wasm.cpp src/selection.cpp src/levels.cpp src/operations.cpp)
set_target_properties(nxr_compute_wasm PROPERTIES
    OUTPUT_NAME nxr_compute
    SUFFIX ".js"        # Emscripten executable → .js + .wasm pair
)
target_link_libraries(nxr_compute_wasm PRIVATE nxr_compute)

# ── Emscripten link options ─────────────────────────────────
#
# --bind                       Enable Embind (C++ ↔ JS class binding)
# MODULARIZE                   Emit factory function rather than runtime IIFE
# EXPORT_NAME=createNxrComputeModule  Name of the factory
# EXPORT_ES6                   Emit ES module (`export default`)
# ALLOW_MEMORY_GROWTH          Linear memory grows on demand (no fixed cap)
# INITIAL_MEMORY=64MB          Enough for a cortex mesh context and its
#                              geodesic paths without a grow. A large
#                              eigensolve grows the heap (ALLOW_MEMORY_GROWTH);
#                              each grow() re-binds the HEAP views, which the
#                              bindings never cache (results are .slice()d
#                              copies; getValue/setValue re-read the view).
#                              512 MB was reserved up front before 2026-09-29
#                              and can fail to allocate in a low-memory tab.
# MAXIMUM_MEMORY=2GB           Browser-side cap
# ENVIRONMENT=web,node,worker  Run in any of these
# NO_EXIT_RUNTIME=1            Keep the runtime alive after main() (so the
#                              module doesn't get torn down)
# EXPORT_EXCEPTION_HANDLING_HELPERS=1  C++ exceptions are native wasm exceptions (-fwasm-exceptions, set for the whole build in
#                              the top-level CMakeLists); this exports getExceptionMessage for them. The old
#                              DISABLE_EXCEPTION_CATCHING=0 (JS exceptions) cannot be combined with -fwasm-exceptions.
# EXPORTED_RUNTIME_METHODS     Heap typed-array views + helpers used by:
#                              • embind's `convertJSArrayToNumberVector`
#                                (HEAPU8 — required for typed-array → C++
#                                vector marshalling; missing it makes ALL
#                                method calls that take typed-array args
#                                crash with "memory access out of bounds"
#                                in the Node embind path)
#                              • exception decoding (UTF8ToString —
#                                lets JS callers read C++ what() strings
#                                without manually walking the heap)
#                              • cancel/progress slots in solveEigenmodes
#                                (getValue/setValue — generic accessors
#                                so callers can avoid manual `Module.HEAP32[ptr>>2]`)
# EXPORTED_FUNCTIONS           _malloc/_free needed by useEigensolve to
#                              allocate cancel + progress int32 slots in
#                              the WASM heap and pass their pointers in.
# STACK_SIZE                   8 MB. Default is 64 KB, which is too small
#                              for Eigen's SimplicialLLT factorize on a
#                              ~14k-vertex Laplacian — it traps with
#                              "memory access out of bounds" because the
#                              elimination-tree traversal blows the stack.
target_link_options(nxr_compute_wasm PRIVATE
    "--bind"
    "-sMODULARIZE=1"
    "-sEXPORT_NAME=createNxrComputeModule"
    "-sEXPORT_ES6=1"
    "-sALLOW_MEMORY_GROWTH=1"
    "-sINITIAL_MEMORY=67108864"
    "-sMAXIMUM_MEMORY=2147483648"
    "-sSTACK_SIZE=8388608"
    "-sENVIRONMENT=web,node,worker"
    "-sNO_EXIT_RUNTIME=1"
    "-sEXPORT_EXCEPTION_HANDLING_HELPERS=1"
    # `getExceptionMessage` is required for Embind exceptions to surface
    # their .message string to JS catch blocks. Without it, JS consumers
    # see `[object Object]` instead of `[ERR_CODE] message | hint: ...`.
    "-sEXPORTED_RUNTIME_METHODS=['HEAP8','HEAPU8','HEAP16','HEAPU16','HEAP32','HEAPU32','HEAPF32','HEAPF64','UTF8ToString','getValue','setValue','getExceptionMessage']"
    "-sEXPORTED_FUNCTIONS=['_malloc','_free']"
)

# Release build: -O3 + LTO. Adds a few minutes to link but produces a
# noticeably smaller / faster .wasm. Override by passing -DCMAKE_BUILD_TYPE
# at configure time.
if(CMAKE_BUILD_TYPE STREQUAL "Release" OR NOT CMAKE_BUILD_TYPE)
    target_compile_options(nxr_compute_wasm PRIVATE -O3)
    target_link_options(nxr_compute_wasm    PRIVATE -O3 -flto)
endif()

# Place outputs at build_wasm/ root for predictable paths.
set_target_properties(nxr_compute_wasm PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
