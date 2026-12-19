# nxr-io in WebAssembly (Emscripten). For now the build and its smoke test; the binding (the JavaScript interface) comes once its target is chosen.
add_executable(nxr_io_wasm_smoke smoke.cpp)
target_link_libraries(nxr_io_wasm_smoke PRIVATE nxr_io)
# NODERAWFS: in Node the WASM reads and writes the real disk (the smoke test only; a browser build mounts its storage instead). ALLOW_MEMORY_GROWTH: arrays of any size.
target_link_options(nxr_io_wasm_smoke PRIVATE -sNODERAWFS=1 -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 -sENVIRONMENT=node)

# THE MODULE (js/index.mjs loads it): Embind, an ES module factory. Node first: NODERAWFS gives it the real disk (the browser's file connection comes later).
# The commands of the command line's table as functions (src/binding.cpp: arrays, options and results converted, no logic; bindings/common/commands.h calls the library's
# function of each command, as the Python face does), and the geometry compute on a mesh in memory (bindings/wasm). The command line itself is not compiled in.
if(NOT TARGET nxr_pipelines)   # an io-only configure (the smoke test above): the module needs compute, meeg and the pipelines (-DNXR_NEURO_BUILD_PIPELINES=ON); its commands call them
  message(STATUS "nxr-io WebAssembly: the module is skipped (the pipelines are not built); the smoke test only")
  return()
endif()
# the core's objects and session (src/core.cpp, js/core.mjs): the session, the classes made or stored, a manifold's grid and filterbank
add_executable(nxr_io_wasm src/binding.cpp src/core.cpp)
target_compile_definitions(nxr_io_wasm PRIVATE NXR_NEURO_VERSION="${PROJECT_VERSION}")
target_include_directories(nxr_io_wasm PRIVATE ${PROJECT_SOURCE_DIR}/bindings/common)
set_target_properties(nxr_io_wasm PROPERTIES OUTPUT_NAME nxr_io SUFFIX ".mjs")
if(TARGET nxr_pipelines)   # compute, meeg and the pipelines: `run`, `compile`, the reads that compute (read crossspectrum, query measurements)
  target_link_libraries(nxr_io_wasm PRIVATE nxr_pipelines nxr_session)
  # the GEOMETRY COMPUTE on a mesh in memory (the toolbox functions `<toolbox>.<function>` on the surface as data: operators, eigenmodes, frames, geodesics, ...) - the compute binding's Embind, in the same module
  target_sources(nxr_io_wasm PRIVATE ${PROJECT_SOURCE_DIR}/bindings/wasm/src/nxr_compute_wasm.cpp ${PROJECT_SOURCE_DIR}/bindings/wasm/src/selection.cpp ${PROJECT_SOURCE_DIR}/bindings/wasm/src/levels.cpp)
endif()
target_link_options(nxr_io_wasm PRIVATE -lembind -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createNxrIo -sNODERAWFS=1 -sENVIRONMENT=node -sALLOW_MEMORY_GROWTH=1 -sEMBIND_STD_STRING_IS_UTF8=1
  # the geometry compute's needs (bindings/wasm): an 8 MB stack (Eigen's SimplicialLLT on a ~14k-vertex Laplacian overflows the default 64 KB), the heap views
  # and malloc/free its JS wrapper passes arrays and cancel/progress slots through, and the message of a C++ exception thrown to JS
  -sSTACK_SIZE=8388608 -sEXPORT_EXCEPTION_HANDLING_HELPERS=1
  "-sEXPORTED_RUNTIME_METHODS=['HEAP8','HEAPU8','HEAP16','HEAPU16','HEAP32','HEAPU32','HEAPF32','HEAPF64','UTF8ToString','getValue','setValue','getExceptionMessage']"
  "-sEXPORTED_FUNCTIONS=['_malloc','_free']")
# the client next to the module, so the build folder is a loadable package (index.mjs imports ./nxr_io.mjs)
add_custom_command(TARGET nxr_io_wasm POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_SOURCE_DIR}/js/index.mjs ${CMAKE_CURRENT_SOURCE_DIR}/js/index.d.ts ${CMAKE_CURRENT_SOURCE_DIR}/js/commands.mjs ${CMAKE_CURRENT_SOURCE_DIR}/js/commands.d.ts ${CMAKE_CURRENT_SOURCE_DIR}/js/arrays.mjs ${CMAKE_CURRENT_SOURCE_DIR}/js/core.mjs ${CMAKE_CURRENT_SOURCE_DIR}/js/core.d.ts ${CMAKE_CURRENT_SOURCE_DIR}/js/storage.mjs ${CMAKE_CURRENT_SOURCE_DIR}/js/errors.mjs ${CMAKE_CURRENT_SOURCE_DIR}/js/errors.d.ts ${CMAKE_CURRENT_SOURCE_DIR}/js/session_types.d.ts $<TARGET_FILE_DIR:nxr_io_wasm>
  COMMAND ${CMAKE_COMMAND} -E copy ${PROJECT_SOURCE_DIR}/bindings/wasm/js/wrap.mjs $<TARGET_FILE_DIR:nxr_io_wasm>/compute.mjs)

# THE BROWSER MODULE (js/web.mjs loads it): the core's session and classes only (src/core.cpp) for a page, a worker or Node, with NO DISK (no NODERAWFS; the
# module's file system is in memory and empty): a copy that reads no dataset (made objects; a follower given the rows by its sequencer). The Studio ships
# this folder's web.mjs, core.mjs, errors.mjs, nxr_session.mjs and nxr_session.wasm. NXR_WASM_WEB_LINK_FLAGS: extra link flags (a release: -O3; the
# development folder links at -O1).
set(NXR_WASM_WEB_LINK_FLAGS "" CACHE STRING "extra link flags of the browser module nxr_session_web (a release: -O3)")
add_executable(nxr_session_web src/core.cpp src/web.cpp)
# NXR_WEB_STORE: the calls that may reach a granted folder are bound async too (src/core.cpp); WASMFS + JSPI + js/granted.lib.js: the folders the user grants
# (File System Access) or the origin-private file system mounted at /granted (src/web.cpp). JSPI needs Chrome 137+ (WebAssembly.Suspending); no fallback.
target_compile_definitions(nxr_session_web PRIVATE NXR_NEURO_VERSION="${PROJECT_VERSION}" NXR_WEB_STORE)
set_target_properties(nxr_session_web PROPERTIES OUTPUT_NAME nxr_session SUFFIX ".mjs")
target_link_libraries(nxr_session_web PRIVATE nxr_session)
separate_arguments(_nxr_web_flags UNIX_COMMAND "${NXR_WASM_WEB_LINK_FLAGS}")
set_property(TARGET nxr_session_web APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/js/granted.lib.js)
target_link_options(nxr_session_web PRIVATE -lembind -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createNxrSession -sENVIRONMENT=web,worker,node -sALLOW_MEMORY_GROWTH=1
  -sMAXIMUM_MEMORY=4GB -sEMBIND_STD_STRING_IS_UTF8=1 -sSTACK_SIZE=8388608 -sEXPORT_EXCEPTION_HANDLING_HELPERS=1
  -sWASMFS -sJSPI --js-library=${CMAKE_CURRENT_SOURCE_DIR}/js/granted.lib.js
  "-sEXPORTED_RUNTIME_METHODS=['HEAPU8','UTF8ToString','getExceptionMessage']" ${_nxr_web_flags})
add_custom_command(TARGET nxr_session_web POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_SOURCE_DIR}/js/web.mjs ${CMAKE_CURRENT_SOURCE_DIR}/js/http.mjs ${CMAKE_CURRENT_SOURCE_DIR}/js/web.d.ts ${CMAKE_CURRENT_SOURCE_DIR}/js/core.mjs ${CMAKE_CURRENT_SOURCE_DIR}/js/core.d.ts
    ${CMAKE_CURRENT_SOURCE_DIR}/js/errors.mjs ${CMAKE_CURRENT_SOURCE_DIR}/js/errors.d.ts ${CMAKE_CURRENT_SOURCE_DIR}/js/session_types.d.ts $<TARGET_FILE_DIR:nxr_session_web>)
