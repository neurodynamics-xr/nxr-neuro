cmake_minimum_required(VERSION 3.20)
project(nxr_neuro VERSION 0.5.39 LANGUAGES CXX)

# nxr-neuro: the project's combined C++ toolkit. One build, separate libraries:
#   compute/    nxr_compute    pure maths (geometry-central + Eigen + Spectra); no file I/O
#   io/         nxr_io         the nxr dataset format (SQLite rows + Zarr v3), the writer, the Brainstorm importer (nxr::bst)
#   pipelines/expression/ nxr_expression  the expression checker: typed nodes, an expression of them checked on types, run block by block; no io
#   pipelines/  nxr_pipelines  the glue: read with nxr_io, compute with nxr_compute, write with nxr_io, cached
#   meeg/       nxr_meeg the MEG and EEG toolbox: head and forward models, and the inverse kernels made from them (whitener, depth weights,
#               minimum-norm kernel, beamformer); Eigen only; no file I/O
#   bindings/   MEX · Node · wasm · CLI shells around nxr_compute; Python (the wheel): nxr_compute and the pure formats of io/formats
#   cli/        the `nxr-neuro` command
# Neither compute nor io includes the other; only pipelines (and cli) see both.

# C++17 floor (matches the nxr fleet; C++20 + Eigen trips an Emscripten template bug in geometry-central).
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
# nlohmann::json's own checks (JSON_ASSERT) throw in every build instead of compiling out: reading a missing key through a const object's operator[] is then an error
# with the reading function's name, not undefined behaviour (it read past the end of the map; #367). Defined once for every target, as the library's inline functions
# must be the same everywhere. A compiler flag, as CMake's compile definitions drop a macro with arguments; written without spaces or quotes, so it passes as one argument.
add_compile_options([[-DJSON_ASSERT(x)=((x)?void(0):throw(std::out_of_range{__func__}))]])

option(NXR_NEURO_BUILD_COMPUTE   "Build the nxr_compute library (compute/)" ON)
option(NXR_NEURO_BUILD_IO        "Build the nxr_io library (io/)" ON)
option(NXR_NEURO_BUILD_MEEG "Build the nxr_meeg library (meeg/): the MEG and EEG toolbox's forward models and inverse kernels; needs Eigen only" ON)
option(NXR_NEURO_BUILD_PIPELINES "Build the pipeline layer (pipelines/); needs compute and io" ON)
option(NXR_NEURO_BUILD_CLI       "Build the nxr-neuro command (cli/); needs io (pipelines are in it when built)" ON)
option(NXR_NEURO_BUILD_BINDINGS  "Build the nxr_compute bindings (bindings/: MEX when MATLAB is found, Node via cmake-js, wasm under Emscripten)" ON)
option(NXR_NEURO_BUILD_PYTHON    "Build the Python module (bindings/python; the wheel: pip install, scikit-build-core); needs compute and io" OFF)
option(NXR_NEURO_PYTHON_ONLY      "With NXR_NEURO_BUILD_PYTHON: build the Python module as the only binding (the wheel build: no MATLAB, Node or smoke shells)" OFF)
option(NXR_NEURO_PORTABLE      "Release build: zstd (c-blosc copy) linked into the binary instead of the system one (SQLite is always the pinned amalgamation)" OFF)
option(NXR_BUILD_BENCH           "Build the benchmarks (bench/; run by tools/bench.py; never part of the test suite)" OFF)
option(NXR_NEURO_BUILD_TESTS     "Build the C++ tests of every library built, and register them with ctest" ON)

if(EMSCRIPTEN)   # WebAssembly: every library (compute, io, meeg, pipelines) into one module (bindings/wasm-io); the command line is compiled INTO it, not as a program
  set(NXR_NEURO_BUILD_CLI OFF)
  set(NXR_NEURO_BUILD_TESTS OFF)
  # ONE exception model for every object (mixing them does not link): WebAssembly's own, which io's errors need (a throw otherwise aborts)
  add_compile_options(-fwasm-exceptions)
  add_link_options(-fwasm-exceptions)
  # WebAssembly's 128-bit vector instructions, so the compiler vectorises the loops of the products (phase_current at the app's shapes: 15 to 20% faster). Every browser with JSPI,
  # which the browser module needs, and Node have them. Eigen 3.4 has no WebAssembly vector path of its own, and its SSE path through Emscripten's emulation is not open to us
  # (a dependency includes the MMX header, which Emscripten does not translate).
  add_compile_options(-msimd128)
endif()
if(NXR_NEURO_BUILD_PIPELINES AND NOT (NXR_NEURO_BUILD_COMPUTE AND NXR_NEURO_BUILD_IO AND NXR_NEURO_BUILD_MEEG))
  message(FATAL_ERROR "NXR_NEURO_BUILD_PIPELINES needs NXR_NEURO_BUILD_COMPUTE, NXR_NEURO_BUILD_IO and NXR_NEURO_BUILD_MEEG")
endif()
if(NXR_NEURO_BUILD_CLI AND NOT NXR_NEURO_BUILD_IO)
  message(FATAL_ERROR "NXR_NEURO_BUILD_CLI needs NXR_NEURO_BUILD_IO")
endif()
if(NXR_NEURO_BUILD_PYTHON AND NOT (NXR_NEURO_BUILD_BINDINGS AND NXR_NEURO_BUILD_IO))
  message(FATAL_ERROR "NXR_NEURO_BUILD_PYTHON needs NXR_NEURO_BUILD_BINDINGS and NXR_NEURO_BUILD_IO")
endif()
if(NXR_NEURO_BUILD_IO AND NOT NXR_NEURO_BUILD_COMPUTE)   # io calls compute for every computation (it holds no mathematics of its own): nxr_compute is built with it
  message(STATUS "NXR_NEURO_BUILD_IO calls compute: nxr_compute is built too")
  set(NXR_NEURO_BUILD_COMPUTE ON)
endif()
if(NXR_NEURO_BUILD_BINDINGS AND NOT NXR_NEURO_BUILD_COMPUTE)
  message(FATAL_ERROR "NXR_NEURO_BUILD_BINDINGS needs NXR_NEURO_BUILD_COMPUTE")
endif()

include(FetchContent)
if(POLICY CMP0169)
  cmake_policy(SET CMP0169 OLD)   # nxr-compute declares its Spectra pin and populates it with FetchContent_Populate
endif()
if(POLICY CMP0144)
  cmake_policy(SET CMP0144 NEW)   # find_package(Matlab) reads MATLAB_ROOT from the environment
endif()
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/test_kinds.cmake)   # nxr_test_kinds(): the kind of every test (tests/kinds.tsv)
if(NXR_NEURO_BUILD_TESTS)
  enable_testing()
  # the layering guard: a recording is read and looped over only by the io chunk service (cmake/check_layering.cmake)
  add_test(NAME layering_recordings_read_by_chunk_service COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR} -P ${CMAKE_SOURCE_DIR}/cmake/check_layering.cmake)
  # its twins on fixtures: a bracket in a comment must not merge the lines after it (no false alarm), and a real SQL string after it must still be caught
  add_test(NAME layering_recordings_read_by_chunk_service_brackets COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR}/cmake/recordings_layering_brackets -P ${CMAKE_SOURCE_DIR}/cmake/check_layering.cmake)
  add_test(NAME layering_recordings_read_by_chunk_service_brackets_catches COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR}/cmake/recordings_layering_brackets_bad -P ${CMAKE_SOURCE_DIR}/cmake/check_layering.cmake)
  set_tests_properties(layering_recordings_read_by_chunk_service_brackets_catches PROPERTIES WILL_FAIL TRUE)
  # the records guard: only io writes SQL or holds the database handle (cmake/check_records_layering.cmake, docs/specs/2026-11-17-io-record-api.md); it reads the allowlist of files not yet migrated
  add_test(NAME layering_sql_only_in_io COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR} -P ${CMAKE_SOURCE_DIR}/cmake/check_records_layering.cmake)
  add_test(NAME layering_expression_users COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR} -P ${CMAKE_SOURCE_DIR}/cmake/check_expression_users.cmake)
  # the make mechanism is retired (docs/system.md: every operation is an Operator): no new users, the list only shrinks (cmake/check_retired_makes.cmake)
  add_test(NAME layering_retired_makes COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR} -P ${CMAKE_SOURCE_DIR}/cmake/check_retired_makes.cmake)
  add_test(NAME layering_retired_makes_catches COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR}/cmake/retired_makes_bad -DALLOW=${CMAKE_SOURCE_DIR}/cmake/retired_makes_bad/allow.txt -P ${CMAKE_SOURCE_DIR}/cmake/check_retired_makes.cmake)
  set_tests_properties(layering_retired_makes_catches PROPERTIES WILL_FAIL TRUE)
  # placement (PI, 2026-12-21): io holds no mathematics of its own; the session holds no per-operation code; both lists only shrink (cmake/check_placement.cmake)
  add_test(NAME layering_placement_io COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR} -DCHECK=io -P ${CMAKE_SOURCE_DIR}/cmake/check_placement.cmake)
  add_test(NAME layering_placement_session COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR} -DCHECK=session -P ${CMAKE_SOURCE_DIR}/cmake/check_placement.cmake)
  add_test(NAME layering_placement_io_catches COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR}/cmake/placement_bad -DCHECK=io -DALLOW=${CMAKE_SOURCE_DIR}/cmake/placement_bad/allow.txt -P ${CMAKE_SOURCE_DIR}/cmake/check_placement.cmake)
  add_test(NAME layering_placement_session_catches COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR}/cmake/placement_bad -DCHECK=session -DALLOW=${CMAKE_SOURCE_DIR}/cmake/placement_bad/allow.txt -DPERMITTED=${CMAKE_SOURCE_DIR}/cmake/placement_bad/permitted.txt -P ${CMAKE_SOURCE_DIR}/cmake/check_placement.cmake)
  add_test(NAME layering_placement_compute COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR} -DCHECK=compute -P ${CMAKE_SOURCE_DIR}/cmake/check_placement.cmake)
  add_test(NAME layering_placement_compute_catches COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR}/cmake/placement_bad -DCHECK=compute -DALLOW=${CMAKE_SOURCE_DIR}/cmake/placement_bad/allow.txt -P ${CMAKE_SOURCE_DIR}/cmake/check_placement.cmake)
  set_tests_properties(layering_placement_io_catches layering_placement_session_catches layering_placement_compute_catches PROPERTIES WILL_FAIL TRUE)
  add_test(NAME layering_sql_only_in_io_catches COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR}/cmake/records_layering_bad -DALLOW=NONE -P ${CMAKE_SOURCE_DIR}/cmake/check_records_layering.cmake)
  set_tests_properties(layering_sql_only_in_io_catches PROPERTIES WILL_FAIL TRUE)
  # the filterbank is the default: a time-domain filter, taps, Hilbert transform or sample resampler is used outside its home only by name with a stated reason (cmake/check_time_filters.cmake)
  add_test(NAME layering_time_filters_by_name_only COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR} -P ${CMAKE_SOURCE_DIR}/cmake/check_time_filters.cmake)
  add_test(NAME layering_time_filters_catches COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR}/cmake/time_filters_bad -P ${CMAKE_SOURCE_DIR}/cmake/check_time_filters.cmake)
  set_tests_properties(layering_time_filters_catches PROPERTIES WILL_FAIL TRUE)
  # no vague toolbox word: the MEG and EEG toolbox is meeg; what limits a measurement is named for what it is (cmake/check_vague_word.cmake)
  add_test(NAME layering_no_vague_toolbox_word COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR} -P ${CMAKE_SOURCE_DIR}/cmake/check_vague_word.cmake)
  add_test(NAME layering_no_vague_toolbox_word_catches COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR}/cmake/vague_word_bad -DMIN=1 -P ${CMAKE_SOURCE_DIR}/cmake/check_vague_word.cmake)
  set_tests_properties(layering_no_vague_toolbox_word_catches PROPERTIES WILL_FAIL TRUE)
  # the toolbox guard: compute's toolboxes include each other in one direction only, no header at the top of compute/include/nxr/ (cmake/check_toolboxes.cmake); its twin must FAIL on a tree that breaks every rule
  add_test(NAME layering_toolboxes_follow_the_dag COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR} -P ${CMAKE_SOURCE_DIR}/cmake/check_toolboxes.cmake)
  add_test(NAME layering_toolboxes_catches COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR}/cmake/toolboxes_bad -DALLOW=NONE -DMIN=2 -P ${CMAKE_SOURCE_DIR}/cmake/check_toolboxes.cmake)
  set_tests_properties(layering_toolboxes_catches PROPERTIES WILL_FAIL TRUE)
  # the nodes guard: a registered node includes no io header and holds no database, subject, dataset or file (cmake/check_nodes_layering.cmake, docs/specs/2026-11-17-compute-and-run.md C4)
  add_test(NAME layering_nodes_without_io COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR} -P ${CMAKE_SOURCE_DIR}/cmake/check_nodes_layering.cmake)
  add_test(NAME layering_nodes_without_io_catches COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR}/cmake/nodes_layering_bad -P ${CMAKE_SOURCE_DIR}/cmake/check_nodes_layering.cmake)
  set_tests_properties(layering_nodes_without_io_catches PROPERTIES WILL_FAIL TRUE)
  # the surface-id guard: kernels are related to surfaces by ids, a vertex count only as a reviewed assertion after the id match (cmake/check_kernel_surface_ids.cmake); its twin must FAIL
  add_test(NAME layering_kernel_surface_ids COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR} -P ${CMAKE_SOURCE_DIR}/cmake/check_kernel_surface_ids.cmake)
  add_test(NAME layering_kernel_surface_ids_catches COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR}/cmake/kernel_surface_ids_bad -DALLOW=NONE -P ${CMAKE_SOURCE_DIR}/cmake/check_kernel_surface_ids.cmake)
  set_tests_properties(layering_kernel_surface_ids_catches PROPERTIES WILL_FAIL TRUE)
  # the dispatch guard: a graph node is called only through the one dispatch point (cmake/check_dispatch.cmake)
  add_test(NAME dispatch_is_the_only_call_path COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR} -P ${CMAKE_SOURCE_DIR}/cmake/check_dispatch.cmake)
endif()
set(NXR_IO_BUILD_TESTS      ${NXR_NEURO_BUILD_TESTS} CACHE BOOL "" FORCE)
set(NXR_COMPUTE_BUILD_TESTS ${NXR_NEURO_BUILD_TESTS} CACHE BOOL "" FORCE)

if(NXR_NEURO_BUILD_COMPUTE OR NXR_NEURO_BUILD_MEEG)
  include(eigen)
endif()
if(NXR_NEURO_BUILD_IO)
  add_subdirectory(io)
endif()
if(NXR_NEURO_BUILD_COMPUTE)
  add_subdirectory(compute)
endif()
if(NXR_NEURO_BUILD_MEEG)
  add_subdirectory(meeg)
endif()
if(NXR_NEURO_BUILD_COMPUTE AND NXR_NEURO_BUILD_MEEG)
  add_subdirectory(pipelines/expression)   # nxr_expression: the expression checker; compute and meeg only, never io (docs/specs/2026-11-17-compute-and-run.md)
endif()
if(NXR_NEURO_BUILD_PIPELINES)
  add_subdirectory(pipelines)
endif()
if(NXR_NEURO_BUILD_PIPELINES)
  add_subdirectory(session)   # nxr_session (the session): above compute and io
endif()
if(NXR_NEURO_BUILD_BINDINGS)
  add_subdirectory(bindings)
endif()
if(EMSCRIPTEN AND NXR_NEURO_BUILD_IO)
  add_subdirectory(bindings/wasm-io)
endif()
if(NXR_NEURO_BUILD_CLI)
  add_subdirectory(cli)
endif()

if(NXR_BUILD_BENCH AND NXR_NEURO_BUILD_COMPUTE AND NOT EMSCRIPTEN)
  add_subdirectory(bench)
endif()

# the kind of the top-level (guard) tests (tests/kinds.tsv)
nxr_test_kinds()
