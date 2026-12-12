# nxr_expression — the expression checker: nodes with typed ports, an expression of them checked on types, run block by block with state carried. Included by ../CMakeLists.txt.
# The spec: docs/specs/2026-11-17-compute-and-run.md. It may depend on compute, meeg, Eigen and nlohmann/json; NEVER on io (the layering guard,
# cmake/check_layering.cmake), so the bindings and the WebAssembly `compute` build get the expression without io. Nothing here reads a file, a subject or a database.
# nlohmann/json is a header, vendored in io/extern and shared by the build; including it is a build rule, not a dependency on the io library
if(NOT TARGET nlohmann_json)
  add_library(nlohmann_json INTERFACE)
  target_include_directories(nlohmann_json INTERFACE ${CMAKE_SOURCE_DIR}/io/extern)
endif()
add_library(nxr_expression
  src/node.cpp
  src/frame_nodes.cpp
  src/types.cpp
  src/checker.cpp
  src/signatures.cpp
  src/dispatch.cpp
  src/expression.cpp
  src/execution.cpp
  src/compute.cpp
  src/type_json.cpp
)
target_include_directories(nxr_expression PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(nxr_expression PUBLIC nlohmann_json)
if(MSVC)
  target_compile_options(nxr_expression PRIVATE /W4)
else()
  target_compile_options(nxr_expression PRIVATE -Wall -Wextra)
endif()

if(NXR_NEURO_BUILD_TESTS)
  add_executable(test_expression test/test_expression.cpp)
  target_link_libraries(test_expression PRIVATE nxr_expression)
  add_test(NAME test_expression COMMAND test_expression)
  add_executable(test_expression_types test/test_expression_types.cpp)
  target_link_libraries(test_expression_types PRIVATE nxr_expression)
  add_test(NAME test_expression_types COMMAND test_expression_types)
  add_executable(test_expression_frames test/test_expression_frames.cpp)
  target_link_libraries(test_expression_frames PRIVATE nxr_expression)
  add_test(NAME test_expression_frames COMMAND test_expression_frames)
  add_executable(test_expression_moves test/test_expression_moves.cpp)
  target_link_libraries(test_expression_moves PRIVATE nxr_expression)
  add_test(NAME test_expression_moves COMMAND test_expression_moves)
  add_executable(test_compute_types test/test_compute_types.cpp)
  target_link_libraries(test_compute_types PRIVATE nxr_expression)
  add_test(NAME test_compute_types COMMAND test_compute_types)
  add_executable(test_expression_type_json test/test_expression_type_json.cpp)   # the structured JSON form of a type against the printed form; external node signatures checked with the built-in nodes
  target_link_libraries(test_expression_type_json PRIVATE nxr_expression)
  target_compile_definitions(test_expression_type_json PRIVATE NXR_TYPES_SCHEMA_FILE="${CMAKE_SOURCE_DIR}/io/schema/nxr.types.schema.json")   # the shipped schema it compares with
  add_test(NAME test_expression_type_json COMMAND test_expression_type_json)
endif()

# CI runs a pull request only the tests of the libraries it touches (.github/workflows/ci.yml): every test added here carries this label.
set_property(DIRECTORY APPEND PROPERTY LABELS pipelines_expression)

# the kind of every test of this folder (tests/kinds.tsv); a test missing from the table fails the configure
if(COMMAND nxr_test_kinds)
  nxr_test_kinds()
endif()
