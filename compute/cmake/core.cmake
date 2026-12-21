# nxr_compute: the core (types, errors, cancellation, progress, parallel, quantities with units, the operations library's declarations). The nxr_core library (nxr_core.cmake) is built first.
# Its headers are compute/include/nxr/core/, its sources compute/src/core/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

include(${CMAKE_CURRENT_LIST_DIR}/nxr_core.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/nxr_operations.cmake)
target_link_libraries(nxr_compute PUBLIC nxr_core nxr_operations)

target_sources(nxr_compute PRIVATE
  src/core/quantity.cpp
)

if(NOT EMSCRIPTEN AND NXR_COMPUTE_BUILD_TESTS)
  add_executable(test_parallel_allocation test/test_parallel_allocation.cpp)
  target_link_libraries(test_parallel_allocation PRIVATE nxr_compute)
  add_test(NAME test_parallel_allocation COMMAND test_parallel_allocation)
  add_executable(test_disjoint_sets test/test_disjoint_sets.cpp)
  target_link_libraries(test_disjoint_sets PRIVATE nxr_compute)
  add_test(NAME test_disjoint_sets COMMAND test_disjoint_sets)
  add_executable(test_operation_library test/test_operation_library.cpp)
  target_link_libraries(test_operation_library PRIVATE nxr_compute)
  target_compile_definitions(test_operation_library PRIVATE NXR_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
  add_test(NAME test_operation_library COMMAND test_operation_library)
  add_executable(test_step_implementations test/test_step_implementations.cpp)
  target_link_libraries(test_step_implementations PRIVATE nxr_compute)
  add_test(NAME test_step_implementations COMMAND test_step_implementations)
endif()
