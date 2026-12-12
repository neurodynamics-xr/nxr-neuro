# nxr_compute: the core grouping (types, errors, cancellation, progress, parallel, general algebra, quantities with units).
# Its headers are compute/include/nxr/core/, its sources compute/src/core/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

include(${CMAKE_CURRENT_LIST_DIR}/nxr_core.cmake)
target_link_libraries(nxr_compute PUBLIC nxr_core)

target_sources(nxr_compute PRIVATE
  src/core/quantity.cpp
)

if(NOT EMSCRIPTEN AND NXR_COMPUTE_BUILD_TESTS)
  add_executable(test_scaling test/test_scaling.cpp)
  target_link_libraries(test_scaling PRIVATE nxr_compute)
  add_test(NAME test_scaling COMMAND test_scaling)
  add_executable(test_cancellation test/test_cancellation.cpp)
  target_link_libraries(test_cancellation PRIVATE nxr_compute)
  add_test(NAME test_cancellation COMMAND test_cancellation)
  add_executable(test_progress test/test_progress.cpp)
  target_link_libraries(test_progress PRIVATE nxr_compute)
  add_test(NAME test_progress COMMAND test_progress)
  add_executable(test_parallel_allocation test/test_parallel_allocation.cpp)
  target_link_libraries(test_parallel_allocation PRIVATE nxr_compute)
  add_test(NAME test_parallel_allocation COMMAND test_parallel_allocation)
  add_executable(test_quantity test/test_quantity.cpp)
  target_link_libraries(test_quantity PRIVATE nxr_compute)
  add_test(NAME test_quantity COMMAND test_quantity)
endif()
