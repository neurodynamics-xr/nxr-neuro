# nxr_compute: statistics, layer 0 (summaries, histograms, estimates over segments, covariance, nulls and surrogates, circular statistics, lags, spans of a series).
# Its headers are compute/include/nxr/statistics/, its sources compute/src/statistics/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

target_sources(nxr_compute PRIVATE
  src/statistics/bandwidth.cpp
  src/statistics/circular.cpp
  src/statistics/covariance.cpp
  src/statistics/histogram.cpp
  src/statistics/identification.cpp
  src/statistics/intervals.cpp
  src/statistics/lag.cpp
  src/statistics/lagfree.cpp
  src/statistics/measurement_estimate.cpp
  src/statistics/measurement_summarize.cpp
  src/statistics/network_flip.cpp
  src/statistics/nulltest.cpp
  src/statistics/operation_implementations.cpp
  src/statistics/seeded_values.cpp
  src/statistics/sign_flip.cpp
  src/statistics/summary.cpp
)

if(NOT EMSCRIPTEN AND NXR_COMPUTE_BUILD_TESTS)
  add_executable(test_stats test/test_stats.cpp)
  target_link_libraries(test_stats PRIVATE nxr_compute)
  target_compile_definitions(test_stats PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_stats COMMAND test_stats)
  add_executable(test_histogram test/test_histogram.cpp)
  target_link_libraries(test_histogram PRIVATE nxr_compute)
  target_compile_definitions(test_histogram PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_histogram COMMAND test_histogram)
  add_executable(test_identification test/test_identification.cpp)
  target_link_libraries(test_identification PRIVATE nxr_compute)
  target_compile_definitions(test_identification PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_identification COMMAND test_identification)
  add_executable(test_covariance test/test_covariance.cpp)
  target_link_libraries(test_covariance PRIVATE nxr_compute)
  target_compile_definitions(test_covariance PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_covariance COMMAND test_covariance)
  add_executable(test_network_flip test/test_network_flip.cpp)   # the flow-through-the-network nulls against numpy (golden/gen_network_flip_golden.py)
  target_link_libraries(test_network_flip PRIVATE nxr_compute)
  target_compile_definitions(test_network_flip PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_network_flip COMMAND test_network_flip)
  add_executable(test_sign_flip test/test_sign_flip.cpp)
  target_link_libraries(test_sign_flip PRIVATE nxr_compute)
  target_compile_definitions(test_sign_flip PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_sign_flip COMMAND test_sign_flip)
  add_executable(test_surrogate test/test_surrogate.cpp)
  target_link_libraries(test_surrogate PRIVATE nxr_compute)
  target_compile_definitions(test_surrogate PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_surrogate COMMAND test_surrogate)
endif()
