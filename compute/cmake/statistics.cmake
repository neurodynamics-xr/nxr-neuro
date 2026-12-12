# nxr_compute: the statistics grouping (summaries, histograms, covariance, principal components, nulls and surrogates).
# Its headers are compute/include/nxr/statistics/, its sources compute/src/statistics/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

target_sources(nxr_compute PRIVATE
  src/statistics/bandwidth.cpp
  src/statistics/circular.cpp
  src/statistics/covariance.cpp
  src/statistics/histogram.cpp
  src/statistics/identification.cpp
  src/statistics/lag.cpp
  src/statistics/lagfree.cpp
  src/statistics/measurement_estimate.cpp
  src/statistics/measurement_summarize.cpp
  src/statistics/network_flip.cpp
  src/statistics/nulltest.cpp
  src/statistics/pca.cpp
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
  add_executable(test_pca test/test_pca.cpp)
  target_link_libraries(test_pca PRIVATE nxr_compute)
  target_compile_definitions(test_pca PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_pca COMMAND test_pca)
  add_executable(test_identification test/test_identification.cpp)
  target_link_libraries(test_identification PRIVATE nxr_compute)
  target_compile_definitions(test_identification PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_identification COMMAND test_identification)
  add_executable(test_fingerprint_features test/test_fingerprint_features.cpp)   # MEG fingerprinting's per-subject features against Brainstorm's release of 2018-10-12
  target_link_libraries(test_fingerprint_features PRIVATE nxr_compute)
  target_compile_definitions(test_fingerprint_features PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_fingerprint_features COMMAND test_fingerprint_features)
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
  add_executable(test_lag test/test_lag.cpp)
  target_link_libraries(test_lag PRIVATE nxr_compute)
  add_test(NAME test_lag COMMAND test_lag)
  add_executable(test_surrogate test/test_surrogate.cpp)
  target_link_libraries(test_surrogate PRIVATE nxr_compute)
  target_compile_definitions(test_surrogate PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_surrogate COMMAND test_surrogate)
endif()
