# nxr_compute: the selection grouping (selections, labellings, the detections that make them, reductions over a selection's members).
# Its headers are compute/include/nxr/selection/, its sources compute/src/selection/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

target_sources(nxr_compute PRIVATE
  src/selection/band_energy.cpp
  src/selection/combine.cpp
  src/selection/congruence_norms.cpp
  src/selection/cores.cpp
  src/selection/crossings.cpp
  src/selection/distance_pairs.cpp
  src/selection/edges.cpp
  src/selection/intervals.cpp
  src/selection/measurement_measures.cpp
  src/selection/measurement_reduce.cpp
  src/selection/measurement_roll_up.cpp
  src/selection/peaks.cpp
  src/selection/regions.cpp
  src/selection/risefall.cpp
  src/selection/selection.cpp
  src/selection/selection_resolved.cpp
  src/selection/tracks.cpp
)

# measurement_measures.cpp / measurement_reduce.cpp are the Studio's measureOverPartition (no FMA in JavaScript): contraction off, so the sums equal the Studio's to the last bit
set_source_files_properties(src/selection/measurement_measures.cpp src/selection/measurement_reduce.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")   # the same arithmetic, moved into the measurement module

if(NOT EMSCRIPTEN AND NXR_COMPUTE_BUILD_TESTS)
  add_executable(test_measurement test/test_measurement.cpp)
  target_link_libraries(test_measurement PRIVATE nxr_compute)
  target_compile_definitions(test_measurement PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_measurement COMMAND test_measurement)
  add_executable(test_intervals test/test_intervals.cpp)
  target_link_libraries(test_intervals PRIVATE nxr_compute)
  add_test(NAME test_intervals COMMAND test_intervals)
  add_executable(test_regions test/test_regions.cpp)
  target_link_libraries(test_regions PRIVATE nxr_compute)
  add_test(NAME test_regions COMMAND test_regions)
  add_executable(test_risefall test/test_risefall.cpp)
  target_link_libraries(test_risefall PRIVATE nxr_compute)
  target_compile_definitions(test_risefall PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_risefall COMMAND test_risefall)
  add_executable(test_burst_stages test/test_burst_stages.cpp)
  target_link_libraries(test_burst_stages PRIVATE nxr_compute)
  target_compile_definitions(test_burst_stages PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_burst_stages COMMAND test_burst_stages)
  add_executable(test_cores test/test_cores.cpp)
  target_link_libraries(test_cores PRIVATE nxr_compute)
  target_compile_definitions(test_cores PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_cores COMMAND test_cores)
  add_executable(test_tracks test/test_tracks.cpp)
  target_link_libraries(test_tracks PRIVATE nxr_compute)
  target_compile_definitions(test_tracks PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_tracks COMMAND test_tracks)
  add_executable(test_crossings test/test_crossings.cpp)
  target_link_libraries(test_crossings PRIVATE nxr_compute)
  target_compile_definitions(test_crossings PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_crossings COMMAND test_crossings)
  add_executable(test_selection_combine test/test_selection_combine.cpp)   # union, intersection, difference of indices and of spans on a line; refusals
  target_link_libraries(test_selection_combine PRIVATE nxr_compute)
  add_test(NAME test_selection_combine COMMAND test_selection_combine)
endif()
