# nxr_compute: grids and selections, layer 1 (the grid of a manifold, levels, addresses, ladders, partitions, band sets, selections and their algebra, measures and roll-ups).
# Its headers are compute/include/nxr/grids/, its sources compute/src/grids/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

target_sources(nxr_compute PRIVATE
  src/grids/addresses.cpp
  src/grids/combine.cpp
  src/grids/congruence_norms.cpp
  src/grids/crossspectral_measures.cpp
  src/grids/product_distance.cpp
  src/grids/distance_ball.cpp
  src/grids/distance_pairs.cpp
  src/grids/edges.cpp
  src/grids/extent.cpp
  src/grids/grid.cpp
  src/grids/independence.cpp
  src/grids/kernel_gains.cpp
  src/grids/ladder.cpp
  src/grids/levels.cpp
  src/grids/operation_implementations.cpp
  src/grids/measurement_measures.cpp
  src/grids/measurement_reduce.cpp
  src/grids/measurement_roll_up.cpp
  src/grids/peaks.cpp
  src/grids/phase_gradient.cpp
  src/grids/phase_gradient_sums.cpp
  src/grids/risefall.cpp
  src/grids/scale.cpp
  src/grids/scalespace.cpp
  src/grids/selection.cpp
  src/grids/selection_bands.cpp
  src/grids/selection_constant_q.cpp
  src/grids/selection_dyadic.cpp
  src/grids/selection_partition.cpp
  src/grids/selection_resolved.cpp
  src/grids/selection_time_rule.cpp
  src/grids/tracks.cpp
)

# measurement_measures.cpp / measurement_reduce.cpp are the Studio's measureOverPartition (no FMA in JavaScript): contraction off, so the sums equal the Studio's to the last bit
set_source_files_properties(src/grids/measurement_measures.cpp src/grids/measurement_reduce.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")   # the same arithmetic, moved into the measurement module

# ladder.cpp is a port of the Studio's ladder.ts (no FMA in JavaScript): contraction off, so areas, distances and the equal-mass cuts tie as they do there
set_source_files_properties(src/grids/ladder.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

set_source_files_properties(src/grids/selection_dyadic.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")   # the Studio's ladder.ts, moved here

if(NOT EMSCRIPTEN AND NXR_COMPUTE_BUILD_TESTS)
  add_executable(test_quantity test/test_quantity.cpp)
  target_link_libraries(test_quantity PRIVATE nxr_compute)
  add_test(NAME test_quantity COMMAND test_quantity)
  add_executable(test_integrals test/test_integrals.cpp)
  target_link_libraries(test_integrals PRIVATE nxr_compute)
  target_compile_definitions(test_integrals PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_integrals COMMAND test_integrals)
  add_executable(test_measurement test/test_measurement.cpp)
  target_link_libraries(test_measurement PRIVATE nxr_compute)
  target_compile_definitions(test_measurement PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_measurement COMMAND test_measurement)
  add_executable(test_roll_up_values test/test_roll_up_values.cpp)   # the closed-form groups, the value folds (sum, max, min, weighted mean), across subjects, the derived formulas' two conventions
  target_link_libraries(test_roll_up_values PRIVATE nxr_compute)
  add_test(NAME test_roll_up_values COMMAND test_roll_up_values)
  add_executable(test_distance_ball test/test_distance_ball.cpp)   # a distance selection resolved by the space's kind: lattice and points closed form, surface heat method, a product
  target_link_libraries(test_distance_ball PRIVATE nxr_compute)
  add_test(NAME test_distance_ball COMMAND test_distance_ball)
  add_executable(test_stated_extent_points test/test_stated_extent_points.cpp)   # a span's bounds as points of a line: outward, the centre's point held, not clipped
  target_link_libraries(test_stated_extent_points PRIVATE nxr_compute)
  add_test(NAME test_stated_extent_points COMMAND test_stated_extent_points)
  add_executable(test_intervals test/test_intervals.cpp)
  target_link_libraries(test_intervals PRIVATE nxr_compute)
  add_test(NAME test_intervals COMMAND test_intervals)
  add_executable(test_risefall test/test_risefall.cpp)
  target_link_libraries(test_risefall PRIVATE nxr_compute)
  target_compile_definitions(test_risefall PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_risefall COMMAND test_risefall)
  add_executable(test_burst_stages test/test_burst_stages.cpp)
  target_link_libraries(test_burst_stages PRIVATE nxr_compute)
  target_compile_definitions(test_burst_stages PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_burst_stages COMMAND test_burst_stages)
  add_executable(test_tracks test/test_tracks.cpp)
  target_link_libraries(test_tracks PRIVATE nxr_compute)
  target_compile_definitions(test_tracks PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_tracks COMMAND test_tracks)
  add_executable(test_selection_combine test/test_selection_combine.cpp)   # union, intersection, difference of indices and of spans on a line; refusals
  target_link_libraries(test_selection_combine PRIVATE nxr_compute)
  add_test(NAME test_selection_combine COMMAND test_selection_combine)
  add_executable(test_quadrature test/test_quadrature.cpp)
  target_link_libraries(test_quadrature PRIVATE nxr_compute)
  target_compile_definitions(test_quadrature PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_quadrature COMMAND test_quadrature)
  add_executable(test_phase test/test_phase.cpp)
  target_link_libraries(test_phase PRIVATE nxr_compute)
  target_compile_definitions(test_phase PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_phase COMMAND test_phase)
  add_executable(test_pyramid test/test_pyramid.cpp)
  target_link_libraries(test_pyramid PRIVATE nxr_compute nxr_meeg)
  target_compile_definitions(test_pyramid PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_pyramid COMMAND test_pyramid)
  add_executable(test_frame_tiling test/test_frame_tiling.cpp)
  target_link_libraries(test_frame_tiling PRIVATE nxr_compute)
  add_test(NAME test_frame_tiling COMMAND test_frame_tiling)
  add_executable(test_independence test/test_independence.cpp)   # an atom's independent count and level
  target_link_libraries(test_independence PRIVATE nxr_compute)
  add_test(NAME test_independence COMMAND test_independence)
  add_executable(test_levels test/test_levels.cpp)
  target_link_libraries(test_levels PRIVATE nxr_compute)
  add_test(NAME test_levels COMMAND test_levels)
  add_executable(test_extent test/test_extent.cpp)
  target_link_libraries(test_extent PRIVATE nxr_compute)
  add_test(NAME test_extent COMMAND test_extent)
  add_executable(test_scale test/test_scale.cpp)
  target_link_libraries(test_scale PRIVATE nxr_compute)
  add_test(NAME test_scale COMMAND test_scale)
  add_executable(test_scalespace test/test_scalespace.cpp)
  target_link_libraries(test_scalespace PRIVATE nxr_compute)
  add_test(NAME test_scalespace COMMAND test_scalespace)
  add_executable(test_group_tree test/test_group_tree.cpp)
  target_link_libraries(test_group_tree PRIVATE nxr_compute)
  target_compile_definitions(test_group_tree PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_group_tree COMMAND test_group_tree)
  add_executable(test_time_tiles test/test_time_tiles.cpp)
  target_link_libraries(test_time_tiles PRIVATE nxr_compute)
  target_compile_definitions(test_time_tiles PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_time_tiles COMMAND test_time_tiles)
  add_executable(test_grid test/test_grid.cpp)
  target_link_libraries(test_grid PRIVATE nxr_compute)
  add_test(NAME test_grid COMMAND test_grid)
  add_executable(test_gabor_golden test/test_gabor_golden.cpp)
  target_link_libraries(test_gabor_golden PRIVATE nxr_compute)
  target_compile_definitions(test_gabor_golden PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_gabor_golden COMMAND test_gabor_golden)
endif()
