# nxr_compute: the grid grouping (the grid of a manifold, its levels and addresses, the ladder, rule-made partitions and band sets, a selection read against the grid).
# Its headers are compute/include/nxr/grid/, its sources compute/src/grid/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

target_sources(nxr_compute PRIVATE
  src/grid/addresses.cpp
  src/grid/extent.cpp
  src/grid/grid.cpp
  src/grid/independence.cpp
  src/grid/ladder.cpp
  src/grid/levels.cpp
  src/grid/scale.cpp
  src/grid/scalespace.cpp
  src/grid/selection_bands.cpp
  src/grid/selection_constant_q.cpp
  src/grid/selection_dyadic.cpp
  src/grid/selection_partition.cpp
  src/grid/selection_time_rule.cpp
)

# ladder.cpp is a port of the Studio's ladder.ts (no FMA in JavaScript): contraction off, so areas, distances and the equal-mass cuts tie as they do there
set_source_files_properties(src/grid/ladder.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set_source_files_properties(src/grid/selection_dyadic.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")   # the Studio's ladder.ts, moved here

if(NOT EMSCRIPTEN AND NXR_COMPUTE_BUILD_TESTS)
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
  add_executable(test_ladder test/test_ladder.cpp)
  target_link_libraries(test_ladder PRIVATE nxr_compute)
  target_compile_definitions(test_ladder PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_ladder COMMAND test_ladder)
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
endif()
