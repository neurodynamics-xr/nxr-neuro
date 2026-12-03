# nxr_compute: the selection toolbox (compute/include/nxr/selection/, compute/src/selection/): its sources, their per-file flags and its tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

target_sources(nxr_compute PRIVATE
  src/selection/combine.cpp
  src/selection/selection.cpp
  src/selection/selection_resolved.cpp
)


if(NOT EMSCRIPTEN AND NXR_COMPUTE_BUILD_TESTS)
  add_executable(test_selection_combine test/test_selection_combine.cpp)   # union, intersection, difference of indices and of spans on a line; refusals
  target_link_libraries(test_selection_combine PRIVATE nxr_compute)
  add_test(NAME test_selection_combine COMMAND test_selection_combine)
endif()
