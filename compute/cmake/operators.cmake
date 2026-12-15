# nxr_compute: the operators grouping (the linear operator type and its forms; the complex linear map of channels; the resolution of a linear estimate).
# Its headers are compute/include/nxr/operators/, its sources compute/src/operators/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

target_sources(nxr_compute PRIVATE
  src/operators/linear_operator.cpp
  src/operators/resolution.cpp
)

if(NOT EMSCRIPTEN AND NXR_COMPUTE_BUILD_TESTS)
  add_executable(test_linear_operator test/test_linear_operator.cpp)
  target_link_libraries(test_linear_operator PRIVATE nxr_compute)
  add_test(NAME test_linear_operator COMMAND test_linear_operator)
  add_executable(test_resolution test/test_resolution.cpp)
  target_link_libraries(test_resolution PRIVATE nxr_compute)
  add_test(NAME test_resolution COMMAND test_resolution)
endif()
