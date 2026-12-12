# nxr_compute: the optimisation grouping's sources in nxr_compute (the optical flow's variational solve, the Gabor fit; the general solvers are in nxr_core.cmake).
# Its headers are compute/include/nxr/optimisation/, its sources compute/src/optimisation/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

target_sources(nxr_compute PRIVATE
  src/optimisation/gabor.cpp
  src/optimisation/opticalflow.cpp
  src/optimisation/opticalflow_connection.cpp
  src/optimisation/opticalflow_methods.cpp
)

if(NOT EMSCRIPTEN AND NXR_COMPUTE_BUILD_TESTS)
  add_executable(test_gabor test/test_gabor.cpp)
  target_link_libraries(test_gabor PRIVATE nxr_compute)
  add_test(NAME test_gabor COMMAND test_gabor)
  add_executable(test_gabor_golden test/test_gabor_golden.cpp)
  target_link_libraries(test_gabor_golden PRIVATE nxr_compute)
  target_compile_definitions(test_gabor_golden PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_gabor_golden COMMAND test_gabor_golden)
  add_executable(test_opticalflow test/test_opticalflow.cpp)
  target_link_libraries(test_opticalflow PRIVATE nxr_compute)
  target_compile_definitions(test_opticalflow PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_opticalflow COMMAND test_opticalflow)
  add_executable(test_opticalflow_ambient test/test_opticalflow_ambient.cpp)
  target_link_libraries(test_opticalflow_ambient PRIVATE nxr_compute)
  target_compile_definitions(test_opticalflow_ambient PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_opticalflow_ambient COMMAND test_opticalflow_ambient)
  add_executable(test_opticalflow_connection test/test_opticalflow_connection.cpp)
  target_link_libraries(test_opticalflow_connection PRIVATE nxr_compute)
  target_compile_definitions(test_opticalflow_connection PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_opticalflow_connection COMMAND test_opticalflow_connection)
  add_executable(test_opticalflow_methods test/test_opticalflow_methods.cpp)
  target_link_libraries(test_opticalflow_methods PRIVATE nxr_compute)
  add_test(NAME test_opticalflow_methods COMMAND test_opticalflow_methods)
endif()
