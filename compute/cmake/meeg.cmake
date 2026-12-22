# nxr_compute: the MEG and EEG toolbox's sensor space, layer 2 (channel positions, the EEG montage; the forward models and inverse kernels are the nxr_meeg library, meeg/).
# Its headers are compute/include/nxr/meeg/sensors/, its sources compute/src/meeg/sensors/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

target_sources(nxr_compute PRIVATE
  src/meeg/sensors/channels.cpp
  src/meeg/sensors/montage.cpp
  src/meeg/sensors/operation_implementations.cpp
  src/meeg/sensors/spherical_spline.cpp
)

if(NOT EMSCRIPTEN AND NXR_COMPUTE_BUILD_TESTS)
  add_executable(test_montage test/test_montage.cpp)   # the 10-05 rule: names, a sphere against MNE (golden/montage_golden.txt, golden/gen_montage_golden.py), an ellipsoid
  target_link_libraries(test_montage PRIVATE nxr_compute)
  target_compile_definitions(test_montage PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_montage COMMAND test_montage)
  add_executable(test_spherical_spline test/test_spherical_spline.cpp)   # the spherical spline against MNE (golden/spherical_spline_golden.txt, golden/gen_spherical_spline_golden.py), the fitted centre, rows, refusals
  target_link_libraries(test_spherical_spline PRIVATE nxr_compute)
  target_compile_definitions(test_spherical_spline PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_spherical_spline COMMAND test_spherical_spline)
  add_executable(test_channel_positions test/test_channel_positions.cpp)   # Brainstorm's channel positions from the coils
  target_link_libraries(test_channel_positions PRIVATE nxr_compute)
  add_test(NAME test_channel_positions COMMAND test_channel_positions)
endif()
