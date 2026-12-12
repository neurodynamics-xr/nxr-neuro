# nxr_compute: the instrument grouping's compute side (channel positions, the EEG montage; the forward models and inverse kernels are the nxr_instrument library, instrument/).
# Its headers are compute/include/nxr/instrument/, its sources compute/src/instrument/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

target_sources(nxr_compute PRIVATE
  src/instrument/channels.cpp
  src/instrument/montage.cpp
)

if(NOT EMSCRIPTEN AND NXR_COMPUTE_BUILD_TESTS)
  add_executable(test_montage test/test_montage.cpp)   # the 10-05 rule: names, a sphere against MNE (golden/montage_golden.txt, golden/gen_montage_golden.py), an ellipsoid
  target_link_libraries(test_montage PRIVATE nxr_compute)
  target_compile_definitions(test_montage PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_montage COMMAND test_montage)
  add_executable(test_channel_positions test/test_channel_positions.cpp)   # Brainstorm's channel positions from the coils
  target_link_libraries(test_channel_positions PRIVATE nxr_compute)
  add_test(NAME test_channel_positions COMMAND test_channel_positions)
endif()
