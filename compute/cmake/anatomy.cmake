# nxr_compute: anatomy, layer 2 (gluing hemispheres, resampling between surfaces and the sphere registration, the structural connectome).
# Its headers are compute/include/nxr/anatomy/, its sources compute/src/anatomy/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

target_sources(nxr_compute PRIVATE
  src/anatomy/connectome.cpp
  src/anatomy/glue.cpp
  src/anatomy/operation_implementations.cpp
  src/anatomy/sphere_registration.cpp
)

# glue.cpp is a port of the Studio's glue.ts (no FMA in JavaScript): contraction off, so the bridge's positions and the stitch's ties are the Studio's
set_source_files_properties(src/anatomy/glue.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

if(NOT EMSCRIPTEN AND NXR_COMPUTE_BUILD_TESTS)
  add_executable(test_sphere_registration test/test_sphere_registration.cpp)
  target_link_libraries(test_sphere_registration PRIVATE nxr_compute)
  add_test(NAME test_sphere_registration COMMAND test_sphere_registration)
  add_executable(test_connectome test/test_connectome.cpp)
  target_link_libraries(test_connectome PRIVATE nxr_compute)
  add_test(NAME test_connectome COMMAND test_connectome)
  add_executable(test_connectome_golden test/test_connectome_golden.cpp)   # against the MATLAB reference (golden/connectome_golden.txt, golden/gen_connectome_golden.m)
  target_link_libraries(test_connectome_golden PRIVATE nxr_compute)
  target_compile_definitions(test_connectome_golden PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_connectome_golden COMMAND test_connectome_golden)
  add_executable(test_connectome_partition test/test_connectome_partition.cpp)
  target_link_libraries(test_connectome_partition PRIVATE nxr_compute)
  add_test(NAME test_connectome_partition COMMAND test_connectome_partition)
  add_executable(test_connectome_gate test/test_connectome_gate.cpp)
  target_link_libraries(test_connectome_gate PRIVATE nxr_compute)
  add_test(NAME test_connectome_gate COMMAND test_connectome_gate)
  add_executable(test_connectome_registration test/test_connectome_registration.cpp)
  target_link_libraries(test_connectome_registration PRIVATE nxr_compute)
  add_test(NAME test_connectome_registration COMMAND test_connectome_registration)
  add_executable(test_anatomy_implementations test/test_anatomy_implementations.cpp)
  target_link_libraries(test_anatomy_implementations PRIVATE nxr_compute)
  add_test(NAME test_anatomy_implementations COMMAND test_anatomy_implementations)
endif()
