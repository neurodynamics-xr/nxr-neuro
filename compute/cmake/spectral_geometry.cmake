# nxr_compute: spectral geometry, layer 1 (the Dirac operators and the eigensolves, fields on a mesh, the operator and field registries, graph and joint wavelets, analysis and synthesis on modes, optical flow).
# Its headers are compute/include/nxr/spectral_geometry/, its sources compute/src/spectral_geometry/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

target_sources(nxr_compute PRIVATE
  src/spectral_geometry/assembled.cpp
  src/spectral_geometry/connection_laplacian.cpp
  src/spectral_geometry/dirac_operator.cpp
  src/spectral_geometry/eigenproblem.cpp
  src/spectral_geometry/eigensolver.cpp
  src/spectral_geometry/extrinsic_weitzenbock.cpp
  src/spectral_geometry/face_gradient.cpp
  src/spectral_geometry/field_generators.cpp
  src/spectral_geometry/field_registry.cpp
  src/spectral_geometry/flow_across_frequencies.cpp
  src/spectral_geometry/flow_readout.cpp
  src/spectral_geometry/graphwavelet.cpp
  src/spectral_geometry/hodge_atoms.cpp
  src/spectral_geometry/hodge_dirac.cpp
  src/spectral_geometry/hodge_weights.cpp
  src/spectral_geometry/intrinsic_forms.cpp
  src/spectral_geometry/sharp_on_edges.cpp
  src/spectral_geometry/jointtransforms.cpp
  src/spectral_geometry/jointwavelet.cpp
  src/spectral_geometry/linear_forms.cpp
  src/spectral_geometry/magnetic.cpp
  src/spectral_geometry/mode_spectrum.cpp
  src/spectral_geometry/normalize.cpp
  src/spectral_geometry/operation_implementations.cpp
  src/spectral_geometry/operator_registry.cpp
  src/spectral_geometry/opticalflow.cpp
  src/spectral_geometry/opticalflow_connection.cpp
  src/spectral_geometry/opticalflow_methods.cpp
  src/spectral_geometry/poisson_solver.cpp
  src/spectral_geometry/source_flow.cpp
  src/spectral_geometry/spin_dirac.cpp
  src/spectral_geometry/tile_flow.cpp
  src/spectral_geometry/tile_network.cpp
  src/spectral_geometry/windowed_graphtransforms.cpp
)

# Treat an unhandled enumerator in a no-default switch as an error for the
# operator-registry TU (so a new OperatorId can't ship without metadata).
# GCC/Clang: -Werror=switch. MSVC: C4062 is the no-default analogue; promote
# it to an error with /we4062. The flags are mutually exclusive: cl.exe parses
# "/Wswitch" as "/W<arg>" and fails with D8021.
if(MSVC)
    set_source_files_properties(src/spectral_geometry/operator_registry.cpp PROPERTIES
        COMPILE_OPTIONS "/we4062")
else()
    set_source_files_properties(src/spectral_geometry/operator_registry.cpp PROPERTIES
        COMPILE_OPTIONS "-Wswitch;-Werror=switch")
endif()

if(NOT EMSCRIPTEN AND NXR_COMPUTE_BUILD_TESTS)
  add_executable(test_linear_operator test/test_linear_operator.cpp)
  target_link_libraries(test_linear_operator PRIVATE nxr_compute)
  add_test(NAME test_linear_operator COMMAND test_linear_operator)
  add_executable(test_field_registry test/test_field_registry.cpp)
  target_link_libraries(test_field_registry PRIVATE nxr_compute)
  add_test(NAME test_field_registry COMMAND test_field_registry)
  add_executable(test_magnetic test/test_magnetic.cpp)
  target_link_libraries(test_magnetic PRIVATE nxr_compute)
  target_compile_definitions(test_magnetic PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_magnetic COMMAND test_magnetic)
  add_executable(test_transport test/test_transport.cpp)
  target_link_libraries(test_transport PRIVATE nxr_compute)
  add_test(NAME test_transport COMMAND test_transport)
  add_executable(test_hodge_atoms test/test_hodge_atoms.cpp)
  target_link_libraries(test_hodge_atoms PRIVATE nxr_compute)
  add_test(NAME test_hodge_atoms COMMAND test_hodge_atoms)
  add_executable(test_intrinsic_forms test/test_intrinsic_forms.cpp)
  target_link_libraries(test_intrinsic_forms PRIVATE nxr_compute)
  add_test(NAME test_intrinsic_forms COMMAND test_intrinsic_forms)
  add_executable(test_mode_spectrum test/test_mode_spectrum.cpp)
  target_link_libraries(test_mode_spectrum PRIVATE nxr_compute)
  add_test(NAME test_mode_spectrum COMMAND test_mode_spectrum)
  add_executable(test_spectral_flow test/test_spectral_flow.cpp)
  target_link_libraries(test_spectral_flow PRIVATE nxr_compute)
  add_test(NAME test_spectral_flow COMMAND test_spectral_flow)
  add_executable(test_flow_readout test/test_flow_readout.cpp)   # the one flow readout, time cells and split (sensor, source, tiles); synthetic
  target_link_libraries(test_flow_readout PRIVATE nxr_compute)
  add_test(NAME test_flow_readout COMMAND test_flow_readout)
  add_executable(test_source_flow test/test_source_flow.cpp)
  target_link_libraries(test_source_flow PRIVATE nxr_compute)
  add_test(NAME test_source_flow COMMAND test_source_flow)
  add_executable(test_tile_flow test/test_tile_flow.cpp)   # the tiles' cross-spectrum and time cells: a planted directed lag
  target_link_libraries(test_tile_flow PRIVATE nxr_compute)
  add_test(NAME test_tile_flow COMMAND test_tile_flow)
  add_executable(test_tile_network test/test_tile_network.cpp)   # the fibre network on tiles: lengths, pairs, the connectome Laplacian's eigenmodes, the potential against a direct solve
  target_link_libraries(test_tile_network PRIVATE nxr_compute)
  add_test(NAME test_tile_network COMMAND test_tile_network)
  add_executable(test_graph_laplacian_modes test/test_graph_laplacian_modes.cpp)   # the graph Laplacian's eigenvectors are the stored graph Hodge-Dirac modes' vertex rows, with the constant
  target_link_libraries(test_graph_laplacian_modes PRIVATE nxr_compute)
  add_test(NAME test_graph_laplacian_modes COMMAND test_graph_laplacian_modes)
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
