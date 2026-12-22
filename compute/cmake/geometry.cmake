# nxr_compute: geometry, layer 1 (meshes, the intrinsic triangulation, charts and frames, curvature, geodesics and distances, transport, parametrisation, point-set meshes, repair, lattices and volume registration, connected regions).
# Its headers are compute/include/nxr/geometry/, its sources compute/src/geometry/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

target_sources(nxr_compute PRIVATE
  src/geometry/chart.cpp
  src/geometry/cores.cpp
  src/geometry/crossings.cpp
  src/geometry/curvatures.cpp
  src/geometry/face_areas.cpp
  src/geometry/face_frames.cpp
  src/geometry/frames.cpp
  src/geometry/geodesic.cpp
  src/geometry/geodesic_path.cpp
  src/geometry/heat_distance.cpp
  src/geometry/geometry_bundle.cpp
  src/geometry/geometry_grid.cpp
  src/geometry/homology.cpp
  src/geometry/intrinsic_surface.cpp
  src/geometry/lattice.cpp
  src/geometry/lattice_fill.cpp
  src/geometry/lattice_tetrahedra.cpp
  src/geometry/lattice_spectrum.cpp
  src/geometry/lattice_pointwise.cpp
  src/geometry/lattice_sheets.cpp
  src/geometry/mesh_checks.cpp
  src/geometry/nearest.cpp
  src/geometry/nested_shells.cpp
  src/geometry/nonuniform_fourier.cpp
  src/geometry/normalize_delaunay.cpp
  src/geometry/normals.cpp
  src/geometry/operation_implementations.cpp
  src/geometry/parametrization.cpp
  src/geometry/cell_domains.cpp
  src/geometry/point_set_mesh.cpp
  src/geometry/point_transform.cpp
  src/geometry/polylines.cpp
  src/geometry/rigid_frames.cpp
  src/geometry/space_time_views.cpp
  src/geometry/query_measure.cpp
  src/geometry/regions.cpp
  src/geometry/riesz.cpp
  src/geometry/signed_heat.cpp
  src/geometry/smooth_field.cpp
  src/geometry/surface_barrier.cpp
  src/geometry/surface_measures.cpp
  src/geometry/surface_operation_implementations.cpp   # lane route-inputs: the white and pial surfaces' steps
  src/geometry/homology_operation_implementations.cpp   # lane route-inputs-2: L-ME19 run as steps
  src/geometry/volume_operation_implementations.cpp     # lane route-inputs-2: L-M28 run as a step
  src/geometry/surface_fit.cpp
  src/geometry/surface_repair.cpp
  src/geometry/topology.cpp
  src/geometry/transport.cpp
  src/geometry/vector_heat.cpp
  src/geometry/vertex_frames.cpp
  src/geometry/volume_registration.cpp
)

# the pinned geometry-central commit (NXR_GC_COMMIT, read in the main file) goes into intrinsic_surface.cpp
set_property(SOURCE src/geometry/intrinsic_surface.cpp APPEND PROPERTY COMPILE_DEFINITIONS NXR_GEOMETRY_CENTRAL_COMMIT="${NXR_GC_COMMIT}")

if(NOT EMSCRIPTEN AND NXR_COMPUTE_BUILD_TESTS)
  add_executable(test_cancellation test/test_cancellation.cpp)
  target_link_libraries(test_cancellation PRIVATE nxr_compute)
  add_test(NAME test_cancellation COMMAND test_cancellation)
  add_executable(test_progress test/test_progress.cpp)
  target_link_libraries(test_progress PRIVATE nxr_compute)
  add_test(NAME test_progress COMMAND test_progress)
  add_executable(test_eigen test/test_eigen.cpp)
  target_link_libraries(test_eigen PRIVATE nxr_compute)
  add_test(NAME test_eigen COMMAND test_eigen)
  add_executable(test_eigen_consistency test/test_eigen_consistency.cpp)
  target_link_libraries(test_eigen_consistency PRIVATE nxr_compute)
  add_test(NAME test_eigen_consistency COMMAND test_eigen_consistency)
  add_executable(test_factorization test/test_factorization.cpp)
  target_link_libraries(test_factorization PRIVATE nxr_compute)
  add_test(NAME test_factorization COMMAND test_factorization)
  add_executable(test_mass_variants test/test_mass_variants.cpp)
  target_link_libraries(test_mass_variants PRIVATE nxr_compute)
  add_test(NAME test_mass_variants COMMAND test_mass_variants)
  add_executable(test_operator_registry test/test_operator_registry.cpp)
  target_link_libraries(test_operator_registry PRIVATE nxr_compute)
  add_test(NAME test_operator_registry COMMAND test_operator_registry)
  add_executable(test_connection_laplacian test/test_connection_laplacian.cpp)
  target_link_libraries(test_connection_laplacian PRIVATE nxr_compute)
  add_test(NAME test_connection_laplacian COMMAND test_connection_laplacian)
  add_executable(test_covariant_differential test/test_covariant_differential.cpp)
  target_link_libraries(test_covariant_differential PRIVATE nxr_compute)
  add_test(NAME test_covariant_differential COMMAND test_covariant_differential)
  add_executable(test_dirac_operator test/test_dirac_operator.cpp)
  target_link_libraries(test_dirac_operator PRIVATE nxr_compute)
  add_test(NAME test_dirac_operator COMMAND test_dirac_operator)
  add_executable(test_dirac_face_operator test/test_dirac_face_operator.cpp)
  target_link_libraries(test_dirac_face_operator PRIVATE nxr_compute)
  add_test(NAME test_dirac_face_operator COMMAND test_dirac_face_operator)
  add_executable(test_operator_eigensolve test/test_operator_eigensolve.cpp)
  target_link_libraries(test_operator_eigensolve PRIVATE nxr_compute)
  add_test(NAME test_operator_eigensolve COMMAND test_operator_eigensolve)
  add_executable(test_hodge_dirac test/test_hodge_dirac.cpp)
  target_link_libraries(test_hodge_dirac PRIVATE nxr_compute)
  add_test(NAME test_hodge_dirac COMMAND test_hodge_dirac)
  add_executable(test_dirac_gain_series test/test_dirac_gain_series.cpp)
  target_link_libraries(test_dirac_gain_series PRIVATE nxr_compute)
  add_test(NAME test_dirac_gain_series COMMAND test_dirac_gain_series)
  add_executable(test_spin_dirac test/test_spin_dirac.cpp)
  target_link_libraries(test_spin_dirac PRIVATE nxr_compute)
  add_test(NAME test_spin_dirac COMMAND test_spin_dirac)
  add_executable(test_graph_eigen test/test_graph_eigen.cpp)
  target_link_libraries(test_graph_eigen PRIVATE nxr_compute)
  add_test(NAME test_graph_eigen COMMAND test_graph_eigen)
  add_executable(test_face_gradient test/test_face_gradient.cpp)
  target_link_libraries(test_face_gradient PRIVATE nxr_compute)
  add_test(NAME test_face_gradient COMMAND test_face_gradient)
  add_executable(test_eigen_complete test/test_eigen_complete.cpp)
  target_link_libraries(test_eigen_complete PRIVATE nxr_compute)
  add_test(NAME test_eigen_complete COMMAND test_eigen_complete)
  add_executable(test_vector_covariant_operators test/test_vector_covariant_operators.cpp)
  target_link_libraries(test_vector_covariant_operators PRIVATE nxr_compute)
  add_test(NAME test_vector_covariant_operators COMMAND test_vector_covariant_operators)
  add_executable(test_graph_agnostic test/test_graph_agnostic.cpp)
  target_link_libraries(test_graph_agnostic PRIVATE nxr_compute)
  add_test(NAME test_graph_agnostic COMMAND test_graph_agnostic)
  add_executable(test_geometry_central_extras test/test_geometry_central_extras.cpp)
  target_link_libraries(test_geometry_central_extras PRIVATE nxr_compute)
  add_test(NAME test_geometry_central_extras COMMAND test_geometry_central_extras)
  add_executable(test_geometry_bundle test/test_geometry_bundle.cpp)
  target_link_libraries(test_geometry_bundle PRIVATE nxr_compute)
  add_test(NAME test_geometry_bundle COMMAND test_geometry_bundle)
  add_executable(test_passthrough_accessors test/test_passthrough_accessors.cpp)
  target_link_libraries(test_passthrough_accessors PRIVATE nxr_compute)
  add_test(NAME test_passthrough_accessors COMMAND test_passthrough_accessors)
  add_executable(test_query_measure test/test_query_measure.cpp)
  target_link_libraries(test_query_measure PRIVATE nxr_compute)
  add_test(NAME test_query_measure COMMAND test_query_measure)
  add_executable(test_normalize test/test_normalize.cpp)
  target_link_libraries(test_normalize PRIVATE nxr_compute)
  add_test(NAME test_normalize COMMAND test_normalize)
  add_executable(test_intrinsic_surface test/test_intrinsic_surface.cpp)
  target_link_libraries(test_intrinsic_surface PRIVATE nxr_compute)
  target_compile_definitions(test_intrinsic_surface PRIVATE NXR_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/..")
  add_test(NAME test_intrinsic_surface COMMAND test_intrinsic_surface)
  add_executable(test_surface_arrays test/test_surface_arrays.cpp)
  target_link_libraries(test_surface_arrays PRIVATE nxr_compute)
  add_test(NAME test_surface_arrays COMMAND test_surface_arrays)
  add_executable(test_intrinsic_delaunay test/test_intrinsic_delaunay.cpp)
  target_link_libraries(test_intrinsic_delaunay PRIVATE nxr_compute)
  add_test(NAME test_intrinsic_delaunay COMMAND test_intrinsic_delaunay)
  add_executable(test_mesh_bundles test/test_mesh_bundles.cpp)
  target_link_libraries(test_mesh_bundles PRIVATE nxr_compute)
  add_test(NAME test_mesh_bundles COMMAND test_mesh_bundles)
  add_executable(test_gauge_workflow test/test_gauge_workflow.cpp)
  target_link_libraries(test_gauge_workflow PRIVATE nxr_compute)
  add_test(NAME test_gauge_workflow COMMAND test_gauge_workflow)
  add_executable(test_heat_distance test/test_heat_distance.cpp)
  target_link_libraries(test_heat_distance PRIVATE nxr_compute)
  add_test(NAME test_heat_distance COMMAND test_heat_distance)
  add_executable(test_chart test/test_chart.cpp)
  target_link_libraries(test_chart PRIVATE nxr_compute)
  target_compile_definitions(test_chart PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_chart COMMAND test_chart)
  add_executable(test_chart_flat_grid test/test_chart_flat_grid.cpp)
  target_link_libraries(test_chart_flat_grid PRIVATE nxr_compute)
  add_test(NAME test_chart_flat_grid COMMAND test_chart_flat_grid)
  add_executable(test_point_set_mesh test/test_point_set_mesh.cpp)
  target_link_libraries(test_point_set_mesh PRIVATE nxr_compute)
  add_test(NAME test_point_set_mesh COMMAND test_point_set_mesh)
  add_executable(test_space_time_views test/test_space_time_views.cpp)   # a path restriction and its speed, a seed's row, the sharp on named edges, the local chart: array functions with known answers
  target_link_libraries(test_space_time_views PRIVATE nxr_compute)
  add_test(NAME test_space_time_views COMMAND test_space_time_views)
  add_executable(test_polylines test/test_polylines.cpp)   # points at equal arc length along polylines; the ones with no length left out
  target_link_libraries(test_polylines PRIVATE nxr_compute)
  add_test(NAME test_polylines COMMAND test_polylines)
  add_executable(test_rigid_frames test/test_rigid_frames.cpp)   # a quarter turn and its inverse, a rigid fit recovering a known transform, the two landmark frames by hand
  target_link_libraries(test_rigid_frames PRIVATE nxr_compute)
  add_test(NAME test_rigid_frames COMMAND test_rigid_frames)
  add_executable(test_point_transform test/test_point_transform.cpp)
  target_link_libraries(test_point_transform PRIVATE nxr_compute)
  add_test(NAME test_point_transform COMMAND test_point_transform)
  add_executable(test_glue test/test_glue.cpp)
  target_link_libraries(test_glue PRIVATE nxr_compute)
  target_compile_definitions(test_glue PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_glue COMMAND test_glue)
  add_executable(test_frames test/test_frames.cpp)
  target_link_libraries(test_frames PRIVATE nxr_compute)
  target_compile_definitions(test_frames PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_frames COMMAND test_frames)
  add_executable(test_vertex_normal_weights test/test_vertex_normal_weights.cpp)   # the one vertex-normals function: corner angle, area, Brainstorm's (#405)
  target_link_libraries(test_vertex_normal_weights PRIVATE nxr_compute)
  add_test(NAME test_vertex_normal_weights COMMAND test_vertex_normal_weights)
  add_executable(test_vertex_normals_patch test/test_vertex_normals_patch.cpp)
  target_link_libraries(test_vertex_normals_patch PRIVATE nxr_compute)
  target_compile_definitions(test_vertex_normals_patch PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_vertex_normals_patch COMMAND test_vertex_normals_patch)
  add_executable(test_field_generators test/test_field_generators.cpp)
  target_link_libraries(test_field_generators PRIVATE nxr_compute)
  add_test(NAME test_field_generators COMMAND test_field_generators)
  add_executable(test_visualization_primitives test/test_visualization_primitives.cpp)
  target_link_libraries(test_visualization_primitives PRIVATE nxr_compute)
  add_test(NAME test_visualization_primitives COMMAND test_visualization_primitives)
  add_executable(test_lattice test/test_lattice.cpp)
  target_link_libraries(test_lattice PRIVATE nxr_compute)
  add_test(NAME test_lattice COMMAND test_lattice)
  add_executable(test_lattice_sheets test/test_lattice_sheets.cpp)   # against the gap-width prototype's formulas (golden/sheet_detector_golden.txt, golden/gen_sheet_detector.py)
  target_link_libraries(test_lattice_sheets PRIVATE nxr_compute)
  target_compile_definitions(test_lattice_sheets PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_lattice_sheets COMMAND test_lattice_sheets)
  add_executable(test_lattice_pointwise test/test_lattice_pointwise.cpp)
  target_link_libraries(test_lattice_pointwise PRIVATE nxr_compute)
  add_test(NAME test_lattice_pointwise COMMAND test_lattice_pointwise)
  add_executable(test_lattice_spectrum test/test_lattice_spectrum.cpp)
  target_link_libraries(test_lattice_spectrum PRIVATE nxr_compute)
  add_test(NAME test_lattice_spectrum COMMAND test_lattice_spectrum)
  add_executable(test_nonuniform_fourier test/test_nonuniform_fourier.cpp)   # against the generative surface fit's golden (golden/surface_fit_golden.txt, golden/gen_surface_fit.py)
  target_link_libraries(test_nonuniform_fourier PRIVATE nxr_compute)
  target_compile_definitions(test_nonuniform_fourier PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_nonuniform_fourier COMMAND test_nonuniform_fourier)
  add_executable(test_surface_fit test/test_surface_fit.cpp)
  target_link_libraries(test_surface_fit PRIVATE nxr_compute)
  add_test(NAME test_surface_fit COMMAND test_surface_fit)
  add_executable(test_homology test/test_homology.cpp)
  target_link_libraries(test_homology PRIVATE nxr_compute)
  add_test(NAME test_homology COMMAND test_homology)
  add_executable(test_volume_registration test/test_volume_registration.cpp)
  target_link_libraries(test_volume_registration PRIVATE nxr_compute)
  add_test(NAME test_volume_registration COMMAND test_volume_registration)
  add_executable(test_kd_tree test/test_kd_tree.cpp)
  target_link_libraries(test_kd_tree PRIVATE nxr_compute)
  add_test(NAME test_kd_tree COMMAND test_kd_tree)
  add_executable(test_face_basis test/test_face_basis.cpp)
  target_link_libraries(test_face_basis PRIVATE nxr_compute)
  add_test(NAME test_face_basis COMMAND test_face_basis)
  add_executable(test_surface_measures test/test_surface_measures.cpp)
  target_link_libraries(test_surface_measures PRIVATE nxr_compute)
  add_test(NAME test_surface_measures COMMAND test_surface_measures)
  add_executable(test_surface_barrier test/test_surface_barrier.cpp)
  target_link_libraries(test_surface_barrier PRIVATE nxr_compute)
  add_test(NAME test_surface_barrier COMMAND test_surface_barrier)
  add_executable(test_surface_repair test/test_surface_repair.cpp)
  target_link_libraries(test_surface_repair PRIVATE nxr_compute)
  target_compile_definitions(test_surface_repair PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_surface_repair COMMAND test_surface_repair)
  add_executable(test_mesh_checks test/test_mesh_checks.cpp)   # a tetrahedron wound inward then outward, the defects of known meshes, distinct edges, pieces
  target_link_libraries(test_mesh_checks PRIVATE nxr_compute)
  add_test(NAME test_mesh_checks COMMAND test_mesh_checks)
  add_executable(test_nested_shells test/test_nested_shells.cpp)
  target_link_libraries(test_nested_shells PRIVATE nxr_compute)
  target_compile_definitions(test_nested_shells PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_nested_shells COMMAND test_nested_shells)
  add_executable(test_regions test/test_regions.cpp)
  target_link_libraries(test_regions PRIVATE nxr_compute)
  add_test(NAME test_regions COMMAND test_regions)
  add_executable(test_cores test/test_cores.cpp)
  target_link_libraries(test_cores PRIVATE nxr_compute)
  target_compile_definitions(test_cores PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_cores COMMAND test_cores)
  add_executable(test_crossings test/test_crossings.cpp)
  target_link_libraries(test_crossings PRIVATE nxr_compute)
  target_compile_definitions(test_crossings PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_crossings COMMAND test_crossings)
  add_executable(test_monogenic test/test_monogenic.cpp)
  target_link_libraries(test_monogenic PRIVATE nxr_compute)
  add_test(NAME test_monogenic COMMAND test_monogenic)
  add_executable(test_band_moments test/test_band_moments.cpp)
  target_link_libraries(test_band_moments PRIVATE nxr_compute)
  add_test(NAME test_band_moments COMMAND test_band_moments)
  add_executable(test_ladder test/test_ladder.cpp)
  target_link_libraries(test_ladder PRIVATE nxr_compute)
  target_compile_definitions(test_ladder PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_ladder COMMAND test_ladder)
endif()
