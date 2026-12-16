# nxr_compute: the geometry grouping (meshes, the intrinsic triangulation, discrete calculus, Laplacians, the Hodge-Dirac pencil and its eigensolve, factorisations, frames, transport, registration, generators of fields on a mesh, the structural connectome).
# Its headers are compute/include/nxr/geometry/, its sources compute/src/geometry/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

target_sources(nxr_compute PRIVATE
  src/geometry/assembled.cpp
  src/geometry/chart.cpp
  src/geometry/connection_laplacian.cpp
  src/geometry/connectome.cpp
  src/geometry/covariant_differential.cpp
  src/geometry/covariant_laplacian.cpp
  src/geometry/curvatures.cpp
  src/geometry/dirac_operator.cpp
  src/geometry/eigenproblem.cpp
  src/geometry/eigensolver.cpp
  src/geometry/extrinsic_weitzenbock.cpp
  src/geometry/face_areas.cpp
  src/geometry/face_frames.cpp
  src/geometry/face_gradient.cpp
  src/geometry/factorization.cpp
  src/geometry/field_generators.cpp
  src/geometry/field_registry.cpp
  src/geometry/frames.cpp
  src/geometry/geodesic.cpp
  src/geometry/geodesic_path.cpp
  src/geometry/geometry_bundle.cpp
  src/geometry/geometry_grid.cpp
  src/geometry/glue.cpp
  src/geometry/graph_laplacian.cpp
  src/geometry/hodge_dirac.cpp
  src/geometry/intrinsic_surface.cpp
  src/geometry/magnetic.cpp
  src/geometry/lattice.cpp
  src/geometry/volume_registration.cpp
  src/geometry/surface_measures.cpp
  src/geometry/surface_repair.cpp
  src/geometry/mesh_operators.cpp
  src/geometry/nearest.cpp
  src/geometry/normalize.cpp
  src/geometry/normalize_delaunay.cpp
  src/geometry/normals.cpp
  src/geometry/operator_registry.cpp
  src/geometry/parametrization.cpp
  src/geometry/point_set_mesh.cpp
  src/geometry/poisson_solver.cpp
  src/geometry/query_measure.cpp
  src/geometry/signed_heat.cpp
  src/geometry/smooth_field.cpp
  src/geometry/sphere_registration.cpp
  src/geometry/spin_dirac.cpp
  src/geometry/topology.cpp
  src/geometry/transport.cpp
  src/geometry/trivial_connection.cpp
  src/geometry/trivial_gauge.cpp
  src/geometry/vector_field.cpp
  src/geometry/vector_heat.cpp
  src/geometry/vertex_frames.cpp
  src/geometry/weak_forms.cpp
)

# Treat an unhandled enumerator in a no-default switch as an error for the
# operator-registry TU (so a new OperatorId can't ship without metadata).
# GCC/Clang: -Werror=switch. MSVC: C4062 is the no-default analogue; promote
# it to an error with /we4062. The flags are mutually exclusive: cl.exe parses
# "/Wswitch" as "/W<arg>" and fails with D8021.
if(MSVC)
    set_source_files_properties(src/geometry/operator_registry.cpp PROPERTIES
        COMPILE_OPTIONS "/we4062")
else()
    set_source_files_properties(src/geometry/operator_registry.cpp PROPERTIES
        COMPILE_OPTIONS "-Wswitch;-Werror=switch")
endif()
# glue.cpp is a port of the Studio's glue.ts (no FMA in JavaScript): contraction off, so the bridge's positions and the stitch's ties are the Studio's
set_source_files_properties(src/geometry/glue.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
# the pinned geometry-central commit (NXR_GC_COMMIT, read in the main file) goes into intrinsic_surface.cpp
set_property(SOURCE src/geometry/intrinsic_surface.cpp APPEND PROPERTY COMPILE_DEFINITIONS NXR_GEOMETRY_CENTRAL_COMMIT="${NXR_GC_COMMIT}")

if(NOT EMSCRIPTEN AND NXR_COMPUTE_BUILD_TESTS)
  add_executable(test_integrals test/test_integrals.cpp)
  target_link_libraries(test_integrals PRIVATE nxr_compute)
  target_compile_definitions(test_integrals PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_integrals COMMAND test_integrals)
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
  add_executable(test_field_registry test/test_field_registry.cpp)
  target_link_libraries(test_field_registry PRIVATE nxr_compute)
  add_test(NAME test_field_registry COMMAND test_field_registry)
  add_executable(test_connection_laplacian test/test_connection_laplacian.cpp)
  target_link_libraries(test_connection_laplacian PRIVATE nxr_compute)
  add_test(NAME test_connection_laplacian COMMAND test_connection_laplacian)
  add_executable(test_operators_facet test/test_operators_facet.cpp)
  target_link_libraries(test_operators_facet PRIVATE nxr_compute)
  add_test(NAME test_operators_facet COMMAND test_operators_facet)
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
  add_executable(test_magnetic test/test_magnetic.cpp)
  target_link_libraries(test_magnetic PRIVATE nxr_compute)
  target_compile_definitions(test_magnetic PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_magnetic COMMAND test_magnetic)
  add_executable(test_sphere_registration test/test_sphere_registration.cpp)
  target_link_libraries(test_sphere_registration PRIVATE nxr_compute)
  add_test(NAME test_sphere_registration COMMAND test_sphere_registration)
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
  add_executable(test_operator_dec test/test_operator_dec.cpp)
  target_link_libraries(test_operator_dec PRIVATE nxr_compute)
  add_test(NAME test_operator_dec COMMAND test_operator_dec)
  add_executable(test_intrinsic_delaunay test/test_intrinsic_delaunay.cpp)
  target_link_libraries(test_intrinsic_delaunay PRIVATE nxr_compute)
  add_test(NAME test_intrinsic_delaunay COMMAND test_intrinsic_delaunay)
  add_executable(test_mesh_bundles test/test_mesh_bundles.cpp)
  target_link_libraries(test_mesh_bundles PRIVATE nxr_compute)
  add_test(NAME test_mesh_bundles COMMAND test_mesh_bundles)
  add_executable(test_gauge_workflow test/test_gauge_workflow.cpp)
  target_link_libraries(test_gauge_workflow PRIVATE nxr_compute)
  add_test(NAME test_gauge_workflow COMMAND test_gauge_workflow)
  add_executable(test_cf_parity test/test_cf_parity.cpp)
  target_link_libraries(test_cf_parity PRIVATE nxr_compute)
  add_test(NAME test_cf_parity COMMAND test_cf_parity)
  add_executable(test_chart test/test_chart.cpp)
  target_link_libraries(test_chart PRIVATE nxr_compute)
  target_compile_definitions(test_chart PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_chart COMMAND test_chart)
  add_executable(test_transport test/test_transport.cpp)
  target_link_libraries(test_transport PRIVATE nxr_compute)
  add_test(NAME test_transport COMMAND test_transport)
  add_executable(test_point_set_mesh test/test_point_set_mesh.cpp)
  target_link_libraries(test_point_set_mesh PRIVATE nxr_compute)
  add_test(NAME test_point_set_mesh COMMAND test_point_set_mesh)
  add_executable(test_glue test/test_glue.cpp)
  target_link_libraries(test_glue PRIVATE nxr_compute)
  target_compile_definitions(test_glue PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_glue COMMAND test_glue)
  add_executable(test_frames test/test_frames.cpp)
  target_link_libraries(test_frames PRIVATE nxr_compute)
  target_compile_definitions(test_frames PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_frames COMMAND test_frames)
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
  add_executable(test_lattice test/test_lattice.cpp)
  target_link_libraries(test_lattice PRIVATE nxr_compute)
  add_test(NAME test_lattice COMMAND test_lattice)
  add_executable(test_volume_registration test/test_volume_registration.cpp)
  target_link_libraries(test_volume_registration PRIVATE nxr_compute)
  add_test(NAME test_volume_registration COMMAND test_volume_registration)
  add_executable(test_surface_measures test/test_surface_measures.cpp)
  target_link_libraries(test_surface_measures PRIVATE nxr_compute)
  add_test(NAME test_surface_measures COMMAND test_surface_measures)
  add_executable(test_surface_repair test/test_surface_repair.cpp)
  target_link_libraries(test_surface_repair PRIVATE nxr_compute)
  add_test(NAME test_surface_repair COMMAND test_surface_repair)
  add_executable(test_connectome_registration test/test_connectome_registration.cpp)
  target_link_libraries(test_connectome_registration PRIVATE nxr_compute)
  add_test(NAME test_connectome_registration COMMAND test_connectome_registration)
endif()
