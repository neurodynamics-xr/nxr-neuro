# nxr_compute: exterior calculus, layer 1 (the DEC complex, stars, Laplacians, weak forms, the factorisations of the complex's systems, the Hodge split, the surface calculus).
# Its headers are compute/include/nxr/exterior_calculus/, its sources compute/src/exterior_calculus/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

target_sources(nxr_compute PRIVATE
  src/exterior_calculus/covariant_differential.cpp
  src/exterior_calculus/covariant_laplacian.cpp
  src/exterior_calculus/factorization.cpp
  src/exterior_calculus/forms.cpp
  src/exterior_calculus/graph_laplacian.cpp
  src/exterior_calculus/hodge_split.cpp
  src/exterior_calculus/isolines.cpp
  src/exterior_calculus/lattice_conduction.cpp
  src/exterior_calculus/mesh_operators.cpp
  src/exterior_calculus/operation_implementations.cpp
  src/exterior_calculus/product_complex.cpp
  src/exterior_calculus/product_fields.cpp
  src/exterior_calculus/streamlines.cpp
  src/exterior_calculus/trivial_connection.cpp
  src/exterior_calculus/trivial_gauge.cpp
  src/exterior_calculus/vector_field.cpp
  src/exterior_calculus/volume_complex.cpp
  src/exterior_calculus/volume_conduction.cpp
  src/exterior_calculus/volume_field_lines.cpp
  src/exterior_calculus/volume_heat_distance.cpp
  src/exterior_calculus/volume_magnetic.cpp
  src/exterior_calculus/weak_forms.cpp
)

set_source_files_properties(src/exterior_calculus/forms.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")   # a port of the Studio's fieldForms.ts / faceGradient.ts (no FMA in JavaScript)

if(NOT EMSCRIPTEN AND NXR_COMPUTE_BUILD_TESTS)
  add_executable(test_lattice_conduction test/test_lattice_conduction.cpp)
  target_link_libraries(test_lattice_conduction PRIVATE nxr_compute)
  add_test(NAME test_lattice_conduction COMMAND test_lattice_conduction)
  add_executable(test_operators_facet test/test_operators_facet.cpp)
  target_link_libraries(test_operators_facet PRIVATE nxr_compute)
  add_test(NAME test_operators_facet COMMAND test_operators_facet)
  add_executable(test_operator_dec test/test_operator_dec.cpp)
  target_link_libraries(test_operator_dec PRIVATE nxr_compute)
  add_test(NAME test_operator_dec COMMAND test_operator_dec)
  add_executable(test_form_columns test/test_form_columns.cpp)
  target_link_libraries(test_form_columns PRIVATE nxr_compute)
  target_compile_definitions(test_form_columns PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_form_columns COMMAND test_form_columns)
  add_executable(test_forms test/test_forms.cpp)
  target_link_libraries(test_forms PRIVATE nxr_compute)
  target_compile_definitions(test_forms PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_forms COMMAND test_forms)
  add_executable(test_isoline_methods test/test_isoline_methods.cpp)
  target_link_libraries(test_isoline_methods PRIVATE nxr_compute)
  add_test(NAME test_isoline_methods COMMAND test_isoline_methods)
  add_executable(test_product_complex test/test_product_complex.cpp)
  target_link_libraries(test_product_complex PRIVATE nxr_compute)
  add_test(NAME test_product_complex COMMAND test_product_complex)
  add_executable(test_product_fields test/test_product_fields.cpp)
  target_link_libraries(test_product_fields PRIVATE nxr_compute)
  add_test(NAME test_product_fields COMMAND test_product_fields)
  add_executable(test_volume_complex test/test_volume_complex.cpp)
  target_link_libraries(test_volume_complex PRIVATE nxr_compute)
  add_test(NAME test_volume_complex COMMAND test_volume_complex)
  add_executable(test_volume_conduction test/test_volume_conduction.cpp)
  target_link_libraries(test_volume_conduction PRIVATE nxr_compute)
  add_test(NAME test_volume_conduction COMMAND test_volume_conduction)
  add_executable(test_lattice_tetrahedra test/test_lattice_tetrahedra.cpp)
  target_link_libraries(test_lattice_tetrahedra PRIVATE nxr_compute)
  add_test(NAME test_lattice_tetrahedra COMMAND test_lattice_tetrahedra)
endif()
