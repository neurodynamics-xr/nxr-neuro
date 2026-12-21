# nxr_compute: linear algebra, layer 0 (the linear operator type and its forms, general algebra, congruence, solves, PCA and the SVD, the linear map of channels, the resolution of a linear estimate).
# Its headers are compute/include/nxr/linear_algebra/, its sources compute/src/linear_algebra/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

target_sources(nxr_compute PRIVATE
  src/linear_algebra/expression.cpp
  src/linear_algebra/linear_operator.cpp
  src/linear_algebra/crossspectral_decomposition.cpp
  src/linear_algebra/pca.cpp
  src/linear_algebra/resolution.cpp
  src/linear_algebra/kernel_application.cpp
  src/linear_algebra/projection.cpp
  src/linear_algebra/normalize.cpp
)

if(NOT EMSCRIPTEN AND NXR_COMPUTE_BUILD_TESTS)
  add_executable(test_m_orthonormalise test/test_m_orthonormalise.cpp)   # normalize: U' M U = I in closed form (diagonal mass), the fallback of a singular Gram matrix
  target_link_libraries(test_m_orthonormalise PRIVATE nxr_compute)
  add_test(NAME test_m_orthonormalise COMMAND test_m_orthonormalise)
  add_executable(test_projection test/test_projection.cpp)   # the SSP projector of known subspaces, its composition, the factored projection of a block against the dense product
  target_link_libraries(test_projection PRIVATE nxr_compute)
  add_test(NAME test_projection COMMAND test_projection)
  add_executable(test_scaling test/test_scaling.cpp)
  target_link_libraries(test_scaling PRIVATE nxr_compute)
  add_test(NAME test_scaling COMMAND test_scaling)
  add_executable(test_resolution test/test_resolution.cpp)
  target_link_libraries(test_resolution PRIVATE nxr_compute)
  add_test(NAME test_resolution COMMAND test_resolution)
  add_executable(test_pca test/test_pca.cpp)
  target_link_libraries(test_pca PRIVATE nxr_compute)
  target_compile_definitions(test_pca PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_pca COMMAND test_pca)
  add_executable(test_kernel_application test/test_kernel_application.cpp)
  target_link_libraries(test_kernel_application PRIVATE nxr_compute)
  add_test(NAME test_kernel_application COMMAND test_kernel_application)
  add_executable(test_pcg_matrix_free test/test_pcg_matrix_free.cpp)
  target_link_libraries(test_pcg_matrix_free PRIVATE nxr_compute)
  add_test(NAME test_pcg_matrix_free COMMAND test_pcg_matrix_free)
  add_executable(test_patterns test/test_patterns.cpp)
  target_link_libraries(test_patterns PRIVATE nxr_compute)
  add_test(NAME test_patterns COMMAND test_patterns)
endif()
