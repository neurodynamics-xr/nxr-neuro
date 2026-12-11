# session/: the grid of a manifold (nxr_grid: compute only) and the session (nxr_session: the grid, io's classes and task API, the pipelines' face).
# Above compute and io, as the command line and the bindings are (ARCHITECTURE.md, the dependency table, amended 2026-12-11).
add_library(nxr_grid STATIC src/grid.cpp)
target_include_directories(nxr_grid PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(nxr_grid PUBLIC nxr_compute)

if(NXR_NEURO_BUILD_TESTS)
  add_executable(test_grid test/test_grid.cpp)
  target_link_libraries(test_grid PRIVATE nxr_grid)
  add_test(NAME test_grid COMMAND test_grid)
endif()
