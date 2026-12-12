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

add_library(nxr_session STATIC src/grid_of.cpp src/session.cpp src/navigation.cpp)
target_include_directories(nxr_session PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(nxr_session PUBLIC nxr_grid nxr_io_classes PRIVATE nxr_pipelines)

if(NXR_NEURO_BUILD_TESTS)
  add_executable(test_session test/test_session.cpp)
  target_link_libraries(test_session PRIVATE nxr_session nxr_pipelines)
  target_compile_definitions(test_session PRIVATE NXR_TYPES_SCHEMA_FILE="${CMAKE_SOURCE_DIR}/io/schema/nxr.types.schema.json")
  add_test(NAME test_session COMMAND test_session)
  add_executable(test_navigation test/test_navigation.cpp)
  target_link_libraries(test_navigation PRIVATE nxr_session)
  add_test(NAME test_navigation COMMAND test_navigation)
endif()
