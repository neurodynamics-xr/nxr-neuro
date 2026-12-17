# nxr_operations: THE OPERATIONS LIBRARY'S DECLARATIONS (nxr/core/operation.h, src/core/operation_library.cpp), pure data with no dependency, so that io's one
# Operator class (io/include/nxr/io/classes/classes.h) copies its declaration's attributes when it is made (amended 2026-12-16, ARCHITECTURE.md dependency table).
# Linked by nxr_compute and nxr_io_classes; io includes nxr/core/operation.h and nothing else of compute (cmake/check_layering.cmake). Included once, by
# compute/cmake/core.cmake or io/CMakeLists.txt, whichever comes first.
if(NOT TARGET nxr_operations)
  add_library(nxr_operations STATIC ${CMAKE_CURRENT_LIST_DIR}/../src/core/operation_library.cpp ${CMAKE_CURRENT_LIST_DIR}/../src/core/operation_query.cpp)
  target_include_directories(nxr_operations PUBLIC ${CMAKE_CURRENT_LIST_DIR}/../include)
  target_compile_features(nxr_operations PUBLIC cxx_std_17)
  set_target_properties(nxr_operations PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
