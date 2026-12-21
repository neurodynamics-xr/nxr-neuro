# nxr-neuro: the one command line. Every `nxr-io` verb (dataset · subject · surface · convert · read) and the pipelines (`run eigensolve`, `noisecov compute`, `inverse compute`).
add_executable(nxr-neuro main.cpp registry.cpp output.cpp command_table.cpp nxr_neuro.cpp read_command.cpp convert_command.cpp package_command.cpp import_command.cpp export_command.cpp node_command.cpp operations_command.cpp)
target_link_libraries(nxr-neuro PRIVATE $<IF:$<TARGET_EXISTS:nxr_pipelines>,nxr_pipelines,nxr_io>)
target_compile_definitions(nxr-neuro PRIVATE NXR_NEURO_VERSION="${PROJECT_VERSION}")
target_include_directories(nxr-neuro PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/extern)   # CLI11 (vendored, BSD-3-Clause)
if(TARGET nxr_pipelines)
  target_sources(nxr-neuro PRIVATE meeg_command.cpp measure_command.cpp run_command.cpp compute_command.cpp)
  target_compile_definitions(nxr-neuro PRIVATE NXR_NEURO_WITH_PIPELINES)
endif()
if(MSVC)
  target_compile_options(nxr-neuro PRIVATE /W4)
else()
  target_compile_options(nxr-neuro PRIVATE -Wall -Wextra)
endif()

# the man pages and the shell completion, made from the command table (cli/command_table.cpp) and installed with the command; made again only when the command
# changes (a stamp states the step's output, so a build leaves nothing out of date)
add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/share/nxr-neuro-docs.stamp
  COMMAND nxr-neuro __man ${CMAKE_BINARY_DIR}/share/man/man1
  COMMAND nxr-neuro __completions ${CMAKE_BINARY_DIR}/share/completions
  COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_BINARY_DIR}/share/nxr-neuro-docs.stamp
  DEPENDS nxr-neuro COMMENT "nxr-neuro: man pages and shell completion")
add_custom_target(nxr-neuro-docs ALL DEPENDS ${CMAKE_BINARY_DIR}/share/nxr-neuro-docs.stamp)
install(TARGETS nxr-neuro RUNTIME DESTINATION bin)
install(DIRECTORY ${CMAKE_BINARY_DIR}/share/man/ DESTINATION share/man)
install(FILES ${CMAKE_BINARY_DIR}/share/completions/nxr-neuro.bash DESTINATION share/bash-completion/completions RENAME nxr-neuro)
install(FILES ${CMAKE_BINARY_DIR}/share/completions/_nxr-neuro DESTINATION share/zsh/site-functions)
install(FILES ${CMAKE_BINARY_DIR}/share/completions/nxr-neuro.fish DESTINATION share/fish/vendor_completions.d)

# the command line, tested through the built executable (cli/test/cli_tests.cmake); the cases need the pipelines
if(NXR_NEURO_BUILD_TESTS AND TARGET nxr_pipelines)
  foreach(case table helptext help verbs aliases refused range output json generated packages pipelines import)
    add_test(NAME cli_${case} COMMAND ${CMAKE_COMMAND} -DCLI=$<TARGET_FILE:nxr-neuro> -DWORK=${CMAKE_CURRENT_BINARY_DIR}/test-${case} -DCASE=${case} -DSRC=${CMAKE_SOURCE_DIR}
                                      -P ${CMAKE_CURRENT_SOURCE_DIR}/test/cli_tests.cmake)
  endforeach()
endif()

# CI runs a pull request only the tests of the libraries it touches (.github/workflows/ci.yml): every test added here carries this label.
set_property(DIRECTORY APPEND PROPERTY LABELS cli)

# the kind of every test of this folder (tests/kinds.tsv); a test missing from the table fails the configure
if(COMMAND nxr_test_kinds)
  nxr_test_kinds()
endif()
