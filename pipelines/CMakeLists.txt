# nxr_pipelines — the thin layer where nxr_io and nxr_compute meet (read with nxr_io, compute with nxr_compute, write with nxr_io, cached).
# Included by ../CMakeLists.txt when both libraries are built. Neither library includes the other; they link into this one directly.

# nxr_compute's identity, recorded in every cached result: compute's version (bindings/package.json is the project's published version of it; none
# here, so the toolkit's) + this checkout's commit (read only; "-dirty" if compute's sources differ from it).
set(NXR_COMPUTE_VERSION "${PROJECT_VERSION}")
find_package(Git QUIET)
if(GIT_FOUND)
  execute_process(COMMAND ${GIT_EXECUTABLE} -C ${CMAKE_SOURCE_DIR} rev-parse --short=10 HEAD OUTPUT_VARIABLE _rev OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE _rc)
  if(_rc EQUAL 0)
    execute_process(COMMAND ${GIT_EXECUTABLE} -C ${CMAKE_SOURCE_DIR} status --porcelain --untracked-files=no -- compute/src compute/include compute/CMakeLists.txt
                    OUTPUT_VARIABLE _dirty OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    set(NXR_COMPUTE_VERSION "${NXR_COMPUTE_VERSION}+${_rev}")
    if(_dirty)
      set(NXR_COMPUTE_VERSION "${NXR_COMPUTE_VERSION}-dirty")
    endif()
  endif()
endif()
message(STATUS "nxr_pipelines: nxr_compute ${NXR_COMPUTE_VERSION}")

# nxr-neuro's own pipeline definitions, compiled in as {name, family, text} (definition.cpp `load` finds them by name): the definitions of the mathematics
# (definitions/*.yaml, family "") and THE METHODS, one folder a family (definitions/<family>/*.yaml: flow, opticalflow, bursts, meeg); pending/ is not shipped.
# No CONFIGURE_DEPENDS: its glob check runs on every build and, in a dry run (`ninja -n`, tools/tests.py), always ends in "Re-running CMake", hiding
# what is out of date. The folders themselves are configure dependencies instead: adding or removing a definition changes their modification time.
set(NXR_METHOD_FAMILIES flow opticalflow bursts meeg anatomy)
set(_defs "")
foreach(_family "" ${NXR_METHOD_FAMILIES})
  if(_family STREQUAL "")
    set(_dir ${CMAKE_CURRENT_SOURCE_DIR}/definitions)
  else()
    set(_dir ${CMAKE_CURRENT_SOURCE_DIR}/definitions/${_family})
  endif()
  file(GLOB _files ${_dir}/*.yaml)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_dir})
  foreach(f ${_files})
    get_filename_component(_n ${f} NAME_WE)
    file(READ ${f} _t)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${f})   # an edited definition re-embeds on the next build
    string(APPEND _defs "{\"${_n}\", \"${_family}\", R\"NXRDEF(${_t})NXRDEF\"},\n")
  endforeach()
endforeach()
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/gen/definitions.inc "${_defs}")

# the map of old node names (renamed_nodes.tsv: old, new, date), compiled in as {old, new} rows, like the definitions (registry.cpp `renamed_steps`)
set(_renamed_tsv ${CMAKE_CURRENT_SOURCE_DIR}/renamed_nodes.tsv)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_renamed_tsv})
file(STRINGS ${_renamed_tsv} _renamed_lines)
set(_renamed "")
foreach(_l ${_renamed_lines})
  if(NOT _l MATCHES "^#" AND NOT _l STREQUAL "")
    string(REPLACE "\t" ";" _cols "${_l}")
    list(GET _cols 0 _old)
    list(GET _cols 1 _new)
    string(APPEND _renamed "{\"${_old}\", \"${_new}\"},\n")
  endif()
endforeach()
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/gen/renamed_nodes.inc "${_renamed}")
# the steps' signatures (step_signatures.jsonl: one step a line, test_step_signatures keeps it equal to the registry), compiled in as one string a line, so reading a
# definition never links the steps' code (step_signature.h)
set(_signatures_file ${CMAKE_CURRENT_SOURCE_DIR}/step_signatures.jsonl)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_signatures_file})
file(STRINGS ${_signatures_file} _signature_lines)
set(_signatures "")
foreach(_l ${_signature_lines})
  if(NOT _l STREQUAL "")
    string(APPEND _signatures "R\"NXRSIG(${_l})NXRSIG\",\n")
  endif()
endforeach()
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/gen/step_signatures.inc "${_signatures}")

add_library(nxr_pipelines
  src/step_signatures.cpp
  src/cache.cpp
  src/definition.cpp
  src/dispatch.cpp
  src/bound.cpp
  src/step_nodes.cpp
  src/port_types.cpp
  src/welch_steps.cpp
  src/meeg_steps.cpp
  src/quadrature_steps.cpp
  src/partition_steps.cpp
  src/pca_steps.cpp
  src/identification_steps.cpp
  src/fingerprint_steps.cpp
  src/flow_steps.cpp
  src/form_steps.cpp
  src/sensor_flow_steps.cpp
  src/bispectrum_steps.cpp
  src/connectome_flow_steps.cpp
  src/source_flow_steps.cpp
  src/operator_steps.cpp
  src/spectral_steps.cpp
  src/verb_steps.cpp
  src/steps_measure.cpp
  src/scale_inputs.cpp
  src/steps_geometry.cpp
  src/steps_patches.cpp
  src/registry.cpp
  src/extent_steps.cpp
  src/cores_steps.cpp
  src/tracks_steps.cpp
  src/crossings_steps.cpp
  src/level_steps.cpp
  src/connectome_steps.cpp
  src/montage_steps.cpp
  src/sensor_surface_steps.cpp
  src/select_nodes.cpp
  src/measurement_nodes.cpp
  src/tiles_steps.cpp
  src/surrogate_steps.cpp
  src/run_repeat.cpp
  src/surrogate_compare.cpp
  src/spatial_events_steps.cpp
  src/gabor_steps.cpp
  src/point_events.cpp
  src/runner.cpp
  src/declared_outputs.cpp
  src/input.cpp
  src/eigen.cpp
  src/grid_store.cpp
  src/eigen_solve.cpp
  src/eigen_migrate.cpp
  src/eigen_steps.cpp
  src/lattice_steps.cpp
  src/stored_steps.cpp
  src/product_steps.cpp
  src/surface_fit_steps.cpp
  src/frames.cpp
  src/registration.cpp
  src/dataset.cpp
  src/listing.cpp
  src/measure.cpp
  src/meeg.cpp
  src/spectral_record.cpp
  src/reading.cpp
  src/spatial_band.cpp
  src/group.cpp
  src/face.cpp
  src/face_run.cpp
  src/commands.cpp
  src/compile.cpp
  src/selection_bridge.cpp
)
target_include_directories(nxr_pipelines PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(nxr_pipelines PUBLIC nxr_io nxr_io_classes nxr_compute nxr_meeg nxr_expression)   # nxr_io_classes: an output written to an object file (save_object)
target_compile_definitions(nxr_pipelines PUBLIC NXR_COMPUTE_VERSION="${NXR_COMPUTE_VERSION}" NXR_NEURO_VERSION="${PROJECT_VERSION}")
if(MSVC)
  target_compile_options(nxr_pipelines PRIVATE /W4)
else()
  target_compile_options(nxr_pipelines PRIVATE -Wall -Wextra)
endif()

# the cache's own test (a key, a lookup, a hit and a miss on a synthetic dataset)
if(NXR_NEURO_BUILD_TESTS)
  add_executable(test_definitions_load test/test_definitions_load.cpp)   # every shipped definition loads on its own (all failures printed)
  target_link_libraries(test_definitions_load PRIVATE nxr_pipelines)
  target_compile_definitions(test_definitions_load PRIVATE NXR_TEST_DEFINITIONS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/definitions")
  add_test(NAME test_definitions_load COMMAND test_definitions_load)
  add_executable(test_pipelines test/test_pipelines.cpp)
  target_link_libraries(test_pipelines PRIVATE nxr_pipelines)
  target_include_directories(test_pipelines PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  add_test(NAME test_pipelines COMMAND test_pipelines)
  add_executable(test_dataset_with_template test/test_dataset_with_template.cpp)
  target_link_libraries(test_dataset_with_template PRIVATE nxr_pipelines)
  target_include_directories(test_dataset_with_template PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  add_test(NAME test_dataset_with_template COMMAND test_dataset_with_template)
  add_executable(test_montage_definition test/test_montage_definition.cpp)
  target_link_libraries(test_montage_definition PRIVATE nxr_pipelines)
  target_include_directories(test_montage_definition PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_montage_definition COMMAND test_montage_definition)
  add_executable(test_registration test/test_registration.cpp)
  target_link_libraries(test_registration PRIVATE nxr_pipelines)
  target_include_directories(test_registration PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  add_test(NAME test_registration COMMAND test_registration)
  add_executable(test_meeg_pipelines test/test_meeg_pipelines.cpp)
  target_link_libraries(test_meeg_pipelines PRIVATE nxr_pipelines)
  target_include_directories(test_meeg_pipelines PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  if(NXR_NEURO_BUILD_CLI)   # the commands too: the test runs the built nxr-neuro
    add_dependencies(test_meeg_pipelines nxr-neuro)
    target_compile_definitions(test_meeg_pipelines PRIVATE NXR_TEST_CLI="$<TARGET_FILE:nxr-neuro>")
  endif()
  add_test(NAME test_meeg_pipelines COMMAND test_meeg_pipelines)
  add_executable(test_projector_choice test/test_projector_choice.cpp)   # --projectors active|none|NAME,... on read field, noisecov and inverse; edit operator --status (synthetic)
  target_link_libraries(test_projector_choice PRIVATE nxr_pipelines)
  target_include_directories(test_projector_choice PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  add_test(NAME test_projector_choice COMMAND test_projector_choice)
  add_executable(test_channels_by_name test/test_channels_by_name.cpp)   # run inverse with a covariance of another channel set, matched to the head model's channels by name (synthetic)
  target_link_libraries(test_channels_by_name PRIVATE nxr_pipelines)
  target_include_directories(test_channels_by_name PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  add_test(NAME test_channels_by_name COMMAND test_channels_by_name)
  add_executable(test_lcmv_pipeline test/test_lcmv_pipeline.cpp)   # the source model of MEG fingerprinting: data and noise covariances, the LCMV kernel, the region map, on a synthetic subject
  target_link_libraries(test_lcmv_pipeline PRIVATE nxr_pipelines)
  target_include_directories(test_lcmv_pipeline PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  add_test(NAME test_lcmv_pipeline COMMAND test_lcmv_pipeline)
  add_executable(test_psd_pipeline test/test_psd_pipeline.cpp)
  target_link_libraries(test_psd_pipeline PRIVATE nxr_pipelines)
  target_include_directories(test_psd_pipeline PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/meeg/test)
  if(NXR_NEURO_BUILD_CLI)
    add_dependencies(test_psd_pipeline nxr-neuro)
    target_compile_definitions(test_psd_pipeline PRIVATE NXR_TEST_CLI="$<TARGET_FILE:nxr-neuro>")
  endif()
  add_test(NAME test_psd_pipeline COMMAND test_psd_pipeline)
  add_executable(test_fingerprint_pipeline test/test_fingerprint_pipeline.cpp)   # the fingerprint definition as a group run on a synthetic cohort
  target_link_libraries(test_fingerprint_pipeline PRIVATE nxr_pipelines)
  target_include_directories(test_fingerprint_pipeline PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  add_test(NAME test_fingerprint_pipeline COMMAND test_fingerprint_pipeline)
  add_executable(test_fingerprint_features_pipeline test/test_fingerprint_features_pipeline.cpp)   # MEG fingerprinting end to end on a synthetic cohort: per band and half the features, then the group run
  target_link_libraries(test_fingerprint_features_pipeline PRIVATE nxr_pipelines)
  target_include_directories(test_fingerprint_features_pipeline PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  add_test(NAME test_fingerprint_features_pipeline COMMAND test_fingerprint_features_pipeline)
  add_executable(test_face test/test_face.cpp)   # what the Python and MATLAB faces call (face.h): run, list, read, on a synthetic dataset; the same result as the command line's
  target_link_libraries(test_face PRIVATE nxr_pipelines matio)   # matio: writes the synthetic Brainstorm protocol of the import face's check (io/test/bst_protocol.h)
  target_include_directories(test_face PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/meeg/test)
  if(NXR_NEURO_BUILD_CLI)
    add_dependencies(test_face nxr-neuro)
    target_compile_definitions(test_face PRIVATE NXR_TEST_CLI="$<TARGET_FILE:nxr-neuro>")
  endif()
  add_test(NAME test_face COMMAND test_face)
  add_executable(test_compile test/test_compile.cpp)   # `compile`: a definition expanded and type-checked without running it (stored or given input types, external signatures), and the command's output
  target_link_libraries(test_compile PRIVATE nxr_pipelines)
  target_include_directories(test_compile PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  if(NXR_NEURO_BUILD_CLI)
    add_dependencies(test_compile nxr-neuro)
    target_compile_definitions(test_compile PRIVATE NXR_TEST_CLI="$<TARGET_FILE:nxr-neuro>")
  endif()
  add_test(NAME test_compile COMMAND test_compile)
  add_executable(test_readonly_readers test/test_readonly_readers.cpp)   # a reader never writes (#144): a schema-50 dataset and a package without `origin` read byte for byte unchanged; only a writable open migrates
  target_link_libraries(test_readonly_readers PRIVATE nxr_pipelines nxr_io_testing)
  target_include_directories(test_readonly_readers PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  if(NXR_NEURO_BUILD_CLI)
    add_dependencies(test_readonly_readers nxr-neuro)
    target_compile_definitions(test_readonly_readers PRIVATE NXR_TEST_CLI="$<TARGET_FILE:nxr-neuro>")
  endif()
  add_test(NAME test_readonly_readers COMMAND test_readonly_readers)
  add_executable(test_read_add test/test_read_add.cpp)   # `read <class>` and `add <class>` (io-service spec, section 4): round trips through .npy files, the refusals, readers write nothing
  target_link_libraries(test_read_add PRIVATE nxr_pipelines)
  target_include_directories(test_read_add PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  if(NXR_NEURO_BUILD_CLI)
    add_dependencies(test_read_add nxr-neuro)
    target_compile_definitions(test_read_add PRIVATE NXR_TEST_CLI="$<TARGET_FILE:nxr-neuro>")
  endif()
  add_test(NAME test_read_add COMMAND test_read_add)
  add_executable(test_renumber_read test/test_renumber_read.cpp)   # issue #309: a renumbered package read back through `read selection`: member numbers, labels, codes, the names
  target_link_libraries(test_renumber_read PRIVATE nxr_pipelines)
  target_include_directories(test_renumber_read PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  add_test(NAME test_renumber_read COMMAND test_renumber_read)
  add_executable(test_add_transition test/test_add_transition.cpp)   # `add operator` as a transition between two coordinate systems: stored, read back, listed, refused, deleted
  target_link_libraries(test_add_transition PRIVATE nxr_pipelines)
  target_include_directories(test_add_transition PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  add_test(NAME test_add_transition COMMAND test_add_transition)
  add_executable(test_read_subject test/test_read_subject.cpp)   # `read subject` and `list <class>` (data-layer queries spec, step 1): descriptions, paging, filters, columns, counts, no schema column in a result
  target_link_libraries(test_read_subject PRIVATE nxr_pipelines)
  target_include_directories(test_read_subject PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  add_test(NAME test_read_subject COMMAND test_read_subject)
  add_executable(test_add_options test/test_add_options.cpp)   # the options of `add`, dictionaries and `edit manifold` (data-layer queries spec, step 2): one round trip each, the refusals
  target_link_libraries(test_add_options PRIVATE nxr_pipelines)
  target_include_directories(test_add_options PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  add_test(NAME test_add_options COMMAND test_add_options)
  add_executable(test_subject_descriptions test/test_subject_descriptions.cpp)   # read subject / list <class>: producer records, --by, a set's members, a line's coordinate, a component's from_index, app dictionaries
  target_link_libraries(test_subject_descriptions PRIVATE nxr_pipelines)
  target_include_directories(test_subject_descriptions PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  add_test(NAME test_subject_descriptions COMMAND test_subject_descriptions)
  add_executable(test_read_region test/test_read_region.cpp)   # read <class> --region; a tiling's spans
  target_link_libraries(test_read_region PRIVATE nxr_pipelines)
  target_include_directories(test_read_region PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  add_test(NAME test_read_region COMMAND test_read_region)
  add_executable(test_list_datasets test/test_list_datasets.cpp)   # list datasets: both forms, an empty folder; the writer lock within one process and its handshake
  target_link_libraries(test_list_datasets PRIVATE nxr_pipelines)
  target_include_directories(test_list_datasets PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  add_test(NAME test_list_datasets COMMAND test_list_datasets)
  add_executable(test_pieces_deletes_jobs test/test_pieces_deletes_jobs.cpp)   # writes in pieces, deletes by class and jobs (data-layer queries spec, step 3): round trips, rollback, the refusals, job rows
  target_link_libraries(test_pieces_deletes_jobs PRIVATE nxr_pipelines)
  target_include_directories(test_pieces_deletes_jobs PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  target_compile_definitions(test_pieces_deletes_jobs PRIVATE NXR_FORMATS_DATA_DIR="${CMAKE_SOURCE_DIR}/io/formats/test/data")
  if(NXR_NEURO_BUILD_CLI)
    add_dependencies(test_pieces_deletes_jobs nxr-neuro)
    target_compile_definitions(test_pieces_deletes_jobs PRIVATE NXR_TEST_CLI="$<TARGET_FILE:nxr-neuro>")
  endif()
  add_test(NAME test_pieces_deletes_jobs COMMAND test_pieces_deletes_jobs)
  add_executable(test_inverse_projectors test/test_inverse_projectors.cpp)
  target_link_libraries(test_inverse_projectors PRIVATE nxr_pipelines)
  target_include_directories(test_inverse_projectors PRIVATE ${CMAKE_SOURCE_DIR}/meeg/test)
  target_compile_definitions(test_inverse_projectors PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_SOURCE_DIR}/meeg/test/golden")
  add_test(NAME test_inverse_projectors COMMAND test_inverse_projectors)
  add_executable(test_psd_golden test/test_psd_golden.cpp)
  target_link_libraries(test_psd_golden PRIVATE nxr_pipelines)
  target_include_directories(test_psd_golden PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/meeg/test ${CMAKE_SOURCE_DIR}/compute/test)
  target_compile_definitions(test_psd_golden PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_SOURCE_DIR}/compute/test/golden")
  add_test(NAME test_psd_golden COMMAND test_psd_golden)
  add_executable(test_source_psd test/test_source_psd.cpp)
  target_link_libraries(test_source_psd PRIVATE nxr_pipelines)
  target_include_directories(test_source_psd PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/meeg/test ${CMAKE_SOURCE_DIR}/compute/test)
  target_compile_definitions(test_source_psd PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_SOURCE_DIR}/meeg/test/golden")
  add_test(NAME test_source_psd COMMAND test_source_psd)
  add_executable(test_welch_overlap test/test_welch_overlap.cpp)   # Welch through the executor: an accumulating node with a right overlap; whole = chunks, bitwise
  target_link_libraries(test_welch_overlap PRIVATE nxr_pipelines)
  add_test(NAME test_welch_overlap COMMAND test_welch_overlap)
  add_executable(test_package_pipelines test/test_package_pipelines.cpp)
  target_link_libraries(test_package_pipelines PRIVATE nxr_pipelines)
  target_include_directories(test_package_pipelines PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/meeg/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_package_pipelines COMMAND test_package_pipelines)
  add_executable(test_import_in_place test/test_import_in_place.cpp)
  target_link_libraries(test_import_in_place PRIVATE nxr_pipelines)
  target_include_directories(test_import_in_place PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/meeg/test)
  target_compile_definitions(test_import_in_place PRIVATE NXR_FORMATS_DATA_DIR="${CMAKE_SOURCE_DIR}/io/formats/test/data")
  add_test(NAME test_import_in_place COMMAND test_import_in_place)
  add_executable(test_quadrature_pipeline test/test_quadrature_pipeline.cpp)
  target_link_libraries(test_quadrature_pipeline PRIVATE nxr_pipelines)
  target_include_directories(test_quadrature_pipeline PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/meeg/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_quadrature_pipeline COMMAND test_quadrature_pipeline)
  add_executable(test_hodge_power test/test_hodge_power.cpp)
  target_link_libraries(test_hodge_power PRIVATE nxr_pipelines)
  target_include_directories(test_hodge_power PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/meeg/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_hodge_power COMMAND test_hodge_power)

  add_executable(test_speedspectrum_pipeline test/test_speedspectrum_pipeline.cpp)
  target_link_libraries(test_speedspectrum_pipeline PRIVATE nxr_pipelines)
  target_include_directories(test_speedspectrum_pipeline PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/meeg/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_speedspectrum_pipeline COMMAND test_speedspectrum_pipeline)

  add_executable(test_frames_pipeline test/test_frames_pipeline.cpp)
  target_link_libraries(test_frames_pipeline PRIVATE nxr_pipelines)
  target_include_directories(test_frames_pipeline PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_frames_pipeline COMMAND test_frames_pipeline)
  add_executable(test_source_tensor test/test_source_tensor.cpp)
  target_link_libraries(test_source_tensor PRIVATE nxr_pipelines)
  target_include_directories(test_source_tensor PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_source_tensor COMMAND test_source_tensor)
  add_executable(test_crossspectrum test/test_crossspectrum.cpp)
  target_link_libraries(test_crossspectrum PRIVATE nxr_pipelines)
  target_include_directories(test_crossspectrum PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_crossspectrum COMMAND test_crossspectrum)
  add_executable(test_phasegradient test/test_phasegradient.cpp)
  target_link_libraries(test_phasegradient PRIVATE nxr_pipelines)
  target_include_directories(test_phasegradient PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_phasegradient COMMAND test_phasegradient)
  add_executable(test_measure_pipeline test/test_measure_pipeline.cpp)
  target_link_libraries(test_measure_pipeline PRIVATE nxr_pipelines)
  target_include_directories(test_measure_pipeline PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_measure_pipeline COMMAND test_measure_pipeline)

  add_executable(test_patches_pipeline test/test_patches_pipeline.cpp)
  target_link_libraries(test_patches_pipeline PRIVATE nxr_pipelines)
  target_include_directories(test_patches_pipeline PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_patches_pipeline COMMAND test_patches_pipeline)




  add_executable(test_cellquadrature test/test_cellquadrature.cpp)
  target_link_libraries(test_cellquadrature PRIVATE nxr_pipelines)
  target_include_directories(test_cellquadrature PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_cellquadrature COMMAND test_cellquadrature)
  add_executable(test_scale_selection test/test_scale_selection.cpp)
  target_link_libraries(test_scale_selection PRIVATE nxr_pipelines)
  target_include_directories(test_scale_selection PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_scale_selection COMMAND test_scale_selection)

  add_executable(test_spatial_band test/test_spatial_band.cpp)
  target_link_libraries(test_spatial_band PRIVATE nxr_pipelines)
  target_include_directories(test_spatial_band PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_spatial_band COMMAND test_spatial_band)
  add_executable(test_spatial_hat test/test_spatial_hat.cpp)
  target_link_libraries(test_spatial_hat PRIVATE nxr_pipelines)
  target_include_directories(test_spatial_hat PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_spatial_hat COMMAND test_spatial_hat)

  add_executable(test_glued_form test/test_glued_form.cpp)
  target_link_libraries(test_glued_form PRIVATE nxr_pipelines)
  target_include_directories(test_glued_form PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  target_compile_definitions(test_glued_form PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_SOURCE_DIR}/compute/test/golden")
  add_test(NAME test_glued_form COMMAND test_glued_form)
  add_executable(test_component_surface test/test_component_surface.cpp)
  target_link_libraries(test_component_surface PRIVATE nxr_pipelines)
  target_include_directories(test_component_surface PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_component_surface COMMAND test_component_surface)
  add_executable(test_plan_attributes test/test_plan_attributes.cpp)
  target_link_libraries(test_plan_attributes PRIVATE nxr_pipelines)
  target_include_directories(test_plan_attributes PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_plan_attributes COMMAND test_plan_attributes)
  add_executable(test_operators_compose test/test_operators_compose.cpp)   # operators.compose from attributes, its realisation, and run forward_modes (G Phi) on a sphere
  target_link_libraries(test_operators_compose PRIVATE nxr_pipelines)
  target_include_directories(test_operators_compose PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_operators_compose COMMAND test_operators_compose)

  add_executable(test_apply_kernel_form test/test_apply_kernel_form.cpp)
  target_link_libraries(test_apply_kernel_form PRIVATE nxr_pipelines)
  target_include_directories(test_apply_kernel_form PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_apply_kernel_form COMMAND test_apply_kernel_form)

  add_executable(test_apply_kernel_levels test/test_apply_kernel_levels.cpp)
  target_link_libraries(test_apply_kernel_levels PRIVATE nxr_pipelines)
  target_include_directories(test_apply_kernel_levels PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_apply_kernel_levels COMMAND test_apply_kernel_levels)

  add_executable(test_select_makers test/test_select_makers.cpp)
  target_link_libraries(test_select_makers PRIVATE nxr_pipelines)
  target_include_directories(test_select_makers PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_select_makers COMMAND test_select_makers)
  add_executable(test_group_tree_package test/test_group_tree_package.cpp)
  target_link_libraries(test_group_tree_package PRIVATE nxr_pipelines)
  target_include_directories(test_group_tree_package PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_group_tree_package COMMAND test_group_tree_package)
  add_executable(test_level_complex test/test_level_complex.cpp)
  target_link_libraries(test_level_complex PRIVATE nxr_pipelines)
  target_include_directories(test_level_complex PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_level_complex COMMAND test_level_complex)
  add_executable(test_glue_onto test/test_glue_onto.cpp)
  target_link_libraries(test_glue_onto PRIVATE nxr_pipelines)
  target_include_directories(test_glue_onto PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_glue_onto COMMAND test_glue_onto)
  add_executable(test_derived_origin test/test_derived_origin.cpp)
  target_link_libraries(test_derived_origin PRIVATE nxr_pipelines)
  target_include_directories(test_derived_origin PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_derived_origin COMMAND test_derived_origin)
  add_executable(test_rollup_parity test/test_rollup_parity.cpp)
  target_link_libraries(test_rollup_parity PRIVATE nxr_pipelines)
  target_include_directories(test_rollup_parity PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_rollup_parity COMMAND test_rollup_parity)
  add_executable(test_spatial_bands test/test_spatial_bands.cpp)
  target_link_libraries(test_spatial_bands PRIVATE nxr_pipelines)
  target_include_directories(test_spatial_bands PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_spatial_bands COMMAND test_spatial_bands)

  add_executable(test_vortex_cores_pipeline test/test_vortex_cores_pipeline.cpp)
  target_link_libraries(test_vortex_cores_pipeline PRIVATE nxr_pipelines)
  target_include_directories(test_vortex_cores_pipeline PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_vortex_cores_pipeline COMMAND test_vortex_cores_pipeline)

  add_executable(test_spatial_events_pipeline test/test_spatial_events_pipeline.cpp)
  target_link_libraries(test_spatial_events_pipeline PRIVATE nxr_pipelines)
  target_include_directories(test_spatial_events_pipeline PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_spatial_events_pipeline COMMAND test_spatial_events_pipeline)

  add_executable(test_scale_step test/test_scale_step.cpp)
  target_link_libraries(test_scale_step PRIVATE nxr_pipelines)
  target_include_directories(test_scale_step PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_scale_step COMMAND test_scale_step)

  add_executable(test_wishart_null test/test_wishart_null.cpp)
  target_link_libraries(test_wishart_null PRIVATE nxr_pipelines)
  target_include_directories(test_wishart_null PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_wishart_null COMMAND test_wishart_null)
  add_executable(test_pointspread test/test_pointspread.cpp)
  target_link_libraries(test_pointspread PRIVATE nxr_pipelines)
  target_include_directories(test_pointspread PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_pointspread COMMAND test_pointspread)
  add_executable(test_spatial_events_planted test/test_spatial_events_planted.cpp)
  target_link_libraries(test_spatial_events_planted PRIVATE nxr_pipelines)
  target_include_directories(test_spatial_events_planted PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_spatial_events_planted COMMAND test_spatial_events_planted)
  set_tests_properties(test_spatial_events_planted PROPERTIES LABELS slow)   # minutes long: CI runs it on main and nightly, not on every pull request
  add_executable(test_spatial_threshold test/test_spatial_threshold.cpp)
  target_link_libraries(test_spatial_threshold PRIVATE nxr_pipelines)
  target_include_directories(test_spatial_threshold PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_spatial_threshold COMMAND test_spatial_threshold)
  set_tests_properties(test_spatial_threshold PROPERTIES LABELS slow)   # minutes long: CI runs it on main and nightly, not on every pull request

  add_executable(test_global_bursts test/test_global_bursts.cpp)
  target_link_libraries(test_global_bursts PRIVATE nxr_pipelines)
  target_include_directories(test_global_bursts PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_global_bursts COMMAND test_global_bursts)

  add_executable(test_spatial_analytic test/test_spatial_analytic.cpp)
  target_link_libraries(test_spatial_analytic PRIVATE nxr_pipelines)
  target_include_directories(test_spatial_analytic PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_spatial_analytic COMMAND test_spatial_analytic)
  add_executable(test_burst_extent test/test_burst_extent.cpp)
  target_link_libraries(test_burst_extent PRIVATE nxr_pipelines)
  target_include_directories(test_burst_extent PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_burst_extent COMMAND test_burst_extent)
  add_executable(test_runner_plan test/test_runner_plan.cpp)
  target_link_libraries(test_runner_plan PRIVATE nxr_pipelines)
  target_include_directories(test_runner_plan PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  target_compile_definitions(test_runner_plan PRIVATE NXR_SHIPPED_DEFINITIONS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/definitions" NXR_TEST_DEFINITIONS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/definitions")
  if(NXR_NEURO_BUILD_CLI)
    add_dependencies(test_runner_plan nxr-neuro)
    target_compile_definitions(test_runner_plan PRIVATE NXR_TEST_CLI="$<TARGET_FILE:nxr-neuro>")
  endif()
  add_test(NAME test_runner_plan COMMAND test_runner_plan)
  # one name per thing across the C++ function, the registered node and the bindings (pipelines/test/names.tsv)
  add_executable(test_names_across_layers test/test_names_across_layers.cpp)
  target_link_libraries(test_names_across_layers PRIVATE nxr_pipelines)
  target_include_directories(test_names_across_layers PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  target_compile_definitions(test_names_across_layers PRIVATE NXR_REPO_ROOT="${CMAKE_SOURCE_DIR}")
  add_test(NAME test_names_across_layers COMMAND test_names_across_layers)
  add_executable(test_step_signatures test/test_step_signatures.cpp)   # the shipped table of the steps' signatures equals the registry (NXR_WRITE_STEP_SIGNATURES=1 writes it)
  target_link_libraries(test_step_signatures PRIVATE nxr_pipelines)
  target_compile_definitions(test_step_signatures PRIVATE NXR_STEP_SIGNATURES_FILE="${CMAKE_CURRENT_SOURCE_DIR}/step_signatures.jsonl")
  add_test(NAME test_step_signatures COMMAND test_step_signatures)
  add_executable(test_renamed_nodes test/test_renamed_nodes.cpp)   # old node names appear only in renamed_nodes.tsv; a stored record naming one still reads
  target_link_libraries(test_renamed_nodes PRIVATE nxr_pipelines)
  target_include_directories(test_renamed_nodes PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  target_compile_definitions(test_renamed_nodes PRIVATE NXR_REPO_ROOT="${CMAKE_SOURCE_DIR}")
  add_test(NAME test_renamed_nodes COMMAND test_renamed_nodes)
  add_test(NAME test_names_across_layers_catches COMMAND test_names_across_layers ${CMAKE_CURRENT_SOURCE_DIR}/test/names_bad.tsv)
  set_tests_properties(test_names_across_layers_catches PROPERTIES WILL_FAIL TRUE)
  add_executable(test_node_traits test/test_node_traits.cpp)
  target_link_libraries(test_node_traits PRIVATE nxr_pipelines)
  target_include_directories(test_node_traits PRIVATE ${CMAKE_SOURCE_DIR}/io/test)
  add_test(NAME test_node_traits COMMAND test_node_traits)
  
  add_executable(test_montage_nodes test/test_montage_nodes.cpp)
  target_link_libraries(test_montage_nodes PRIVATE nxr_pipelines)
  target_include_directories(test_montage_nodes PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_montage_nodes COMMAND test_montage_nodes)
  add_executable(test_analytic_frames_step test/test_analytic_frames_step.cpp)
  target_link_libraries(test_analytic_frames_step PRIVATE nxr_pipelines)
  target_include_directories(test_analytic_frames_step PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_analytic_frames_step COMMAND test_analytic_frames_step)
  add_executable(test_member_analytic_stored test/test_member_analytic_stored.cpp)
  target_link_libraries(test_member_analytic_stored PRIVATE nxr_pipelines)
  target_include_directories(test_member_analytic_stored PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_member_analytic_stored COMMAND test_member_analytic_stored)
  add_executable(test_phase_split test/test_phase_split.cpp)
  target_link_libraries(test_phase_split PRIVATE nxr_pipelines)
  target_include_directories(test_phase_split PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_phase_split COMMAND test_phase_split)
add_executable(test_sensor_flow test/test_sensor_flow.cpp)   # the sensor-space flow nodes: serving with overlap, chunk spectra, spectral flow, time cells, sign flip, aperiodic; synthetic
  target_link_libraries(test_sensor_flow PRIVATE nxr_pipelines)
  target_include_directories(test_sensor_flow PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_sensor_flow COMMAND test_sensor_flow)
add_executable(test_graph_network test/test_graph_network.cpp)   # the fibre network as a graph manifold, its metric and its Hodge-Dirac modes (eigenmodes --graph, store on miss); synthetic
  target_link_libraries(test_graph_network PRIVATE nxr_pipelines)
  target_include_directories(test_graph_network PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_graph_network COMMAND test_graph_network)
add_executable(test_connectome_flow test/test_connectome_flow.cpp)   # the fibre network and connectome flow nodes on a small surface with planted lags; synthetic
  target_link_libraries(test_connectome_flow PRIVATE nxr_pipelines)
  target_include_directories(test_connectome_flow PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_connectome_flow COMMAND test_connectome_flow)
add_executable(test_sensor_bispectrum test/test_sensor_bispectrum.cpp)   # the bispectrum and flow-across-frequencies nodes on chunk spectra served from synthetic recordings on a sphere
  target_link_libraries(test_sensor_bispectrum PRIVATE nxr_pipelines)
  target_include_directories(test_sensor_bispectrum PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_sensor_bispectrum COMMAND test_sensor_bispectrum)
add_executable(test_source_pair_operators test/test_source_pair_operators.cpp)   # the kernel composed onto the modes through the runner; synthetic
  target_link_libraries(test_source_pair_operators PRIVATE nxr_pipelines)
  target_include_directories(test_source_pair_operators PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_source_pair_operators COMMAND test_source_pair_operators)
add_executable(test_source_flow_nodes test/test_source_flow_nodes.cpp)   # the source-flow nodes: the MNE kernel projected onto the cortex's eigenmodes, options A and B, per hemisphere and glued; synthetic
  target_link_libraries(test_source_flow_nodes PRIVATE nxr_pipelines)
  target_include_directories(test_source_flow_nodes PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_source_flow_nodes COMMAND test_source_flow_nodes)
  add_executable(test_source_flow_store test/test_source_flow_store.cpp)   # run source_flow end to end on a tiny synthetic subject: its chunk spectra and float32 measurements stored (#292)
  target_link_libraries(test_source_flow_store PRIVATE nxr_pipelines)
  target_include_directories(test_source_flow_store PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_source_flow_store COMMAND test_source_flow_store)
add_executable(test_chunk_spectra_region test/test_chunk_spectra_region.cpp)   # a region (the run's chunks, the bins of a frequency span) of a stored chunk spectrum, a factored field's draws; synthetic
  target_link_libraries(test_chunk_spectra_region PRIVATE nxr_pipelines)
  target_include_directories(test_chunk_spectra_region PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_chunk_spectra_region COMMAND test_chunk_spectra_region)
add_executable(test_rfft_store test/test_rfft_store.cpp)   # run rfft stores each chunk's FFT with its overlap on the channels, equal to numpy's; a rerun is a cache hit; synthetic
  target_link_libraries(test_rfft_store PRIVATE nxr_pipelines)
  target_include_directories(test_rfft_store PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_rfft_store COMMAND test_rfft_store)
add_executable(test_filter_gain_line test/test_filter_gain_line.cpp)   # a filter's gain from the frequency line alone (gain_from frequency_line): no FFT stored, equal bin for bin to the gain on a stored FFT; synthetic
  target_link_libraries(test_filter_gain_line PRIVATE nxr_pipelines)
  target_include_directories(test_filter_gain_line PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_filter_gain_line COMMAND test_filter_gain_line)
  add_executable(test_connectome_nodes test/test_connectome_nodes.cpp)
  target_link_libraries(test_connectome_nodes PRIVATE nxr_pipelines)
  target_include_directories(test_connectome_nodes PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_connectome_nodes COMMAND test_connectome_nodes)
  add_executable(test_connectome_definition test/test_connectome_definition.cpp)
  target_link_libraries(test_connectome_definition PRIVATE nxr_pipelines)
  target_compile_definitions(test_connectome_definition PRIVATE NXR_PENDING_DEFINITIONS="${CMAKE_CURRENT_SOURCE_DIR}/definitions/pending" NXR_DEFINITIONS="${CMAKE_CURRENT_SOURCE_DIR}/definitions")
  add_test(NAME test_connectome_definition COMMAND test_connectome_definition)

  add_executable(test_runner_outputs test/test_runner_outputs.cpp)
  target_link_libraries(test_runner_outputs PRIVATE nxr_pipelines)
  target_include_directories(test_runner_outputs PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_runner_outputs COMMAND test_runner_outputs)
  add_executable(test_runner_execute test/test_runner_execute.cpp)
  target_link_libraries(test_runner_execute PRIVATE nxr_pipelines)
  target_include_directories(test_runner_execute PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  target_compile_definitions(test_runner_execute PRIVATE NXR_TEST_DEFINITIONS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/definitions")
  if(NXR_NEURO_BUILD_CLI)
    add_dependencies(test_runner_execute nxr-neuro)
    target_compile_definitions(test_runner_execute PRIVATE NXR_TEST_CLI="$<TARGET_FILE:nxr-neuro>")
  endif()
  add_test(NAME test_runner_execute COMMAND test_runner_execute)
  add_executable(test_band_bursts test/test_band_bursts.cpp)
  target_link_libraries(test_band_bursts PRIVATE nxr_pipelines)
  target_include_directories(test_band_bursts PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_band_bursts COMMAND test_band_bursts)
  add_executable(test_gabor_bursts test/test_gabor_bursts.cpp)
  target_link_libraries(test_gabor_bursts PRIVATE nxr_pipelines)
  target_include_directories(test_gabor_bursts PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_gabor_bursts COMMAND test_gabor_bursts)
  add_executable(test_filter_pipeline test/test_filter_pipeline.cpp)
  target_link_libraries(test_filter_pipeline PRIVATE nxr_pipelines)
  target_include_directories(test_filter_pipeline PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/meeg/test)
  if(NXR_NEURO_BUILD_CLI)
    add_dependencies(test_filter_pipeline nxr-neuro)
    target_compile_definitions(test_filter_pipeline PRIVATE NXR_TEST_CLI="$<TARGET_FILE:nxr-neuro>")
  endif()
  add_test(NAME test_filter_pipeline COMMAND test_filter_pipeline)
  add_executable(test_migrate_eigensolve test/test_migrate_eigensolve.cpp)   # migrate eigensolve: the earlier form converted in place, synthetic
  target_link_libraries(test_migrate_eigensolve PRIVATE nxr_pipelines)
  target_include_directories(test_migrate_eigensolve PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_migrate_eigensolve COMMAND test_migrate_eigensolve)
  add_executable(test_sensor_surface test/test_sensor_surface.cpp)   # the sensor surface (a derived manifold of the channels) and its Hodge-Dirac modes, the sensor flow on it (a span: issue #291), the fibre network and its flow from `add fibres`; synthetic
  target_link_libraries(test_sensor_surface PRIVATE nxr_pipelines)
  target_include_directories(test_sensor_surface PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_sensor_surface COMMAND test_sensor_surface)
  add_executable(test_copy_nodes test/test_copy_nodes.cpp)   # a subject's solves copied from another package (io/copy_nodes.h), read and found again without a solve, synthetic
  target_link_libraries(test_copy_nodes PRIVATE nxr_pipelines)
  target_include_directories(test_copy_nodes PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/compute/test)
  add_test(NAME test_copy_nodes COMMAND test_copy_nodes)
  add_executable(test_headmodel test/test_headmodel.cpp)
  target_link_libraries(test_headmodel PRIVATE nxr_pipelines)
  target_include_directories(test_headmodel PRIVATE ${CMAKE_SOURCE_DIR}/io/test ${CMAKE_SOURCE_DIR}/meeg/test)
  if(NXR_NEURO_BUILD_CLI)
    add_dependencies(test_headmodel nxr-neuro)
    target_compile_definitions(test_headmodel PRIVATE NXR_TEST_CLI="$<TARGET_FILE:nxr-neuro>")
  endif()
  add_test(NAME test_headmodel COMMAND test_headmodel)
  # the type system on the shipped definitions (spec docs/specs/2026-11-17-type-system.md, T2): synthetic input types, no data
  add_executable(test_definitions_typed test/test_definitions_typed.cpp)
  target_link_libraries(test_definitions_typed PRIVATE nxr_pipelines)
  add_test(NAME test_definitions_typed COMMAND test_definitions_typed)
  # every pipeline test may use io's test-only probe (nxr/io/testing/probe.h) for assertions about what was written
  get_directory_property(_pipeline_targets BUILDSYSTEM_TARGETS)
  foreach(_t ${_pipeline_targets})
    if(_t MATCHES "^test_")
      target_link_libraries(${_t} PRIVATE nxr_io_testing)
    endif()
  endforeach()
endif()

# CI runs a pull request only the tests of the libraries it touches (.github/workflows/ci.yml): every test added here carries this label.
set_property(DIRECTORY APPEND PROPERTY LABELS pipelines)

# the kind of every test of this folder (tests/kinds.tsv); a test missing from the table fails the configure
if(COMMAND nxr_test_kinds)
  nxr_test_kinds()
endif()
