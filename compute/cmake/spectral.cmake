# nxr_compute: the spectral grouping: line (time and frequency), surface (on eigenmodes), joint (their products: joint filterbanks and the flow of a cross-spectrum).
# Its headers are compute/include/nxr/spectral/, its sources compute/src/spectral/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

target_sources(nxr_compute PRIVATE
  src/spectral/joint/flow_across_frequencies.cpp
  src/spectral/joint/flow_readout.cpp
  src/spectral/joint/jointfilterbank.cpp
  src/spectral/joint/jointtransforms.cpp
  src/spectral/joint/jointwavelet.cpp
  src/spectral/joint/kernels.cpp
  src/spectral/joint/source_flow.cpp
  src/spectral/joint/spectral_flow.cpp
  src/spectral/joint/speedspectrum.cpp
  src/spectral/joint/tile_flow.cpp
  src/spectral/joint/tile_network.cpp
  src/spectral/line/aperiodic.cpp
  src/spectral/line/bispectrum.cpp
  src/spectral/line/complex_signal.cpp
  src/spectral/line/correlation.cpp
  src/spectral/line/crossspectral_bins.cpp
  src/spectral/line/crossspectral_decomposition.cpp
  src/spectral/line/crossspectral_measures.cpp
  src/spectral/line/filters.cpp
  src/spectral/line/filters_fir.cpp
  src/spectral/line/filters_fir_design.cpp
  src/spectral/line/filters_iir.cpp
  src/spectral/line/fourier.cpp
  src/spectral/line/istft.cpp
  src/spectral/line/kernel_gains.cpp
  src/spectral/line/polarisation.cpp
  src/spectral/line/spectral.cpp
  src/spectral/line/spectral_scaling.cpp
  src/spectral/line/timefilterbank.cpp
  src/spectral/line/timefilterbank_kinds.cpp
  src/spectral/line/wavelet.cpp
  src/spectral/line/wavelet_cross.cpp
  src/spectral/shapes.cpp
  src/spectral/linear_forms.cpp
  src/spectral/surface/forms.cpp
  src/spectral/surface/graphfilterbank.cpp
  src/spectral/surface/graphtransforms.cpp
  src/spectral/surface/graphwavelet.cpp
  src/spectral/surface/hodge_atoms.cpp
  src/spectral/surface/hodge_decomposition.cpp
  src/spectral/surface/hodge_weights.cpp
  src/spectral/surface/intrinsic_forms.cpp
  src/spectral/surface/isolines.cpp
  src/spectral/surface/mode_spectrum.cpp
  src/spectral/surface/phase_gradient.cpp
  src/spectral/surface/phase_gradient_sums.cpp
  src/spectral/surface/riesz.cpp
  src/spectral/surface/streamlines.cpp
  src/spectral/surface/windowed_graphtransforms.cpp
)

set_source_files_properties(src/spectral/line/filters_fir.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")    # nxr's taps.py (numpy: no FMA)
set_source_files_properties(src/spectral/surface/forms.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")   # a port of the Studio's fieldForms.ts / faceGradient.ts (no FMA in JavaScript)

if(NOT EMSCRIPTEN AND NXR_COMPUTE_BUILD_TESTS)
  add_executable(test_hodge_atoms test/test_hodge_atoms.cpp)
  target_link_libraries(test_hodge_atoms PRIVATE nxr_compute)
  add_test(NAME test_hodge_atoms COMMAND test_hodge_atoms)
  add_executable(test_hodge_weights test/test_hodge_weights.cpp)
  target_link_libraries(test_hodge_weights PRIVATE nxr_compute)
  target_compile_definitions(test_hodge_weights PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_hodge_weights COMMAND test_hodge_weights)
  add_executable(test_intrinsic_forms test/test_intrinsic_forms.cpp)
  target_link_libraries(test_intrinsic_forms PRIVATE nxr_compute)
  add_test(NAME test_intrinsic_forms COMMAND test_intrinsic_forms)
  add_executable(test_mode_spectrum test/test_mode_spectrum.cpp)
  target_link_libraries(test_mode_spectrum PRIVATE nxr_compute)
  add_test(NAME test_mode_spectrum COMMAND test_mode_spectrum)
  add_executable(test_spectral_flow test/test_spectral_flow.cpp)
  target_link_libraries(test_spectral_flow PRIVATE nxr_compute)
  add_test(NAME test_spectral_flow COMMAND test_spectral_flow)
  add_executable(test_shapes test/test_shapes.cpp)   # the gain library: every family's shapes, by name, refusals; a bank of one shape; the atom as an impulse's analysis
  target_link_libraries(test_shapes PRIVATE nxr_compute)
  add_test(NAME test_shapes COMMAND test_shapes)
  add_executable(test_kernel_gains test/test_kernel_gains.cpp)   # kernelGains: the one evaluator of a kernel set; the flow's old gains bit for bit, the banks' own shapes
  target_link_libraries(test_kernel_gains PRIVATE nxr_compute)
  add_test(NAME test_kernel_gains COMMAND test_kernel_gains)
  add_executable(test_flow_readout test/test_flow_readout.cpp)   # the one flow readout, time cells and split (sensor, source, tiles); synthetic
  target_link_libraries(test_flow_readout PRIVATE nxr_compute)
  add_test(NAME test_flow_readout COMMAND test_flow_readout)
  add_executable(test_source_flow test/test_source_flow.cpp)
  target_link_libraries(test_source_flow PRIVATE nxr_compute)
  add_test(NAME test_source_flow COMMAND test_source_flow)
  add_executable(test_aperiodic test/test_aperiodic.cpp)
  target_link_libraries(test_aperiodic PRIVATE nxr_compute)
  target_compile_definitions(test_aperiodic PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_aperiodic COMMAND test_aperiodic)
  add_executable(test_tile_flow test/test_tile_flow.cpp)   # the tiles' cross-spectrum and time cells: a planted directed lag
  target_link_libraries(test_tile_flow PRIVATE nxr_compute)
  add_test(NAME test_tile_flow COMMAND test_tile_flow)
  add_executable(test_bispectrum test/test_bispectrum.cpp)
  target_link_libraries(test_bispectrum PRIVATE nxr_compute)
  add_test(NAME test_bispectrum COMMAND test_bispectrum)
  add_executable(test_patterns test/test_patterns.cpp)
  target_link_libraries(test_patterns PRIVATE nxr_compute)
  add_test(NAME test_patterns COMMAND test_patterns)
  add_executable(test_spectral_scaling test/test_spectral_scaling.cpp)
  target_link_libraries(test_spectral_scaling PRIVATE nxr_compute)
  add_test(NAME test_spectral_scaling COMMAND test_spectral_scaling)
  add_executable(test_signal_design test/test_signal_design.cpp)
  target_link_libraries(test_signal_design PRIVATE nxr_compute)
  target_compile_definitions(test_signal_design PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_signal_design COMMAND test_signal_design)
  add_executable(test_signal_grid test/test_signal_grid.cpp)
  target_link_libraries(test_signal_grid PRIVATE nxr_compute)
  target_compile_definitions(test_signal_grid PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_signal_grid COMMAND test_signal_grid)
  add_executable(test_fft test/test_fft.cpp)
  target_link_libraries(test_fft PRIVATE nxr_compute)
  target_compile_definitions(test_fft PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_fft COMMAND test_fft)
  add_executable(test_filterbank test/test_filterbank.cpp)
  target_link_libraries(test_filterbank PRIVATE nxr_compute)
  target_compile_definitions(test_filterbank PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_filterbank COMMAND test_filterbank)
  add_executable(test_eigenspectrum test/test_eigenspectrum.cpp)
  target_link_libraries(test_eigenspectrum PRIVATE nxr_compute)
  add_test(NAME test_eigenspectrum COMMAND test_eigenspectrum)
  add_executable(test_timebank test/test_timebank.cpp)
  target_link_libraries(test_timebank PRIVATE nxr_compute)
  target_compile_definitions(test_timebank PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_timebank COMMAND test_timebank)
  add_executable(test_jointbank test/test_jointbank.cpp)
  target_link_libraries(test_jointbank PRIVATE nxr_compute)
  target_compile_definitions(test_jointbank PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_jointbank COMMAND test_jointbank)
  add_executable(test_speedspectrum test/test_speedspectrum.cpp)
  target_link_libraries(test_speedspectrum PRIVATE nxr_compute)
  add_test(NAME test_speedspectrum COMMAND test_speedspectrum)
  add_executable(test_spacetime_kernels test/test_spacetime_kernels.cpp)
  target_link_libraries(test_spacetime_kernels PRIVATE nxr_compute)
  target_compile_definitions(test_spacetime_kernels PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_spacetime_kernels COMMAND test_spacetime_kernels)
  add_executable(test_welch test/test_welch.cpp)
  target_link_libraries(test_welch PRIVATE nxr_compute)
  target_compile_definitions(test_welch PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_welch COMMAND test_welch)
  add_executable(test_quadrature test/test_quadrature.cpp)
  target_link_libraries(test_quadrature PRIVATE nxr_compute)
  target_compile_definitions(test_quadrature PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_quadrature COMMAND test_quadrature)
  add_executable(test_wt_at test/test_wt_at.cpp)
  target_link_libraries(test_wt_at PRIVATE nxr_compute)
  add_test(NAME test_wt_at COMMAND test_wt_at)
  add_executable(test_psd_linear_map test/test_psd_linear_map.cpp)
  target_link_libraries(test_psd_linear_map PRIVATE nxr_compute)
  add_test(NAME test_psd_linear_map COMMAND test_psd_linear_map)
  add_executable(test_analytic test/test_analytic.cpp)
  target_link_libraries(test_analytic PRIVATE nxr_compute)
  add_test(NAME test_analytic COMMAND test_analytic)
  add_executable(test_phase test/test_phase.cpp)
  target_link_libraries(test_phase PRIVATE nxr_compute)
  target_compile_definitions(test_phase PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_phase COMMAND test_phase)
  add_executable(test_monogenic test/test_monogenic.cpp)
  target_link_libraries(test_monogenic PRIVATE nxr_compute)
  add_test(NAME test_monogenic COMMAND test_monogenic)
  add_executable(test_cross_spectrum test/test_cross_spectrum.cpp)
  target_link_libraries(test_cross_spectrum PRIVATE nxr_compute)
  add_test(NAME test_cross_spectrum COMMAND test_cross_spectrum)
  add_executable(test_band_moments test/test_band_moments.cpp)
  target_link_libraries(test_band_moments PRIVATE nxr_compute)
  add_test(NAME test_band_moments COMMAND test_band_moments)
  add_executable(test_taps test/test_taps.cpp)
  target_link_libraries(test_taps PRIVATE nxr_compute)
  target_compile_definitions(test_taps PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_taps COMMAND test_taps)
  add_executable(test_morlet test/test_morlet.cpp)
  target_link_libraries(test_morlet PRIVATE nxr_compute)
  target_compile_definitions(test_morlet PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_morlet COMMAND test_morlet)
  add_executable(test_hat test/test_hat.cpp)
  target_link_libraries(test_hat PRIVATE nxr_compute)
  target_compile_definitions(test_hat PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_hat COMMAND test_hat)
  add_executable(test_pyramid test/test_pyramid.cpp)
  target_link_libraries(test_pyramid PRIVATE nxr_compute nxr_instrument)
  target_compile_definitions(test_pyramid PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_pyramid COMMAND test_pyramid)
  add_executable(test_frame_tiling test/test_frame_tiling.cpp)
  target_link_libraries(test_frame_tiling PRIVATE nxr_compute)
  add_test(NAME test_frame_tiling COMMAND test_frame_tiling)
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
  add_executable(test_filter test/test_filter.cpp)
  target_link_libraries(test_filter PRIVATE nxr_compute)
  target_compile_definitions(test_filter PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_filter COMMAND test_filter)
  foreach(t test_crossspectrum_bins test_tensor test_wave)   # moved from meeg: they read compute's functions (and meeg's source power)
    add_executable(${t} test/${t}.cpp)
    target_link_libraries(${t} PRIVATE nxr_compute nxr_instrument)
    target_compile_definitions(${t} PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
    add_test(NAME ${t} COMMAND ${t})
  endforeach()
  add_executable(test_tile_network test/test_tile_network.cpp)   # the fibre network on tiles: lengths, pairs, the connectome Laplacian's eigenmodes, the potential against a direct solve
  target_link_libraries(test_tile_network PRIVATE nxr_compute)
  add_test(NAME test_tile_network COMMAND test_tile_network)
  add_executable(test_graph_laplacian_modes test/test_graph_laplacian_modes.cpp)   # the graph Laplacian's eigenvectors are the stored graph Hodge-Dirac modes' vertex rows, with the constant
  target_link_libraries(test_graph_laplacian_modes PRIVATE nxr_compute)
  add_test(NAME test_graph_laplacian_modes COMMAND test_graph_laplacian_modes)
endif()
