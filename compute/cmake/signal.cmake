# nxr_compute: signal processing, layer 0 (the gain library, the Fourier transform, time filterbanks and wavelets, filters, spectra and cross-spectra, filterbank design on any line).
# Its headers are compute/include/nxr/signal/, its sources compute/src/signal/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

target_sources(nxr_compute PRIVATE
  src/signal/aperiodic.cpp
  src/signal/band_energy.cpp
  src/signal/bispectrum.cpp
  src/signal/complex_signal.cpp
  src/signal/correlation.cpp
  src/signal/crossspectral_bins.cpp
  src/signal/filters.cpp
  src/signal/filters_fir.cpp
  src/signal/filters_fir_design.cpp
  src/signal/filters_iir.cpp
  src/signal/filters_resample.cpp
  src/signal/synthetic_oscillations.cpp
  src/signal/factored_cross_spectrum.cpp
  src/signal/fourier.cpp
  src/signal/graphfilterbank.cpp
  src/signal/domain_filterbank.cpp
  src/signal/cross_spectrum_row.cpp
  src/signal/graphtransforms.cpp
  src/signal/istft.cpp
  src/signal/jointfilterbank.cpp
  src/signal/kernels.cpp
  src/signal/operation_implementations.cpp
  src/signal/polarisation.cpp
  src/signal/shapes.cpp
  src/signal/spectral.cpp
  src/signal/spectral_flow.cpp
  src/signal/spectral_scaling.cpp
  src/signal/speedspectrum.cpp
  src/signal/timefilterbank.cpp
  src/signal/timefilterbank_kinds.cpp
  src/signal/wavelet.cpp
  src/signal/wavelet_cross.cpp
)

set_source_files_properties(src/signal/filters_fir.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")    # nxr's taps.py (numpy: no FMA)

if(NOT EMSCRIPTEN AND NXR_COMPUTE_BUILD_TESTS)
  add_executable(test_fingerprint_features test/test_fingerprint_features.cpp)   # MEG fingerprinting's per-subject features against Brainstorm's release of 2018-10-12
  target_link_libraries(test_fingerprint_features PRIVATE nxr_compute)
  target_compile_definitions(test_fingerprint_features PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_fingerprint_features COMMAND test_fingerprint_features)
  add_executable(test_domain_filterbank test/test_domain_filterbank.cpp)   # the three filterbanks on stated domains: one filter per grid level, tight frames, an icosphere's coverage, the joint atoms, one-member banks
  target_link_libraries(test_domain_filterbank PRIVATE nxr_compute)
  add_test(NAME test_domain_filterbank COMMAND test_domain_filterbank)
  add_executable(test_filters_resample test/test_filters_resample.cpp)   # resampling by up / down: ratio, length, the filter's DC gain and symmetry, a constant and a sinusoid onto the new times
  target_link_libraries(test_filters_resample PRIVATE nxr_compute)
  add_test(NAME test_filters_resample COMMAND test_filters_resample)
  add_executable(test_synthetic_oscillations test/test_synthetic_oscillations.cpp)   # sines and noise keyed by (seed, channel, sample): exact values, any block the same
  target_link_libraries(test_synthetic_oscillations PRIVATE nxr_compute)
  add_test(NAME test_synthetic_oscillations COMMAND test_synthetic_oscillations)
  add_executable(test_factored_cross_spectrum test/test_factored_cross_spectrum.cpp)   # a cross-spectrum held as draws, read by region: hand-computed cells, Hermitian, weights
  target_link_libraries(test_factored_cross_spectrum PRIVATE nxr_compute)
  add_test(NAME test_factored_cross_spectrum COMMAND test_factored_cross_spectrum)
  add_executable(test_lag test/test_lag.cpp)
  target_link_libraries(test_lag PRIVATE nxr_compute)
  add_test(NAME test_lag COMMAND test_lag)
  add_executable(test_hodge_weights test/test_hodge_weights.cpp)
  target_link_libraries(test_hodge_weights PRIVATE nxr_compute)
  target_compile_definitions(test_hodge_weights PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_hodge_weights COMMAND test_hodge_weights)
  add_executable(test_shapes test/test_shapes.cpp)   # the gain library: every family's shapes, by name, refusals; a bank of one shape; the atom as an impulse's analysis
  target_link_libraries(test_shapes PRIVATE nxr_compute)
  add_test(NAME test_shapes COMMAND test_shapes)
  add_executable(test_kernel_gains test/test_kernel_gains.cpp)   # kernelGains: the one evaluator of a kernel set; the flow's old gains bit for bit, the banks' own shapes
  target_link_libraries(test_kernel_gains PRIVATE nxr_compute)
  add_test(NAME test_kernel_gains COMMAND test_kernel_gains)
  add_executable(test_aperiodic test/test_aperiodic.cpp)
  target_link_libraries(test_aperiodic PRIVATE nxr_compute)
  target_compile_definitions(test_aperiodic PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_aperiodic COMMAND test_aperiodic)
  add_executable(test_bispectrum test/test_bispectrum.cpp)
  target_link_libraries(test_bispectrum PRIVATE nxr_compute)
  add_test(NAME test_bispectrum COMMAND test_bispectrum)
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
  add_executable(test_wt_at test/test_wt_at.cpp)
  target_link_libraries(test_wt_at PRIVATE nxr_compute)
  add_test(NAME test_wt_at COMMAND test_wt_at)
  add_executable(test_psd_linear_map test/test_psd_linear_map.cpp)
  target_link_libraries(test_psd_linear_map PRIVATE nxr_compute)
  add_test(NAME test_psd_linear_map COMMAND test_psd_linear_map)
  add_executable(test_analytic test/test_analytic.cpp)
  target_link_libraries(test_analytic PRIVATE nxr_compute)
  add_test(NAME test_analytic COMMAND test_analytic)
  add_executable(test_cross_spectrum test/test_cross_spectrum.cpp)
  target_link_libraries(test_cross_spectrum PRIVATE nxr_compute)
  add_test(NAME test_cross_spectrum COMMAND test_cross_spectrum)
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
  add_executable(test_filter test/test_filter.cpp)
  target_link_libraries(test_filter PRIVATE nxr_compute)
  target_compile_definitions(test_filter PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
  add_test(NAME test_filter COMMAND test_filter)
  foreach(t test_crossspectrum_bins test_tensor test_wave)   # moved from meeg: they read compute's functions (and meeg's source power)
    add_executable(${t} test/${t}.cpp)
    target_link_libraries(${t} PRIVATE nxr_compute nxr_meeg)
    target_compile_definitions(${t} PRIVATE NXR_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")
    add_test(NAME ${t} COMMAND ${t})
  endforeach()
  add_executable(test_gabor test/test_gabor.cpp)
  target_link_libraries(test_gabor PRIVATE nxr_compute)
  add_test(NAME test_gabor COMMAND test_gabor)
endif()
