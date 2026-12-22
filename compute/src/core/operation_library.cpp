// The operations library in code (nxr/core/operation.h): the declarations, the controlled lists, and the table written from them.
#include "nxr/core/operation.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace nxr::operators {

namespace {

// THE DECLARATIONS, in the library's order: {id, name, family, layer, home toolbox, {tags}, from, to, linear, part of, {forms}, {realisations}}.
// Not const: an implementation's callable is bound into its entry later (bindOperationCallable); nothing else changes after start-up.
std::vector<OperationDeclaration> kLibrary = {
  {"L-F01", "filterbank design: named shapes with parameters on a line, plus duals (time, graph, joint); a single filter is a one-member bank", "manifold-op", 0, "signal processing",
   {"filterbank", "spectral geometry"},
   {"line", "0", "manifold"}, {"line", "0", "operator"}, false, "",
   {{"cells", "", {{"fir1", "compute/include/nxr/signal/filters_fir_design.h"}}},
    {"spectral", "", {{"timeBank", "compute/include/nxr/signal/timefilterbank.h"}, {"design", "compute/include/nxr/signal/graphfilterbank.h"}, {"shapeBank", "compute/include/nxr/signal/graphfilterbank.h"}, {"dyadic", "compute/include/nxr/signal/graphfilterbank.h"}, {"filterbank_on", "compute/include/nxr/signal/domain_filterbank.h"}, {"filterbank_gains", "compute/include/nxr/signal/domain_filterbank.h"}, {"filterbank_analysis", "compute/include/nxr/signal/domain_filterbank.h"}, {"filterbank_synthesis", "compute/include/nxr/signal/domain_filterbank.h"}}}},
   {{"C++", "fir1", "compute/include/nxr/signal/filters_fir_design.h"},
    {"C++", "butter", "compute/include/nxr/signal/filters_iir.h"},
    {"C++", "butterSos", "compute/include/nxr/signal/filters_iir.h"},
    {"C++", "timeBank", "compute/include/nxr/signal/timefilterbank.h"},
    {"C++", "bandGains", "compute/include/nxr/signal/timefilterbank.h"},
    {"C++", "gains", "compute/include/nxr/signal/timefilterbank.h"},
    {"C++", "dualGains", "compute/include/nxr/signal/timefilterbank.h"},
    {"C++", "design", "compute/include/nxr/signal/graphfilterbank.h"},
    {"C++", "shapeBank", "compute/include/nxr/signal/graphfilterbank.h"},
    {"C++", "dyadic", "compute/include/nxr/signal/graphfilterbank.h"},
    {"C++", "gains", "compute/include/nxr/signal/graphfilterbank.h"},
    {"C++", "dualGains", "compute/include/nxr/signal/graphfilterbank.h"},
    {"C++", "JointFilterbank make", "compute/include/nxr/signal/jointfilterbank.h"},
    {"C++", "jointfilters", "compute/include/nxr/signal/jointfilterbank.h"},
    {"C++", "frameOperator", "compute/include/nxr/signal/jointfilterbank.h"},
    {"C++", "framebounds", "compute/include/nxr/signal/jointfilterbank.h"},
    {"C++", "gabor", "compute/include/nxr/signal/kernels.h"},
    {"C++", "travwave", "compute/include/nxr/signal/kernels.h"},
    {"C++", "resonator", "compute/include/nxr/signal/kernels.h"},
    {"C++", "stmatern", "compute/include/nxr/signal/kernels.h"},
    {"C++", "normaliseBySumOfSquaredGains", "compute/include/nxr/signal/spectral_flow.h"},
    {"C++", "frameOperator", "compute/include/nxr/signal/timefilterbank.h"},
    {"C++", "framebounds", "compute/include/nxr/signal/timefilterbank.h"},
    {"C++", "isframetight", "compute/include/nxr/signal/timefilterbank.h"},
    {"C++", "framebounds", "compute/include/nxr/signal/graphfilterbank.h"},
    {"C++", "isframetight", "compute/include/nxr/signal/graphfilterbank.h"},
    {"C++", "enbw", "compute/include/nxr/statistics/bandwidth.h"},
    {"C++", "statisticalBandwidth", "compute/include/nxr/statistics/bandwidth.h"},
    {"C++", "spectral_kernelGains", "bindings/python/src/access.cpp"},
    {"C++", "spectral_timeBank", "bindings/python/src/access.cpp"},
    {"C++", "spectral_graphBank", "bindings/python/src/access.cpp"},
    {"C++", "Filterbank.gains", "bindings/python/src/grid.cpp"},
    {"C++", "Manifold.filterbank", "bindings/python/src/grid.cpp"},
    {"C++", "filterbank_on", "compute/include/nxr/signal/domain_filterbank.h"},
    {"C++", "filterbank_gains", "compute/include/nxr/signal/domain_filterbank.h"},
    {"C++", "filterbank_analysis", "compute/include/nxr/signal/domain_filterbank.h"},
    {"C++", "filterbank_synthesis", "compute/include/nxr/signal/domain_filterbank.h"},
    {"C++", "filterbank_of", "session/src/grid_of.cpp"},
    {"TS CPU", "dyadicFrame / frameGain / meyerBand", ""},
    {"TS CPU", "windowFrame / weylFrame / rankFrame", ""},
    {"TS CPU", "gainSpreads / timeSpreads", ""},
    {"TS CPU", "nonseparableGains / supportOf / matchedSpeed / travel", ""},
    {"TS CPU", "jointGains", ""},
    {"WebGPU", "gaborGrid / gaborGain / widthBank", ""},
    {"numpy", "filters.analysis.bank_of / points_needed", ""},
    {"numpy", "filters.bank.time_filterbank", ""},
    {"numpy", "filters.bank.graph_filterbank", ""},
    {"numpy", "filters.bank.joint_filterbank", ""},
    {"numpy", "filters.bank.canonical_dual", ""},
    {"numpy", "filters.bank.cwt_centres / log_centres / gabor_grid / window_edges / weyl_sigma", ""},
    {"numpy", "filters.shapes.* (meyer_band, itersine, morlet, morse, amor, bump, gabor, heat, mexican_hat, DoG, matern, diffusion, wave, damped_wave, klein_gordon, resonator, travelling_wave, speed_ridge, signed_ridge, ...)", ""},
    {"numpy", "filters.shapes.hodge_parity", ""},
    {"numpy", "filters.atoms.atoms / atom_gains / atom_measures", ""},
    {"torch", "filters.transform.joint_synthesis_gains", ""},
    {"torch", "spectral.cross_spectrum.time_weights / cell_weights / cell_window", ""},
    {"C++", "Instance.filterbank", "bindings/wasm-io/src/core.cpp"}}},
  {"L-F02", "FILTER: one member applied, a field to a field on the same cells (heat, wave, Poisson, spatial band, smoothing, band filter in time, Hilbert, the Hodge split)", "endomorphism", 1, "spectral geometry",
   {"filterbank", "signal processing", "exterior calculus", "flow"},
   {"any", "any", "any"}, {"any", "any", "any"}, true, "",
   {{"cells", "taps: to their length; Chebyshev: the gain to degree K on the whole complex; solves: exact", {{"chebyshev", "compute/include/nxr/signal/graphtransforms.h"}, {"polynomial", "compute/include/nxr/spectral_geometry/linear_forms.h"}, {"poisson", "compute/include/nxr/spectral_geometry/eigen.h"}, {"hodge", "compute/include/nxr/exterior_calculus/hodge_split.h"}, {"filter", "compute/include/nxr/signal/filters.h"}, {"spectral.hilbert", "pipelines/src/fingerprint_steps.cpp"}}},
    {"cells", "a gain on an operator's eigenvalue as a described form: a Chebyshev series of degree `order` (its coefficients) in M^-1 S on [lower, upper], S a sparse stiffness (CSR indptr, indices, data) and M a diagonal mass (mass), applied by the one recurrence; exact to the series' degree on the whole complex; the cell form of a gain on mu (the D^2 block of a rank of the Hodge-Dirac pencil, an even gain), with no modes", {{"chebyshevSeries", "compute/include/nxr/signal/graphtransforms.h"}, {"gainSeries", "compute/include/nxr/spectral_geometry/dirac.h"}}, "chebyshev"},
    {"spectral", "exact within the stored bins / modes", {{"diffusion", "compute/include/nxr/signal/kernels.h"}, {"wave", "compute/include/nxr/signal/kernels.h"}, {"dampedwave", "compute/include/nxr/signal/kernels.h"}, {"kleingordon", "compute/include/nxr/signal/kernels.h"}, {"schrodinger", "compute/include/nxr/signal/kernels.h"}, {"modeAnalysis", "compute/include/nxr/spectral_geometry/linear_forms.h"}, {"filter", "compute/include/nxr/spectral_geometry/linear_forms.h"}, {"modeSynthesis", "compute/include/nxr/spectral_geometry/linear_forms.h"}, {"splitPhase", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"}, {"spectral.filter_gain", "pipelines/src/meeg_steps.cpp"}, {"spectral.analytic_stored", "pipelines/src/meeg_steps.cpp"}, {"spectral.member_analytic_stored", "pipelines/src/flow_steps.cpp"}}},
    {"cells", "a voxel grid: exact (taps [out, in, k, k, k], stride and padding; with a stride it also changes the grid level, L-M15); transposed (params.transpose, weights [in, out, k, k, k]) the adjoint of the strided form; torch's cross-correlation; the output volume is placed where its windows are centred (session convolution_grid); an epilogue fused in the same pass: the bias, an added field (role add) and the rectifier (params.relu)", {}, "convolution"}},
   {{"C++", "modeSynthesis", "compute/include/nxr/spectral_geometry/linear_forms.h"},
    {"C++", "modeAnalysis", "compute/include/nxr/spectral_geometry/linear_forms.h"},
    {"C++", "convolve", "session/src/cpu_engine.cpp"},
    {"C++", "schrodinger", "compute/include/nxr/signal/kernels.h"},
    {"C++", "kleingordon", "compute/include/nxr/signal/kernels.h"},
    {"C++", "dampedwave", "compute/include/nxr/signal/kernels.h"},
    {"C++", "wave", "compute/include/nxr/signal/kernels.h"},
    {"C++", "diffusion", "compute/include/nxr/signal/kernels.h"},
    {"C++", "spectral.hilbert", "pipelines/src/fingerprint_steps.cpp"},
    {"C++", "filter", "compute/include/nxr/signal/filters.h"},
    {"C++", "convolveRows", "compute/include/nxr/signal/filters_fir.h"},   // lane grid-loop: the taps' cell form, run over the pieces of a partition
    {"C++", "hodge", "compute/include/nxr/exterior_calculus/hodge_split.h"},
    {"C++", "poisson", "compute/include/nxr/spectral_geometry/eigen.h"},
    {"C++", "polynomial", "compute/include/nxr/spectral_geometry/linear_forms.h"},
    {"C++", "chebyshevSeries", "compute/include/nxr/signal/graphtransforms.h"},
    {"C++", "gainSeries", "compute/include/nxr/spectral_geometry/dirac.h"},
    {"C++", "heat", "compute/include/nxr/signal/kernels.h"},
    {"C++", "mexhat", "compute/include/nxr/signal/kernels.h"},
    {"C++", "diffgauss", "compute/include/nxr/signal/kernels.h"},
    {"C++", "readBank", "compute/include/nxr/geometry/lattice_spectrum.h"},
    {"C++", "bandGain", "compute/include/nxr/geometry/lattice_spectrum.h"},
    {"C++", "readBankOnLattice", "compute/src/geometry/operation_implementations.cpp"},
    {"C++", "applyGain", "compute/include/nxr/geometry/lattice_spectrum.h"},
    {"C++", "applyGainOnLattice", "compute/src/geometry/operation_implementations.cpp"},
    {"C++", "eigenmode_gain", "compute/src/spectral_geometry/operation_implementations.cpp"},
    {"WebGPU", "LiveEffects", ""},
    {"TS CPU", "waveField / deviceWave", ""},
    {"C++", "chebyshev", "compute/include/nxr/signal/graphtransforms.h"},
    {"C++", "chebyshevCoefficients", "compute/include/nxr/signal/graphtransforms.h"},
    {"C++", "grid.at_level", "pipelines/src/spatial_events_steps.cpp"},
    {"TS CPU", "applySeries / applySeriesMany", ""},
    {"TS CPU", "heatCoefficients / chebyshevCoefficients / truncated / evalSeries / pinnedSeries / seriesFor / designRoute", ""},
    {"TS CPU", "filterField", ""},
    {"TS CPU", "bandFilter", ""},
    {"TS CPU", "curlField", ""},
    {"WebGPU", "ChebyshevGpu", ""},
    {"WebGPU", "ChebyshevManyGpu", ""},
    {"WebGPU", "LiveModeView", ""},
    {"WebGPU", "SpatialBandNode", ""},
    {"C++", "geometry_poisson", "bindings/python/src/operators.cpp"},
    {"C++", "removeDC", "compute/include/nxr/spectral_geometry/eigen.h"},
    {"C++", "geometry.poisson", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "geometry.removeDC", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "splitPhase", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "splitPhases", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "spectral_splitPhase", "bindings/python/src/operators.cpp"},
    {"C++", "flowSplit", "compute/include/nxr/spectral_geometry/flow_readout.h"},
    {"C++", "spectral.phase_split", "pipelines/src/form_steps.cpp"},
    {"C++", "networkFlow", "compute/include/nxr/spectral_geometry/tile_network.h"},
    {"C++", "spectral.network_flow", "pipelines/src/connectome_flow_steps.cpp"},
    {"TS CPU", "hodge", ""},
    {"TS CPU", "hodgeSplitOperators / splitParts", ""},
    {"numpy", "differential.edge_part_operators / edge_parts / edge_hodge_parts / edge_gradient_part / edge_potentials / edge_energies", ""},
    {"numpy", "differential.helmholtz", ""},
    {"torch", "flow.fibres.gradient_potential / graph_extrema / fibre_reads / fibre_delay / fibre_pairs", ""},
    {"torch", "validate.verification.eigenmode_equivalence.split_equivalence", ""},
    {"C++", "spectral.hodge", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "lowpass", "compute/include/nxr/signal/filters.h"},
    {"C++", "highpass", "compute/include/nxr/signal/filters.h"},
    {"C++", "bandpass", "compute/include/nxr/signal/filters.h"},
    {"C++", "bandstop", "compute/include/nxr/signal/filters.h"},
    {"C++", "notch", "compute/include/nxr/signal/filters.h"},
    {"C++", "spectral.filter_gain", "pipelines/src/meeg_steps.cpp"},
    {"C++", "filter", "compute/include/nxr/spectral_geometry/linear_forms.h"},
    {"C++", "bandpass", "pipelines/definitions/bandpass.yaml"},
    {"C++", "bandstop", "pipelines/definitions/bandstop.yaml"},
    {"C++", "highpass", "pipelines/definitions/highpass.yaml"},
    {"C++", "lowpass", "pipelines/definitions/lowpass.yaml"},
    {"C++", "notch", "pipelines/definitions/notch.yaml"},
    {"WebGPU", "filter form (meyer, morlet)", ""},
    {"numpy", "spectral.chain.span_gains", ""},
    {"numpy", "spectral.transform.transformed_field", ""},
    {"C++", "spectral.analytic_stored", "pipelines/src/meeg_steps.cpp"},
    {"C++", "spectral.member_analytic_stored", "pipelines/src/flow_steps.cpp"},
    {"C++", "spectral.analytic", "pipelines/src/registry.cpp"},
    {"C++", "spectral.envelope", "pipelines/src/registry.cpp"},
    {"C++", "band_analytic", "pipelines/definitions/band_analytic.yaml"},
    {"C++", "activation", "compute/include/nxr/spectral_geometry/opticalflow.h"},
    {"C++", "hilbert", "compute/include/nxr/spectral_geometry/opticalflow.h"},
    {"TSL", "convolution", ""},
    {"torch", "torch.nn.functional.conv3d / conv_transpose3d (the reconstruction network's U-Net)", ""}}},
  {"L-F03", "ANALYSIS: a field to coefficients per member (the members become an axis); an atom is the analysis of an impulse; a point read is analysis at scattered points", "basis", 1, "spectral geometry",
   {"filterbank", "time-frequency"},
   {"any", "any", "any"}, {"product", "any", "complex"}, true, "",
   {{"cells", "", {{"gwt", "compute/include/nxr/spectral_geometry/graphwavelet.h"}, {"jwt", "compute/include/nxr/spectral_geometry/jointwavelet.h"}}},
    {"spectral", "within the stored bins / modes", {{"wtFromBins", "compute/include/nxr/signal/wavelet.h"}, {"hodgeAtoms", "compute/include/nxr/spectral_geometry/hodge_atoms.h"}, {"gwt", "compute/include/nxr/spectral_geometry/graphwavelet.h"}, {"jwtSpectrum", "compute/include/nxr/spectral_geometry/jointwavelet.h"}, {"ijwtSpectrum", "compute/include/nxr/spectral_geometry/jointwavelet.h"}}}},
   {{"C++", "hodgeAtoms", "compute/include/nxr/spectral_geometry/hodge_atoms.h"},
    {"C++", "jwt", "compute/include/nxr/spectral_geometry/jointwavelet.h"},
    {"C++", "gwt", "compute/include/nxr/spectral_geometry/graphwavelet.h"},
    {"C++", "wtFromBins", "compute/include/nxr/signal/wavelet.h"},
    {"C++", "bandSignal", "compute/include/nxr/signal/fourier.h"},
    {"C++", "spectral_bandSignal", "bindings/python/src/compute.cpp"},
    {"C++", "filterbankAnalysis", "compute/include/nxr/spectral_geometry/linear_forms.h"},
    {"C++", "wtDecimated", "compute/include/nxr/signal/wavelet.h"},
    {"TS CPU", "bandSignals", ""},
    {"WebGPU", "FilterbankAnalysis", ""},
    {"WebGPU", "bankGrid", ""},
    {"WebGPU", "SpectrumLanes / filterLanes / filterFrames", ""},
    {"WebGPU", "levelReads / cellWeights / cellWindow", ""},
    {"numpy", "io.neuro.chunk_band / band_chunks / stored_filter_gain", ""},
    {"torch", "filters.analysis.grid", ""},
    {"torch", "filters.analysis.times", ""},
    {"torch", "filters.transform.wt", ""},
    {"torch", "flow.cross_spectra.level_reads / atom_span / reversed_spectrum", ""},
    {"torch", "spectral.stored_band.at_times_bank / at_times / at_times_batches", ""},
    {"WebGPU", "GaborPoints", ""},
    {"WebGPU", "gaborRefine", ""},
    {"torch", "filters.analysis.gabor_points", ""},
    {"torch", "filters.analysis.gabor_rows", ""},
    {"C++", "spectral_hodgeAtoms", "bindings/python/src/operators.cpp"},
    {"TS CPU", "clAtom / clAtomParts / clAtoms / diracAtom / diracAtomParts / diracAtoms / atom / atoms", ""},
    {"TS CPU", "ModesFreeFrame / SampledFrame", ""},
    {"TS CPU", "timeAtoms", ""},
    {"WebGPU", "GpuAtoms", ""},
    {"WebGPU", "SpectralWavelet / HodgeSpectral", ""},
    {"torch", "filters.transform.impulse / hodge_impulse", ""},
    {"C++", "igwt", "compute/include/nxr/spectral_geometry/graphwavelet.h"},
    {"C++", "spectral_gwt", "bindings/python/src/access.cpp"},
    {"C++", "spectral_igwt", "bindings/python/src/access.cpp"},
    {"C++", "ijwt", "compute/include/nxr/spectral_geometry/jointwavelet.h"},
    {"C++", "ijwtComplex", "compute/include/nxr/spectral_geometry/jointwavelet.h"},
    {"C++", "jwtSpectrum", "compute/include/nxr/spectral_geometry/jointwavelet.h"},
    {"C++", "ijwtSpectrum", "compute/include/nxr/spectral_geometry/jointwavelet.h"},
    {"C++", "jft", "compute/include/nxr/spectral_geometry/jointtransforms.h"},
    {"C++", "ijft", "compute/include/nxr/spectral_geometry/jointtransforms.h"},
    {"C++", "spectral_jwt", "bindings/python/src/access.cpp"},
    {"C++", "spectral_ijwt", "bindings/python/src/access.cpp"},
    {"C++", "scatter", "compute/include/nxr/signal/kernels.h"},
    {"WebGPU", "atomGain", ""},
    {"WebGPU", "ModeGainsNode", ""}}},
  {"L-F04", "SYNTHESIS: coefficients per member back to a field through the duals", "basis", 1, "spectral geometry",
   {"filterbank"},
   {"product", "any", "complex"}, {"any", "any", "any"}, true, "",
   {{"spectral", "", {{"iwt", "compute/include/nxr/signal/wavelet.h"}, {"iwtComplex", "compute/include/nxr/signal/wavelet.h"}}}},
   {{"C++", "iwt", "compute/include/nxr/signal/wavelet.h"},
    {"C++", "iwtComplex", "compute/include/nxr/signal/wavelet.h"},
    {"C++", "filterbankSynthesis", "compute/include/nxr/spectral_geometry/linear_forms.h"},
    {"C++", "spectral_iwt", "bindings/python/src/access.cpp"},
    {"torch", "filters.transform.iwt", ""}}},
  {"L-D01", "exterior derivative d_0 (vertex 0-form to edge 1-form)", "differential", 1, "exterior calculus",
   {"flow"},
   {"surface", "0", "any"}, {"surface", "1", "any"}, true, "",
   {{"cells", "exact on the whole complex", {{"d0", "compute/include/nxr/exterior_calculus/dec.h"}}},
    {"spectral", "exact within the stored modes (needs the Hodge-Dirac solve stored); truncation smooths near a delta", {{"hodgeDiracEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"}}}},
   {{"C++", "hodgeDiracEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"},
    {"C++", "d0", "compute/include/nxr/exterior_calculus/dec.h"},
    {"C++", "gradient", "compute/include/nxr/exterior_calculus/dec.h"},
    {"numpy", "differential.d0_matrix", ""},
    {"C++", "geometry.gradient", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "d0", "compute/include/nxr/exterior_calculus/lattice_conduction.h"},
    {"C++", "coboundary0", "compute/include/nxr/exterior_calculus/lattice_conduction.h"}}},
  {"L-D02", "exterior derivative d_1 (edge 1-form to face 2-form; discrete curl)", "differential", 1, "exterior calculus",
   {"flow"},
   {"surface", "1", "any"}, {"surface", "2", "any"}, true, "",
   {{"cells", "exact on the whole complex", {{"d1", "compute/include/nxr/exterior_calculus/dec.h"}}},
    {"spectral", "exact within the stored modes (needs the Hodge-Dirac solve stored); truncation smooths near a delta", {{"hodgeDiracEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"}}}},
   {{"C++", "hodgeDiracEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"},
    {"C++", "d1", "compute/include/nxr/exterior_calculus/dec.h"},
    {"C++", "d1", "compute/include/nxr/exterior_calculus/lattice_conduction.h"}}},
  {"L-D03", "codifferential delta_1 = star0^-1 d0^T star1 (divergence of a 1-form; net outflow at a vertex)", "differential", 1, "exterior calculus",
   {"flow"},
   {"surface", "1", "any"}, {"surface", "0", "any"}, true, "",
   {{"cells", "exact on the whole complex", {{"vertexOutflow", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"}}},
    {"spectral", "exact within the stored modes (needs the Hodge-Dirac solve stored); truncation smooths near a delta", {{"hodgeDiracEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"}}}},
   {{"C++", "hodgeDiracEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"},
    {"C++", "vertexOutflow", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"TS CPU", "vertexStencils", ""}}},
  {"L-D04", "codifferential delta_2 = star1^-1 d1^T star2 (circulation of a 1-form round a vertex; dual curl)", "differential", 1, "exterior calculus",
   {"flow"},
   {"surface", "2", "any"}, {"surface", "1", "any"}, true, "",
   {{"cells", "exact on the whole complex", {{"vertexCirculation", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"}}},
    {"spectral", "exact within the stored modes (needs the Hodge-Dirac solve stored); truncation smooths near a delta", {{"hodgeDiracEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"}}}},
   {{"C++", "hodgeDiracEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"},
    {"C++", "vertexCirculation", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"}}},
  {"L-D05", "divergence of a tangent vector field (delta of its flat)", "differential", 1, "exterior calculus",
   {"flow"},
   {"surface", "0", "vector3"}, {"surface", "0", "real"}, true, "",
   {{"cells", "exact on the whole complex", {{"weakDivergence", "compute/include/nxr/exterior_calculus/weak_forms.h"}}}},
   {{"C++", "weakDivergence", "compute/include/nxr/exterior_calculus/weak_forms.h"},
    {"C++", "flowReadout", "compute/include/nxr/spectral_geometry/opticalflow.h"},
    {"WebGPU", "FormPass / CurlPass", ""},
    {"numpy", "differential.divergence", ""}}},
  {"L-D06", "curl (normal component) of a tangent vector field (star d of its flat)", "differential", 1, "exterior calculus",
   {"flow"},
   {"surface", "0", "vector3"}, {"surface", "0", "real"}, true, "",
   {{"cells", "exact on the whole complex", {{"weakCurl", "compute/include/nxr/exterior_calculus/weak_forms.h"}}}},
   {{"C++", "weakCurl", "compute/include/nxr/exterior_calculus/weak_forms.h"},
    {"numpy", "differential.curl", ""}}},
  {"L-D07", "surface gradient as a tangent vector field (sharp of d0)", "differential", 1, "exterior calculus",
   {"flow"},
   {"surface", "0", "real"}, {"surface", "2", "vector3"}, true, "",
   {{"cells", "exact on the whole complex", {{"vertexGradient", "compute/include/nxr/grids/phase_gradient.h"}}},
    {"spectral", "exact within the stored modes (needs the Hodge-Dirac solve stored); truncation smooths near a delta", {{"oneFormParts", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"}}}},
   {{"C++", "oneFormParts", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "vertexGradient", "compute/include/nxr/grids/phase_gradient.h"},
    {"C++", "spectral_vertexGradient", "bindings/python/src/operators.cpp"},
    {"C++", "ChartKit::gradient", "compute/include/nxr/geometry/charts.h"},
    {"TS CPU", "assembleFaceGradient", ""},
    {"TS CPU", "vertexGradient / lumpedMass / sourcePair", ""},
    {"TS CPU", "intrinsicGradient", ""},
    {"TS CPU", "surfaceGradientY", ""},
    {"numpy", "operators.face_gradient", ""}}},
  {"L-D08", "covariant derivative / connection gradient of a tangent field", "differential", 1, "geometry",
   {"flow", "exterior calculus"},
   {"surface", "0", "complex"}, {"surface", "1", "complex"}, true, "",
   {{"cells", "exact on the whole complex", {{"assembleConnectionGradient", "compute/include/nxr/exterior_calculus/laplacians.h"}}}},
   {{"C++", "assembleConnectionGradient", "compute/include/nxr/exterior_calculus/laplacians.h"},
    {"C++", "covariantGradient", "compute/include/nxr/exterior_calculus/laplacians.h"}}},
  {"L-D09", "phase current / phase gradient of a complex field (instantaneous or from a cross-spectrum)", "differential", 0, "signal processing",
   {"flow", "time-frequency"},
   {"surface", "0", "complex"}, {"surface", "1", "real"}, false, "",
   {{"cells", "exact on the whole complex", {{"phaseCurrent", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"}}}},
   {{"C++", "phaseCurrent", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "phaseGradient", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "spectral_phaseGradient", "bindings/python/src/operators.cpp"},
    {"C++", "spectral_phaseCurrent", "bindings/python/src/operators.cpp"},
    {"C++", "phaseCurrentInFrames", "compute/include/nxr/grids/phase_gradient.h"},
    {"TS CPU", "edgeCurrent", ""},
    {"WebGPU", "TravelPass", ""}}},
  {"L-D10", "winding / index of a phase or direction field round a face", "differential", 1, "geometry",
   {"flow"},
   {"surface", "0", "complex"}, {"surface", "2", "integer"}, false, "",
   {{"cells", "exact on the whole complex", {{"winding", "compute/include/nxr/exterior_calculus/laplacians.h"}}}},
   {{"C++", "winding", "compute/include/nxr/exterior_calculus/laplacians.h"},
    {"C++", "holonomy", "compute/include/nxr/statistics/lag.h"},
    {"TS CPU", "fieldIndex", ""}}},
  {"L-H01", "Hodge stars star_0, star_1, star_2 and inverses (mass matrices)", "duality", 1, "exterior calculus",
   {"flow"},
   {"surface", "any", "any"}, {"surface", "any", "any"}, true, "",
   {{"cells", "exact on the whole complex", {{"hodge0", "compute/include/nxr/exterior_calculus/dec.h"}}}},
   {{"C++", "hodge0", "compute/include/nxr/exterior_calculus/dec.h"},
    {"C++", "hodge1", "compute/include/nxr/exterior_calculus/dec.h"},
    {"C++", "hodge2", "compute/include/nxr/exterior_calculus/dec.h"},
    {"C++", "hodge1Inverse", "compute/include/nxr/exterior_calculus/dec.h"},
    {"C++", "vertexMass", "compute/include/nxr/exterior_calculus/dec.h"},
    {"C++", "area2form", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "vertexDensity", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"TS CPU", "decStars", ""},
    {"TS CPU", "lumpedMass", ""},
    {"numpy", "differential.face_areas / density_at_vertices", ""}}},
  {"L-H02", "face-to-vertex area-weighted mean (2-form or face value to vertex value)", "duality", 1, "exterior calculus",
   {"flow"},
   {"surface", "2", "real"}, {"surface", "0", "real"}, true, "",
   {{"cells", "exact on the whole complex", {{"streamFunctionAtVertices", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"}}}},
   {{"C++", "streamFunctionAtVertices", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"TS CPU", "faceToVertexCpu", ""}}},
  {"L-R01", "flat: vector field to edge 1-form", "representation", 1, "exterior calculus",
   {"flow"},
   {"surface", "0", "vector3"}, {"surface", "1", "real"}, true, "",
   {{"cells", "exact on the whole complex", {{"flat", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"}}}},
   {{"C++", "flat", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "spectral_flat", "bindings/python/src/operators.cpp"},
    {"numpy", "differential.flat / whitney", ""}}},
  {"L-R02", "sharp: edge 1-form to tangent vector per vertex or face", "representation", 1, "exterior calculus",
   {"flow"},
   {"surface", "1", "real"}, {"surface", "0", "vector3"}, true, "",
   {{"cells", "exact on the whole complex", {{"sharpOperator", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"}, {"sharp", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"}}}},
   {{"C++", "sharpOnNamedEdges", "compute/src/spectral_geometry/operation_implementations.cpp"},
    {"C++", "sharpOperator", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "sharp", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "spectral_sharp", "bindings/python/src/operators.cpp"},
    {"TS CPU", "sharp", ""},
    {"numpy", "eigen.hodge_dirac.parts / vertex_vectors / pick / per_mm / wavelength_mm", ""},
    {"torch", "flow.operators.arrows / mode_parts", ""},
    {"C++", "spectral.sharp", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-R03", "Whitney interpolation of a 1-form to faces", "representation", 1, "exterior calculus",
   {"flow"},
   {"surface", "1", "real"}, {"surface", "2", "vector3"}, true, "",
   {{"cells", "exact on the whole complex", {{"whitney", "compute/include/nxr/exterior_calculus/surface_calculus.h"}}}},
   {{"C++", "whitney", "compute/include/nxr/exterior_calculus/surface_calculus.h"},
    {"C++", "spectral.whitney", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-R04", "tangent vector: gauge components <-> ambient 3-vector (embed / project; normal part)", "representation", 1, "geometry",
   {"flow", "exterior calculus"},
   {"surface", "0", "complex"}, {"surface", "0", "vector3"}, true, "",
   {{"cells", "exact on the whole complex", {{"geometry.frame_embed", "pipelines/expression/src/frame_nodes.cpp"}}}},
   {{"C++", "geometry.frame_embed", "pipelines/expression/src/frame_nodes.cpp"},
    {"C++", "geometry.frame_project", "pipelines/expression/src/frame_nodes.cpp"},
    {"C++", "liftToWorld", "compute/include/nxr/exterior_calculus/laplacians.h"},
    {"C++", "liftToFrame", "compute/include/nxr/exterior_calculus/laplacians.h"},
    {"C++", "tangentFaceField", "compute/include/nxr/exterior_calculus/weak_forms.h"},
    {"C++", "embedAtCentres", "compute/include/nxr/geometry/track_crossings.h"},
    {"C++", "rieszTransform", "compute/include/nxr/geometry/riesz.h"},
    {"C++", "amplitude", "compute/include/nxr/geometry/riesz.h"},
    {"C++", "phase", "compute/include/nxr/geometry/riesz.h"},
    {"C++", "orientation", "compute/include/nxr/geometry/riesz.h"},
    {"TS CPU", "embedTangent", ""},
    {"TS CPU", "embedAt", ""},
    {"TS CPU", "toIntrinsic", ""},
    {"TS CPU", "normalPartCpu", ""}}},
  {"L-R05", "frame rotation / change of gauge (spin-k rotation, anatomical components, angle from anterior)", "representation", 1, "geometry",
   {"flow", "exterior calculus"},
   {"surface", "0", "complex"}, {"surface", "0", "complex"}, true, "",
   {{"cells", "exact on the whole complex", {{"geometry.frame_rotate", "pipelines/expression/src/frame_nodes.cpp"}}}},
   {{"C++", "geometry.frame_rotate", "pipelines/expression/src/frame_nodes.cpp"},
    {"C++", "gaugeAngle", "compute/include/nxr/geometry/frames.h"},
    {"C++", "anatomicalComponents", "compute/include/nxr/geometry/frames.h"},
    {"C++", "angleFromAnterior", "compute/include/nxr/geometry/frames.h"}}},
  {"L-R06", "spinor transfer vertex to face (spin Dirac)", "representation", 1, "spectral geometry",
   {"exterior calculus"},
   {"surface", "0", "quaternion"}, {"surface", "2", "quaternion"}, true, "",
   {{"cells", "exact on the whole complex", {{"vertexToFace", "compute/include/nxr/spectral_geometry/dirac.h"}}}},
   {{"C++", "vertexToFace", "compute/include/nxr/spectral_geometry/dirac.h"},
    {"TS CPU", "vertexToFace (spinors)", ""}}},
  {"L-R07", "current dipoles from a 1-form on edges", "representation", 1, "exterior calculus",
   {"flow"},
   {"surface", "1", "real"}, {"surface", "1", "vector3"}, true, "",
   {{"cells", "exact on the whole complex", {{"spectral_currentDipoles", "bindings/python/src/operators.cpp"}}}},
   {{"C++", "spectral_currentDipoles", "bindings/python/src/operators.cpp"},
    {"C++", "spectral.currentDipoles", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-R08", "energy density of a 1-form at vertices", "representation", 1, "exterior calculus",
   {"flow"},
   {"surface", "1", "real"}, {"surface", "0", "real"}, false, "",
   {{"cells", "exact on the whole complex", {{"vertexEnergy", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"}}}},
   {{"C++", "vertexEnergy", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "spectral_vertexEnergy", "bindings/python/src/operators.cpp"},
    {"C++", "spectral.vertexEnergy", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-P01", "complex parts: modulus, phase, real, imaginary, squared modulus", "pointwise", 0, "signal processing",
   {"time-frequency"},
   {"any", "any", "complex"}, {"any", "any", "real"}, false, "",
   {{"cells", "exact on the whole complex", {{"abs", "compute/include/nxr/signal/complex_signal.h"}}}},
   {{"C++", "abs", "compute/include/nxr/signal/complex_signal.h"},
    {"C++", "angle", "compute/include/nxr/signal/complex_signal.h"},
    {"C++", "spectral.field_form", "pipelines/src/measurement_nodes.cpp"},
    {"C++", "spectral.form", "pipelines/src/registry.cpp"},
    {"TS CPU", "formValues", ""},
    {"WebGPU", "complexPart", ""},
    {"WebGPU", "DeviceForms (scope forms)", ""},
    {"WebGPU", "PolarPoints / ReferencePhase / ModeBandPower / ModeBandAmplitude", ""}}},
  {"L-P02", "elementwise arithmetic (sum, product, maximum, ratio, sign, square, comparison)", "pointwise", 0, "linear algebra",
   {},
   {"any", "any", "any"}, {"any", "any", "any"}, false, "",
   {{"cells", "exact: with a field of the same cells, an array over the channels, the cells or every value, or a constant", {}, "add"},
    {"cells", "exact (as add)", {}, "multiply"},
    {"cells", "exact (as add); the rectifier (ReLU) is the maximum with the constant 0", {}, "maximum"}},
   {{"TSL", "add", ""},
    {"TSL", "multiply", ""},
    {"TSL", "maximum", ""},
    {"C++", "clip", "compute/include/nxr/geometry/lattice_sheets.h"},
    {"C++", "clipAbove", "compute/src/geometry/operation_implementations.cpp"},
    {"torch", "torch.add / torch.mul / torch.relu (the reconstruction network)", ""}}},
  {"L-P04", "cross-spectral normalisations: coherency, coherence, imaginary coherence, phase, delay, co/quad spectrum", "pointwise", 0, "signal processing",
   {"time-frequency"},
   {"product", "0", "complex"}, {"product", "0", "complex"}, false, "",
   {{"cells", "exact on the whole complex", {{"coherency", "compute/include/nxr/signal/crossspectral.h"}}},
    {"spectral", "n.a.", {{"coherency", "compute/include/nxr/signal/crossspectral.h"}}}},
   {{"C++", "seedRowOf", "compute/src/signal/operation_implementations.cpp"},
    {"C++", "coherency", "compute/include/nxr/signal/crossspectral.h"},
    {"C++", "cospectrum", "compute/include/nxr/signal/crossspectral.h"},
    {"C++", "quadspectrum", "compute/include/nxr/signal/crossspectral.h"},
    {"C++", "phaseSpectrum", "compute/include/nxr/signal/crossspectral.h"},
    {"C++", "timeDelay", "compute/include/nxr/signal/crossspectral.h"},
    {"C++", "laggedShare", "compute/include/nxr/statistics/lagfree.h"},
    {"WebGPU", "CrossImage", ""},
    {"WebGPU", "TopoLag", ""}}},
  {"L-P05", "instantaneous frequency and phase unwrapping", "pointwise", 0, "signal processing",
   {"time-frequency"},
   {"line", "0", "complex"}, {"line", "0", "real"}, false, "",
   {{"cells", "exact on samples", {{"instfreq", "compute/include/nxr/signal/complex_signal.h"}}}},
   {{"C++", "instfreq", "compute/include/nxr/signal/complex_signal.h"},
    {"C++", "unwrap", "compute/include/nxr/signal/complex_signal.h"}}},
  {"L-P06", "polarisation of a pair of analytic signals (Stokes parameters, Poincare states, rotary components)", "pointwise", 0, "signal processing",
   {"time-frequency"},
   {"line", "0", "complex"}, {"line", "0", "real"}, false, "",
   {{"cells", "exact on the whole complex", {{"stokes", "compute/include/nxr/signal/polarisation.h"}}},
    {"spectral", "n.a.", {{"stokes", "compute/include/nxr/signal/polarisation.h"}}}},
   {{"C++", "stokes", "compute/include/nxr/signal/polarisation.h"},
    {"C++", "rotaryPower", "compute/include/nxr/signal/crossspectral.h"},
    {"C++", "rotarySpectrum", "compute/include/nxr/signal/crossspectral.h"},
    {"WebGPU", "TorusPoints / PhaseJoint / PhaseMeanPath / PhaseHelix / StokesPoints / StokesSums", ""},
    {"numpy", "spectral.poincare.states / degree_of_polarization / windowed / sliding_s3 / locking / coherency / dwell / condition", ""},
    {"numpy", "spectral.rotary.rotary_amplitudes / amplitude_centroid / centroid_speed / sense_index", ""},
    {"torch", "spectral.phase.pair_phase / phase_joint / phase_mean_path / stokes / stokes_mean / cycle_starts / principal_vector", ""}}},
  {"L-P07", "flow read-outs from current and power: power, phase gradient j/p, phase velocity, speed, travelling index", "pointwise", 3, "flow",
   {},
   {"surface", "1", "real"}, {"surface", "0", "real"}, false, "",
   {{"cells", "exact on the whole complex", {{"phaseVelocity", "compute/include/nxr/grids/phase_gradient.h"}}},
    {"spectral", "n.a.", {{"phaseVelocity", "compute/include/nxr/grids/phase_gradient.h"}}}},
   {{"C++", "power", "compute/include/nxr/grids/phase_gradient.h"},
    {"C++", "gradientPower", "compute/include/nxr/grids/phase_gradient.h"},
    {"C++", "phaseGradient", "compute/include/nxr/grids/phase_gradient.h"},
    {"C++", "phaseVelocity", "compute/include/nxr/grids/phase_gradient.h"},
    {"C++", "travellingIndex", "compute/include/nxr/grids/phase_gradient.h"},
    {"C++", "spectral_phaseGradient", "bindings/python/src/operators.cpp"},
    {"C++", "spectral.gradient_power", "pipelines/src/registry.cpp"},
    {"TS CPU", "velocity", ""},
    {"TS CPU", "phaseSpeed", ""}}},
  {"L-P09", "robust normalisation: divide by a baseline, standardise by median and MAD", "pointwise", 0, "statistics",
   {},
   {"any", "any", "real"}, {"any", "any", "real"}, true, "",
   {{"cells", "exact on the whole complex", {{"standardize", "compute/include/nxr/grids/extent.h"}}},
    {"spectral", "n.a.", {{"standardize", "compute/include/nxr/grids/extent.h"}}}},
   {{"C++", "standardize", "compute/include/nxr/grids/extent.h"},
    {"C++", "selection.relative", "pipelines/src/spatial_events_steps.cpp"}}},
  {"L-P12", "eigen-decomposition of a symmetric 3 x 3 field at every cell (eigenvalues descending, the unit eigenvector of the largest)", "pointwise", 0, "linear algebra",
   {},
   {"any", "any", "real"}, {"any", "any", "real"}, false, "",
   {{"cells", "exact to rounding", {{"symmetricEigen", "compute/include/nxr/geometry/lattice_pointwise.h"}}},
    {"spectral", "n.a.", {{"symmetricEigen", "compute/include/nxr/geometry/lattice_pointwise.h"}}}},
   {{"C++", "symmetricEigen", "compute/include/nxr/geometry/lattice_pointwise.h"},
    {"C++", "symmetricEigenOfLevels", "compute/src/geometry/operation_implementations.cpp"}}},
  {"L-P13", "best level of a bank at every cell: argmax over the level axis with a parabolic refinement between levels", "pointwise", 0, "signal processing",
   {},
   {"any", "any", "real"}, {"any", "any", "real"}, false, "",
   {{"cells", "exact (a parabola, limited to half a step; the first and last level are not refined)", {{"argmaxLevels", "compute/include/nxr/geometry/lattice_pointwise.h"}}},
    {"spectral", "n.a.", {{"argmaxLevels", "compute/include/nxr/geometry/lattice_pointwise.h"}}}},
   {{"C++", "argmaxLevels", "compute/include/nxr/geometry/lattice_pointwise.h"},
    {"C++", "argmaxOverLevels", "compute/src/geometry/operation_implementations.cpp"}}},
  {"L-P10", "unit and spectral-scaling conversions", "pointwise", 0, "signal processing",
   {"time-frequency"},
   {"any", "any", "any"}, {"any", "any", "any"}, true, "",
   {{"cells", "exact on the whole complex", {{"convert", "compute/include/nxr/signal/spectral_scaling.h"}}},
    {"spectral", "n.a.", {{"convert", "compute/include/nxr/signal/spectral_scaling.h"}}}},
   {{"C++", "convert", "compute/include/nxr/signal/spectral_scaling.h"},
    {"C++", "to_reference", "compute/include/nxr/core/quantity.h"},
    {"C++", "unit_factor", "compute/include/nxr/core/quantity.h"}}},
  {"L-P11", "analytic expression: a field made by a formula in its manifold's coordinates (a time line's time, a volume's axes and x y z, points' x y z)", "pointwise", 0, "linear algebra",
   {},
   {"any", "0", "real"}, {"any", "0", "real"}, false, "",
   {{"cells", "exact at each cell's coordinates", {{"Expression", "compute/include/nxr/linear_algebra/expression.h"}}, "expression"}},
   {{"C++", "Expression", "compute/include/nxr/linear_algebra/expression.h"},
    {"C++", "fit", "compute/include/nxr/geometry/surface_fit.h"}}},
  {"L-E01", "Laplace-Beltrami (cotan) operator on 0-forms", "endomorphism", 1, "exterior calculus",
   {"geometry"},
   {"surface", "0", "any"}, {"surface", "0", "any"}, false, "",
   {{"cells", "exact on the whole complex", {{"cotanLaplacian", "compute/include/nxr/exterior_calculus/dec.h"}}},
    {"spectral", "exact within the stored modes (needs the Hodge-Dirac solve stored); truncation smooths near a delta", {{"hodgeDiracEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"}}}},
   {{"C++", "hodgeDiracEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"},
    {"C++", "cotanLaplacian", "compute/include/nxr/exterior_calculus/dec.h"},
    {"C++", "laplacian", "compute/include/nxr/exterior_calculus/dec.h"},
    {"C++", "IntrinsicSurface::cotanLaplacian", "compute/include/nxr/geometry/intrinsic_surface.h"},
    {"C++", "bendingOperator", "compute/include/nxr/exterior_calculus/dec.h"},
    {"C++", "geometry_assembleManifoldOperators", "bindings/python/src/operators.cpp"},
    {"TS CPU", "cotanLaplacian", ""},
    {"TS CPU", "anisotropicStiffness", ""},
    {"TS CPU", "meanCurvatureCpu / divCurv2HCpu", ""},
    {"C++", "geometry.assembleManifoldOperators", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-E02", "graph (combinatorial) Laplacian, incl. a grid level's Laplacian", "endomorphism", 1, "grids and selections",
   {"graphs"},
   {"graph", "0", "any"}, {"graph", "0", "any"}, true, "",
   {{"cells", "exact on the whole complex", {{"graphLaplacian", "compute/include/nxr/exterior_calculus/laplacians.h"}}},
    {"cells", "exact on a line's or a lattice's grid graph, from its shape alone (L = D - A, unit weights)", {{"grid_laplacian", "session/src/cpu_engine.cpp"}}, "laplacian"}},
   {{"C++", "graphLaplacian", "compute/include/nxr/exterior_calculus/laplacians.h"},
    {"C++", "grid_laplacian", "session/src/cpu_engine.cpp"},
    {"C++", "laplacian", "compute/include/nxr/grids/levels.h"},
    {"C++", "Level.laplacian", "bindings/python/src/levels.cpp"},
    {"C++", "select.laplacian", "bindings/wasm/src/levels.cpp"}}},
  {"L-E03", "connection (vector) Laplacian on tangent fields", "endomorphism", 1, "exterior calculus",
   {"geometry"},
   {"surface", "0", "complex"}, {"surface", "0", "complex"}, true, "",
   {{"cells", "exact on the whole complex", {{"vertexConnectionLaplacian", "compute/include/nxr/exterior_calculus/assembled.h"}}}},
   {{"C++", "vertexConnectionLaplacian", "compute/include/nxr/exterior_calculus/assembled.h"},
    {"C++", "covariantLaplacian", "compute/include/nxr/exterior_calculus/assembled.h"},
    {"C++", "IntrinsicSurface::connectionLaplacian", "compute/include/nxr/geometry/intrinsic_surface.h"},
    {"C++", "connectionGrid", "compute/include/nxr/exterior_calculus/assembled.h"},
    {"C++", "leviCivita", "compute/include/nxr/geometry/transport.h"},
    {"C++", "transport::frames", "compute/include/nxr/geometry/transport.h"},
    {"TS CPU", "connectionLaplacian", ""},
    {"TS CPU", "connectionMass", ""},
    {"C++", "geometry.assembleConnectionLaplacian", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-E04", "magnetic / transport-twisted graph Laplacians", "endomorphism", 1, "spectral geometry",
   {"graphs"},
   {"graph", "0", "complex"}, {"graph", "0", "complex"}, true, "",
   {{"cells", "exact on the whole complex", {{"magneticLaplacian", "compute/include/nxr/exterior_calculus/laplacians.h"}}}},
   {{"C++", "magneticLaplacian", "compute/include/nxr/exterior_calculus/laplacians.h"},
    {"C++", "transportLaplacian", "compute/include/nxr/exterior_calculus/laplacians.h"},
    {"C++", "blockMagneticLaplacian", "compute/include/nxr/exterior_calculus/laplacians.h"}}},
  {"L-E05", "spin / relative Dirac operators on quaternion spinors (incl. extrinsic Weitzenbock) and their modes", "endomorphism", 1, "spectral geometry",
   {"exterior calculus"},
   {"surface", "0", "quaternion"}, {"surface", "0", "quaternion"}, false, "",
   {{"cells", "exact on the whole complex", {{"spin::assemble", "compute/include/nxr/spectral_geometry/dirac.h"}}},
    {"spectral", "within its own solve", {{"spinEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"}}}},
   {{"C++", "dirac::matrix", "compute/include/nxr/spectral_geometry/dirac.h"},
    {"C++", "spin::assemble", "compute/include/nxr/spectral_geometry/dirac.h"},
    {"C++", "diracFamily", "compute/include/nxr/exterior_calculus/assembled.h"},
    {"C++", "assembleExtrinsicWeitzenbock", "compute/include/nxr/exterior_calculus/laplacians.h"},
    {"C++", "spinEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"},
    {"TS CPU", "diracD", ""},
    {"TS CPU", "extrinsicBlock", ""},
    {"TS CPU", "relativeDirac", ""},
    {"TS CPU", "extrinsicDirac / intrinsicDirac", ""},
    {"TS CPU", "gaussMapEnergy / diracScale", ""},
    {"numpy", "eigen.crane_dirac.operator / pencil / spin_fit / spinor / coefficients / positive_share", ""}}},
  {"L-E06", "heat flow / diffusion for time t (smoothing; heat kernel)", "endomorphism", 1, "spectral geometry",
   {"smoothing", "distances"},
   {"surface", "any", "any"}, {"surface", "any", "any"}, true, "L-F02",
   {{"cells", "implicit Euler is first-order in t; Chebyshev exact to its degree", {{"chebyshev", "compute/include/nxr/signal/graphtransforms.h"}}}},
   {{"C++", "chebyshev", "compute/include/nxr/signal/graphtransforms.h"},
    {"C++", "heat", "compute/include/nxr/signal/kernels.h"},
    {"C++", "mexhat", "compute/include/nxr/signal/kernels.h"},
    {"C++", "diffgauss", "compute/include/nxr/signal/kernels.h"},
    {"WebGPU", "LiveEffects", ""},
    {"C++", "fit", "compute/include/nxr/geometry/surface_fit.h"}}},
  {"L-E07", "wave and damped-wave propagators", "endomorphism", 1, "spectral geometry",
   {"smoothing", "distances"},
   {"surface", "0", "any"}, {"surface", "0", "any"}, false, "L-F02",
   {{"spectral", "exact within the stored modes (needs the Hodge-Dirac solve stored); truncation smooths near a delta", {{"diffusion", "compute/include/nxr/signal/kernels.h"}, {"wave", "compute/include/nxr/signal/kernels.h"}, {"dampedwave", "compute/include/nxr/signal/kernels.h"}, {"kleingordon", "compute/include/nxr/signal/kernels.h"}, {"schrodinger", "compute/include/nxr/signal/kernels.h"}}}},
   {{"C++", "diffusion", "compute/include/nxr/signal/kernels.h"},
    {"C++", "wave", "compute/include/nxr/signal/kernels.h"},
    {"C++", "dampedwave", "compute/include/nxr/signal/kernels.h"},
    {"C++", "kleingordon", "compute/include/nxr/signal/kernels.h"},
    {"C++", "schrodinger", "compute/include/nxr/signal/kernels.h"},
    {"TS CPU", "waveField / deviceWave", ""}}},
  {"L-E08", "spatial filter g(Delta): spatial band, smoothing/sharpening, hat level (any gain on eigenvalue)", "endomorphism", 1, "spectral geometry",
   {"smoothing", "distances"},
   {"surface", "any", "any"}, {"surface", "any", "any"}, true, "L-F02",
   {{"cells", "exact to the series degree (needs lambda_max)", {{"polynomial", "compute/include/nxr/spectral_geometry/linear_forms.h"}}},
    {"spectral", "exact within the stored modes (needs the Hodge-Dirac solve stored); truncation smooths near a delta", {{"modeAnalysis", "compute/include/nxr/spectral_geometry/linear_forms.h"}, {"filter", "compute/include/nxr/spectral_geometry/linear_forms.h"}, {"modeSynthesis", "compute/include/nxr/spectral_geometry/linear_forms.h"}}}},
   {{"C++", "modeSynthesis", "compute/include/nxr/spectral_geometry/linear_forms.h"},
    {"C++", "filter", "compute/include/nxr/spectral_geometry/linear_forms.h"},
    {"C++", "modeAnalysis", "compute/include/nxr/spectral_geometry/linear_forms.h"},
    {"C++", "polynomial", "compute/include/nxr/spectral_geometry/linear_forms.h"},
    {"C++", "chebyshev", "compute/include/nxr/signal/graphtransforms.h"},
    {"C++", "chebyshevCoefficients", "compute/include/nxr/signal/graphtransforms.h"},
    {"C++", "grid.at_level", "pipelines/src/spatial_events_steps.cpp"},
    {"TS CPU", "applySeries / applySeriesMany", ""},
    {"TS CPU", "heatCoefficients / chebyshevCoefficients / truncated / evalSeries / pinnedSeries / seriesFor / designRoute", ""},
    {"TS CPU", "filterField", ""},
    {"TS CPU", "bandFilter", ""},
    {"TS CPU", "curlField", ""},
    {"WebGPU", "ChebyshevGpu", ""},
    {"WebGPU", "ChebyshevManyGpu", ""},
    {"WebGPU", "LiveModeView", ""},
    {"WebGPU", "SpatialBandNode", ""}}},
  {"L-E09", "Poisson solve / Green's function (inverse Laplacian off the harmonic part); with a material in the star, the conduction solve d star_sigma d phi = d J_p on a volume complex (form conduction_solve: the conductivity is the Hodge star of 1-forms, air its zero)", "endomorphism", 1, "spectral geometry",
   {"smoothing", "distances"},
   {"any", "0", "real"}, {"any", "0", "real"}, true, "L-F02",
   {{"cells", "exact on the whole complex", {{"poisson", "compute/include/nxr/spectral_geometry/eigen.h"}}},
    {"cells", "conjugate gradients to a stated relative residual on a lattice's cell complex (the conductivity averaged over each dual face, or cut cells: the edge's tissue lengths in series, the dual face's sub-point columns in parallel; air the zero star)", {{"cutCellEdgeStar", "compute/include/nxr/geometry/lattice_fill.h"}, {"solveConduction", "compute/include/nxr/exterior_calculus/lattice_conduction.h"}, {"edgeStar", "compute/include/nxr/exterior_calculus/lattice_conduction.h"}, {"dipoleCurrent", "compute/include/nxr/exterior_calculus/lattice_conduction.h"}}, "conduction_solve"}},
   {{"C++", "poisson", "compute/include/nxr/spectral_geometry/eigen.h"},
    {"C++", "geometry_poisson", "bindings/python/src/operators.cpp"},
    {"C++", "removeDC", "compute/include/nxr/spectral_geometry/eigen.h"},
    {"C++", "geometry.poisson", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "geometry.removeDC", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "solveConduction", "compute/include/nxr/exterior_calculus/lattice_conduction.h"},
    {"C++", "edgeStar", "compute/include/nxr/exterior_calculus/lattice_conduction.h"},
    {"C++", "dipoleCurrent", "compute/include/nxr/exterior_calculus/lattice_conduction.h"},
    {"C++", "insideToConductivity", "compute/include/nxr/exterior_calculus/lattice_conduction.h"},
    {"C++", "cutCellEdgeStar", "compute/include/nxr/geometry/lattice_fill.h"},
    {"C++", "conductionOnLattice", "compute/src/exterior_calculus/operation_implementations.cpp"},
    {"C++", "stiffness", "compute/include/nxr/exterior_calculus/volume_conduction.h"},
    {"C++", "solveStiffness", "compute/include/nxr/exterior_calculus/volume_conduction.h"},
    {"C++", "dipoleSource", "compute/include/nxr/exterior_calculus/volume_conduction.h"},
    {"C++", "venantSource", "compute/include/nxr/exterior_calculus/volume_conduction.h"},
    {"C++", "subtractionSource", "compute/include/nxr/exterior_calculus/volume_conduction.h"},
    {"C++", "conductionOnTetrahedra", "compute/src/exterior_calculus/operation_implementations.cpp"}}},
  {"L-E10", "the Hodge split of a 1-form into exact, coexact and harmonic parts", "endomorphism", 1, "exterior calculus",
   {"flow"},
   {"surface", "1", "any"}, {"surface", "1", "any"}, true, "L-F02",
   {{"cells", "exact on the whole complex", {{"hodge", "compute/include/nxr/exterior_calculus/hodge_split.h"}}},
    {"spectral", "exact within the stored modes (needs the Hodge-Dirac solve stored); truncation smooths near a delta; the tail beyond the kept modes is a solve (GN-12)", {{"splitPhase", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"}}}},
   {{"C++", "flow_split", "compute/src/spectral_geometry/operation_implementations.cpp"},
    {"C++", "hodge", "compute/include/nxr/exterior_calculus/hodge_split.h"},
    {"C++", "splitPhase", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "splitPhases", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "spectral_splitPhase", "bindings/python/src/operators.cpp"},
    {"C++", "flowSplit", "compute/include/nxr/spectral_geometry/flow_readout.h"},
    {"C++", "spectral.phase_split", "pipelines/src/form_steps.cpp"},
    {"C++", "networkFlow", "compute/include/nxr/spectral_geometry/tile_network.h"},
    {"C++", "spectral.network_flow", "pipelines/src/connectome_flow_steps.cpp"},
    {"TS CPU", "hodge", ""},
    {"TS CPU", "hodgeSplitOperators / splitParts", ""},
    {"numpy", "differential.edge_part_operators / edge_parts / edge_hodge_parts / edge_gradient_part / edge_potentials / edge_energies", ""},
    {"numpy", "differential.helmholtz", ""},
    {"torch", "flow.fibres.gradient_potential / graph_extrema / fibre_reads / fibre_delay / fibre_pairs", ""},
    {"torch", "validate.verification.eigenmode_equivalence.split_equivalence", ""},
    {"C++", "spectral.hodge", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-E11", "projection onto a selection of channels or modes (SSP/ICA projector, nuisance regression, re-reference)", "endomorphism", 0, "linear algebra",
   {"MEG and EEG", "source imaging"},
   {"points", "0", "any"}, {"points", "0", "any"}, true, "",
   {{"cells", "exact on the whole complex", {{"operators.project", "pipelines/src/meeg_steps.cpp"}}}},
   {{"C++", "operators.project", "pipelines/src/meeg_steps.cpp"},
    {"C++", "operators.projector", "pipelines/src/meeg_steps.cpp"},
    {"C++", "complement_projector", "compute/include/nxr/linear_algebra/projection.h"},
    {"C++", "composed_projectors", "compute/include/nxr/linear_algebra/projection.h"},
    {"C++", "low_rank_complement", "compute/include/nxr/linear_algebra/projection.h"},
    {"C++", "apply_low_rank_projection", "compute/include/nxr/linear_algebra/projection.h"},
    {"TS CPU", "upload (projector)", ""},
    {"TS CPU", "referenceMap / applyMap", ""},
    {"numpy", "spectral.nuisance.project_out / design / weights", ""}}},
  {"L-E12", "neighbour sum: the adjacency applied, (A x)_v = sum of x over the neighbours of v, from a table of each vertex's neighbours (A = D - L, beside L-E02)", "endomorphism", 1, "grids and selections",
   {"graphs"},
   {"graph", "0", "any"}, {"graph", "0", "any"}, true, "",
   {{"cells", "exact on the whole graph: a table [V, K] int32, -1 pads", {}, "neighbour_sum"}},
   {{"TSL", "neighbour_sum", ""},
    {"torch", "SparseGraphConv's neighbour aggregation (the reconstruction network)", ""}}},
  {"L-T01", "band filter in time (low, high, band-pass, band-stop, notch; zero phase)", "endomorphism", 0, "signal processing",
   {"time-frequency"},
   {"line", "0", "real"}, {"line", "0", "real"}, true, "L-F02",
   {{"cells", "exact for its taps; edges need the overlap", {{"filter", "compute/include/nxr/signal/filters.h"}}},
    {"spectral", "exact (the overlap of half a chunk each side)", {{"gainOnLine", "compute/include/nxr/signal/filters.h"}, {"spectral.filter_gain", "pipelines/src/meeg_steps.cpp"}}}},
   {{"C++", "filter", "compute/include/nxr/signal/filters.h"},
    {"C++", "filterGainOnLine", "compute/src/signal/operation_implementations.cpp"},   // lane route-products: the gain on a frequency line, run as a step
    {"C++", "gainOnLine", "compute/include/nxr/signal/filters.h"},
    {"C++", "lowpass", "compute/include/nxr/signal/filters.h"},
    {"C++", "highpass", "compute/include/nxr/signal/filters.h"},
    {"C++", "bandpass", "compute/include/nxr/signal/filters.h"},
    {"C++", "bandstop", "compute/include/nxr/signal/filters.h"},
    {"C++", "notch", "compute/include/nxr/signal/filters.h"},
    {"C++", "spectral.filter_gain", "pipelines/src/meeg_steps.cpp"},
    {"C++", "filter", "compute/include/nxr/spectral_geometry/linear_forms.h"},
    {"C++", "bandpass", "pipelines/definitions/bandpass.yaml"},
    {"C++", "bandstop", "pipelines/definitions/bandstop.yaml"},
    {"C++", "highpass", "pipelines/definitions/highpass.yaml"},
    {"C++", "lowpass", "pipelines/definitions/lowpass.yaml"},
    {"C++", "notch", "pipelines/definitions/notch.yaml"},
    {"WebGPU", "filter form (meyer, morlet)", ""},
    {"numpy", "spectral.chain.span_gains", ""},
    {"numpy", "spectral.transform.transformed_field", ""}}},
  {"L-T02", "analytic signal / Hilbert transform (and its envelope)", "endomorphism", 0, "signal processing",
   {"time-frequency"},
   {"line", "0", "real"}, {"line", "0", "complex"}, true, "L-F02",
   {{"cells", "approximate (taps)", {{"spectral.hilbert", "pipelines/src/fingerprint_steps.cpp"}}},
    {"spectral", "exact", {{"spectral.analytic_stored", "pipelines/src/meeg_steps.cpp"}, {"spectral.member_analytic_stored", "pipelines/src/flow_steps.cpp"}}}},
   {{"C++", "spectral.hilbert", "pipelines/src/fingerprint_steps.cpp"},
    {"C++", "spectral.analytic_stored", "pipelines/src/meeg_steps.cpp"},
    {"C++", "spectral.member_analytic_stored", "pipelines/src/flow_steps.cpp"},
    {"C++", "spectral.analytic", "pipelines/src/registry.cpp"},
    {"C++", "spectral.envelope", "pipelines/src/registry.cpp"},
    {"C++", "band_analytic", "pipelines/definitions/band_analytic.yaml"},
    {"C++", "activation", "compute/include/nxr/spectral_geometry/opticalflow.h"},
    {"C++", "hilbert", "compute/include/nxr/spectral_geometry/opticalflow.h"},
    {"C++", "monogenic", "compute/include/nxr/geometry/lattice_pointwise.h"},
    {"C++", "monogenicOfRieszReads", "compute/src/geometry/operation_implementations.cpp"}}},
  {"L-T03", "resampling of samples by a rational factor up / down (polyphase FIR: zeros inserted, low-pass, decimated; scipy resample_poly)", "map", 0, "signal processing",
   {"time-frequency"},
   {"line", "0", "real"}, {"line", "0", "real"}, true, "",
   {{"cells", "exact for its taps (fir1 with a Kaiser window, beta 5); the ends read zeros beyond the samples", {{"resample_polyphase", "compute/include/nxr/signal/filters_resample.h"}}}},
   {{"C++", "resample_polyphase", "compute/include/nxr/signal/filters_resample.h"},
    {"C++", "polyphase_filter", "compute/include/nxr/signal/filters_resample.h"},
    {"C++", "resampling_ratio", "compute/include/nxr/signal/filters_resample.h"},
    {"C++", "resampled_length", "compute/include/nxr/signal/filters_resample.h"},
    {"numpy", "scipy.signal.resample_poly", ""}}},
  {"L-B01", "Fourier transform of a recording or of a field on a lattice (the spectrum; forward and inverse)", "basis", 0, "signal processing",
   {"time-frequency"},
   {"line", "0", "real"}, {"line", "0", "complex"}, true, "",
   {{"spectral", "exact", {{"spectral.rfft", "pipelines/src/welch_steps.cpp"}}}},
   {{"C++", "rfft", "compute/include/nxr/signal/fourier.h"},
    {"C++", "irfft", "compute/include/nxr/signal/fourier.h"},
    {"C++", "fft", "compute/include/nxr/signal/fourier.h"},
    {"C++", "ifft", "compute/include/nxr/signal/fourier.h"},
    {"C++", "c2c", "compute/include/nxr/signal/fourier.h"},
    {"C++", "r2c", "compute/include/nxr/signal/fourier.h"},
    {"C++", "c2r", "compute/include/nxr/signal/fourier.h"},
    {"C++", "fourier", "compute/include/nxr/spectral_geometry/linear_forms.h"},
    {"C++", "forward", "compute/include/nxr/geometry/lattice_spectrum.h"},
    {"C++", "inverse", "compute/include/nxr/geometry/lattice_spectrum.h"},
    {"C++", "embed", "compute/include/nxr/geometry/lattice_spectrum.h"},
    {"C++", "frequencyRadius", "compute/include/nxr/geometry/lattice_spectrum.h"},
    {"C++", "spectral.rfft", "pipelines/src/welch_steps.cpp"},
    {"C++", "chunkSpectraOfPieces", "compute/src/signal/operation_implementations.cpp"},   // lane loop-wiring: over the pieces of a partition (face recording_spectrum)
    {"C++", "rfft", "pipelines/definitions/rfft.yaml"},
    {"C++ CPU", "io.neuro.recording_fft / stored_fft", ""},
    {"TS CPU", "bitReversalPermutation", ""},
    {"WebGPU", "ChunkFft", ""},
    {"WebGPU", "fourier / inverse_fourier forms", ""},
    {"WebGPU", "the RFFT node of the Studio's signal chain", ""},
    {"torch", "spectral.power.prepare / power_density / analytic_gains / analytic_signal(s) / filtered_signals / band_signals / spectrogram", ""},
    {"C++", "spectral.rfft", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-B02", "time filterbank analysis (band / wavelet / Gabor coefficients on a grid)", "basis", 0, "signal processing",
   {"time-frequency"},
   {"line", "0", "complex"}, {"product", "0", "complex"}, true, "L-F03",
   {{"spectral", "exact", {{"wtFromBins", "compute/include/nxr/signal/wavelet.h"}}}},
   {{"C++", "wtFromBins", "compute/include/nxr/signal/wavelet.h"},
    {"C++", "bandSignal", "compute/include/nxr/signal/fourier.h"},
    {"C++", "spectral_bandSignal", "bindings/python/src/compute.cpp"},
    {"C++", "filterbankAnalysis", "compute/include/nxr/spectral_geometry/linear_forms.h"},
    {"C++", "wtDecimated", "compute/include/nxr/signal/wavelet.h"},
    {"C++", "bandCoefficientsOfPieces", "compute/src/signal/operation_implementations.cpp"},   // lane loop-wiring: over the pieces of a partition (face filterbank_analysis)
    {"TS CPU", "bandSignals", ""},
    {"WebGPU", "FilterbankAnalysis", ""},
    {"WebGPU", "bankGrid", ""},
    {"WebGPU", "SpectrumLanes / filterLanes / filterFrames", ""},
    {"WebGPU", "levelReads / cellWeights / cellWindow", ""},
    {"numpy", "io.neuro.chunk_band / band_chunks / stored_filter_gain", ""},
    {"torch", "filters.analysis.grid", ""},
    {"torch", "filters.analysis.times", ""},
    {"torch", "filters.transform.wt", ""},
    {"torch", "flow.cross_spectra.level_reads / atom_span / reversed_spectrum", ""},
    {"torch", "spectral.stored_band.at_times_bank / at_times / at_times_batches", ""}}},
  {"L-B03", "time filterbank synthesis (inverse wavelet / dual frame)", "basis", 0, "signal processing",
   {"time-frequency"},
   {"product", "0", "complex"}, {"line", "0", "complex"}, true, "L-F04",
   {{"spectral", "exact (tight or canonical dual)", {{"iwt", "compute/include/nxr/signal/wavelet.h"}, {"iwtComplex", "compute/include/nxr/signal/wavelet.h"}}}},
   {{"C++", "iwt", "compute/include/nxr/signal/wavelet.h"},
    {"C++", "iwtComplex", "compute/include/nxr/signal/wavelet.h"},
    {"C++", "filterbankSynthesis", "compute/include/nxr/spectral_geometry/linear_forms.h"},
    {"C++", "spectral_iwt", "bindings/python/src/access.cpp"},
    {"torch", "filters.transform.iwt", ""}}},
  {"L-B05", "analysis and synthesis on the stored Hodge-Dirac modes (any rank; the graph Fourier transform)", "basis", 1, "spectral geometry",
   {"flow", "time-frequency"},
   {"surface", "0+1+2", "any"}, {"line", "0", "any"}, true, "",
   {{"spectral", "n.a.", {{"modeAnalysis", "compute/include/nxr/spectral_geometry/linear_forms.h"}, {"modeSynthesis", "compute/include/nxr/spectral_geometry/linear_forms.h"}, {"spectral.mode_analysis", "pipelines/src/spectral_steps.cpp"}}}},
   {{"C++", "modeAnalysis", "compute/include/nxr/spectral_geometry/linear_forms.h"},
    {"C++", "modeSynthesis", "compute/include/nxr/spectral_geometry/linear_forms.h"},
    {"C++", "modeAnalysis", "compute/include/nxr/spectral_geometry/mode_spectrum.h"},
    {"C++", "modeAnalysisOfComponents", "compute/include/nxr/spectral_geometry/mode_spectrum.h"},
    {"C++", "hodgeSynthesis", "compute/include/nxr/spectral_geometry/hodge_synthesis_weights.h"},
    {"C++", "oneFormParts", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "projectOneForm", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "synthesizeOneForm", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "projectTwoForm", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "synthesizeTwoForm", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "spectral_modesOf", "bindings/python/src/operators.cpp"},
    {"C++", "spectral_projectOneForm", "bindings/python/src/operators.cpp"},
    {"C++", "spectral_synthesizeOneForm", "bindings/python/src/operators.cpp"},
    {"C++", "spectral_projectTwoForm", "bindings/python/src/operators.cpp"},
    {"C++", "spectral_synthesizeTwoForm", "bindings/python/src/operators.cpp"},
    {"C++", "spectral.hodge_one_form_parts", "pipelines/src/form_steps.cpp"},
    {"C++", "spectral.mode_analysis", "pipelines/src/spectral_steps.cpp"},
    {"C++", "eigenmodeField", "compute/include/nxr/spectral_geometry/fields.h"},
    {"C++", "flowCoefficients", "compute/include/nxr/spectral_geometry/opticalflow.h"},
    {"TS CPU", "project", ""},
    {"TS CPU", "synthesise", ""},
    {"WebGPU", "CurrentAssembler", ""},
    {"numpy", "eigen.hodge_basis.analysis", ""},
    {"numpy", "eigen.hodge_basis.fields / flow / read / read_fields", ""},
    {"numpy", "generate.space.project_on_modes / field_from_modes / span_share / scale_gain / gaussian", ""},
    {"numpy", "opticalflow.coefficients", ""},
    {"numpy", "register.coefficients.Coefficients (truncated pseudo-inverse fit of the template's stored modes)", ""},
    {"C++", "spectral.modesOf", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "spectral.projectOneForm", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "spectral.synthesizeOneForm", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-B06", "atom of a bank member: impulse response at a vertex or a time (graph wavelet atom)", "basis", 1, "spectral geometry",
   {"flow", "time-frequency"},
   {"any", "0", "selection"}, {"any", "0", "real"}, true, "L-F03",
   {{"spectral", "exact within the stored modes (needs the Hodge-Dirac solve stored); truncation smooths near a delta", {{"hodgeAtoms", "compute/include/nxr/spectral_geometry/hodge_atoms.h"}}}},
   {{"C++", "hodgeAtoms", "compute/include/nxr/spectral_geometry/hodge_atoms.h"},
    {"C++", "spectral_hodgeAtoms", "bindings/python/src/operators.cpp"},
    {"TS CPU", "clAtom / clAtomParts / clAtoms / diracAtom / diracAtomParts / diracAtoms / atom / atoms", ""},
    {"TS CPU", "ModesFreeFrame / SampledFrame", ""},
    {"TS CPU", "timeAtoms", ""},
    {"WebGPU", "GpuAtoms", ""},
    {"WebGPU", "SpectralWavelet / HodgeSpectral", ""},
    {"torch", "filters.transform.impulse / hodge_impulse", ""}}},
  {"L-B07", "graph wavelet analysis and synthesis (spatial filterbank on a manifold)", "basis", 1, "spectral geometry",
   {"flow", "time-frequency"},
   {"surface", "0", "any"}, {"product", "0", "any"}, true, "L-F03",
   {{"cells", "to degree", {{"gwt", "compute/include/nxr/spectral_geometry/graphwavelet.h"}}},
    {"spectral", "exact within the stored modes (needs the Hodge-Dirac solve stored); truncation smooths near a delta", {{"gwt", "compute/include/nxr/spectral_geometry/graphwavelet.h"}}}},
   {{"C++", "gwt", "compute/include/nxr/spectral_geometry/graphwavelet.h"},
    {"C++", "igwt", "compute/include/nxr/spectral_geometry/graphwavelet.h"},
    {"C++", "spectral_gwt", "bindings/python/src/access.cpp"},
    {"C++", "spectral_igwt", "bindings/python/src/access.cpp"}}},
  {"L-B08", "joint space x time filterbank analysis and synthesis (joint Fourier, joint wavelets, scattering)", "basis", 1, "spectral geometry",
   {"flow", "time-frequency"},
   {"product", "0", "any"}, {"product", "0", "complex"}, true, "L-F03",
   {{"cells", "to degree", {{"jwt", "compute/include/nxr/spectral_geometry/jointwavelet.h"}}},
    {"spectral", "exact within the stored modes (needs the Hodge-Dirac solve stored); truncation smooths near a delta", {{"jwtSpectrum", "compute/include/nxr/spectral_geometry/jointwavelet.h"}, {"ijwtSpectrum", "compute/include/nxr/spectral_geometry/jointwavelet.h"}}}},
   {{"C++", "jwt", "compute/include/nxr/spectral_geometry/jointwavelet.h"},
    {"C++", "ijwt", "compute/include/nxr/spectral_geometry/jointwavelet.h"},
    {"C++", "ijwtComplex", "compute/include/nxr/spectral_geometry/jointwavelet.h"},
    {"C++", "jwtSpectrum", "compute/include/nxr/spectral_geometry/jointwavelet.h"},
    {"C++", "ijwtSpectrum", "compute/include/nxr/spectral_geometry/jointwavelet.h"},
    {"C++", "jft", "compute/include/nxr/spectral_geometry/jointtransforms.h"},
    {"C++", "ijft", "compute/include/nxr/spectral_geometry/jointtransforms.h"},
    {"C++", "spectral_jwt", "bindings/python/src/access.cpp"},
    {"C++", "spectral_ijwt", "bindings/python/src/access.cpp"},
    {"C++", "scatter", "compute/include/nxr/signal/kernels.h"},
    {"WebGPU", "atomGain", ""},
    {"WebGPU", "ModeGainsNode", ""}}},
  {"L-B09", "transfer between two Hodge-Dirac bases (registration in modes)", "basis", 2, "anatomy",
   {"spectral geometry", "group"},
   {"line", "0", "any"}, {"line", "0", "any"}, true, "",
   {{"cells", "exact", {{"resample_operator", "compute/include/nxr/anatomy/resample.h"}}}},
   {{"C++", "resample_operator", "compute/include/nxr/anatomy/resample.h"},
    {"WebGPU", "registerFramesCpu / flowScales", ""},
    {"numpy", "register.modes.glued_registration / mode_registration / register_in_modes / to_glued / to_input / fold", ""}}},
  {"L-M01", "Hodge-Dirac eigensolve: the d + delta pencil on stacked cells 0+1+2; eigenvalues +-mu, paired modes, kinds exact / coexact / harmonic", "manifold-op", 1, "spectral geometry",
   {"eigensolve"},
   {"surface", "0+1+2", "manifold"}, {"line", "0", "manifold"}, false, "",
   {{"cells", "exact on the whole complex (assembly); solve to the asked count", {{"hodgedirac::assemble", "compute/include/nxr/spectral_geometry/dirac.h"}}},
    {"spectral", "n.a.", {{"hodgeDiracEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"}, {"geometry.hodge_dirac_eigensolve", "pipelines/src/eigen_steps.cpp"}, {"eigenmodes", "pipelines/definitions/eigensolve.yaml"}}}},
   {{"C++", "hodgedirac::assemble", "compute/include/nxr/spectral_geometry/dirac.h"},
    {"C++", "geometry_assemble", "bindings/python/src/operators.cpp"},
    {"C++", "hodgeDiracEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"},
    {"C++", "geometry_hodgeDiracEigensolve", "bindings/python/src/operators.cpp"},
    {"C++", "geometry.hodge_dirac_eigensolve", "pipelines/src/eigen_steps.cpp"},
    {"C++", "graphHodgeDirac", "compute/include/nxr/spectral_geometry/tile_network.h"},
    {"C++", "eigenmodes", "pipelines/definitions/eigensolve.yaml"},
    {"C++", "largestEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"},
    {"C++", "slicedEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"},
    {"C++", "hermitianEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"},
    {"C++", "hermitianDenseEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"},
    {"C++", "hodgeDiracLadderEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"},
    {"C++", "hodgeDiracLaddersEigensolve", "compute/include/nxr/spectral_geometry/eigen.h"},
    {"C++", "geometry_hodgeDiracLaddersEigensolve", "bindings/python/src/operators.cpp"},
    {"C++", "classifyHodgeModes", "compute/include/nxr/spectral_geometry/eigen.h"},
    {"C++", "reconstructDiracMultiplets", "compute/include/nxr/spectral_geometry/eigen.h"},
    {"TS CPU", "hodgeDirac", ""},
    {"TS CPU", "gramNormalise / coexactGramCpu / choleskyOf / choleskySolve", ""},
    {"numpy", "eigen.hodge_basis.seed_weights / weights_from_coefficients / gram_normalise / coexact_gram / seeds_in_time", ""},
    {"numpy", "pipelines.hodge.solve / solve_and_store", ""},
    {"numpy", "generate.sphere.icosphere / complex_ / complete_modes / hodge_factors", ""},
    {"C++", "geometry.normalize", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "normalize", "compute/include/nxr/linear_algebra/normalize.h"}}},
  {"L-M02", "Laplace-Beltrami eigensolve (and the closed-form spherical harmonics, the sphere's Laplace-Beltrami eigenvectors)", "manifold-op", 1, "spectral geometry",
   {"eigensolve"},
   {"surface", "0", "manifold"}, {"line", "0", "manifold"}, false, "",
   {{"cells", "to the asked count", {{"geometry_eigen", "bindings/python/src/compute.cpp"}}}},
   {{"C++", "geometry_eigen", "bindings/python/src/compute.cpp"},
    {"TS CPU", "realSphericalHarmonic", ""},
    {"C++", "geometry.eigensolve", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "geometry.operatorEigensolve", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-M03", "graph Hodge-Dirac eigensolve (a network)", "manifold-op", 1, "spectral geometry",
   {"eigensolve"},
   {"graph", "0+1", "manifold"}, {"line", "0", "manifold"}, false, "",
   {{"cells", "exact", {{"graphHodgeDirac", "compute/include/nxr/spectral_geometry/tile_network.h"}}}},
   {{"C++", "graphHodgeDirac", "compute/include/nxr/spectral_geometry/tile_network.h"},
    {"C++", "geometry.graph_hodge_dirac_eigensolve", "pipelines/src/connectome_flow_steps.cpp"}}},
  {"L-M04", "PCA (the eigensolve of a covariance or cross-spectrum; leading eigenvectors) and the SVD", "manifold-op", 0, "linear algebra",
   {"eigensolve", "statistics"},
   {"product", "0", "complex"}, {"line", "0", "manifold"}, true, "",
   {{"cells", "exact (to the rank asked)", {{"pca", "compute/include/nxr/linear_algebra/pca.h"}, {"reconstruct", "compute/include/nxr/linear_algebra/pca.h"}}},
    {"spectral", "n.a.", {{"statistics.pca", "pipelines/src/pca_steps.cpp"}}}},
   {{"C++", "pca", "compute/include/nxr/linear_algebra/pca.h"},
    {"C++", "reconstruct", "compute/include/nxr/linear_algebra/pca.h"},
    {"C++", "principal_components", "compute/src/statistics/operation_implementations.cpp"},
    {"C++", "statistics.pca", "pipelines/src/pca_steps.cpp"},
    {"C++", "pca", "pipelines/definitions/pca.yaml"},
    {"C++", "statistics_pca", "bindings/python/src/compute.cpp"},
    {"C++", "statistics_reconstruct", "bindings/python/src/compute.cpp"},
    {"C++", "statistics.region_pca", "pipelines/src/meeg_steps.cpp"},
    {"C++", "statistics.region_pca_basis", "pipelines/src/meeg_steps.cpp"},
    {"C++", "region_pca", "pipelines/definitions/meeg/region_pca.yaml"},
    {"C++", "leading", "compute/include/nxr/linear_algebra/crossspectral_decomposition.h"},
    {"C++", "planes", "compute/include/nxr/linear_algebra/crossspectral_decomposition.h"},
    {"C++", "top_plane", "compute/include/nxr/linear_algebra/crossspectral_decomposition.h"},
    {"C++", "hermitianFactor", "compute/include/nxr/linear_algebra/algebra.h"},
    {"C++", "symmetricSquareRoot", "compute/include/nxr/linear_algebra/algebra.h"},
    {"C++", "skewFactor", "compute/include/nxr/linear_algebra/algebra.h"},
    {"C++", "standing_patterns", "compute/src/exterior_calculus/operation_implementations.cpp"},
    {"TS CPU", "hermitianLeading / hermitianLeadingBy", ""},
    {"TS CPU", "patterns", ""},
    {"TS CPU", "leadingPattern / standingTravelling", ""},
    {"torch", "spectral.poincare.rotation_plane / coherency_matrix / plane_agreement / held_out_readings", ""},
    {"torch", "flow.states.fit / assign / membership / unit_patterns / principal_angle / matched_accuracy", ""}}},
  {"L-M05", "intrinsic Delaunay triangulation (and signposts / FlipOut structure)", "manifold-op", 1, "geometry",
   {},
   {"surface", "any", "manifold"}, {"surface", "any", "manifold"}, false, "",
   {{"cells", "exact", {{"intrinsicTriangulation", "compute/include/nxr/geometry/surface_arrays.h"}}}},
   {{"C++", "intrinsicTriangulation", "compute/include/nxr/geometry/surface_arrays.h"},
    {"C++", "geometry.intrinsic", "pipelines/src/eigen_steps.cpp"},
    {"C++", "intrinsic", "pipelines/definitions/intrinsic.yaml"},
    {"C++", "surfaceArrays", "compute/include/nxr/geometry/surface_arrays.h"},
    {"C++", "geometry_surfaceArrays", "bindings/python/src/geometry.cpp"},
    {"TS CPU", "intrinsicMesh", ""},
    {"TS CPU", "addSignposts", ""},
    {"TS CPU", "mollify", ""},
    {"TS CPU", "flipToDelaunay", ""},
    {"TS CPU", "intrinsicForms", ""},
    {"TS CPU", "flipMesh", ""},
    {"C++", "geometry.surfaceArrays", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-M06", "DEC complex assembly (d_k, stars, edges, faces, topology, lengths, angles)", "manifold-op", 1, "exterior calculus",
   {"geometry"},
   {"surface", "any", "manifold"}, {"surface", "0+1+2", "manifold"}, false, "",
   {{"cells", "exact", {{"intrinsicComplex", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"}}}},
   {{"C++", "decMatrices", "compute/include/nxr/exterior_calculus/dec.h"},
    {"C++", "embeddedDEC", "compute/include/nxr/exterior_calculus/dec.h"},
    {"C++", "assembleDECOperators", "compute/include/nxr/exterior_calculus/dec.h"},
    {"C++", "intrinsicComplex", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "geometry_assembleDECOperators", "bindings/python/src/operators.cpp"},
    {"C++", "spectral_intrinsicComplex", "bindings/python/src/operators.cpp"},
    {"C++", "geometry_complex", "bindings/python/src/geometry.cpp"},
    {"C++", "meshTopology", "compute/include/nxr/geometry/mesh.h"},
    {"C++", "geometry_meshTopology", "bindings/python/src/geometry.cpp"},
    {"C++", "meshGeometry", "compute/include/nxr/geometry/mesh.h"},
    {"numpy", "differential.hodge_factors", ""},
    {"numpy", "operators.faces.FaceOperators", ""},
    {"numpy", "geom.edgegraph.edgegraph", ""},
    {"C++", "geometry.assembleDECOperators", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "spectral.intrinsicComplex", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-M07", "triangulation of a point set (sensor surface, coil shapes, 2-D topography layout)", "manifold-op", 1, "geometry",
   {"MEG and EEG"},
   {"points", "0", "manifold"}, {"surface", "any", "manifold"}, false, "",
   {{"cells", "exact", {{"pointSetMesh", "compute/include/nxr/geometry/point_set_mesh.h"}}}},
   {{"C++", "pointSetMesh", "compute/include/nxr/geometry/point_set_mesh.h"},
    {"C++", "planarDelaunay", "compute/include/nxr/geometry/point_set_mesh.h"},
    {"C++", "geometry.point_set_mesh", "pipelines/src/sensor_surface_steps.cpp"},
    {"C++", "sensor_mesh", "pipelines/definitions/sensor_mesh.yaml"},
    {"C++", "sensor_surface", "pipelines/definitions/sensor_surface.yaml"},
    {"C++", "sensor_coils", "pipelines/definitions/sensor_coils.yaml"},
    {"C++", "meeg.coil_shapes", "pipelines/src/sensor_surface_steps.cpp"},
    {"numpy", "geom.topography.project2d / channel_tesselate / tess_refine / topography", ""}}},
  {"L-M08", "tangent frames: face/vertex frames, canonical (registered sphere), anatomical", "manifold-op", 1, "geometry",
   {},
   {"surface", "any", "manifold"}, {"surface", "0", "vector3"}, false, "",
   {{"cells", "exact", {{"geometry.surface_frames", "pipelines/src/steps_geometry.cpp"}}}},
   {{"C++", "frames", "compute/include/nxr/geometry/frames.h"},
    {"C++", "vertexFrames", "compute/include/nxr/geometry/frames.h"},
    {"C++", "canonicalFrames", "compute/include/nxr/geometry/frames.h"},
    {"C++", "anatomicalProjection", "compute/include/nxr/geometry/frames.h"},
    {"C++", "vertexGrid", "compute/include/nxr/geometry/frames.h"},
    {"C++", "vertexFrameMatrices", "compute/include/nxr/exterior_calculus/laplacians.h"},
    {"C++", "geometry.surface_frames", "pipelines/src/steps_geometry.cpp"},
    {"C++", "surface_frames", "pipelines/definitions/surface_frames.yaml"},
    {"C++", "geometry_vertexFrames", "bindings/python/src/geometry.cpp"},
    {"C++", "geometry_frames", "bindings/python/src/geometry.cpp"},
    {"TS CPU", "tangentBasis", ""},
    {"WebGPU", "colouring / tangentFrames", ""},
    {"numpy", "geom.frames.optimal_field / hemisphere_frames / meridian_angle / jacobians / vertex_gradient / vertex_normals", ""},
    {"torch", "flow.operators.colouring / tangent_frames", ""},
    {"C++", "geometry.frames", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "geometry.vertexFrames", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-M09", "mesh geometry: normals, face areas, curvatures, principal directions", "manifold-op", 1, "geometry",
   {},
   {"surface", "any", "manifold"}, {"surface", "any", "real"}, false, "",
   {{"cells", "exact", {{"curvatures", "compute/include/nxr/geometry/curvature.h"}}}},
   {{"C++", "curvatures", "compute/include/nxr/geometry/curvature.h"},
    {"C++", "vertexCurvature", "compute/include/nxr/geometry/curvature.h"},
    {"C++", "vertexNormals", "compute/include/nxr/geometry/frames.h"},
    {"C++", "normals", "compute/include/nxr/geometry/frames.h"},
    {"C++", "faceAreas", "compute/include/nxr/geometry/mesh.h"},
    {"C++", "geometry_vertexNormals", "bindings/python/src/geometry.cpp"},
    {"C++", "geometry_eulerCharacteristic", "bindings/python/src/geometry.cpp"},
    {"TS CPU", "faceCurvatures", ""},
    {"TS CPU", "vertexConcavity", ""},
    {"TS CPU", "vertexNormals", ""},
    {"TS CPU", "principalDirections", ""},
    {"WebGPU", "vertexNormals (charts)", ""},
    {"C++", "geometry.normals", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "geometry.curvatures", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-M10", "gluing two hemispheres into one closed surface", "manifold-op", 2, "anatomy",
   {"geometry"},
   {"surface", "any", "manifold"}, {"surface", "any", "manifold"}, false, "",
   {{"cells", "exact", {{"geometry.glue", "pipelines/src/eigen_steps.cpp"}}}},
   {{"C++", "glueMesh", "compute/include/nxr/geometry/surface_maps.h"},
    {"C++", "geometry.glue", "pipelines/src/eigen_steps.cpp"},
    {"C++", "glue", "pipelines/definitions/glue.yaml"},
    {"C++", "gluedKernel", "compute/include/nxr/spectral_geometry/hodge_synthesis_weights.h"}}},
  {"L-M11", "spectral bound lambda_max (for Chebyshev scaling)", "manifold-op", 1, "spectral geometry",
   {"decomposition"},
   {"any", "any", "operator"}, {"points", "0", "real"}, false, "",
   {{"cells", "to tolerance", {{"lambdaMax", "compute/include/nxr/grids/grid.h"}}}},
   {{"C++", "estimateLmax", "compute/include/nxr/signal/graphtransforms.h"},
    {"C++", "lambdaMax", "compute/include/nxr/grids/grid.h"},
    {"TS CPU", "lambdaMax", ""}}},
  {"L-M12", "direction-field design: trivial connection, smoothest n-RoSy field", "manifold-op", 1, "geometry",
   {},
   {"surface", "any", "manifold"}, {"surface", "0", "complex"}, false, "",
   {{"cells", "exact", {{"smoothFace", "compute/include/nxr/geometry/direction_fields.h"}}}},
   {{"C++", "smoothFace", "compute/include/nxr/geometry/direction_fields.h"},
    {"C++", "smoothVertex", "compute/include/nxr/geometry/direction_fields.h"},
    {"C++", "computeTrivialConnection", "compute/include/nxr/exterior_calculus/trivial_connection.h"},
    {"C++", "trivial", "compute/include/nxr/exterior_calculus/trivial_connection.h"},
    {"TS CPU", "curvatureLines / smoothest / transported", ""},
    {"C++", "geometry.trivial", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "geometry.smoothFace", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "geometry.smoothVertex", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-M13", "filterbank design: gains on a coordinate line (time, graph, joint), duals, frame bounds, Chebyshev coefficients of a gain, FIR/IIR design", "manifold-op", 0, "signal processing",
   {"spectral geometry", "filterbank"},
   {"line", "0", "manifold"}, {"line", "0", "operator"}, false, "L-F01",
   {{"cells", "exact", {{"fir1", "compute/include/nxr/signal/filters_fir_design.h"}}},
    {"spectral", "exact", {{"timeBank", "compute/include/nxr/signal/timefilterbank.h"}, {"design", "compute/include/nxr/signal/graphfilterbank.h"}, {"shapeBank", "compute/include/nxr/signal/graphfilterbank.h"}, {"dyadic", "compute/include/nxr/signal/graphfilterbank.h"}, {"filterbank_on", "compute/include/nxr/signal/domain_filterbank.h"}, {"filterbank_gains", "compute/include/nxr/signal/domain_filterbank.h"}, {"filterbank_analysis", "compute/include/nxr/signal/domain_filterbank.h"}, {"filterbank_synthesis", "compute/include/nxr/signal/domain_filterbank.h"}}}},
   {{"C++", "fir1", "compute/include/nxr/signal/filters_fir_design.h"},
    {"C++", "gain", "compute/include/nxr/signal/shapes.h"},
    {"C++", "butter", "compute/include/nxr/signal/filters_iir.h"},
    {"C++", "butterSos", "compute/include/nxr/signal/filters_iir.h"},
    {"C++", "timeBank", "compute/include/nxr/signal/timefilterbank.h"},
    {"C++", "bandGains", "compute/include/nxr/signal/timefilterbank.h"},
    {"C++", "gains", "compute/include/nxr/signal/timefilterbank.h"},
    {"C++", "dualGains", "compute/include/nxr/signal/timefilterbank.h"},
    {"C++", "design", "compute/include/nxr/signal/graphfilterbank.h"},
    {"C++", "shapeBank", "compute/include/nxr/signal/graphfilterbank.h"},
    {"C++", "dyadic", "compute/include/nxr/signal/graphfilterbank.h"},
    {"C++", "gains", "compute/include/nxr/signal/graphfilterbank.h"},
    {"C++", "dualGains", "compute/include/nxr/signal/graphfilterbank.h"},
    {"C++", "JointFilterbank make", "compute/include/nxr/signal/jointfilterbank.h"},
    {"C++", "jointfilters", "compute/include/nxr/signal/jointfilterbank.h"},
    {"C++", "frameOperator", "compute/include/nxr/signal/jointfilterbank.h"},
    {"C++", "framebounds", "compute/include/nxr/signal/jointfilterbank.h"},
    {"C++", "gabor", "compute/include/nxr/signal/kernels.h"},
    {"C++", "travwave", "compute/include/nxr/signal/kernels.h"},
    {"C++", "resonator", "compute/include/nxr/signal/kernels.h"},
    {"C++", "stmatern", "compute/include/nxr/signal/kernels.h"},
    {"C++", "normaliseBySumOfSquaredGains", "compute/include/nxr/signal/spectral_flow.h"},
    {"C++", "frameOperator", "compute/include/nxr/signal/timefilterbank.h"},
    {"C++", "framebounds", "compute/include/nxr/signal/timefilterbank.h"},
    {"C++", "isframetight", "compute/include/nxr/signal/timefilterbank.h"},
    {"C++", "framebounds", "compute/include/nxr/signal/graphfilterbank.h"},
    {"C++", "isframetight", "compute/include/nxr/signal/graphfilterbank.h"},
    {"C++", "enbw", "compute/include/nxr/statistics/bandwidth.h"},
    {"C++", "statisticalBandwidth", "compute/include/nxr/statistics/bandwidth.h"},
    {"C++", "spectral_kernelGains", "bindings/python/src/access.cpp"},
    {"C++", "spectral_timeBank", "bindings/python/src/access.cpp"},
    {"C++", "spectral_graphBank", "bindings/python/src/access.cpp"},
    {"C++", "Filterbank.gains", "bindings/python/src/grid.cpp"},
    {"C++", "Manifold.filterbank", "bindings/python/src/grid.cpp"},
    {"C++", "filterbank_on", "compute/include/nxr/signal/domain_filterbank.h"},
    {"C++", "filterbank_gains", "compute/include/nxr/signal/domain_filterbank.h"},
    {"C++", "filterbank_analysis", "compute/include/nxr/signal/domain_filterbank.h"},
    {"C++", "filterbank_synthesis", "compute/include/nxr/signal/domain_filterbank.h"},
    {"C++", "filterbank_of", "session/src/grid_of.cpp"},
    {"TS CPU", "dyadicFrame / frameGain / meyerBand", ""},
    {"TS CPU", "windowFrame / weylFrame / rankFrame", ""},
    {"TS CPU", "gainSpreads / timeSpreads", ""},
    {"TS CPU", "nonseparableGains / supportOf / matchedSpeed / travel", ""},
    {"TS CPU", "jointGains", ""},
    {"WebGPU", "gaborGrid / gaborGain / widthBank", ""},
    {"numpy", "filters.analysis.bank_of / points_needed", ""},
    {"numpy", "filters.bank.time_filterbank", ""},
    {"numpy", "filters.bank.graph_filterbank", ""},
    {"numpy", "filters.bank.joint_filterbank", ""},
    {"numpy", "filters.bank.canonical_dual", ""},
    {"numpy", "filters.bank.cwt_centres / log_centres / gabor_grid / window_edges / weyl_sigma", ""},
    {"numpy", "filters.shapes.* (meyer_band, itersine, morlet, morse, amor, bump, gabor, heat, mexican_hat, DoG, matern, diffusion, wave, damped_wave, klein_gordon, resonator, travelling_wave, speed_ridge, signed_ridge, ...)", ""},
    {"numpy", "filters.shapes.hodge_parity", ""},
    {"numpy", "filters.atoms.atoms / atom_gains / atom_measures", ""},
    {"torch", "filters.transform.joint_synthesis_gains", ""},
    {"torch", "spectral.cross_spectrum.time_weights / cell_weights / cell_window", ""},
    {"C++", "Instance.filterbank", "bindings/wasm-io/src/core.cpp"}}},
  {"L-M14", "restriction to a selection's members / embedding (zero extension), incl. masks", "map", 1, "grids and selections",
   {},
   {"any", "any", "any"}, {"any", "any", "any"}, true, "",
   {{"cells", "exact: a slice of a volume (the cells with one axis at one voxel) is the identity on the other two axes' lines Kronecker the restriction to one cell of the fixed axis' line, run as a gather", {{"restriction", "compute/include/nxr/linear_algebra/linear_operator.h"}}, "restriction"},
    {"spectral", "exact", {{"restriction", "compute/include/nxr/linear_algebra/linear_operator.h"}}}},
   {{"C++", "rowsOfMeshBlock", "compute/src/geometry/surface_operation_implementations.cpp"},
    {"C++", "sliceOfVolume", "compute/src/grids/operation_implementations.cpp"},   // lane route-products: a volume's slice, its objects io's (attributes only)
    {"C++", "restriction", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "embedding", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "restrictionOfCodes", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "embeddingOfCodes", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"WebGPU", "restriction / embedding forms", ""},
    {"WebGPU", "select", ""},
    {"WebGPU", "CortexMaskPass", ""}}},
  {"L-M15", "between grid levels: prolongation, reduction and expansion operators", "map", 1, "grids and selections",
   {},
   {"any", "any", "any"}, {"any", "any", "any"}, true, "",
   {{"cells", "exact", {{"cellMap", "compute/include/nxr/grids/levels.h"}, {"reductionOperator", "compute/include/nxr/grids/levels.h"}, {"expansionOperator", "compute/include/nxr/grids/levels.h"}}}},
   {{"C++", "expandByLabelling", "compute/src/grids/operation_implementations.cpp"},
    {"C++", "prolongation", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "cellMap", "compute/include/nxr/grids/levels.h"},
    {"C++", "reductionOperator", "compute/include/nxr/grids/levels.h"},
    {"C++", "expansionOperator", "compute/include/nxr/grids/levels.h"},
    {"C++", "Level.reductionOperator", "bindings/python/src/levels.cpp"},
    {"C++", "Level.expansionOperator", "bindings/python/src/levels.cpp"},
    {"C++", "select.reductionOperator", "bindings/wasm/src/levels.cpp"},
    {"C++", "select.expansionOperator", "bindings/wasm/src/levels.cpp"}}},
  {"L-M16", "imaging kernel: sensors to sources (minimum norm, LCMV), and its application", "map", 2, "MEG and EEG",
   {"MEG and EEG"},
   {"points", "0", "any"}, {"surface", "0", "any"}, false, "",
   {{"cells", "exact", {{"meeg.minimum_norm", "pipelines/src/meeg_steps.cpp"}, {"operators.apply_kernel", "pipelines/src/registry.cpp"}}},
    {"spectral", "exact within the stored modes (needs the Hodge-Dirac solve stored); truncation smooths near a delta", {{"spectral.source_mode_operator", "pipelines/src/source_flow_steps.cpp"}}}},
   {{"C++", "meeg.lcmv", "pipelines/src/meeg_steps.cpp"},
    {"C++", "meeg.minimum_norm", "pipelines/src/meeg_steps.cpp"},
    {"C++", "meeg.minimum_norm_factors", "pipelines/src/meeg_steps.cpp"},
    {"C++", "inverse", "pipelines/definitions/meeg/inverse.yaml"},
    {"C++", "inverse_remainder", "pipelines/definitions/meeg/inverse_remainder.yaml"},
    {"C++", "inverse_source_factor", "pipelines/definitions/meeg/inverse_source_factor.yaml"},
    {"C++", "lcmv", "pipelines/definitions/meeg/lcmv.yaml"},
    {"C++", "linearMap", "compute/include/nxr/linear_algebra/linear_map.h"},
    {"C++", "operators.apply_kernel", "pipelines/src/registry.cpp"},
    {"C++", "operators.linear_map", "pipelines/src/welch_steps.cpp"},
    {"C++", "spectral.apply_to_spectra", "pipelines/src/sensor_flow_steps.cpp"},
    {"C++", "mapDrawsOfPieces", "compute/src/exterior_calculus/operation_implementations.cpp"},   // lane route-products-2: applied to a cross-spectrum's draws, run as a step
    {"C++", "spectral.source_mode_operator", "pipelines/src/source_flow_steps.cpp"},
    {"C++", "hodgeWeights", "compute/include/nxr/spectral_geometry/hodge_synthesis_weights.h"},
    {"C++", "spectral.hodge_weights", "pipelines/src/meeg_steps.cpp"},
    {"C++", "member_activation", "pipelines/definitions/opticalflow/member_activation.yaml"},
    {"C++", "cortical_band", "pipelines/definitions/meeg/cortical_band.yaml"},
    {"C++", "spectral.tile_operator", "pipelines/src/connectome_flow_steps.cpp"},
    {"C++", "tileOperator", "compute/include/nxr/spectral_geometry/tile_flow.h"},
    {"C++", "rotationPlaneFilters", "compute/include/nxr/linear_algebra/crossspectral_decomposition.h"},
    {"TS CPU", "applyAt / gemvAt", ""},
    {"TS CPU", "applyOperator", ""},
    {"TS CPU", "outputFrames / framesOver", ""},
    {"TS CPU", "hodgeProjectedKernel / hodgeSynthesisWeights / flowSystem / luOf / luSolve", ""},
    {"WebGPU", "LiveOutput", ""},
    {"WebGPU", "gemvAtPlayhead", ""},
    {"WebGPU", "formKernel", ""},
    {"numpy", "inverse.fused.fused_weights / glued_kernel / registered_weights / synthesis", ""}}},
  {"L-M17", "forward model (leadfield): sources to sensors; point-spread", "map", 2, "MEG and EEG",
   {"MEG and EEG"},
   {"surface", "0", "any"}, {"points", "0", "any"}, false, "",
   {{"cells", "exact", {{"meeg.spherical_head_model", "pipelines/src/meeg_steps.cpp"}}}},
   {{"C++", "meeg.spherical_head_model", "pipelines/src/meeg_steps.cpp"},
    {"C++", "headmodel", "pipelines/definitions/meeg/headmodel.yaml"},
    {"C++", "meeg.pointspread", "pipelines/src/verb_steps.cpp"},
    {"C++", "pointspread", "pipelines/definitions/meeg/pointspread.yaml"},
    {"WebGPU", "forwardOnDevice", ""},
    {"numpy", "inverse.forward.forward_operator / forward_project", ""},
    {"numpy", "inverse.entries.forward_operator / forward_project / leakage", ""}}},
  {"L-M18", "cross-spectrum through a linear map (congruence) A C A^H, at chosen pairs or blocks", "map", 0, "linear algebra",
   {"source imaging", "flow"},
   {"product", "0", "complex"}, {"product", "0", "complex"}, false, "",
   {{"cells", "exact", {{"congruence", "compute/include/nxr/linear_algebra/congruence.h"}}}},
   {{"C++", "congruence", "compute/include/nxr/linear_algebra/congruence.h"},
    {"C++", "blockCongruence", "compute/include/nxr/linear_algebra/congruence.h"},
    {"C++", "sparseCongruence", "compute/include/nxr/linear_algebra/congruence.h"},
    {"C++", "sparseCongruenceBlocked", "compute/include/nxr/linear_algebra/congruence.h"},
    {"C++", "groupedCongruenceNorms", "compute/include/nxr/grids/congruence_norms.h"},
    {"C++", "pairCongruenceNorms", "compute/include/nxr/grids/congruence_norms.h"},
    {"C++", "quadratureEnergy", "compute/include/nxr/grids/congruence_norms.h"},
    {"C++", "congruenceNorms", "compute/include/nxr/grids/congruence_norms.h"},
    {"C++", "spectral.source_tensor", "pipelines/src/welch_steps.cpp"},
    {"C++", "sourcetensor", "pipelines/definitions/meeg/sourcetensor.yaml"},
    {"C++", "psd", "compute/include/nxr/signal/spectral.h"},
    {"C++", "pairFlow", "compute/include/nxr/spectral_geometry/flow_readout.h"},
    {"C++", "bandReadouts", "compute/include/nxr/spectral_geometry/source_flow.h"},
    {"TS CPU", "noiseCorrected / noiseThroughOperator", ""},
    {"WebGPU", "gatherPairs", ""},
    {"WebGPU", "edgeBilinear", ""},
    {"WebGPU", "DeviceCrossSource", ""},
    {"torch", "flow.source.lagged_pairs / mode_coefficients / real_pairs / remainder_applied / cell_coefficients", ""},
    {"torch", "flow.source.cortex_pairs", ""}}},
  {"L-M19", "registration of a subject to the template (vertex map R; tangent push; carry fields)", "map", 2, "anatomy",
   {"group", "geometry"},
   {"surface", "0", "any"}, {"surface", "0", "any"}, true, "",
   {{"cells", "exact for R", {{"resample_operator", "compute/include/nxr/anatomy/resample.h"}}}},
   {{"C++", "nearestVertices", "compute/include/nxr/geometry/surface_maps.h"},
    {"C++", "resample_operator", "compute/include/nxr/anatomy/resample.h"},
    {"C++", "carry", "compute/include/nxr/anatomy/resample.h"},
    {"C++", "registrationMatch", "compute/include/nxr/anatomy/connectome.h"},
    {"C++", "carryEnds", "compute/include/nxr/anatomy/connectome.h"},
    {"C++", "geometry.carry_ends", "pipelines/src/connectome_steps.cpp"},
    {"C++", "geometry.nearest_vertex", "pipelines/src/connectome_steps.cpp"},
    {"C++", "geometry.registration_match", "pipelines/src/connectome_steps.cpp"},
    {"C++", "carryAnatomical", "compute/include/nxr/geometry/frames.h"},
    {"C++", "transfer", "compute/include/nxr/grids/partition.h"},
    {"TS CPU", "registerFrame / registeredValues", ""},
    {"numpy", "register.sphere.registration / shepard_weights / hemispheres", ""},
    {"numpy", "register.vertices.register_values / register_phase / carry / nearest_vertices / in_gauge / to_anatomical", ""},
    {"numpy", "register.tangent.register_tangent / register_oneform / phase_flux / tangent_score", ""},
    {"numpy", "register.faces.face_carry / face_to_vertex / vertex_to_face", ""},
    {"numpy", "register.interpolation.interpolation / locate", ""},
    {"numpy", "register.entries.registration / register_field / register_phase", ""},
    {"numpy", "group.registration.register / registered / register_packed / correspondence", ""},
    {"numpy", "pipelines.register.build_registration / carry_of / register_field / register_points / add_interpolation", ""},
    {"numpy", "register.templateview.template_view", ""},
    {"numpy", "register.head.head_to_points", ""}}},
  {"L-M20", "parallel transport / carrying tangent vectors (vector heat; Levi-Civita between tile centres)", "map", 1, "geometry",
   {"flow", "exterior calculus"},
   {"surface", "0", "complex"}, {"surface", "0", "complex"}, true, "",
   {{"cells", "approximate (heat)", {{"vectorheat::parallel", "compute/include/nxr/geometry/transport.h"}}}},
   {{"C++", "vectorheat::parallel", "compute/include/nxr/geometry/transport.h"},
    {"C++", "transported", "compute/include/nxr/geometry/charts.h"},
    {"C++", "leviCivita", "compute/include/nxr/grids/dyadic.h"},
    {"C++", "carriedToCentre", "compute/include/nxr/grids/dyadic.h"},
    {"C++", "frameTransport", "compute/include/nxr/exterior_calculus/laplacians.h"},
    {"C++", "vectorheat::extendScalar", "compute/include/nxr/geometry/transport.h"},
    {"numpy", "geom.logmap.GeometryKit (lift, carry, turn, embed, disc, log map)", ""},
    {"C++", "geometry.parallel", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "geometry.extendScalar", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-M21", "log map / geodesic polar coordinates about a point", "map", 1, "geometry",
   {"flow", "exterior calculus"},
   {"surface", "any", "manifold"}, {"surface", "0", "complex"}, false, "",
   {{"cells", "approximate", {{"vectorheat::logMap", "compute/include/nxr/geometry/transport.h"}}}},
   {{"C++", "logMapChart", "compute/src/geometry/operation_implementations.cpp"},
    {"C++", "vectorheat::logMap", "compute/include/nxr/geometry/transport.h"},
    {"C++", "logMap", "compute/include/nxr/geometry/charts.h"},
    {"C++", "geometry_logMap", "bindings/python/src/geometry.cpp"},
    {"TS CPU", "logMap", ""},
    {"numpy", "geom.measure.geodesic_polar", ""},
    {"numpy", "geom.coords.two_pole_coords / meridian / iso_lines / level_paths / equator_coords", ""},
    {"C++", "geometry.logMap", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-M22", "conformal flattening (boundary-first flattening)", "map", 1, "geometry",
   {"flow", "exterior calculus"},
   {"surface", "any", "manifold"}, {"surface", "any", "manifold"}, false, "",
   {{"cells", "exact", {{"bff", "compute/include/nxr/geometry/parametrization.h"}}}},
   {{"C++", "bff", "compute/include/nxr/geometry/parametrization.h"},
    {"C++", "geometry.bff", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-M23", "point sampling and positions: channel and coil positions, fibre ends, coordinate transitions, topography interpolation, volume reads", "map", 2, "MEG and EEG",
   {"fibres"},
   {"any", "any", "manifold"}, {"points", "0", "vector3"}, true, "",
   {{"cells", "exact for its rule", {{"meeg.channel_positions", "pipelines/src/sensor_surface_steps.cpp"}}}},
   {{"C++", "channelPositions", "compute/include/nxr/meeg/sensors/channels.h"},
    {"C++", "meeg.channel_positions", "pipelines/src/sensor_surface_steps.cpp"},
    {"C++", "geometry.fiber_ends", "pipelines/src/connectome_steps.cpp"},
    {"C++", "equal_arc_points", "compute/include/nxr/geometry/polylines.h"},
    {"C++", "requireRotation", "compute/include/nxr/geometry/point_transform.h"},
    {"C++", "rotateValues", "compute/include/nxr/geometry/point_transform.h"},
    {"C++", "geometry.positions_transition", "pipelines/src/partition_steps.cpp"},
    {"C++", "positions_transition", "pipelines/definitions/positions_transition.yaml"},
    {"C++", "carryByTransition", "compute/src/geometry/operation_implementations.cpp"},
    {"C++", "sphericalSplineMatrix", "compute/include/nxr/meeg/sensors/spherical_spline.h"},
    {"C++", "sphericalSplineOperator", "compute/src/meeg/sensors/operation_implementations.cpp"},
    {"C++", "fitSphere", "compute/include/nxr/optimisation/sphere_fit.h"},
        {"C++", "sphereThroughPoints", "compute/src/geometry/operation_implementations.cpp"},
    {"C++", "tenFive", "compute/include/nxr/meeg/sensors/montage.h"},
    {"C++", "inionFromLandmarks", "compute/src/meeg/sensors/operation_implementations.cpp"},
    {"C++", "tenFivePositions", "compute/src/meeg/sensors/operation_implementations.cpp"},
    {"C++", "meeg.eeg_montage_1005", "pipelines/src/montage_steps.cpp"},
    {"C++", "meeg.inion_from_landmarks", "pipelines/src/montage_steps.cpp"},
    {"C++", "montage", "pipelines/definitions/montage.yaml"},
    {"WebGPU", "TopoGather", ""},
    {"WebGPU", "composeMaps", ""},
    {"WebGPU", "fibreGather / targetGather", ""}}},
  {"L-M24", "surrogates and null draws: circular shift, phase randomisation, lag-free draw, standing surrogate, shaped noise, time reversal", "map", 0, "statistics",
   {"nulls"},
   {"line", "0", "real"}, {"line", "0", "real"}, true, "",
   {{"cells", "exact", {{"circularShift", "compute/include/nxr/statistics/lag.h"}}},
    {"spectral", "exact", {{"statistics.lagfree", "pipelines/src/surrogate_steps.cpp"}}}},
   {{"C++", "circularShift", "compute/include/nxr/statistics/lag.h"},
    {"C++", "shapedNoiseBlock", "compute/include/nxr/statistics/lagfree.h"},
    {"C++", "lagfreeBlock", "compute/include/nxr/statistics/lagfree.h"},
    {"C++", "standingSurrogate", "compute/include/nxr/signal/complex_signal.h"},
    {"C++", "lagfreeSecondMomentDraw", "compute/include/nxr/statistics/lagfree.h"},
    {"C++", "zeroLagMixing", "compute/include/nxr/statistics/lagfree.h"},
    {"C++", "zero_lag_mixing", "compute/src/exterior_calculus/operation_implementations.cpp"},
    {"C++", "statistics.lagfree", "pipelines/src/surrogate_steps.cpp"},
    {"C++", "statistics.lagfree_mixing", "pipelines/src/surrogate_steps.cpp"},
    {"TS CPU", "phaseSurrogate", ""},
    {"numpy", "generate.time.reversible_surrogate / reversal_control / reverse", ""},
    {"torch", "spectral.poincare.random_phase_null / shift_null", ""}}},
  {"L-M25", "read a grid field at points: trilinear on a voxel grid (corners aligned, borders clamped); the volume reads of L-M23; also at points in millimetres through the voxel-to-mm map, with the gradient of the interpolant (sampleMillimetres, sampleWithGradient)", "map", 1, "grids and selections",
   {"anatomy", "MEG and EEG"},
   {"volume", "3", "any"}, {"any", "0", "any"}, true, "",
   {{"cells", "exact for trilinear interpolation, corners aligned: at the points of a points manifold or a surface (their positions in the volume's millimetres, through the inverse of its voxel-to-mm transform; or a field of positions in params.coordinates mm, voxel, or normalised [-1, 1] with x along the grid's last axis), or at the voxels of another volume through a stated affine map (target voxel to source voxel, params.affine); params.outside: clamp (the nearest voxel) or zero (a position outside [0, n - 1] on any axis reads 0, the patch read); cost 8 reads a point and channel, the volume read once", {}, "sample_at_points"}},
   {{"C++", "sample", "compute/include/nxr/geometry/lattice.h"},
    {"C++", "sampleMillimetres", "compute/include/nxr/geometry/lattice.h"},
    {"C++", "sampleWithGradient", "compute/include/nxr/geometry/lattice.h"},
    {"C++", "resample", "compute/include/nxr/geometry/lattice.h"},
    {"TSL", "sample_at_points", ""},
    {"torch", "torch.nn.functional.grid_sample (align_corners, border; the reconstruction network)", ""},
    {"WebGPU", "sampleVolume", ""},
    {"C++", "readAtPoints", "compute/include/nxr/exterior_calculus/lattice_conduction.h"},
    {"C++", "readOnLattice", "compute/src/exterior_calculus/operation_implementations.cpp"},
    {"C++", "readOnTetrahedra", "compute/src/exterior_calculus/operation_implementations.cpp"}}},
  {"L-M26", "triangulated lattice: the cells of a rectangle of vertices (two triangles a square) in coordinates u v; a parametric manifold gives them positions by formulas of u v", "manifold-op", 1, "geometry",
   {},
   {"any", "any", "any"}, {"surface", "0", "manifold"}, false, "",
   {{"cells", "exact", {{"triangulated_lattice", "compute/include/nxr/geometry/cell_domains.h"}}}},
   {{"C++", "triangulated_lattice", "compute/include/nxr/geometry/cell_domains.h"}}},
  {"L-M27", "icosahedral subdivision: the cells of an icosahedron split in four a stated number of times, on the unit sphere, in coordinates x y z; a parametric manifold gives them positions by formulas of x y z", "manifold-op", 1, "geometry",
   {},
   {"any", "any", "any"}, {"surface", "0", "manifold"}, false, "",
   {{"cells", "exact", {{"icosahedral_subdivision", "compute/include/nxr/geometry/cell_domains.h"}}}},
   {{"C++", "icosahedral_subdivision", "compute/include/nxr/geometry/cell_domains.h"}}},
  {"L-M28", "affine registration of a volume to a template volume (12 parameters; 1 - normalised cross-correlation at the template foreground, coarse-to-fine block means, a search over starts)", "map", 1, "geometry",
   {"anatomy"},
   {"volume", "3", "real"}, {"volume", "3", "operator"}, false, "",
   {{"cells", "a local optimum (Adam on the analytic gradient); the starts searched are stated options", {{"registerAffine", "compute/include/nxr/geometry/volume_registration.h"}}}},
   {{"C++", "registerAffine", "compute/include/nxr/geometry/volume_registration.h"},
    {"C++", "affineLossGradient", "compute/include/nxr/geometry/volume_registration.h"},
    {"C++", "registerVolumeAffine", "compute/src/geometry/volume_operation_implementations.cpp"},   // lane route-inputs-2
    {"C++", "geometry_registerAffine", "bindings/python/src/geometry.cpp"}}},
  {"L-M29", "self-intersections and crossings of surfaces: the faces that cross (detect), a step limited so that no crossing appears (the non-crossing barrier: conservative advancement of point-face and edge-edge pairs, per-vertex shares of the step), and the vertices moved apart by a gap (repair; a white and pial pair kept in order, the pial regrown from the white under the barrier, or a list of nested closed surfaces each with its own faces: repair_shells, and check_shells for their closedness, Betti numbers, crossings and exact least gaps)", "map", 1, "geometry",
   {"anatomy"},
   {"surface", "0", "manifold"}, {"surface", "0", "manifold"}, false, "",
   {{"cells", "exact detection of crossing faces; the barrier limits a step by conservative advancement of point-face and edge-edge pairs from a grid of swept boxes, each pair keeping a floor; the white and pial repair untangles the white (implicit umbrella smoothing of its crossing patch when averaging leaves crossings), regrows the pial from it and flows both back toward the inputs under the barrier; a list of nested shells is repaired to a gap from every vertex to the next shell's surface (an edge to an edge is measured exactly by the check, not guaranteed)", {{"repairWhitePial", "compute/include/nxr/geometry/surface_repair.h"}, {"repairShells", "compute/include/nxr/geometry/nested_shells.h"}}},
    {"cells", "the flow toward targets under the barrier (flowToward) as a described form: x the start positions and target the targets (vector fields on the surface's vertices, several surfaces as one mesh), the faces the surface's, the optional array surface (a label a vertex: the separation kept between surfaces only), every option stated (separation, share, least, reach, max_rounds, max_iterations, band, resolution, step_share, tolerance, move_tolerance, max_steps, stall_steps); the C++ engine runs flowToward in double, a GPU engine the same steps in float32 with its resolution raised to a few spacings of its coordinates", {{"flowToward", "compute/include/nxr/geometry/surface_barrier.h"}}, "barrier_flow"}},
   {{"C++", "selfIntersections", "compute/include/nxr/geometry/surface_measures.h"},
    {"C++", "repairShells", "compute/include/nxr/geometry/nested_shells.h"},
    {"C++", "checkShells", "compute/include/nxr/geometry/nested_shells.h"},
    {"C++", "leastDistance", "compute/include/nxr/geometry/nested_shells.h"},
    {"C++", "repair_shells", "session/src/makes.cpp"},
    {"C++", "check_shells", "session/src/makes.cpp"},
    {"C++", "removeSelfIntersections", "compute/include/nxr/geometry/surface_repair.h"},
    {"C++", "repairWhitePial", "compute/include/nxr/geometry/surface_repair.h"},
    {"C++", "limitStep", "compute/include/nxr/geometry/surface_barrier.h"},
    {"C++", "flowToward", "compute/include/nxr/geometry/surface_barrier.h"},
    {"TSL", "barrier_flow", ""},
    {"C++", "geometry_selfIntersections", "bindings/python/src/geometry.cpp"},
    {"C++", "geometry_removeSelfIntersections", "bindings/python/src/geometry.cpp"},
    {"C++", "geometry_repairWhitePial", "bindings/python/src/geometry.cpp"},
    {"C++", "keepFromCrossing", "compute/src/geometry/surface_operation_implementations.cpp"},
    {"C++", "crossingFaces", "compute/src/geometry/surface_operation_implementations.cpp"},
    {"C++", "geometry.surface_noncrossing", "pipelines/src/surface_fit_steps.cpp"},
    {"C++", "geometry.surface_crossings", "pipelines/src/surface_fit_steps.cpp"}}},
  {"L-M30", "a current dipole in an unbounded homogeneous medium: its potential phi = Q.d / (4 pi sigma |d|^3), its electric field E = -grad phi and the primary current's magnetic field B0 = mu_0 Q x d / (4 pi |d|^3), d = r - r0 (the free-space Green's function of the Laplacian applied to a dipole; Plonsey and Barr; Hamalainen et al. 1993); a named realisation of L-M17", "map", 1, "exterior calculus",
   {"MEG and EEG", "source imaging"},
   {"points", "0", "vector3"}, {"points", "0", "real"}, true, "L-M17",
   {{"cells", "exact (closed form)", {{"unboundedPotentialGain", "meeg/include/nxr/meeg/kernels/forward.h"}, {"unboundedFieldGain", "meeg/include/nxr/meeg/kernels/forward.h"}, {"primaryMagneticGain", "meeg/include/nxr/meeg/kernels/forward.h"}}, "dipole_unbounded"}},
   {{"C++", "unboundedPotentialGain", "meeg/include/nxr/meeg/kernels/forward.h"},
    {"C++", "unboundedFieldGain", "meeg/include/nxr/meeg/kernels/forward.h"},
    {"C++", "primaryMagneticGain", "meeg/include/nxr/meeg/kernels/forward.h"}}},
  {"L-M31", "Sarvas: the magnetic field of a current dipole in a conducting sphere, at any point outside it along any orientation, B = mu_0 / (4 pi F^2) (F Q x r0 - (Q x r0 . r) grad F) (Sarvas, Phys. Med. Biol. 32:11-22, 1987); in one sphere or in a sphere a channel (overlapping spheres: Huang, Mosher and Leahy 1999); a named realisation of L-M17", "map", 2, "MEG and EEG",
   {"source imaging"},
   {"points", "0", "vector3"}, {"points", "0", "real"}, true, "L-M17",
   {{"cells", "exact (closed form) for a spherically symmetric conductor", {{"sarvasPointGain", "meeg/include/nxr/meeg/kernels/forward.h"}, {"sarvasGain", "meeg/include/nxr/meeg/kernels/forward.h"}}, "sarvas"}},
   {{"C++", "sarvasPointGain", "meeg/include/nxr/meeg/kernels/forward.h"},
    {"C++", "sarvasGain", "meeg/include/nxr/meeg/kernels/forward.h"},
    {"C++", "meeg.spherical_head_model", "pipelines/src/meeg_steps.cpp"}}},
  {"L-M32", "the multi-shell sphere: the EEG potential of a current dipole in concentric shells of different conductivities as a series in Legendre polynomials with the coefficients f_n of the shells' transfer-matrix recursion (Zhang, Phys. Med. Biol. 40:335-349, 1995), and its Berg-Scherg equivalent of J dipoles in one shell (Berg and Scherg 1994); a named realisation of L-M17", "map", 2, "MEG and EEG",
   {"source imaging"},
   {"points", "0", "vector3"}, {"points", "0", "real"}, true, "L-M17",
   {{"cells", "exact up to the series' truncation (Series); the Berg-Scherg fit's residual (BergScherg)", {{"eegSphereGain", "meeg/include/nxr/meeg/kernels/forward.h"}, {"multiShellCoefficients", "meeg/include/nxr/meeg/kernels/forward.h"}, {"fitBergScherg", "meeg/include/nxr/meeg/kernels/forward.h"}}, "multishell_sphere"}},
   {{"C++", "eegSphereGain", "meeg/include/nxr/meeg/kernels/forward.h"},
    {"C++", "multiShellCoefficients", "meeg/include/nxr/meeg/kernels/forward.h"},
    {"C++", "fitBergScherg", "meeg/include/nxr/meeg/kernels/forward.h"},
    {"C++", "meeg.spherical_head_model", "pipelines/src/meeg_steps.cpp"}}},
  {"L-M33", "Biot-Savart for a general current: B = mu_0 curl (G * J), G = 1 / (4 pi |r|) the Laplace Green's function, as a convolution on a lattice (spectral form: the vector potential A = mu_0 G * J has the gain 1 / |2 pi k|^2 on the lattice's frequencies, free space by zero padding to twice the lattice, the kernel's own transform), then B = dA (L-D02 on the lattice: the flux of B through a face is the circulation of A round it); a named realisation of L-M17 (the composition L-E09 in free space, then L-D02)", "map", 1, "exterior calculus",
   {"MEG and EEG", "source imaging"},
   {"volume", "1", "real"}, {"volume", "2", "real"}, true, "L-M17",
   {{"spectral", "exact discrete convolution with the sampled kernel on twice the lattice (its mean over a cell at 0)", {{"freeSpacePotential", "compute/include/nxr/exterior_calculus/lattice_conduction.h"}, {"d1", "compute/include/nxr/exterior_calculus/lattice_conduction.h"}}, "biot_savart"}},
   {{"C++", "freeSpacePotential", "compute/include/nxr/exterior_calculus/lattice_conduction.h"},
    {"C++", "d1", "compute/include/nxr/exterior_calculus/lattice_conduction.h"},
    {"C++", "biotSavartOnLattice", "compute/src/exterior_calculus/operation_implementations.cpp"},
    {"C++", "depositElements", "compute/include/nxr/exterior_calculus/lattice_conduction.h"},
    {"C++", "fieldOfElements", "compute/include/nxr/exterior_calculus/volume_conduction.h"},
    {"C++", "unboundedCurrentElements", "compute/include/nxr/exterior_calculus/volume_conduction.h"},
    {"C++", "biotSavartOnTetrahedra", "compute/src/exterior_calculus/operation_implementations.cpp"}}},
  {"L-M34", "Geselowitz: the magnetic field of a primary current in a piecewise-constant conductor, B(r) = B0(r) - mu_0 / (4 pi) sum_j (sigma_inside - sigma_outside) oint_Sj phi n x grad_x (1 / |r - x|) dS, the primary field plus terms on every interface weighted by its conductivity jump (Geselowitz, Biophys. J. 10:46-53, 1970); a named realisation of L-M17", "map", 2, "MEG and EEG",
   {"source imaging"},
   {"points", "0", "vector3"}, {"points", "0", "real"}, true, "L-M17",
   {{"cells", "not yet realised", {}, "geselowitz"}},
   {}},
  {"L-M35", "fill of a closed surface on a lattice: each cube's fraction inside it (the dual of boundary of: the indicator's jump is the surface), by supersampled scanlines; nested surfaces give tissue fractions, the volume conductor's conductivities", "map", 1, "geometry",
   {"anatomy", "MEG and EEG"},
   {"surface", "2", "manifold"}, {"volume", "3", "real"}, false, "",
   {{"cells", "exact up to the supersampling (s^3 sub-points a cube)", {{"insideFractions", "compute/include/nxr/geometry/lattice_fill.h"}}},
    {"spectral", "exact within the lattice's band: the indicator's transform from the divergence theorem, i k . J(k) / (2 pi |k|^2) with J the transform of the surface measure n dA (L-B10), the volume at k = 0; the quadrature's and the gridding's error about 1e-4 of the peak", {{"spectrum", "compute/include/nxr/geometry/nonuniform_fourier.h"}, {"applyGain", "compute/include/nxr/geometry/lattice_spectrum.h"}}, "indicator_spectrum"}},
   {{"C++", "insideFractions", "compute/include/nxr/geometry/lattice_fill.h"},
    {"C++", "spectrum", "compute/include/nxr/geometry/nonuniform_fourier.h"},
    {"C++", "applyGain", "compute/include/nxr/geometry/lattice_spectrum.h"},
    {"C++", "insideFractionsOnLattice", "compute/src/geometry/operation_implementations.cpp"}}},
  {"L-ME01", "reduce a field over a selection's members (sum, mean, rule; levels; roll-up across levels or subjects)", "measure", 1, "grids and selections",
   {"measure"},
   {"any", "any", "any"}, {"points", "0", "measurements"}, true, "",
   {{"cells", "exact", {{"selection.reduce", "pipelines/src/measurement_nodes.cpp"}}},
    {"cells", "the minimum or the maximum of a field over ALL the cells of its manifold, one value a channel on a one-cell manifold (the form reduce, params.rule minimum or maximum; a NaN among the cells gives NaN; a complex field has no order); min-max rescaling (L-P09) is these two then an expression; cost one read of each value (a tree of partial results on a GPU)", {{"reduce_cells", "session/src/cpu_engine.cpp"}}, "reduce"}},
   {{"C++", "reduce_cells", "session/src/cpu_engine.cpp"},
    {"C++", "reduceOverPieces", "compute/src/grids/operation_implementations.cpp"},   // lane loop-wiring-2: over the pieces of a partition of a line (face reduce_over_pieces)
    {"C++", "reduce", "compute/include/nxr/grids/reduce.h"},
    {"C++", "merge", "compute/include/nxr/grids/reduce.h"},
    {"C++", "roll_up", "compute/include/nxr/grids/roll_up.h"},
    {"C++", "across", "compute/include/nxr/grids/roll_up.h"},
    {"C++", "roll_values", "compute/include/nxr/grids/roll_up.h"},
    {"C++", "reduce", "compute/include/nxr/grids/levels.h"},
    {"C++", "Level.reduce", "bindings/python/src/levels.cpp"},
    {"C++", "selection.reduce", "pipelines/src/measurement_nodes.cpp"},
    {"C++", "selection.reduce_members", "pipelines/src/measurement_nodes.cpp"},
    {"C++", "selection.roll_up", "pipelines/src/measurement_nodes.cpp"},
    {"C++", "measure", "pipelines/definitions/measure.yaml"},
    {"C++", "roll_up", "pipelines/definitions/roll_up.yaml"},
    {"C++", "statistics.reduce_statistic", "pipelines/src/measurement_nodes.cpp"},
    {"C++", "value", "compute/include/nxr/grids/measures.h"},
    {"C++", "derive", "compute/include/nxr/grids/measures.h"},
    {"C++", "derived_value", "compute/include/nxr/grids/measures.h"},
    {"C++", "shift_groups", "compute/include/nxr/grids/roll_up.h"},
    {"C++", "factor_groups", "compute/include/nxr/grids/roll_up.h"},
    {"C++", "fold_values", "compute/include/nxr/grids/roll_up.h"},
    {"C++", "across_values", "compute/include/nxr/grids/roll_up.h"},
    {"C++", "memberships", "compute/include/nxr/anatomy/connectome.h"},
    {"C++", "selection.cellquadrature", "pipelines/src/steps_patches.cpp"},
    {"C++", "cellquadrature", "pipelines/definitions/flow/cellquadrature.yaml"},
    {"C++", "query::point", "compute/include/nxr/geometry/geodesics.h"},
    {"C++", "line", "compute/include/nxr/geometry/geodesics.h"},
    {"C++", "area", "compute/include/nxr/geometry/geodesics.h"},
    {"TS CPU", "weightCounts / weighted / moments", ""},
    {"WebGPU", "reduce", ""},
    {"WebGPU", "GroupReduce", ""},
    {"WebGPU", "moments", ""},
    {"WebGPU", "blockSum", ""},
    {"torch", "measure.address.over / at / to_elements / labels_on / factor_on / points_in", ""},
    {"torch", "measure.entries.flux / circulation / occupancy / mean", ""},
    {"torch", "flow.reads.selection_rows", ""},
    {"C++", "select.reduce", "bindings/wasm/src/levels.cpp"}}},
  {"L-ME02", "robust level: median and MAD (and weighted median)", "measure", 0, "statistics",
   {},
   {"any", "any", "real"}, {"points", "0", "real"}, false, "",
   {{"cells", "exact", {{"median", "compute/include/nxr/statistics/events.h"}, {"mad", "compute/include/nxr/statistics/events.h"}}}},
   {{"C++", "median", "compute/include/nxr/statistics/events.h"},
    {"C++", "mad", "compute/include/nxr/statistics/events.h"},
    {"C++", "selection_median", "bindings/python/src/access.cpp"},
    {"C++", "selection_mad", "bindings/python/src/access.cpp"},
    {"TS CPU", "percentile", ""},
    {"WebGPU", "levels", ""},
    {"WebGPU", "weightedMedian", ""},
    {"WebGPU", "levelAt", ""}}},
  {"L-ME03", "summary statistics of values (mean, sd, percentiles, histograms, densities)", "measure", 0, "statistics",
   {},
   {"any", "any", "real"}, {"points", "0", "real"}, false, "",
   {{"cells", "exact", {{"statistics.summarize", "pipelines/src/registry.cpp"}}},
    {"spectral", "n.a.", {{"statistics.summarize", "pipelines/src/registry.cpp"}}}},
   {{"C++", "summarize", "compute/include/nxr/statistics/summarize.h"},
    {"C++", "summary", "compute/include/nxr/statistics/summary.h"},
    {"C++", "statistics.summarize", "pipelines/src/registry.cpp"},
    {"C++", "summarize", "pipelines/definitions/summarize.yaml"},
    {"C++", "logBinsFor", "compute/include/nxr/statistics/histogram.h"},
    {"C++", "binOf", "compute/include/nxr/statistics/histogram.h"},
    {"C++", "binnedPercentile", "compute/include/nxr/statistics/histogram.h"},
    {"C++", "binnedMedian", "compute/include/nxr/statistics/histogram.h"},
    {"C++", "binnedMad", "compute/include/nxr/statistics/histogram.h"},
    {"WebGPU", "GlobeDevice", ""},
    {"WebGPU", "DensityGpu (+ fixed.ts)", ""},
    {"WebGPU", "ColumnHistogram / ColumnTiles / ColumnCells", ""},
    {"torch", "measure.densities.* (histogram, joint, waveform_time, head_sphere, lambert, cell_tilt, mask_mean_tangent, source_pair, principal, ...)", ""}}},
  {"L-ME04", "cross-spectrum summed over a cell (constant-Q joint cells; coarser reads are sums): a band of bins, an event's chunks or time cells", "measure", 0, "signal processing",
   {"flow", "time-frequency"},
   {"product", "0", "complex"}, {"product", "0", "complex"}, true, "",
   {{"cells", "exact: the sums of the stored draws over the cell (a band's bins weighted by g^2, an event's chunks or the time cells of an analysis), read by region; never a dense cross-spectrum a bin",
     {{"reduceRest", "compute/include/nxr/exterior_calculus/product_fields.h"}, {"factoredField", "compute/include/nxr/exterior_calculus/product_fields.h"}}}},
   {{"C++", "crossSpectrumOverCell", "compute/src/exterior_calculus/operation_implementations.cpp"},   // lane loop-wiring-2: on the generic route (face cross_spectrum_band)
    {"C++", "welchCrossOfPieces", "compute/src/signal/operation_implementations.cpp"},   // lane loop-wiring-2: Welch per band over the pieces of a partition (face welch_cross_spectrum)
    {"C++", "welchCrossFinish", "compute/src/signal/operation_implementations.cpp"},   // lane loop-wiring-2: its finish
    {"C++", "reduceRest", "compute/include/nxr/exterior_calculus/product_fields.h"},
    {"C++", "factoredField", "compute/include/nxr/exterior_calculus/product_fields.h"}}},
  {"L-ME06", "band power over a cell (diagonal of L-ME04) and power per mode / spatial spectrum", "measure", 0, "signal processing",
   {"flow", "time-frequency"},
   {"product", "0", "complex"}, {"product", "0", "real"}, false, "",
   {{"cells", "exact", {{"scalogram", "compute/include/nxr/signal/band_energy.h"}, {"energies", "compute/include/nxr/signal/band_energy.h"}, {"memberTotals", "compute/include/nxr/signal/band_energy.h"}, {"scaleEnergy", "compute/include/nxr/signal/band_energy.h"}, {"memberEnergy", "compute/include/nxr/signal/band_energy.h"}}},
    {"spectral", "exact", {{"modePower", "compute/include/nxr/signal/mode_power.h"}}}},
   {{"C++", "scalogram", "compute/include/nxr/signal/band_energy.h"},
    {"C++", "energies", "compute/include/nxr/signal/band_energy.h"},
    {"C++", "memberTotals", "compute/include/nxr/signal/band_energy.h"},
    {"C++", "scaleEnergy", "compute/include/nxr/signal/band_energy.h"},
    {"C++", "memberEnergy", "compute/include/nxr/signal/band_energy.h"},
    {"C++", "modePower", "compute/include/nxr/signal/mode_power.h"},
    {"C++", "welchPowerOfPieces", "compute/src/signal/operation_implementations.cpp"},   // lane loop-wiring-2: Welch over the pieces of a partition (face welch_psd)
    {"C++", "welchPowerFinish", "compute/src/signal/operation_implementations.cpp"},   // lane loop-wiring-2: its finish, the summed power over the summed segments
    {"C++", "powerOnModes", "compute/src/spectral_geometry/operation_implementations.cpp"},
    {"C++", "bandMoments", "compute/include/nxr/signal/band_energy.h"},
    {"C++", "bandPower", "compute/include/nxr/signal/band_energy.h"},
    {"C++", "hodgepower", "pipelines/definitions/meeg/hodgepower.yaml"},
    {"C++", "spectral.source_planes", "pipelines/src/quadrature_steps.cpp"},
    {"C++", "spectral.speed_spectrum", "pipelines/src/meeg_steps.cpp"},
    {"C++", "speedspectrum", "pipelines/definitions/flow/speedspectrum.yaml"},
    {"C++", "speedspectrum::compute", "compute/include/nxr/signal/speedspectrum.h"},
    {"C++", "speedSpectrumOfModes", "compute/src/signal/operation_implementations.cpp"},   // lane route-products-2: the speed spectrum run as a step
    {"C++", "quadraturePlanesOfBands", "compute/src/grids/operation_implementations.cpp"},   // lane route-products-2: the quadrature planes of a map's bands, run as a step
    {"TS CPU", "flowEnergy", ""},
    {"TS CPU", "scaleEnergies / currentFloor", ""},
    {"TS CPU", "jointPower", ""},
    {"WebGPU", "ModePower", ""},
    {"numpy", "eigen.coefficients.gamma_share / gamma_bins", ""},
    {"numpy", "eigen.spectra.map_spectrum / sorted_modes / wavelengths", ""},
    {"numpy", "pipelines.band_regions.band_kernels / band_regions / band_pairs", ""},
    {"torch", "measure.scalars.band_power / map_stats / analytic_bands / band_pieces / leaf_operator", ""},
    {"torch", "spectral.joint.joint_power", ""}}},
  {"L-ME07", "bispectrum / bicoherence of atom triples", "measure", 0, "signal processing",
   {"flow", "time-frequency"},
   {"line", "0", "complex"}, {"product", "0", "complex"}, false, "",
   {{"cells", "exact", {{"atomTriples", "compute/include/nxr/signal/bispectrum.h"}, {"atomBispectrum", "compute/include/nxr/signal/bispectrum.h"}}},
    {"spectral", "n.a.", {{"spectral.bispectrum", "pipelines/src/bispectrum_steps.cpp"}}}},
   {{"C++", "atomTriples", "compute/include/nxr/signal/bispectrum.h"},
    {"C++", "atomBispectrum", "compute/include/nxr/signal/bispectrum.h"},
    {"C++", "bandTripleBispectrum", "compute/include/nxr/signal/bispectrum.h"},
    {"C++", "spectral.bispectrum", "pipelines/src/bispectrum_steps.cpp"},
    {"C++", "sensor_bispectrum", "pipelines/definitions/flow/sensor_bispectrum.yaml"}}},
  {"L-ME08", "lag measures: phase slope index, cross-correlation, lagged share, lag statistics", "measure", 0, "signal processing",
   {"flow", "time-frequency"},
   {"product", "0", "complex"}, {"product", "0", "real"}, false, "",
   {{"cells", "exact", {{"phaseSlope", "compute/include/nxr/signal/crossspectral.h"}, {"phase_slope_index", "compute/include/nxr/signal/crossspectral.h"}}},
    {"spectral", "exact", {{"xcorr", "compute/include/nxr/signal/correlation.h"}}}},
   {{"C++", "phaseSlope", "compute/include/nxr/signal/crossspectral.h"},
    {"C++", "phase_slope_index", "compute/include/nxr/signal/crossspectral.h"},
    {"C++", "xcorr", "compute/include/nxr/signal/correlation.h"},
    {"C++", "lagStatistics", "compute/include/nxr/statistics/lag.h"},
    {"C++", "statistics.lagfree_pairs", "pipelines/src/verb_steps.cpp"},
    {"C++", "surrogate_lagfree_pairs", "pipelines/definitions/bursts/surrogate_lagfree_pairs.yaml"},
    {"C++", "impropriety", "compute/include/nxr/signal/complex_signal.h"},
    {"TS CPU", "imaginaryCoherency", ""}}},
  {"L-ME09", "flow read of the cells: net flow, divergence/curl, speeds, spatial bands read from summed coefficients", "measure", 3, "flow",
   {},
   {"line", "0", "complex"}, {"points", "0", "measurements"}, false, "",
   {{"cells", "exact", {{"flowReadout", "compute/include/nxr/spectral_geometry/opticalflow.h"}}}},
   {{"C++", "flowReadout", "compute/include/nxr/spectral_geometry/opticalflow.h"},
    {"C++", "spectral.cortical_flow", "pipelines/src/source_flow_steps.cpp"},
    {"C++", "spectral.spectral_flow", "pipelines/src/sensor_flow_steps.cpp"},
    {"C++", "flowAcrossFrequencies", "compute/include/nxr/spectral_geometry/flow_across_frequencies.h"},
    {"C++", "spectral.flow_across_frequencies", "pipelines/src/bispectrum_steps.cpp"},
    {"C++", "sensor_flow_across_frequencies", "pipelines/definitions/flow/sensor_flow_across_frequencies.yaml"},
    {"C++", "weightedPhaseGradient", "compute/include/nxr/grids/phase_gradient.h"},
    {"C++", "phaseSums", "compute/include/nxr/grids/phase_gradient.h"},
    {"C++", "phaseReadout", "compute/include/nxr/grids/phase_gradient.h"},
    {"C++", "crossings", "compute/include/nxr/geometry/track_crossings.h"},
    {"C++", "poolSenses", "compute/include/nxr/geometry/track_crossings.h"},
    {"C++", "repeat", "compute/include/nxr/geometry/track_crossings.h"},
    {"C++", "selection.tile_crossings", "pipelines/src/crossings_steps.cpp"},
    {"C++", "centres", "compute/include/nxr/grids/extent.h"},
    {"C++", "pathLength", "compute/include/nxr/grids/extent.h"},
    {"WebGPU", "flowOperators", ""},
    {"WebGPU", "summedGraph / vertexMapsGraph", ""},
    {"WebGPU", "readOutGraph / readOutOf", ""},
    {"WebGPU", "speedsGraph", ""},
    {"WebGPU", "spatialBandsGraph / cellReaders", ""},
    {"WebGPU", "cellsGraphs / cellsOf / turnsOf", ""},
    {"torch", "flow.reads.mode_reads / cell_flow / summed", ""},
    {"torch", "flow.reads.read_out / flow_forms / speeds / cell_omega / spatial_bands / band_wavelengths / vertex_maps / burst_read", ""},
    {"torch", "flow.spacetime.spatial_cells / cell_readers / fibre_readers", ""},
    {"torch", "flow.operators.flow_operators / FlowOperators", ""},
    {"torch", "flow.links.flow_vectors / winding_inputs / zero_points / winding_points", ""},
    {"torch", "measure.integrals.flux / circulation / face_field / vertex_area", ""},
    {"torch", "measure.vectors.Pooling / levi_civita / lc_resultant / vector_stats", ""}}},
  {"L-ME10", "covariance, correlation, noise covariance", "measure", 0, "statistics",
   {},
   {"product", "0", "real"}, {"product", "0", "real"}, false, "",
   {{"cells", "exact", {{"statistics.cov", "pipelines/src/fingerprint_steps.cpp"}}}},
   {{"C++", "cov", "compute/include/nxr/statistics/covariance.h"},
    {"C++", "secondMoment", "compute/src/statistics/operation_implementations.cpp"},   // lane grid-loop: the summed second moment over the pieces of a partition
    {"C++", "covarianceOfPieces", "compute/src/statistics/operation_implementations.cpp"},   // lane loop-wiring-2: over the pieces of a partition (face covariance)
    {"C++", "covarianceFinish", "compute/src/statistics/operation_implementations.cpp"},   // lane loop-wiring-2: its finish, the mean removed from the summed sums
    {"C++", "correlation", "compute/include/nxr/statistics/covariance.h"},
    {"C++", "correlation_of_covariance", "compute/src/statistics/operation_implementations.cpp"},
    {"C++", "statistics.correlation", "pipelines/src/fingerprint_steps.cpp"},
    {"C++", "statistics.cov", "pipelines/src/fingerprint_steps.cpp"},
    {"C++", "meeg.noise_covariance", "pipelines/src/meeg_steps.cpp"},
    {"C++", "noisecov", "pipelines/definitions/meeg/noisecov.yaml"},
    {"C++", "statistics.estimate", "pipelines/src/measurement_nodes.cpp"},
    {"WebGPU", "EnvCorr", ""}}},
  {"L-ME11", "fibre connectome: end counts, partition counts, tile network, lengths, gating, pruning, hop smoothing", "measure", 3, "fibres",
   {"connectome"},
   {"line", "0", "manifold"}, {"product", "0", "real"}, false, "",
   {{"cells", "exact", {{"geometry.partition_counts", "pipelines/src/connectome_steps.cpp"}}}},
   {{"C++", "partitionCounts", "compute/include/nxr/anatomy/connectome.h"},
    {"C++", "endConnectome", "compute/include/nxr/anatomy/connectome.h"},
    {"C++", "fiberEnds", "compute/include/nxr/anatomy/connectome.h"},
    {"C++", "withinGate", "compute/include/nxr/anatomy/connectome.h"},
    {"C++", "smoothMemberships", "compute/include/nxr/anatomy/connectome.h"},
    {"C++", "largestComponent", "compute/include/nxr/anatomy/connectome.h"},
    {"C++", "geometry.end_connectome", "pipelines/src/connectome_steps.cpp"},
    {"C++", "geometry.partition_counts", "pipelines/src/connectome_steps.cpp"},
    {"C++", "connectome", "pipelines/definitions/connectome.yaml"},
    {"C++", "connectome_vertices", "pipelines/definitions/connectome_vertices.yaml"},
    {"C++", "connectome_template", "pipelines/definitions/pending/connectome_template.yaml"},
    {"C++", "geometry.tile_pairs", "pipelines/src/connectome_flow_steps.cpp"},
    {"C++", "tile_network", "pipelines/definitions/flow/tile_network.yaml"},
    {"C++", "geometry.fiber_lengths", "pipelines/src/connectome_flow_steps.cpp"},
    {"C++", "fiberLengths", "compute/include/nxr/spectral_geometry/tile_network.h"},
    {"C++", "strongestDestination", "compute/include/nxr/anatomy/connectome.h"},
    {"C++", "pruneBelow", "compute/include/nxr/anatomy/connectome.h"},
    {"C++", "geometry.prune_below", "pipelines/src/connectome_steps.cpp"},
    {"C++", "geometry.end_gate", "pipelines/src/connectome_steps.cpp"},
    {"C++", "connectionWeights", "compute/include/nxr/anatomy/connectome.h"},
    {"C++", "geometry.connection_weights", "pipelines/src/connectome_steps.cpp"},
    {"C++", "smoothingOperator", "compute/include/nxr/anatomy/connectome.h"},
    {"C++", "geometry.smooth_memberships", "pipelines/src/connectome_steps.cpp"},
    {"C++", "tilePairs", "compute/include/nxr/spectral_geometry/tile_network.h"},
    {"C++", "connectome_flow", "pipelines/definitions/flow/connectome_flow.yaml"},
    {"C++", "statistics.connectomeFeature", "pipelines/src/fingerprint_steps.cpp"},
    {"none", "pipelines.tile_connectome.run", ""}}},
  {"L-ME12", "aperiodic (1/f) fit of a spectrum", "measure", 0, "signal processing",
   {},
   {"line", "0", "real"}, {"points", "0", "real"}, false, "",
   {{"cells", "to tolerance", {{"fitAperiodic", "compute/include/nxr/signal/aperiodic.h"}, {"evaluateAperiodic", "compute/include/nxr/signal/aperiodic.h"}}},
    {"spectral", "n.a.", {{"statistics.aperiodic_fit", "pipelines/src/sensor_flow_steps.cpp"}}}},
   {{"C++", "fitAperiodic", "compute/include/nxr/signal/aperiodic.h"},
    {"C++", "evaluateAperiodic", "compute/include/nxr/signal/aperiodic.h"},
    {"C++", "aperiodic_fit", "compute/src/signal/operation_implementations.cpp"},
    {"C++", "statistics.aperiodic_fit", "pipelines/src/sensor_flow_steps.cpp"},
    {"TS CPU", "fitAperiodic / splitGains / binPower", ""},
    {"numpy", "spectral.aperiodic.fit / evaluate / gains", ""}}},
  {"L-ME13", "geodesic distance from sources (heat method, exact polyhedral, Varadhan)", "measure", 1, "geometry",
   {"distances"},
   {"any", "0", "selection"}, {"any", "0", "real"}, false, "",
   {{"cells", "heat: approximate (first order in the edge length at t = h^2), on any complex with d0, the 0- and 1-form stars and a gradient on its top cells "
              "(triangles, tetrahedra, prisms, the cubes of a lattice in a mask); MMP: exact on a surface",
     {{"Solver", "compute/include/nxr/geometry/heat_distance.h"}, {"heat", "compute/include/nxr/geometry/geodesics.h"}}}},
   {{"C++", "Solver", "compute/include/nxr/geometry/heat_distance.h"},
    {"C++", "fromSurface", "compute/include/nxr/geometry/heat_distance.h"},
    {"C++", "fromVolume", "compute/include/nxr/exterior_calculus/volume_heat_distance.h"},
    {"C++", "fromLattice", "compute/include/nxr/geometry/heat_distance.h"},
    {"C++", "heat", "compute/include/nxr/geometry/geodesics.h"},
    {"C++", "heatDistance", "compute/include/nxr/geometry/charts.h"},
    {"C++", "heatDistanceSet", "compute/include/nxr/geometry/charts.h"},
    {"C++", "geometry_heat", "bindings/python/src/geometry.cpp"},
    {"C++", "exactDistance", "compute/include/nxr/geometry/geodesics.h"},
    {"C++", "exactFromPoint", "compute/include/nxr/geometry/geodesics.h"},
    {"TS CPU", "distance / spectralDistance / distanceSet", ""},
    {"WebGPU", "VortexCore", ""},
    {"numpy", "geom.measure.heatDistance / heatDistanceEach", ""},
    {"C++", "geometry.heat", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "geometry.exactDistance", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "geometry.exactFromPoint", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-ME14", "signed distance to curves and centre of a vertex set (signed heat)", "measure", 1, "geometry",
   {"distances"},
   {"surface", "0", "selection"}, {"surface", "0", "real"}, false, "",
   {{"cells", "approximate", {{"signedHeat", "compute/include/nxr/geometry/geodesics.h"}}}},
   {{"C++", "signedHeat", "compute/include/nxr/geometry/geodesics.h"},
    {"TS CPU", "signedHeat steps (curveNormals, faceDirection)", ""},
    {"numpy", "geom.measure.signedHeatDistance", ""},
    {"C++", "geometry.signedHeat", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "geometry.findCenter", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-ME18", "closest point on a surface: for each point its nearest point on a triangulated surface and the distance; the signed distance of a closed surface at the voxels of a lattice (signedDistanceGrid)", "measure", 1, "geometry",
   {"distances", "anatomy"},
   {"points", "0", "any"}, {"points", "0", "real"}, false, "",
   {{"cells", "exact (the nearest point of each triangle)", {{"closestPoints", "compute/include/nxr/geometry/surface_measures.h"}}}},
   {{"C++", "closestPoints", "compute/include/nxr/geometry/surface_measures.h"},
    {"C++", "surfaceDistance", "compute/include/nxr/geometry/surface_measures.h"},
    {"C++", "thickness", "compute/include/nxr/geometry/surface_measures.h"},
    {"C++", "outside", "compute/include/nxr/geometry/surface_measures.h"},
    {"C++", "signedDistanceGrid", "compute/include/nxr/geometry/surface_measures.h"},
    {"C++", "geometry_signedDistanceGrid", "bindings/python/src/geometry.cpp"},
    {"C++", "geometry_closestPoints", "bindings/python/src/geometry.cpp"},
    {"C++", "geometry_thickness", "bindings/python/src/geometry.cpp"}}},
  {"L-ME19", "Betti numbers of a cell complex by rank (homology over the field with two elements, from the boundary maps): components, independent cycles, cavities; also on arrays (the faces of a mesh, a voxel mask), with the vertices in no face found (verticesInNoFace)", "measure", 1, "geometry",
   {},
   {"any", "any", "any"}, {"points", "0", "integer"}, false, "",
   {{"cells", "exact (over GF(2), equal to the rational numbers when the homology has no 2-torsion): sparse elimination of the boundary maps, fast paths for points, products of paths and circles, graphs, triangle meshes and voxel sets",
     {{"bettiFromBoundaries", "compute/include/nxr/geometry/homology.h"}, {"bettiOfTriangleMesh", "compute/include/nxr/geometry/homology.h"},
      {"bettiOfGraph", "compute/include/nxr/geometry/homology.h"}, {"kunneth", "compute/include/nxr/core/kunneth.h"},
      {"bettiOfVoxelMask", "compute/include/nxr/geometry/homology.h"}, {"bettiOfTopology", "compute/include/nxr/geometry/homology.h"},
      {"appendMaskAbove", "compute/include/nxr/geometry/homology.h"}}}},
   {{"C++", "bettiFromBoundaries", "compute/include/nxr/geometry/homology.h"},
    {"C++", "bettiOfTriangleMesh", "compute/include/nxr/geometry/homology.h"},
    {"C++", "bettiOfGraph", "compute/include/nxr/geometry/homology.h"},
    {"C++", "kunneth", "compute/include/nxr/core/kunneth.h"},
    {"C++", "bettiOfVoxelMask", "compute/include/nxr/geometry/homology.h"},
    {"C++", "verticesInNoFace", "compute/include/nxr/geometry/homology.h"},
    {"C++", "bettiOfTopology", "compute/include/nxr/geometry/homology.h"},
    {"C++", "appendMaskAbove", "compute/include/nxr/geometry/homology.h"},
    {"C++", "bettiOfManifold", "compute/src/geometry/homology_operation_implementations.cpp"},    // lane route-inputs-2
    {"C++", "bettiOfMaskAbove", "compute/src/geometry/homology_operation_implementations.cpp"},   // lane route-inputs-2
    {"C++", "betti_of", "io/src/manifold_homology.cpp"},
    {"C++", "betti_of_mask", "io/src/manifold_homology.cpp"},
    {"C++", "geometry_bettiOfTriangleMesh", "bindings/python/src/geometry.cpp"},
    {"C++", "geometry_bettiOfVoxelMask", "bindings/python/src/geometry.cpp"}}},
  {"L-ME20", "width of a sheet at its position from its mass at one fixed scale (the largest eigenvalue of the Hessian of a Gaussian over the contrast, through the table of the mass of a blurred box)", "measure", 3, "events",
   {},
   {"volume", "0", "real"}, {"volume", "0", "real"}, false, "",
   {{"cells", "exact to the table's points", {{"sheetWidth", "compute/include/nxr/geometry/lattice_sheets.h"}}},
    {"spectral", "exact", {{"sheetWidth", "compute/include/nxr/geometry/lattice_sheets.h"}}}},
   {{"C++", "sheetWidth", "compute/include/nxr/geometry/lattice_sheets.h"},
    {"C++", "sheetWidthAtPosition", "compute/src/geometry/operation_implementations.cpp"},
    {"C++", "geometry.lattice_sheet_width", "pipelines/src/lattice_steps.cpp"},
    {"numpy", "mass_lookup / the width at the reference scale (the gap-width study)", ""}}},
  {"L-S01", "threshold with hysteresis in time -> spans (merge, keep, stages)", "select", 3, "events",
   {"time-frequency"},
   {"line", "0", "real"}, {"line", "0", "selection"}, false, "",
   {{"cells", "exact", {{"crossings", "compute/include/nxr/statistics/events.h"}, {"mergeSpans", "compute/include/nxr/statistics/events.h"}, {"keepSpans", "compute/include/nxr/statistics/events.h"}, {"halfWaves", "compute/include/nxr/statistics/events.h"}}}},
   {{"C++", "crossings", "compute/include/nxr/statistics/events.h"},
    {"C++", "mergeSpans", "compute/include/nxr/statistics/events.h"},
    {"C++", "keepSpans", "compute/include/nxr/statistics/events.h"},
    {"C++", "halfWaves", "compute/include/nxr/statistics/events.h"},
    {"C++", "selection_crossings", "bindings/python/src/access.cpp"},
    {"C++", "selection_mergeSpans", "bindings/python/src/access.cpp"},
    {"C++", "selection_keepSpans", "bindings/python/src/access.cpp"},
    {"C++", "selection.events.spans", "pipelines/src/select_nodes.cpp"},
    {"C++", "selection_stagesOf", "bindings/python/src/access.cpp"},
    {"WebGPU", "DeviceGate", ""}}},
  {"L-S02", "connected supra-threshold regions on a surface or graph (patches, cores, hysteresis regions)", "select", 1, "geometry",
   {"select"},
   {"surface", "0", "real"}, {"surface", "0", "selection"}, false, "",
   {{"cells", "exact", {{"detectRegions", "compute/include/nxr/geometry/regions.h"}}}},
   {{"C++", "detectRegions", "compute/include/nxr/geometry/regions.h"},
    {"C++", "windowRegions", "compute/include/nxr/grids/extent.h"},
    {"C++", "selection.events.patches", "pipelines/src/select_nodes.cpp"},
    {"C++", "selection.events.regions", "pipelines/src/select_nodes.cpp"},
    {"C++", "selection.patch_summaries", "pipelines/src/steps_patches.cpp"},
    {"C++", "patches", "pipelines/definitions/patches.yaml"},
    {"C++", "spatial_events", "pipelines/definitions/bursts/spatial_events.yaml"},
    {"C++", "spatial_events_outside", "pipelines/definitions/bursts/spatial_events_outside.yaml"},
    {"C++", "spatial_threshold", "pipelines/definitions/bursts/spatial_threshold.yaml"},
    {"C++", "corePatches", "compute/include/nxr/geometry/cores.h"},
    {"C++", "selection.events.cores", "pipelines/src/select_nodes.cpp"},
    {"C++", "vortex_core_threshold", "pipelines/definitions/flow/vortex_core_threshold.yaml"},
    {"C++", "vortex_cores", "pipelines/definitions/flow/vortex_cores.yaml"},
    {"C++", "surrogate_lagfree_vortex", "pipelines/definitions/flow/surrogate_lagfree_vortex.yaml"},
    {"C++", "surrogate_lagfree_spatial_events", "pipelines/definitions/bursts/surrogate_lagfree_spatial_events.yaml"},
    {"C++", "spatial_baseline", "pipelines/definitions/bursts/spatial_baseline.yaml"},
    {"TS CPU", "bandRegion / edgeRegion", ""}}},
  {"L-S04", "grid of a manifold: time grid, constant-Q partition, dyadic surface tiles, products, level complexes, addresses, tile adjacency", "select", 1, "grids and selections",
   {},
   {"any", "any", "manifold"}, {"any", "any", "selection"}, false, "",
   {{"cells", "exact", {{"session::grid_of", "session/src/grid_of.cpp"}}}},
   {{"C++", "constant_q", "compute/include/nxr/grids/partition.h"},
    {"C++", "constant_q_design", "compute/include/nxr/grids/partition.h"},
    {"C++", "time_grid", "compute/include/nxr/grids/partition.h"},
    {"C++", "time_rule", "compute/include/nxr/grids/partition.h"},
    {"C++", "grid.time_grid", "pipelines/src/select_nodes.cpp"},
    {"C++", "select_time_grid", "pipelines/definitions/select_time_grid.yaml"},
    {"C++", "dyadic", "compute/include/nxr/grids/partition.h"},
    {"C++", "grid.dyadic_surface", "pipelines/src/select_nodes.cpp"},
    {"C++", "select_dyadic_surface", "pipelines/definitions/select_dyadic_surface.yaml"},
    {"C++", "surfaceLadder", "compute/include/nxr/grids/dyadic.h"},
    {"C++", "subjectTree", "compute/include/nxr/grids/dyadic.h"},
    {"C++", "groupTreeFor", "compute/include/nxr/grids/dyadic.h"},
    {"C++", "grid_subjectTree", "bindings/python/src/levels.cpp"},
    {"C++", "levelComplex", "compute/include/nxr/grids/levels.h"},
    {"C++", "vertexLevel", "compute/include/nxr/grids/levels.h"},
    {"C++", "dyadicLevel", "compute/include/nxr/grids/levels.h"},
    {"C++", "lineLevel", "compute/include/nxr/grids/levels.h"},
    {"C++", "grid.level_complex", "pipelines/src/level_steps.cpp"},
    {"C++", "grid_levelComplex", "bindings/python/src/levels.cpp"},
    {"C++", "level_complex", "pipelines/definitions/level_complex.yaml"},
    {"C++", "productLevel", "compute/include/nxr/grids/levels.h"},
    {"C++", "productOperators", "compute/include/nxr/grids/levels.h"},
    {"C++", "grid.product", "pipelines/src/select_nodes.cpp"},
    {"C++", "select_product", "pipelines/definitions/select_product.yaml"},
    {"C++", "support_of", "compute/include/nxr/grids/addresses.h"},
    {"C++", "address_on_line", "compute/include/nxr/grids/addresses.h"},
    {"C++", "dyadic_address", "compute/include/nxr/grids/addresses.h"},
    {"C++", "timeLevelOfBand", "compute/include/nxr/grids/addresses.h"},
    {"C++", "space_level_of_band", "compute/include/nxr/grids/addresses.h"},
    {"C++", "duration", "compute/include/nxr/grids/addresses.h"},
    {"C++", "diameter", "compute/include/nxr/grids/addresses.h"},
    {"C++", "area", "compute/include/nxr/grids/addresses.h"},
    {"C++", "wavelength", "compute/include/nxr/grids/addresses.h"},
    {"C++", "weylLevels", "compute/include/nxr/grids/grid.h"},
    {"C++", "tileCentres", "compute/include/nxr/grids/dyadic.h"},
    {"C++", "tileAdjacency", "compute/include/nxr/grids/dyadic.h"},
    {"C++", "spaceTimePairs", "compute/include/nxr/grids/extent.h"},
    {"C++", "session::grid_of", "session/src/grid_of.cpp"},
    {"TS CPU", "JointIndex", ""},
    {"TS CPU", "timeLevels / speedBands", ""},
    {"numpy", "select.tiling / time_ladder / surface_ladder", ""},
    {"numpy", "geom.ladder.tile_centres / component_mesh / vertex_areas", ""},
    {"numpy", "geom.trees.levels / subject_tree / Template", ""},
    {"C++", "select.levelComplex", "bindings/wasm/src/levels.cpp"}}},
  {"L-S05", "selection makers and resolution (point, span, distance ball, band set, kernel set, elements, subjects, good channels)", "select", 1, "grids and selections",
   {},
   {"any", "any", "any"}, {"any", "any", "selection"}, false, "",
   {{"cells", "exact", {{"point", "compute/include/nxr/grids/selection.h"}, {"span", "compute/include/nxr/grids/selection.h"}, {"span_about", "compute/include/nxr/grids/selection.h"}, {"distance", "compute/include/nxr/grids/selection.h"}, {"indices", "compute/include/nxr/grids/selection.h"}, {"set", "compute/include/nxr/grids/selection.h"}, {"tiled", "compute/include/nxr/grids/selection.h"}}},
    {"cells", "exact: a field thresholded into a selection, s(c) = 1[f(c) in A], A an interval [low, high) or a set of codes", {{"Pointwise", "session/src/cpu_engine.cpp"}}, "threshold"},
    {"spectral", "exact", {{"grid.bands", "pipelines/src/select_nodes.cpp"}, {"selection.kernels", "pipelines/src/select_nodes.cpp"}}}},
   {{"C++", "Pointwise", "session/src/cpu_engine.cpp"},
    {"C++", "point", "compute/include/nxr/grids/selection.h"},
    {"C++", "span", "compute/include/nxr/grids/selection.h"},
    {"C++", "span_about", "compute/include/nxr/grids/selection.h"},
    {"C++", "distance", "compute/include/nxr/grids/selection.h"},
    {"C++", "within_product_distance", "compute/include/nxr/grids/product_distance.h"},
    {"C++", "indices", "compute/include/nxr/grids/selection.h"},
    {"C++", "set", "compute/include/nxr/grids/selection.h"},
    {"C++", "tiled", "compute/include/nxr/grids/selection.h"},
    {"C++", "resolve", "compute/include/nxr/grids/resolved.h"},
    {"C++", "resolve_rule", "compute/include/nxr/grids/resolved.h"},
    {"C++", "resolve_elements", "compute/include/nxr/grids/resolved.h"},
    {"C++", "resolve_member_of", "compute/include/nxr/grids/resolved.h"},
    {"C++", "resolve_intervals", "compute/include/nxr/grids/resolved.h"},
    {"C++", "intervals_of", "compute/include/nxr/grids/resolved.h"},
    {"C++", "elements_of", "compute/include/nxr/grids/resolved.h"},
    {"C++", "member_of_from", "compute/include/nxr/grids/resolved.h"},
    {"C++", "selection_resolve_rule", "bindings/python/src/selection.cpp"},
    {"C++", "selection_resolve_intervals", "bindings/python/src/selection.cpp"},
    {"C++", "selection_resolve_elements", "bindings/python/src/selection.cpp"},
    {"C++", "selection_resolve_member_of_elements", "bindings/python/src/selection.cpp"},
    {"C++", "selection_resolve_product", "bindings/python/src/selection.cpp"},
    {"C++", "selection_resolve_distances", "bindings/python/src/selection.cpp"},
    {"C++", "resolve_distance", "compute/include/nxr/grids/selection.h"},
    {"C++", "bands_by_frequency", "compute/include/nxr/grids/bands.h"},
    {"C++", "bands_by_eigenvalue", "compute/include/nxr/grids/bands.h"},
    {"C++", "bands_by_wavelength", "compute/include/nxr/grids/bands.h"},
    {"C++", "bands_by_parts", "compute/include/nxr/grids/bands.h"},
    {"C++", "bands_by_levels", "compute/include/nxr/grids/bands.h"},
    {"C++", "band_preset", "compute/include/nxr/grids/bands.h"},
    {"C++", "octave_bands", "compute/include/nxr/grids/bands.h"},
    {"C++", "grid.bands", "pipelines/src/select_nodes.cpp"},
    {"C++", "select_bands", "pipelines/definitions/select_bands.yaml"},
    {"C++", "selection.kernels", "pipelines/src/select_nodes.cpp"},
    {"C++", "select_kernels", "pipelines/definitions/select_kernels.yaml"},
    {"C++", "select_kernel_product", "pipelines/definitions/select_kernel_product.yaml"},
    {"C++", "kernelGains", "compute/include/nxr/grids/kernel_gains.h"},
    {"C++", "selection.elements", "pipelines/src/select_nodes.cpp"},
    {"C++", "selection.run_span", "pipelines/src/select_nodes.cpp"},
    {"C++", "selection.subjects", "pipelines/src/select_nodes.cpp"},
    {"C++", "select_subjects", "pipelines/definitions/select_subjects.yaml"},
    {"C++", "meeg.good_channels", "pipelines/src/meeg_steps.cpp"},
    {"C++", "meeg.good_channels_of_type", "pipelines/src/sensor_surface_steps.cpp"},
    {"C++", "meeg.montage_labels", "pipelines/src/montage_steps.cpp"},
    {"C++", "goodChannelsOfOneType", "compute/src/meeg/sensors/operation_implementations.cpp"},   // lane route-inputs
    {"C++", "goodChannelsOfLabellings", "compute/src/meeg/sensors/operation_implementations.cpp"},   // lane route-inputs
    {"C++", "montageSystems", "compute/src/meeg/sensors/operation_implementations.cpp"},   // lane route-inputs
    {"C++", "narrowestSystem", "compute/include/nxr/meeg/sensors/montage.h"},   // lane route-inputs
    {"C++", "coneOfInfluence", "compute/include/nxr/signal/wavelet_cross.h"},
    {"C++", "disc", "compute/include/nxr/geometry/charts.h"},
    {"C++", "pairsAtDistance", "compute/include/nxr/grids/distance_pairs.h"},
    {"TS CPU", "weightsAt / onLine / snapToLadder / chainSelection", ""},
    {"TS CPU", "disc", ""},
    {"numpy", "geom.select.cortex", ""},
    {"numpy", "select.cells / spans / labelling / coordinates / kind / picked / codes / dictionary / spans_of / with_code / value", ""},
    {"numpy", "pipelines.cell_selections.run", ""},
    {"C++", "select.resolveRule", "bindings/wasm/src/selection.cpp"},
    {"C++", "resolveIntervals", "bindings/wasm/src/selection.cpp"},
    {"C++", "resolveElements", "bindings/wasm/src/selection.cpp"},
    {"C++", "select.resolveMemberOfElements", "bindings/wasm/src/selection.cpp"},
    {"C++", "select.resolveMemberOfLine", "bindings/wasm/src/selection.cpp"},
    {"C++", "resolveProduct", "bindings/wasm/src/selection.cpp"},
    {"C++", "resolveBox", "bindings/wasm/src/selection.cpp"},
    {"C++", "resolveDistances", "bindings/wasm/src/selection.cpp"}}},
  {"L-S06", "set algebra on selections (union, intersection, difference, toggle) and mask morphology", "select", 1, "grids and selections",
   {},
   {"any", "any", "selection"}, {"any", "any", "selection"}, false, "",
   {{"cells", "exact", {{"union_of", "compute/include/nxr/grids/combine.h"}, {"intersection_of", "compute/include/nxr/grids/combine.h"}, {"difference_of", "compute/include/nxr/grids/combine.h"}}}},
   {{"C++", "union_of", "compute/include/nxr/grids/combine.h"},
    {"C++", "intersection_of", "compute/include/nxr/grids/combine.h"},
    {"C++", "difference_of", "compute/include/nxr/grids/combine.h"},
    {"C++", "selection_union_of", "bindings/python/src/selection.cpp"},
    {"C++", "intersection_of", "bindings/python/src/selection.cpp"},
    {"C++", "difference_of", "bindings/python/src/selection.cpp"},
    {"C++", "session::union_of", "session/src/objects.cpp"},
    {"C++", "session::intersection_of", "session/src/objects.cpp"},
    {"C++", "session::difference_of", "session/src/objects.cpp"},
    {"C++", "toggle", "session/src/objects.cpp"},
    {"TS CPU", "combineSelections", ""},
    {"TS CPU", "expandMask / contractMask / borderMask / featherField", ""},
    {"TS CPU", "cutRegion", ""},
    {"numpy", "select.union / intersection / difference", ""},
    {"C++", "select.unionOf", "bindings/wasm/src/selection.cpp"},
    {"C++", "intersectionOf", "bindings/wasm/src/selection.cpp"},
    {"C++", "differenceOf", "bindings/wasm/src/selection.cpp"},
    {"C++", "Instance.combine", "bindings/wasm-io/src/core.cpp"}}},
  {"L-S07", "connected components of a mesh or graph", "select", 1, "grids and selections",
   {},
   {"surface", "any", "manifold"}, {"surface", "0", "selection"}, false, "",
   {{"cells", "exact", {{"componentsOf", "compute/include/nxr/anatomy/connectome.h"}}}},
   {{"C++", "componentsOf", "compute/include/nxr/anatomy/connectome.h"},
    {"C++", "geometry.largest_component", "pipelines/src/connectome_steps.cpp"},
    {"TS CPU", "connectedPieces", ""},
    {"TS CPU", "componentMesh", ""}}},
  {"L-S08", "independent cells of an atom (cells that may be summed)", "select", 1, "grids and selections",
   {},
   {"line", "0", "operator"}, {"line", "0", "selection"}, false, "",
   {{"cells", "exact", {{"independent_count", "compute/include/nxr/grids/independence.h"}, {"independent_level", "compute/include/nxr/grids/independence.h"}}},
    {"spectral", "exact", {{"independent_count", "compute/include/nxr/grids/independence.h"}, {"independent_level", "compute/include/nxr/grids/independence.h"}}}},
   {{"C++", "independent_count", "compute/include/nxr/grids/independence.h"},
    {"C++", "independent_level", "compute/include/nxr/grids/independence.h"},
    {"TS CPU", "atomIndependence", ""},
    {"numpy", "measure.independence.atom_independence / independent_time_cells / support_seconds", ""}}},
  {"L-S09", "scale selection: each event's characteristic level in space and time", "select", 3, "events",
   {"time-frequency"},
   {"product", "0", "real"}, {"points", "0", "selection"}, false, "",
   {{"cells", "exact", {{"grid.scale_selection", "pipelines/src/steps_measure.cpp"}}}},
   {{"C++", "selectScale", "compute/include/nxr/grids/scale_selection.h"},
    {"C++", "selectLevel", "compute/include/nxr/grids/scale_selection.h"},
    {"C++", "grid.scale", "pipelines/src/spatial_events_steps.cpp"},
    {"C++", "grid.scale_selection", "pipelines/src/steps_measure.cpp"},
    {"C++", "scaleselection", "pipelines/definitions/bursts/scaleselection.yaml"}}},
  {"L-S12", "tracking: link events over frames into tracks (nearest, Kalman / PHD), best paths over tiles", "select", 3, "events",
   {"time-frequency"},
   {"points", "0", "selection"}, {"points", "0", "selection"}, false, "",
   {{"cells", "exact for its model", {{"link", "compute/include/nxr/grids/tracks.h"}, {"trackStats", "compute/include/nxr/grids/tracks.h"}}}},
   {{"C++", "link", "compute/include/nxr/grids/tracks.h"},
    {"C++", "trackStats", "compute/include/nxr/grids/tracks.h"},
    {"C++", "selection.events.tracks", "pipelines/src/select_nodes.cpp"},
    {"TS CPU", "linkSingularities / classify / shuffledLengths / lengthTable", ""},
    {"TS CPU", "tilePath", ""},
    {"numpy", "flow.tracks.track / phd / refit", ""}}},
  {"L-S13", "sheet position: where a thin dark sheet lies in a volume (the ridge of the phase congruency of a bank's monogenic reads across the sheet, along the normal of the smoothed structure tensor)", "select", 3, "events",
   {"flow"},
   {"volume", "0", "real"}, {"volume", "0", "selection"}, false, "",
   {{"cells", "exact to rounding", {{"sheetPosition", "compute/include/nxr/geometry/lattice_sheets.h"}}},
    {"spectral", "exact", {{"sheetPosition", "compute/include/nxr/geometry/lattice_sheets.h"}}}},
   {{"C++", "sheetPosition", "compute/include/nxr/geometry/lattice_sheets.h"},
    {"C++", "sheetPositionOfRieszReads", "compute/src/geometry/operation_implementations.cpp"},
    {"C++", "geometry.lattice_sheet_position", "pipelines/src/lattice_steps.cpp"},
    {"C++", "sheet_detection", "pipelines/definitions/sheet_detection.yaml"},
    {"numpy", "monogenic_bank / ridge_mask (the gap-width study)", ""}}},
  {"L-DR01", "geodesic path between two vertices (FlipOut; shortest path on a graph)", "draw", 1, "geometry",
   {"draw"},
   {"surface", "0", "selection"}, {"line", "0", "vector3"}, false, "",
   {{"cells", "exact geodesic", {{"tracePath", "compute/include/nxr/geometry/geodesics.h"}}}},
   {{"C++", "restrictToGeodesicPath", "compute/src/geometry/operation_implementations.cpp"},
    {"C++", "tracePath", "compute/include/nxr/geometry/geodesics.h"},
    {"C++", "tracePathSurface", "compute/include/nxr/geometry/geodesics.h"},
    {"C++", "Session.shortest_path", "bindings/python/src/session.cpp"},
    {"C++", "GraphNavigation::shortest_path", "session/src/navigation.cpp"},
    {"C++", "steepest", "session/src/navigation.cpp"},
    {"TS CPU", "flipOut", ""},
    {"TS CPU", "geodesicLeg", ""},
    {"numpy", "geom.draw.line / flipOut / flipMesh / geodesic_vertex_path", ""},
    {"C++", "geometry.tracePath", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-DR02", "straightest geodesic from a point along a direction", "draw", 1, "geometry",
   {"draw"},
   {"surface", "0", "vector3"}, {"line", "0", "vector3"}, false, "",
   {{"cells", "exact", {{"traceGeodesic", "compute/include/nxr/geometry/geodesics.h"}}}},
   {{"C++", "traceGeodesic", "compute/include/nxr/geometry/geodesics.h"},
    {"C++", "Session.trace_geodesic", "bindings/python/src/session.cpp"},
    {"C++", "SurfaceNavigation::along", "session/src/navigation.cpp"},
    {"C++", "carried", "session/src/navigation.cpp"},
    {"C++", "ring_angles", "session/src/navigation.cpp"},
    {"WebGPU", "traceGeodesic / traceFromVertex / buildSurfaceArrows", ""}}},
  {"L-DR03", "level curve / isoline of a scalar", "draw", 1, "geometry",
   {"draw"},
   {"surface", "0", "real"}, {"line", "0", "vector3"}, false, "",
   {{"cells", "exact (piecewise linear)", {{"spectral.isoline", "bindings/wasm/src/nxr_compute_wasm.cpp"}}}},
   {{"TS CPU", "levelCurve", ""},
    {"TS CPU", "levelSegments (charts/src/views/levelCurves.ts: a surface's crossing of a volume's voxel plane)", ""},
    {"C++", "spectral.isoline", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-DR04", "streamline / steepest path of a field", "draw", 1, "geometry",
   {"draw"},
   {"surface", "0", "vector3"}, {"line", "0", "vector3"}, false, "",
   {{"cells", "to step size", {{"spectral.streamline", "bindings/wasm/src/nxr_compute_wasm.cpp"}}}},
   {{"C++", "Session.trace_field", "bindings/python/src/session.cpp"},
    {"C++", "follow_field", "session/src/navigation.cpp"},
    {"C++", "spectral.streamline", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "streamlines", "compute/include/nxr/exterior_calculus/lattice_conduction.h"},
    {"C++", "streamlinesOnLattice", "compute/src/exterior_calculus/operation_implementations.cpp"},
    {"C++", "trace", "compute/include/nxr/exterior_calculus/volume_field_lines.h"},
    {"C++", "sphereSeeds", "compute/include/nxr/exterior_calculus/volume_field_lines.h"},
    {"C++", "circleSeeds", "compute/include/nxr/exterior_calculus/volume_field_lines.h"},
    {"C++", "streamlinesOfCurrent", "compute/src/exterior_calculus/operation_implementations.cpp"},
    {"C++", "streamlinesOfMagneticField", "compute/src/exterior_calculus/operation_implementations.cpp"},
    {"C++", "seedsOnSphere", "compute/src/exterior_calculus/operation_implementations.cpp"},
    {"C++", "seedsOnCircles", "compute/src/exterior_calculus/operation_implementations.cpp"}}},
  {"L-O01", "operator forms and apply (identity, diagonal, dense, sparse, low rank; matvec / matmul)", "other", 0, "linear algebra",
   {},
   {"any", "any", "any"}, {"any", "any", "any"}, true, "",
   {{"cells", "exact", {{"LinearOperator::apply", "compute/include/nxr/linear_algebra/linear_operator.h"}}},
    {"cells", "exact: a matrix `values` [out, in], over the channels at every cell (params.over channels) or over the cells, from one manifold's to another's (over cells)", {}, "dense"},
    {"cells", "exact: a CSR matrix (`data`, `indices`, `indptr`) [out, in] over the cells, from one manifold's to another's", {{"sparse", "compute/include/nxr/linear_algebra/linear_operator.h"}}, "sparse"},
    {"cells", "exact: two matrices kept apart, `left` [out, rank] times `right` [rank, in], over the cells (a composition of linear maps through fewer coordinates than either end has, held at its smallest size)", {{"lowRank", "compute/include/nxr/linear_algebra/linear_operator.h"}}, "low_rank"}},
   {{"C++", "LinearOperator::apply", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "identity", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "dense", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "sparse", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "diagonal", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "lowRank", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "session::linear", "session/src/objects.cpp"},
    {"TS CPU", "spmm / spmv", ""},
    {"TS CPU", "csrApply / matmul", ""},
    {"WebGPU", "dense form", ""},
    {"WebGPU", "diagonal / sparse / low_rank forms", ""},
    {"WebGPU", "matmul", ""},
    {"WebGPU", "scaleAxis", ""},
    {"WebGPU", "LinearExecutor", ""},
    {"TSL", "dense", ""},
    {"torch", "torch.nn.functional.linear (the reconstruction network's graph layers)", ""}}},
  {"L-O02", "operator algebra: compose, sum, scale, stacks, block diagonal, Kronecker, fuse", "other", 0, "linear algebra",
   {},
   {"any", "any", "operator"}, {"any", "any", "operator"}, true, "",
   {{"cells", "exact", {{"compose", "compute/include/nxr/linear_algebra/linear_operator.h"}}},
    {"cells", "a dense map on the channel factor, the identity on the cells (the form channel_map: weights [out, in], an optional bias [out], an added field and the rectifier fused in the same pass; a folded batch normalisation or a linear layer on vertex features is one); cost one read of the cell's channels and out x in multiply-adds a cell", {{"map_channels", "session/src/cpu_engine.cpp"}}, "channel_map"}},
   {{"C++", "compose", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "compose", "session/src/description.cpp"},
    {"C++", "map_channels", "session/src/cpu_engine.cpp"},
    {"C++", "sum", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "scaled", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "verticalStack", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "horizontalStack", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "blockDiagonal", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "kronecker", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "fuse", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"WebGPU", "sum / scaled / stacks / block_diagonal forms", ""},
    {"WebGPU", "kronecker form", ""},
    {"WebGPU", "composition form", ""}}},
  {"L-O03", "adjoint and declared inverse of an operator; linear solves (Cholesky, LDL^T, PCG)", "other", 0, "linear algebra",
   {},
   {"any", "any", "operator"}, {"any", "any", "operator"}, true, "",
   {{"cells", "exact / to tolerance", {{"factoredInverse", "compute/include/nxr/linear_algebra/linear_operator.h"}}}},
   {{"C++", "LinearOperator::adjoint", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "LinearOperator::inverse", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "factoredInverse", "compute/include/nxr/linear_algebra/linear_operator.h"},
    {"C++", "laplacianFactor", "compute/include/nxr/exterior_calculus/factorization.h"},
    {"C++", "exactFormFactor", "compute/include/nxr/exterior_calculus/factorization.h"},
    {"C++", "coexactFormSolver", "compute/include/nxr/exterior_calculus/factorization.h"},
    {"C++", "pcg", "compute/include/nxr/linear_algebra/pcg.h"},
    {"C++", "pcgMatrixFree", "compute/include/nxr/linear_algebra/pcg.h"},
    {"C++", "fminsearch", "compute/include/nxr/optimisation/fminsearch.h"},
    {"C++", "fit", "compute/include/nxr/geometry/surface_fit.h"},
    {"TS CPU", "ldlt / ldltSolve / ldltRefactor", ""}}},
  {"L-C02", "optical flow (Horn-Schunck with the connection Laplacian) and apparent flow", "composite", 3, "flow",
   {"optical flow"},
   {"product", "0", "real"}, {"product", "0", "complex"}, false, "",
   {{"cells", "to tolerance", {{"opticalflowScalar", "compute/include/nxr/spectral_geometry/opticalflow.h"}}}},
   {{"C++", "opticalflowScalar", "compute/include/nxr/spectral_geometry/opticalflow.h"},
    {"C++", "realConnectionLaplacian", "compute/include/nxr/spectral_geometry/opticalflow_connection.h"},
    {"C++", "optimisation.optical_flow_velocity", "pipelines/src/flow_steps.cpp"},
    {"C++", "optimisation.optical_flow_series", "pipelines/src/flow_steps.cpp"},
    {"C++", "optimisation.optical_flow_modes", "pipelines/src/flow_steps.cpp"},
    {"C++", "optimisation.optical_flow_activation", "pipelines/src/flow_steps.cpp"},
    {"C++", "optimisation.optical_flow_max_amplitude", "pipelines/src/flow_steps.cpp"},
    {"C++", "optical_flow_modes", "pipelines/definitions/opticalflow/optical_flow_modes.yaml"},
    {"C++", "apparent", "compute/include/nxr/spectral_geometry/opticalflow.h"},
    {"TS CPU", "opticalFlow", ""},
    {"TS CPU", "measureFlow / flowEnvelope / analyticSensors / solveFlow", ""},
    {"WebGPU", "FlowCgGpu", ""},
    {"WebGPU", "FlowEnvelopeGpu", ""},
    {"numpy", "opticalflow.scalar", ""},
    {"numpy", "opticalflow.apparent", ""},
    {"numpy", "pipelines.opticalflow.compute", ""},
    {"numpy", "opticalflow.activation", ""}}},
  {"L-C03", "flow from potentials: assemble the current or field from alpha and psi (d alpha + star d psi), patterns, brushes", "composite", 3, "flow",
   {},
   {"surface", "0+2", "real"}, {"surface", "1", "real"}, true, "",
   {{"cells", "exact on the whole complex", {{"oneFormFromParts", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"}}},
    {"spectral", "exact within the stored modes (needs the Hodge-Dirac solve stored); truncation smooths near a delta", {{"exactPotential", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"}, {"coexactStream", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"}}}},
   {{"C++", "oneFormFromParts", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "exactPotential", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "coexactStream", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"C++", "spectral_exactPotential", "bindings/python/src/operators.cpp"},
    {"C++", "spectral_coexactStream", "bindings/python/src/operators.cpp"},
    {"C++", "patternFields", "compute/include/nxr/spectral_geometry/intrinsic_forms.h"},
    {"TS CPU", "streamFunction / gradientPotential", ""},
    {"TS CPU", "hodgeFlowForms", ""},
    {"TS CPU", "brushCurrent / brushField / readCurrent / mapCorrelation", ""},
    {"numpy", "differential.field_of / hodge_parts", ""},
    {"numpy", "group.template_surface.template_complex / stream_on_vertices", ""},
    {"C++", "spectral.exactPotential", "bindings/wasm/src/nxr_compute_wasm.cpp"},
    {"C++", "spectral.coexactStream", "bindings/wasm/src/nxr_compute_wasm.cpp"}}},
  {"L-C04", "synthetic data: deltas, random forms, planted patterns and recordings, sphere fields, brushes", "composite", 3, "validations",
   {"synthetic"},
   {"any", "any", "manifold"}, {"any", "any", "real"}, false, "",
   {{"cells", "exact: one value a cell of the stated rank, from a stated seed and distribution (random) or one amplitude at one stated cell (a delta)", {{"noise_field", "compute/src/statistics/operation_implementations.cpp"}, {"delta_field", "compute/src/statistics/operation_implementations.cpp"}, {"seededNormal", "compute/include/nxr/statistics/seeded_values.h"}, {"seededUniform", "compute/include/nxr/statistics/seeded_values.h"}, {"delta", "compute/include/nxr/statistics/seeded_values.h"}}}},
   {{"C++", "noise_field", "compute/src/statistics/operation_implementations.cpp"},
    {"C++", "delta_field", "compute/src/statistics/operation_implementations.cpp"},
    {"C++", "seededNormal", "compute/include/nxr/statistics/seeded_values.h"},
    {"C++", "seededUniform", "compute/include/nxr/statistics/seeded_values.h"},
    {"C++", "delta", "compute/include/nxr/statistics/seeded_values.h"},
    {"C++", "synthetic_phases", "compute/include/nxr/signal/synthetic_oscillations.h"},
    {"C++", "synthetic_block", "compute/include/nxr/signal/synthetic_oscillations.h"}}},
  // ── THE PRODUCT OF MANIFOLDS AS A COMPLEX and its operators (issue #388; proposals of 2026-12-18 until the library's owner agrees) ──
  {"L-M40", "product complex: the cells of M x N are products of cells (a vertex x an edge an edge, an edge x an edge a square, a triangle x an edge a prism, a triangle x a triangle a 4-cell), ranks add (the bidegree (p, q)), the boundary by the Leibniz rule, the Betti numbers by Kunneth (proposal 2026-12-18)", "manifold-op", 1, "exterior calculus",
   {"geometry", "spectral geometry"},
   {"any", "any", "manifold"}, {"product", "any", "manifold"}, false, "",
   {{"cells", "exact: counts by the product of the factors' f-vectors (any rank), d by the Leibniz rule (d d = 0), the Betti numbers multiply (Kunneth over a field); assembled only for small products, else block by block",
     {{"productCells", "compute/include/nxr/exterior_calculus/product_complex.h"}, {"productComplex", "compute/include/nxr/exterior_calculus/product_complex.h"}}}},
   {{"C++", "product_complex", "compute/src/exterior_calculus/operation_implementations.cpp"},
    {"C++", "cross_spectrum", "compute/src/exterior_calculus/operation_implementations.cpp"},
    {"C++", "factored_cross_spectrum_cells", "compute/include/nxr/signal/factored_cross_spectrum.h"},
    {"C++", "productCells", "compute/include/nxr/exterior_calculus/product_complex.h"},
    {"C++", "productComplex", "compute/include/nxr/exterior_calculus/product_complex.h"},
    {"C++", "pointsComplex", "compute/include/nxr/exterior_calculus/product_complex.h"},
    {"C++", "lineComplex", "compute/include/nxr/exterior_calculus/product_complex.h"},
    {"C++", "surfaceComplex", "compute/include/nxr/exterior_calculus/product_complex.h"},
    {"C++", "boundaryMaps", "compute/include/nxr/exterior_calculus/product_complex.h"},
    {"C++", "bettiOf", "compute/include/nxr/exterior_calculus/product_complex.h"},
    {"C++", "derivativeSquared", "compute/include/nxr/exterior_calculus/product_complex.h"}}},
  {"L-D11", "exterior derivative of a product: d = d (x) 1 + (-1)^p 1 (x) d on bidegree (p, q), to (p + 1, q) and (p, q + 1) (proposal 2026-12-18)", "differential", 1, "exterior calculus",
   {"flow"},
   {"product", "p,q", "any"}, {"product", "p+1,q and p,q+1", "any"}, true, "",
   {{"cells", "exact on the whole complex: each part the Kronecker product of a factor's d and an identity, applied to the values laid out [n_p x n_q] (never assembled for large factors)",
     {{"applyLeftDerivative", "compute/include/nxr/exterior_calculus/product_complex.h"}, {"applyRightDerivative", "compute/include/nxr/exterior_calculus/product_complex.h"}}}},
   {{"C++", "applyLeftDerivative", "compute/include/nxr/exterior_calculus/product_complex.h"},
    {"C++", "applyRightDerivative", "compute/include/nxr/exterior_calculus/product_complex.h"},
    {"C++", "productComplex", "compute/include/nxr/exterior_calculus/product_complex.h"}}},
  {"L-H03", "Hodge star of a product: star_(p,q) = star_p (x) star_q, the dual of a product cell the product of the duals (proposal 2026-12-18)", "duality", 1, "exterior calculus",
   {"flow"},
   {"product", "p,q", "any"}, {"product", "p,q", "any"}, true, "",
   {{"cells", "exact for circumcentric duals under the product metric (the factors orthogonal: volumes multiply); otherwise the product of the factors' own stars (a mixed Voronoi mass)",
     {{"applyStar", "compute/include/nxr/exterior_calculus/product_complex.h"}}}},
   {{"C++", "applyStar", "compute/include/nxr/exterior_calculus/product_complex.h"},
    {"C++", "productComplex", "compute/include/nxr/exterior_calculus/product_complex.h"}}},
  {"L-E13", "Laplacian of a product: Laplacian_M (x) 1 + 1 (x) Laplacian_N, its eigenpairs (lambda_a + lambda_b, phi_a (x) phi_b) from the factors' stored eigenpairs (proposal 2026-12-18)", "endomorphism", 1, "spectral geometry",
   {"exterior calculus", "eigensolve"},
   {"product", "p,q", "any"}, {"product", "p,q", "any"}, true, "",
   {{"cells", "exact on every block of every degree (the mixed terms cancel by the Leibniz sign)", {{"laplacian", "compute/include/nxr/exterior_calculus/product_complex.h"}}},
    {"spectral", "exact: the gain lambda_a + lambda_b on the product's modes; factored fields stay factored (twice the draws)",
     {{"productEigenvalues", "compute/include/nxr/exterior_calculus/product_fields.h"}, {"productLaplacian", "compute/include/nxr/exterior_calculus/product_fields.h"}}}},
   {{"C++", "product_laplacian", "compute/src/exterior_calculus/operation_implementations.cpp"},
    {"C++", "laplacian", "compute/include/nxr/exterior_calculus/product_complex.h"},
    {"C++", "productEigenvalues", "compute/include/nxr/exterior_calculus/product_fields.h"},
    {"C++", "productLaplacian", "compute/include/nxr/exterior_calculus/product_fields.h"}}},
  {"L-E14", "swap of the factors of M x M: (swap C)(x, y) = C(y, x), an involution; a cross-spectrum is Hermitian, swap C = conj C (its real part even, its imaginary part odd) (proposal 2026-12-18)", "endomorphism", 1, "exterior calculus",
   {"flow"},
   {"product", "0,0", "complex"}, {"product", "0,0", "complex"}, true, "",
   {{"cells", "exact: factored, the draws exchanged and conjugated (a Hermitian field's draws conjugated); in modes, the coefficients transposed; dense, transposed",
     {{"swap", "compute/include/nxr/exterior_calculus/product_fields.h"}, {"isHermitian", "compute/include/nxr/exterior_calculus/product_fields.h"}}}},
   {{"C++", "product_swap", "compute/src/exterior_calculus/operation_implementations.cpp"},
    {"C++", "swap", "compute/include/nxr/exterior_calculus/product_fields.h"},
    {"C++", "isHermitian", "compute/include/nxr/exterior_calculus/product_fields.h"}}},
  {"L-M41", "pullback to the diagonal of M x M: (iota* C)(x) = C(x, x), the power of a cross-spectrum (proposal 2026-12-18; a restriction, L-M14, read through the diagonal embedding)", "map", 1, "exterior calculus",
   {"flow", "measure"},
   {"product", "0,0", "complex"}, {"any", "0", "complex"}, true, "L-M14",
   {{"cells", "exact: factored, the readout applied to the draws once, then sum w |z|^2 (O(n K D)); in modes, diag(Phi A Phi^T) (O(n K^2))",
     {{"diagonal", "compute/include/nxr/exterior_calculus/product_fields.h"}}}},
   {{"C++", "diagonal_pullback", "compute/src/exterior_calculus/operation_implementations.cpp"},
    {"C++", "diagonalOfPieces", "compute/src/exterior_calculus/operation_implementations.cpp"},   // lane route-products-2: with a frequency factor, over pieces
    {"C++", "diagonal", "compute/include/nxr/exterior_calculus/product_fields.h"}}},
  {"L-D12", "transverse derivative at the diagonal: the phase current of a cross-spectrum, j = Im iota*[(d (x) 1) C], Im C(tip, tail) on each oriented edge = A^2 d theta to first order (proposal 2026-12-18; L-D09 on the product)", "differential", 0, "signal processing",
   {"flow", "exterior calculus"},
   {"product", "0,0", "complex"}, {"any", "1", "real"}, false, "L-D09",
   {{"cells", "exact on the whole complex: factored, sum w Im(conj(z_tail) z_tip) after one readout (O(n K D + E D)); either end of the edge stands for the diagonal (a Hermitian field's diagonal is real)",
     {{"transverseDerivative", "compute/include/nxr/exterior_calculus/product_fields.h"}}}},
   {{"C++", "phase_current", "compute/src/exterior_calculus/operation_implementations.cpp"},
    {"C++", "transverseDerivative", "compute/include/nxr/exterior_calculus/product_fields.h"}}},
  {"L-M42", "restriction of a field on M x M to the near-diagonal: the pairs within r rings of each other (proposal 2026-12-18; L-M14 on the product)", "map", 1, "grids and selections",
   {"select", "flow"},
   {"product", "0,0", "complex"}, {"product", "0,0", "complex"}, true, "L-M14",
   {{"cells", "exact: the pairs found by a breadth-first search of r rings, read from the draws (O(n K D + P D)) or the modes (O(n K^2 + P K))",
     {{"nearDiagonalPairs", "compute/include/nxr/exterior_calculus/product_fields.h"}, {"pairs", "compute/include/nxr/exterior_calculus/product_fields.h"}}}},
   {{"C++", "near_diagonal", "compute/src/exterior_calculus/operation_implementations.cpp"},
    {"C++", "nearDiagonalPairs", "compute/include/nxr/exterior_calculus/product_fields.h"},
    {"C++", "pairs", "compute/include/nxr/exterior_calculus/product_fields.h"}}},
  {"L-E15", "gain on pairs of eigenvalues (lambda_a, lambda_b): a spatial band on the pairs of a product M x N (proposal 2026-12-18)", "endomorphism", 1, "spectral geometry",
   {"filterbank", "flow"},
   {"product", "0,0", "complex"}, {"product", "0,0", "complex"}, true, "L-F02",
   {{"spectral", "exact within the stored modes: a separable gain h_M(lambda_a) h_N(lambda_b) scales the draws (stays factored, O(K D)); any other gain forms the modes once (O(K^2 D))",
     {{"separableGain", "compute/include/nxr/exterior_calculus/product_fields.h"}, {"gain", "compute/include/nxr/exterior_calculus/product_fields.h"}}}},
   {{"C++", "product_gain", "compute/src/exterior_calculus/operation_implementations.cpp"},
    {"C++", "separableGain", "compute/include/nxr/exterior_calculus/product_fields.h"},
    {"C++", "gain", "compute/include/nxr/exterior_calculus/product_fields.h"},
    {"C++", "reduceRest", "compute/include/nxr/exterior_calculus/product_fields.h"}}},
  {"L-M43", "volume cell complex: tetrahedra and triangular prisms placed in space, their edges, faces (triangles, quadrilaterals) and signed incidences d_0, d_1, d_2; the union of two complexes on shared vertices; the faces on its boundary (proposal 2026-12-18)", "manifold-op", 1, "exterior calculus",
   {"geometry"},
   {"points", "0", "real"}, {"volume", "any", "manifold"}, false, "L-M06",
   {{"cells", "exact: cells found once from the 3-cells' vertices (d d = 0); a union identifies the cells on the same vertices and carries the second's orientation by its sign",
     {{"tetrahedralComplex", "compute/include/nxr/exterior_calculus/volume_complex.h"}, {"unionOf", "compute/include/nxr/exterior_calculus/volume_complex.h"}}}},
   {{"C++", "tetrahedralComplex", "compute/include/nxr/exterior_calculus/volume_complex.h"},
    {"C++", "triangleComplex", "compute/include/nxr/exterior_calculus/volume_complex.h"},
    {"C++", "unionOf", "compute/include/nxr/exterior_calculus/volume_complex.h"},
    {"C++", "boundaryFaces", "compute/include/nxr/exterior_calculus/volume_complex.h"},
    {"C++", "cellMeasures", "compute/include/nxr/exterior_calculus/volume_complex.h"}}},
  {"L-M44", "prism layer: the layer between two surfaces of one triangulation (vertex i of the inner joined to vertex i of the outer), k prisms through it; the product of the surface and a path (L-M40) placed by its own positions, not a product metric (proposal 2026-12-18)", "manifold-op", 1, "exterior calculus",
   {"geometry", "anatomy"},
   {"surface", "0", "vector3"}, {"volume", "any", "manifold"}, false, "L-M40",
   {{"cells", "exact: the product's cells, order and Leibniz boundary; level l of vertex i at inner_i + (l / k)(outer_i - inner_i)",
     {{"prismLayer", "compute/include/nxr/exterior_calculus/volume_complex.h"}}}},
   {{"C++", "prismLayer", "compute/include/nxr/exterior_calculus/volume_complex.h"}}},
  {"L-M45", "conforming tetrahedral mesh cut from a lattice at nested closed surfaces: the lattice's cubes in Kuhn tetrahedra, vertices near a surface moved onto it, the tetrahedra still crossed cut along it (prisms and pyramids split by the lowest-number diagonals), each tetrahedron labelled by the region it lies in (proposal 2026-12-19)", "manifold-op", 1, "geometry",
   {"geometry", "anatomy"},
   {"volume", "0", "real"}, {"volume", "any", "manifold"}, false, "L-M43",
   {{"cells", "conforming: every cut edge has one vertex on the surface (regula falsi on the exact distance), shared by its tetrahedra; the interface is the surface to O(h^2)",
     {{"cutLattice", "compute/include/nxr/geometry/lattice_tetrahedra.h"}}}},
   {{"C++", "cutLatticeToTetrahedra", "compute/src/geometry/operation_implementations.cpp"},
    {"C++", "cutLattice", "compute/include/nxr/geometry/lattice_tetrahedra.h"},
    {"C++", "dihedralAngles", "compute/include/nxr/geometry/lattice_tetrahedra.h"}}},
  {"L-M46", "triangle mesh checks and orientation: each vertex-connected component wound outward by its signed volume; counts of non-manifold, boundary and inconsistently wound edges, duplicate and degenerate faces, vertices in no face; the distinct edges the faces span; the face-connected pieces; coincident vertices separated to the mean of their neighbours", "manifold-op", 1, "geometry",
   {"geometry"},
   {"surface", "2", "manifold"}, {"surface", "2", "manifold"}, false, "",
   {{"cells", "exact: union-find over the faces' vertices, the divergence theorem's volume, sorted edge and face lists",
     {{"wound_outward", "compute/include/nxr/geometry/mesh_checks.h"}, {"mesh_defects", "compute/include/nxr/geometry/mesh_checks.h"}}}},
   {{"C++", "wound_outward", "compute/include/nxr/geometry/mesh_checks.h"},
    {"C++", "mesh_defects", "compute/include/nxr/geometry/mesh_checks.h"},
    {"C++", "distinct_edges", "compute/include/nxr/geometry/mesh_checks.h"},
    {"C++", "face_connected_pieces", "compute/include/nxr/geometry/mesh_checks.h"},
    {"C++", "separate_coincident_vertices", "compute/include/nxr/geometry/mesh_checks.h"}}},
  {"L-D13", "exterior derivative d_2 (face 2-form to volume 3-form; discrete divergence of a flux) (proposal 2026-12-18)", "differential", 1, "exterior calculus",
   {"flow"},
   {"volume", "2", "real"}, {"volume", "3", "real"}, true, "",
   {{"cells", "exact on the whole complex: the signed incidence of faces in 3-cells", {{"tetrahedralComplex", "compute/include/nxr/exterior_calculus/volume_complex.h"}}}},
   {{"C++", "tetrahedralComplex", "compute/include/nxr/exterior_calculus/volume_complex.h"},
    {"C++", "prismLayer", "compute/include/nxr/exterior_calculus/volume_complex.h"}}},
  {"L-H04", "Whitney mass matrices (the Galerkin Hodge star of the lowest-order finite elements) M_0 .. M_3 of a volume complex, M_1 weighted by a conductivity on the 3-cells (scalar or symmetric tensor); and the diagonal stars of a volume complex with its dual a named choice (circumcentric, barycentric), star_1 weighted by the conductivity (proposal 2026-12-18)", "duality", 1, "exterior calculus",
   {"source imaging"},
   {"volume", "any", "real"}, {"volume", "any", "real"}, true, "L-H01",
   {{"cells", "Whitney: exact on tetrahedra and on prisms whose triangles are translates, else to the quadrature (degree 4 x three Gauss points); diagonal stars: exact for the chosen dual",
     {{"whitneyMass", "compute/include/nxr/exterior_calculus/volume_complex.h"}, {"diagonalStars", "compute/include/nxr/exterior_calculus/volume_complex.h"}}}},
   {{"C++", "calculusOfTetrahedra", "compute/src/exterior_calculus/operation_implementations.cpp"},
    {"C++", "calculusOfTetrahedra", "compute/src/exterior_calculus/operation_implementations.cpp"},
    {"C++", "whitneyMass", "compute/include/nxr/exterior_calculus/volume_complex.h"},
    {"C++", "diagonalStars", "compute/include/nxr/exterior_calculus/volume_complex.h"},
    {"C++", "withStars", "compute/include/nxr/exterior_calculus/volume_complex.h"}}},
  {"L-E16", "Laplacian on k-forms of a cell complex with a metric (Hodge Laplacian d delta + delta d) as a pencil: stiffness d^T M d + M d M^-1 d^T M, mass M (proposal 2026-12-18)", "endomorphism", 1, "exterior calculus",
   {"eigensolve"},
   {"volume", "any", "real"}, {"volume", "any", "real"}, true, "L-E01",
   {{"cells", "exact on the whole complex for the given masses; the codifferential's inverse needs a diagonal mass below (a Whitney Laplacian on k >= 1 forms is a mixed problem)",
     {{"laplacianPencil", "compute/include/nxr/exterior_calculus/volume_complex.h"}}}},
   {{"C++", "laplacianPencil", "compute/include/nxr/exterior_calculus/volume_complex.h"},
    {"C++", "laplacian", "compute/include/nxr/exterior_calculus/product_complex.h"}}},
  {"L-B10", "nonuniform Fourier transforms on a lattice: type 1, the transform of a measure at scattered points on the lattice's frequencies; type 2, its adjoint, the band-limited function of a lattice's spectrum read at scattered points (Gaussian gridding onto a finer lattice, one FFT, division by the Gaussian's transform); L-B01 where the points are not the lattice's own (proposed)", "basis", 0, "signal processing",
   {"anatomy"},
   {"points", "0", "real"}, {"points", "0", "complex"}, true, "",
   {{"spectral", "to the gridding's accuracy: about 1e-5 of the peak at oversampling 1.5, width 0.7, support 7", {{"spectrum", "compute/include/nxr/geometry/nonuniform_fourier.h"}, {"read", "compute/include/nxr/geometry/nonuniform_fourier.h"}}, "nonuniform_fourier"}},
   {{"C++", "spectrum", "compute/include/nxr/geometry/nonuniform_fourier.h"},
    {"C++", "read", "compute/include/nxr/geometry/nonuniform_fourier.h"}}},
  {"L-M36", "a surface offset along its vertex normals by a distance: the pial surface re-grown from a fitted white (proposed)", "map", 1, "geometry",
   {"anatomy"},
   {"surface", "0", "manifold"}, {"surface", "0", "manifold"}, false, "",
   {{"cells", "exact (area-weighted vertex normals)", {{"offsetAlongNormals", "compute/include/nxr/geometry/surface_fit.h"}}}},
   {{"C++", "offsetAlongNormals", "compute/include/nxr/geometry/surface_fit.h"},
    {"C++", "regrowPial", "compute/src/geometry/surface_operation_implementations.cpp"},
    {"C++", "geometry.surface_regrow", "pipelines/src/surface_fit_steps.cpp"}}},
  {"L-ME22", "facing-bank gap of a surface: for each vertex the least distance to a face of the sheet across a narrow gap (opposing normals, each in front of the other, a path along the surface longer than a multiple of the distance) (proposed)", "measure", 1, "geometry",
   {"anatomy"},
   {"surface", "0", "manifold"}, {"surface", "0", "real"}, false, "",
   {{"cells", "exact point-to-triangle distance among the facing vertices' faces within the reach; the geodesic test by a bounded Dijkstra on the edges", {{"facingGaps", "compute/include/nxr/geometry/surface_measures.h"}}}},
   {{"C++", "facingGaps", "compute/include/nxr/geometry/surface_measures.h"},
    {"C++", "facingGapOfSurface", "compute/src/geometry/surface_operation_implementations.cpp"},
    {"C++", "geometry.surface_facing_gaps", "pipelines/src/surface_fit_steps.cpp"}}},
  // ── lane wire-selection-statistics: the identification of a cohort's members (proposals: the fingerprint operations had no row) ──
  {"L-ME23", "feature vectors of a cohort's members from their stored features: each member's values laid out as a vector (flattened, or the upper triangle with the diagonal of a square per trailing slice), the targets' rows then the database's (proposed)", "measure", 0, "statistics",
   {"statistics"},
   {"product", "0", "real"}, {"product", "0", "real"}, false, "",
   {{"cells", "exact: a copy of the stored values in a stated layout", {{"featureTable", "compute/include/nxr/statistics/identification.h"}}}},
   {{"C++", "feature_table", "compute/src/statistics/operation_implementations.cpp"},
    {"C++", "featureTable", "compute/include/nxr/statistics/identification.h"},
    {"C++", "spectral_feature", "compute/src/statistics/operation_implementations.cpp"},
    {"C++", "connectome_feature", "compute/src/statistics/operation_implementations.cpp"},
    {"C++", "statistics.spectralFeature", "pipelines/src/fingerprint_steps.cpp"},
    {"C++", "statistics.connectomeFeature", "pipelines/src/fingerprint_steps.cpp"},
    {"C++", "statistics.featureTable", "pipelines/src/identification_steps.cpp"}}},
  {"L-ME24", "identification of a cohort's members from two feature vectors each (Finn et al. 2015; Amico and Goni 2018): Pearson's r of every target with every database vector, the accuracy both ways, self-identifiability, and per feature ICC(1,1), differential power and group consistency (proposed)", "measure", 0, "statistics",
   {"statistics"},
   {"product", "0", "real"}, {"product", "0", "real"}, false, "",
   {{"cells", "exact", {{"identification", "compute/src/statistics/operation_implementations.cpp"}, {"identificationCorrelation", "compute/include/nxr/statistics/identification.h"}}}},
   {{"C++", "identification", "compute/src/statistics/operation_implementations.cpp"},
    {"C++", "identificationCorrelation", "compute/include/nxr/statistics/identification.h"},
    {"C++", "statistics.identification", "pipelines/src/identification_steps.cpp"}}},
  {"L-ME25", "identification of the PCA reconstructions of a cohort's stacked feature table at increasing numbers of components, and the best one's self-identifiability and edgewise reliability (Amico and Goni 2018) (proposed)", "measure", 0, "statistics",
   {"statistics"},
   {"product", "0", "real"}, {"points", "0", "real"}, false, "",
   {{"cells", "exact", {{"identificationCurve", "compute/include/nxr/statistics/identification.h"}}}},
   {{"C++", "identification_curve", "compute/src/statistics/operation_implementations.cpp"},
    {"C++", "identificationCurve", "compute/include/nxr/statistics/identification.h"},
    {"C++", "statistics.identificationCurve", "pipelines/src/identification_steps.cpp"}}},
  // lane route-products-2: a proposal (no row covered the test of the flow cells)
  {"L-ME26", "sign-flip (time-reversal) consistency of a direction over time cells: per element the resultant R1 of the cells' unit vectors against the null of random sign patterns over the cells, a family-wise maximum, the median's null, neighbouring cells' correlation (proposed)", "measure", 0, "statistics",
   {"statistics", "flow"},
   {"product", "0", "real"}, {"product", "0", "real"}, false, "L-M24",
   {{"cells", "exact for the drawn patterns (the null by the generator's draws)", {{"signFlipConsistency", "compute/include/nxr/statistics/sign_flip.h"}}}},
   {{"C++", "signFlipConsistency", "compute/include/nxr/statistics/sign_flip.h"},
    {"C++", "drawSigns", "compute/include/nxr/statistics/sign_flip.h"},
    {"C++", "signFlipOfCells", "compute/src/grids/operation_implementations.cpp"},
    {"C++", "statistics.sign_flip_consistency", "pipelines/src/sensor_flow_steps.cpp"}}},
  {"L-C07", "the generative surface fit (composite): white and pial surfaces placed in a volume by the forward model of their interiors (L-B10, L-M35 spectral form, L-F02 gains: point spread and band) with tissue levels and a smooth bias (L-O03, L-P11), the shape derivative read at the vertices (L-B10 type 2), a Gauss-Newton step smoothed on the surface (L-E06), the pial re-grown from the white (L-M36), crossings repaired (L-M29), facing gaps measured (L-ME22) (proposed)", "composite", 2, "anatomy",
   {"geometry"},
   {"volume", "0", "real"}, {"surface", "0", "manifold"}, false, "",
   {{"spectral", "the model is exact to the transforms' accuracy within the lattice's band; the fit is a local optimum from its start", {{"fit", "compute/include/nxr/geometry/surface_fit.h"}}, "surface_fit"}},
   {{"C++", "fit", "compute/include/nxr/geometry/surface_fit.h"},
    {"C++", "fitSurfaces", "compute/src/geometry/surface_operation_implementations.cpp"},   // lane route-inputs-2
    {"C++", "geometry.surface_fit", "pipelines/src/surface_fit_steps.cpp"},
    {"C++", "surface_fit", "pipelines/definitions/anatomy/surface_fit.yaml"}}},
};

// ── THE IMPLEMENTATIONS RUN AS STEPS (OperationSignature): what each reads and makes, by role, and its parameters; merged into their entries below ──

OperationObject reads(const std::string& role, const std::string& object, std::vector<std::string> arrays, const std::string& on = "", const std::string& cell = "",
                      const std::string& to_cell = "") {
  OperationObject o;
  o.role = role;
  o.object = object;
  o.arrays = std::move(arrays);
  o.on = on;
  o.cell = cell;
  o.to_cell = to_cell;
  return o;
}
OperationObject givesManifold(const std::string& role, const std::string& kind, std::vector<std::string> arrays, std::vector<std::string> cells, const std::string& frame,
                              const std::string& intrinsic = "") {
  OperationObject o;
  o.role = role;
  o.object = "manifold";
  o.kind = kind;
  o.arrays = std::move(arrays);
  o.cells = std::move(cells);
  o.frame = frame;
  o.intrinsic = intrinsic;
  return o;
}
OperationObject givesField(const std::string& role, const std::string& on, const std::string& cell, const std::string& value, std::vector<std::string> labels = {}) {
  OperationObject o;
  o.role = role;
  o.object = "field";
  o.arrays = {"values"};
  o.on = on;
  o.cell = cell;
  o.value = value;
  o.labels = std::move(labels);
  return o;
}
OperationObject givesOperator(const std::string& role, const std::string& layout, const std::string& from, const std::string& from_cell, const std::string& to,
                              const std::string& to_cell) {
  OperationObject o;
  o.role = role;
  o.object = "operator";
  o.layout = layout;
  o.arrays = layout == "dense" ? std::vector<std::string>{"values"} : std::vector<std::string>{"data", "indices", "indptr"};
  o.on = from;
  o.cell = from_cell;
  o.to = to;
  o.to_cell = to_cell;
  return o;
}

// lane route-inputs-2: THE SIGNATURES OF THIS LANE (merged into the table below): what a step keeps on what it reads and answers from it, and the operations
// it unblocks
void addRouteInputs2Signatures(std::vector<std::pair<std::string, OperationSignature>>& t) {
  // L-ME19 on a manifold: answered from its kept rows (a product's from its factors', each found first); else found from the arrays its kind stores and kept
  {
    OperationObject manifold = reads("manifold", "manifold", {"faces?", "edges?", "volumes?"});
    manifold.attributes = {"name", "intrinsic"};
    OperationObject boundary = reads("boundary", "operator", {"indptr", "indices"}, "manifold", "1", "2");
    boundary.optional = true;
    OperationSignature s{"bettiOfManifold", {}, {manifold, boundary}, {}};
    s.answer = {"betti[]=betti", "euler_characteristic=euler_characteristic"};
    s.answered_by = {"betti=@manifold.betti", "euler_characteristic=@manifold.euler_characteristic"};
    s.by_factors = "manifold";
    s.keeps = {"manifold.homology=betti"};
    s.faces = {{"homology", "+manifold", {}}};
    t.push_back({"L-ME19", s});
  }
  // L-ME19 on a mask: the voxels of a field on a lattice above `threshold`, a property of a selection of its cells, so made: a record with its numbers
  {
    OperationObject record = givesManifold("record", "points", {"positions"}, {"1"}, "");
    record.name = "homology";
    std::vector<OperationObject> gives{record};
    for (const char* rank : {"b0", "b1", "b2"}) {
      OperationObject number = givesField(rank, "record", "0", "scalar");
      number.name = std::string("homology ") + rank;
      number.unit = "1";
      gives.push_back(number);
    }
    OperationSignature s{"bettiOfMaskAbove", {{"threshold", "number", "", "a voxel is in the mask when its value is above it (no default)"}}, {reads("field", "field", {"values"})}, gives};
    s.answer = {"betti[]=betti", "euler_characteristic=euler_characteristic"};
    s.faces = {{"homology", "+field", {}}};
    t.push_back({"L-ME19", s});
  }
  // L-C07 the generative surface fit: each hemisphere's white and pial (lists, entry k one topology) placed in the image's lattice, in millimetres from each
  // surface's frame unit (or `surface_unit`); the lattice in the surfaces' frame by its voxel-to-mm, or by the transition read (its attributes stated)
  {
    OperationObject image = reads("image", "field", {"values"});
    image.attributes = {"manifold"};
    OperationObject weights = reads("weights", "field", {"values"}, "image.on");
    weights.optional = true;
    OperationObject whites = reads("whites", "manifold", {"positions", "faces"});
    whites.count = "*";
    whites.kind = "surface";
    OperationObject pials = reads("pials", "manifold", {"positions", "faces"});
    pials.count = "whites_count";
    pials.kind = "surface";
    OperationObject transition = reads("transition", "operator", {"values"});
    transition.optional = true;
    transition.attributes = {"transition"};
    const auto fitted = [](const std::string& role, const std::string& list) {
      OperationObject made = givesManifold(role, "surface", {"positions", "faces=" + list + "[]/faces"}, {list + "[]_cells0", list + "[]_cells1", list + "[]_cells2"}, list + "[]");
      made.count = "whites_count";
      made.name = "{" + list + "[]} fitted";
      made.homology = "betti";
      return made;
    };
    OperationObject record = givesManifold("record", "points", {"positions"}, {"1"}, "");
    record.name = "surface fit";
    std::vector<OperationObject> gives{fitted("white", "whites"), fitted("pial", "pials"), record};
    for (const auto& [role, unit] : std::vector<std::pair<std::string, std::string>>{
             {"level_outside", "{image.unit}"}, {"level_grey_step", "{image.unit}"}, {"level_white_step", "{image.unit}"}, {"normalisation", "{image.unit}"},
             {"iterations_run", "1"}, {"iterations_rejected", "1"}, {"energy_first", "1"}, {"energy_last", "1"}, {"seconds", "s"}, {"weighted_voxels", "1"}, {"kappa", "1/mm^4"}}) {
      OperationObject number = givesField(role, "record", "0", "scalar");
      number.name = "surface fit " + role;
      number.unit = unit;
      gives.push_back(number);
    }
    OperationSignature s{"fitSurfaces",
                         {{"oversampling", "number", "1.5", "the nonuniform transform's finer lattice, points a side over the volume's"},
                          {"width", "number", "0.7", "the gridding Gaussian's width, in steps of the finer lattice"},
                          {"support", "whole", "7", "the gridding Gaussian's points a side (odd)"},
                          {"quadrature", "whole", "3", "the triangle rule of the surface measure: 1 (the centroid) or 3 (degree 2)"},
                          {"point_spread", "number", "0.5", "the standard deviation of the acquisition's Gaussian point spread, mm (0: none)"},
                          {"voxel_box", "flag", "false", "whether the voxel's box gain multiplies the acquisition's"},
                          {"weights_margin", "number", "0", "the given weights' region grown by this distance, mm (0: as given)"},
                          {"mask_from_pial", "flag", "false", "the weights are the interior of the start pial surfaces"},
                          {"pial_mask_margin", "number", "0", "the pial interior's mask grown by this distance, mm"},
                          {"statistics_in_weights", "flag", "false", "the intensity quantile is taken over the voxels inside the weights (false: over the crop)"},
                          {"crop_margin", "number", "10", "the margin around the surfaces' bounds the volume is cropped to, mm"},
                          {"crop_multiple", "whole", "8", "the crop's counts are rounded up to multiples of this"},
                          {"intensity_quantile", "number", "0.98", "the volume is divided by this quantile of its positive values in the crop"},
                          {"band_mask", "flag", "false", "keep the weights only in a band around the start surfaces, away from the medial wall"},
                          {"band_blur", "number", "2", "the width of the Gaussian that blurs the start surfaces' indicators for the band, mm"},
                          {"band_low", "number", "0.03", "the band's lower edge on a blurred indicator"},
                          {"band_high", "number", "0.97", "the band's upper edge on a blurred indicator"},
                          {"medial_thickness", "number", "0.3", "start vertices whose white and pial are closer than this mark the medial wall, mm"},
                          {"medial_blur", "number", "3", "the width of the Gaussian that blurs the medial wall's vertices, mm"},
                          {"medial_level", "number", "0.001", "voxels where the blurred medial wall is above this share of its peak are left out"},
                          {"bias_degree", "whole", "2", "the bias' Legendre polynomials' highest total degree"},
                          {"alternations", "whole", "2", "the alternations of the levels' and the bias' least squares an iteration"},
                          {"ridge", "number", "1e-9", "added to the least squares' normal equations' diagonal"},
                          {"huber", "number", "0.1", "Huber's threshold on the residual, in the normalised volume's unit (0: least squares)"},
                          {"iterations", "whole", "40", "the most iterations (the step cap)"},
                          {"energy_tolerance", "number", "1e-4", "an iteration whose energy changed by less than this share ends its smoothing stage (0: off)"},
                          {"smoothing_times", "numbers", "[16, 8, 4, 2, 1]", "the step's smoothing time, in turn over the iterations, mm^2"},
                          {"smoothing_iterations", "whole", "30", "the conjugate-gradient iterations of the smoothing"},
                          {"cotangent_cap", "number", "10", "each corner's cotangent weight is clamped to [0, this]"},
                          {"step_cap", "number", "0.5", "the largest step along the normal an iteration, mm"},
                          {"damping", "number", "0.7", "the share of the smoothed step taken"},
                          {"rejection", "number", "1.0005", "an iteration whose energy exceeds this times the last accepted one is undone"},
                          {"contrast_floor", "number", "0.05", "the smallest contrast and bias the step is divided by"},
                          {"tangential", "number", "0.1", "the share of the umbrella relaxation's tangential part added each iteration"},
                          {"bend", "number", "0", "the share of the umbrella relaxation's normal part"},
                          {"white_inside_pial", "flag", "true", "each white vertex is kept inside its pial along the white's normal"},
                          {"minimum_thickness", "number", "0", "the least distance a white vertex is kept inside its pial, mm"},
                          {"fit_white", "flag", "true", "the whites move"},
                          {"fit_pial", "flag", "true", "the pials move"},
                          {"surface_unit", "text", "\"\"", "the length unit of the surfaces' positions when their coordinate system states none (m, cm, mm or um); empty: the coordinate system's"}},
                         {image, weights, whites, pials, transition},
                         gives};
    s.faces = {{"surface_fit", "", {}}};
    t.push_back({"L-C07", s});
  }
  // L-M28 a volume registered affinely to a template volume: a made transition from the template's millimetres to the moving volume's (its record the stated
  // options, its producer the convention) and a record of the fit
  {
    OperationObject moving = reads("moving", "field", {"values"}), templ = reads("template", "field", {"values"}), brain = reads("brain", "field", {"values"});
    moving.attributes = templ.attributes = brain.attributes = {"name", "manifold"};
    OperationObject transition = givesOperator("transition", "transition", "template.on", "0", "moving.on", "0");
    transition.arrays = {"values"};
    transition.name = "{moving} from {template} registered";
    transition.record = {"levels=@levels", "iterations=@iterations", "learning_rate=@learning_rate", "foreground=@foreground", "start_pitches=@start_pitches",
                         "start_rises=@start_rises", "head_level=@head_level", "max_cut=@max_cut"};
    transition.producer = {"library='L-M28'",
                           "convention='moving_mm = values @ [x y z 1], with [x y z] in the template volume's millimetres: the template's point p is the moving volume's point A p'",
                           "from_unit='mm'", "output_unit='mm'", "method='registerAffine'"};
    OperationObject record = givesManifold("record", "points", {"positions"}, {"1"}, "");
    record.name = "registration";
    std::vector<OperationObject> gives{transition, record};
    for (const auto& [role, unit] : std::vector<std::pair<std::string, std::string>>{{"loss", "1"}, {"start_pitch", "deg"}, {"start_rise", "mm"}, {"cut_fraction", "1"}}) {
      OperationObject number = givesField(role, "record", "0", "scalar");
      number.name = "registration " + role;
      number.unit = unit;
      gives.push_back(number);
    }
    OperationSignature s{"registerVolumeAffine",
                         {{"levels", "numbers", "[4, 2, 1]", "the block sizes, coarse to fine, in voxels (whole numbers of at least 1)"},
                          {"iterations", "numbers", "[200, 100, 50]", "the Adam steps at each level (one a level)"},
                          {"learning_rate", "number", "0.01", "Adam's learning rate, above 0"},
                          {"foreground", "number", "0.05", "the template's points read: values above this share of its maximum"},
                          {"start_pitches", "numbers", "[-30, -15, 0, 15, 30]", "the starts' pitches about the left-right axis, degrees"},
                          {"start_rises", "numbers", "[0, 20, 40]", "the starts' rises along the third axis above the centroids' offset, mm"},
                          {"head_level", "number", "0.05", "the moving volume's dark voxels for its head: at most this share of its 99.9th percentile"},
                          {"max_cut", "number", "0.01", "refused above this share of the template's brain outside the moving volume's head"}},
                         {moving, templ, brain},
                         gives};
    s.faces = {{"register_affine", "", {}}};
    t.push_back({"L-M28", s});
  }
}

// lane route-inputs: THE SIGNATURES OF THIS LANE (merged into the table below): what a step reads about a read object (its names, ...) and the operations it unblocks
void addRouteInputsSignatures(std::vector<std::pair<std::string, OperationSignature>>& t) {
  // L-S05: the channels' good channels from their labellings READ BY THEIR NAMES (the type's members, e.g. MEG GRAD; the quality's, good or bad), given as a pick of
  // the channels (an indices selection, ascending)
  {
    OperationObject type = reads("type", "field", {"values"}), quality = reads("quality", "field", {"values"}, "type.on");
    type.names = quality.names = true;
    OperationObject pick;
    pick.role = "pick";
    pick.object = "selection";
    pick.kind = "indices";
    pick.arrays = {"values"};
    pick.on = "type.on";
    pick.cell = "0";
    pick.name = "good {sensor_type} channels of {type}";
    OperationSignature s{"goodChannelsOfOneType",
                         {{"sensor_type", "text", "", "MEG (MEG, MEG MAG, MEG GRAD; never MEG REF) or EEG: the one sensor type a sensor surface is made of (no default)"}},
                         {type, quality},
                         {pick}};
    s.faces = {{"good_channels_of_type", "", {}}};
    t.push_back({"L-S05", s});
  }
  {
    OperationObject type = reads("type", "field", {"values"}), quality = reads("quality", "field", {"values"}), flags = reads("flags", "field", {"values"});
    type.names = quality.names = flags.names = true;
    type.optional = quality.optional = flags.optional = true;
    OperationObject channels;
    channels.role = "channels";
    channels.object = "selection";
    channels.kind = "indices";
    channels.arrays = {"values"};
    channels.on = "type.on|flags.on|quality.on";
    channels.cell = "0";
    channels.name = "good channels";
    OperationSignature s{"goodChannelsOfLabellings",
                         {{"channel_types", "texts", "[\"MEG\", \"MEG MAG\", \"MEG GRAD\", \"EEG\", \"SEEG\", \"ECOG\"]", "the channel types covered (only good channels of them); empty: every type"}},
                         {type, quality, flags},
                         {channels}};
    s.faces = {{"good_channels", "", {}}};
    t.push_back({"L-S05", s});
  }
  // L-S05: the narrowest standard system of each montage point (10-20, 10-10, 10-05), from the points' names labelling read by its names
  {
    OperationObject names = reads("names", "field", {"values"});
    names.names = true;
    OperationObject system = givesField("system", "names.on", "0", "labelling", {"10-20", "10-10", "10-05"});
    system.name = "{names} system";
    OperationSignature s{"montageSystems", {}, {names}, {system}};
    s.faces = {{"montage_labels", "", {}}};
    t.push_back({"L-S05", s});
  }
  // THE WHITE AND PIAL SURFACES' STEPS (surface_operation_implementations.cpp): each surface's positions read in its coordinate system's unit (`<role>_frame_unit`,
  // stated by the route), or in `surface_unit` when its system states none; computed in millimetres; made surfaces given back in the unit and frame of the surface
  // they come from, with its faces, under the role of the surface they replace (white, pial). A record of numbers is a points manifold of one point and a field of one value each.
  const OperationParameter surface_unit{"surface_unit", "text", "\"\"", "the length unit of the surfaces' positions when their coordinate system states none (m, cm, mm or um); empty: the coordinate system's, refused when it states none"};
  const auto surface_like = [](const std::string& role, const std::string& like, const std::string& name) {
    OperationObject made = givesManifold(role, "surface", {"positions", "faces=" + like + "/faces"}, {like + "_cells0", like + "_cells1", like + "_cells2"}, like);
    made.name = name;
    return made;
  };
  const auto record_of = [](const std::string& title) {
    OperationObject record = givesManifold("record", "points", {"positions"}, {"1"}, "");
    record.name = title;
    return record;
  };
  const auto number_of = [](const std::string& role, const std::string& title) {
    OperationObject number = givesField(role, "record", "0", "scalar");
    number.name = title + " " + role;
    number.unit = "1";
    return number;
  };
  // L-M36: the pial re-grown from the white along its normals (white_first_regrow) or kept (joint)
  {
    OperationSignature s{"regrowPial",
                         {{"strategy", "text", "", "white_first_regrow (the pial re-grown from the white, `offset` along its vertex normals) or joint (the pial kept as it is); no default"},
                          {"offset", "number", "2.0", "the distance the pial is re-grown from the white along its normals, in millimetres"},
                          surface_unit},
                         {reads("white", "manifold", {"positions", "faces"}), reads("pial", "manifold", {"positions", "faces"})},
                         {surface_like("pial", "pial", "{pial} regrown")}};
    s.faces = {{"surface_regrow", "", {}}};
    t.push_back({"L-M36", s});
  }
  // L-M29: the white and the pial kept from crossing (repair) or measured as they are (none); the faces crossing after it, a record
  {
    OperationSignature s{"keepFromCrossing",
                         {{"method", "text", "", "repair (the white untangled, the pair moved apart by `gap` under the non-crossing barrier) or none (measured as they are); no default"},
                          {"gap", "number", "0.01", "the separation kept between the surfaces, in millimetres"},
                          {"max_rounds", "whole", "100", "the most rounds of the repair"},
                          {"smoothing_times", "numbers", "[1, 2, 4, 8, 16, 32, 64]", "the implicit smoothing's times of the white's crossing patch, mm^2, coarse to fine"},
                          {"smoothing_rings", "whole", "2", "the rings of neighbours around a crossing patch that the smoothing takes in"},
                          {"gap_within_surface", "flag", "true", "true: the gap is kept by every pair (within the white, within the pial, between them); false: between the white and the pial only"},
                          {"band", "number", "1e-6", "the barrier's relative band at the gap: a pair within it counts as at the gap"},
                          {"resolution", "number", "0.0", "the barrier's resolution in millimetres: a pair closer is not brought closer (0: none)"},
                          surface_unit},
                         {reads("white", "manifold", {"positions", "faces"}), reads("pial", "manifold", {"positions", "faces"})},
                         {surface_like("white", "white", "{white} noncrossing"), surface_like("pial", "pial", "{pial} noncrossing"), record_of("noncrossing"),
                          number_of("white_crossing_after", "noncrossing"), number_of("pial_crossing_after", "noncrossing"), number_of("white_pial_crossing_after", "noncrossing")}};
    s.faces = {{"surface_noncrossing", "", {}}};
    t.push_back({"L-M29", s});
  }
  // L-ME22: each vertex's least distance to a face across a narrow facing gap, in millimetres
  {
    OperationObject gap = givesField("gap", "surface", "0", "scalar");
    gap.name = "{surface} facing gap";
    gap.unit = "mm";
    OperationSignature s{"facingGapOfSurface",
                         {{"reach", "number", "3.5", "the farthest a facing face is looked for, in millimetres"},
                          {"facing_cosine", "number", "-0.25", "two normals face each other when their cosine is below this"},
                          {"clearance", "number", "0.05", "a face nearer than this along the surface's own sheet is not across the gap, in millimetres"},
                          {"geodesic_minimum", "number", "3.0", "the least path along the surface between the two banks, in millimetres"},
                          {"geodesic_factor", "number", "3.0", "the path along the surface is longer than this multiple of the distance"},
                          surface_unit},
                         {reads("surface", "manifold", {"positions", "faces"})},
                         {gap}};
    s.faces = {{"surface_facing_gaps", "", {}}};
    t.push_back({"L-ME22", s});
  }
  // L-M29: the faces crossing their own surface and, with a partner, the faces crossing the partner and none of their own; the counts, a record
  {
    OperationObject partner = reads("partner", "manifold", {"positions", "faces"});
    partner.optional = true;
    OperationObject self = givesField("self", "surface", "2", "scalar");
    self.name = "{surface} self crossing";
    self.unit = "1";
    OperationObject crossing = givesField("partner_crossing", "surface", "2", "scalar");
    crossing.name = "{surface} partner crossing";
    crossing.unit = "1";
    crossing.when = "+partner";
    OperationObject partner_count = number_of("partner_count", "crossings");
    partner_count.when = "+partner";
    OperationSignature s{"crossingFaces", {surface_unit}, {reads("surface", "manifold", {"positions", "faces"}), partner},
                         {self, crossing, record_of("crossings"), number_of("self_count", "crossings"), partner_count}};
    s.faces = {{"surface_crossings", "", {}}};
    t.push_back({"L-M29", s});
  }
  // L-M14 (a restriction to a block of rows): a surface placed from a positions field's rows of the block its package states for a mesh, on the mesh's faces,
  // in the frame of the positions' manifold with the field's unit (attributes asked of the reads: the field's unit and vertex blocks, the mesh's name)
  {
    OperationObject positions = reads("positions", "field", {"values"});
    positions.attributes = {"unit", "vertex_blocks"};
    OperationObject mesh = reads("mesh", "manifold", {"faces"});
    mesh.kind = "surface";
    mesh.attributes = {"name"};
    OperationObject placed = givesManifold("surface", "surface", {"positions", "faces=mesh/faces"}, {"mesh_cells0", "mesh_cells1", "mesh_cells2"}, "positions.on;unit=@positions_unit");
    placed.name = "{mesh} placed from {positions}";
    OperationSignature s{"rowsOfMeshBlock", {}, {positions, mesh}, {placed}};
    s.faces = {{"restrict_to_mesh", "", {}}};
    t.push_back({"L-M14", s});
  }
  // L-M23: the spherical spline of the sensors' points onto a surface's or points manifold's points, an operator [targets x sensors]; its producer records
  // the method, the reference and the options as stated (`centre` "fitted" when left out)
  {
    OperationObject from = reads("from", "manifold", {"positions"});
    from.kind = "points";
    OperationObject interpolation = givesOperator("interpolation", "dense", "from", "0", "to", "0");
    interpolation.name = "{from} to {to} spherical spline";
    interpolation.record = {"method='spherical_spline'", "reference='Perrin, Pernier, Bertrand and Echallier 1989'", "parameters{stiffness,legendre_terms,regularization,centre|fitted}=@"};
    OperationSignature s{"sphericalSplineOperator",
                         {{"stiffness", "number", "4", "m of the kernel's gains 1 / (n (n + 1))^m, the order of the spline; above 0"},
                          {"legendre_terms", "whole", "50", "the terms of the kernel's Legendre series"},
                          {"regularization", "number", "1e-5", "added to the sensors' kernel diagonal; not below 0"},
                          {"centre", "numbers", "null", "the sphere's centre in the points' frame (three numbers); left out: the sphere fitted to the sensors"}},
                         {from, reads("to", "manifold", {"positions"})},
                         {interpolation}};
    s.faces = {{"interpolate_sensors", "", {}}};
    t.push_back({"L-M23", s});
  }
}

const std::vector<std::pair<std::string, OperationSignature>>& signatureTable() {
  static const std::vector<std::pair<std::string, OperationSignature>> table = [] {
    std::vector<std::pair<std::string, OperationSignature>> t;
    // L-M26 and L-M27: the cells of a domain, its vertices placed by three formulas of the domain's coordinates (a parametric surface): the surface, its Betti
    // numbers kept as its homology, and on the sphere the round sphere it is when it is one
    const auto parametric = [] {
      OperationObject surface = givesManifold("surface", "surface", {"positions", "faces"}, {}, "@coordinate_system");
      surface.name = "{name}";
      surface.homology = "betti";
      surface.record = {"sphere{radius,centre[3]}=sphere"};
      return surface;
    };
    {
      OperationObject surface = parametric();
      surface.cells = {"vertices0 * vertices1",
                       "(vertices0 - 1 + periodic0) * vertices1 + vertices0 * (vertices1 - 1 + periodic1) + (vertices0 - 1 + periodic0) * (vertices1 - 1 + periodic1)",
                       "2 * (vertices0 - 1 + periodic0) * (vertices1 - 1 + periodic1)"};
      t.push_back({"L-M26", {"triangulated_lattice",
                             {{"vertices", "numbers", "", "the lattice's `vertices`: [vertices along u, vertices along v], two whole numbers", 2},
                              {"origin", "numbers", "[0, 0]", "the coordinates u v of the first vertex", 2},
                              {"spacing", "numbers", "[1, 1]", "the spacings along u and v, above 0", 2},
                              {"periodic", "flags", "[false, false]", "along u and along v: the last row of vertices joins the first (a cylinder; both: a torus)", 2},
                              {"positions", "formulas", "", "three formulas, x y and z of a vertex, in the coordinates u v"},
                              {"coordinate_system", "frame", "null", "the frame the positions are in: its name, or {name, unit} (none: the surface states none)"},
                              {"name", "label", "\"lattice\"", "the surface's name"}},
                             {},
                             {surface}}});
      t.back().second.faces = {{"parametric", "domain=lattice", {}}};
    }
    {
      OperationObject surface = parametric();
      surface.cells = {"10 * 4 ^ subdivisions + 2", "30 * 4 ^ subdivisions", "20 * 4 ^ subdivisions"};
      t.push_back({"L-M27", {"icosahedral_subdivision",
                             {{"subdivisions", "whole", "", "the times every triangle of the icosahedron is split in four (0 to 9)"},
                              {"positions", "formulas", "[\"x\", \"y\", \"z\"]", "three formulas, x y and z of a vertex, in the coordinates x y z of its point on the unit sphere"},
                              {"coordinate_system", "frame", "null", "the frame the positions are in: its name, or {name, unit} (none: the surface states none)"},
                              {"name", "label", "\"icosahedral\"", "the surface's name"}},
                             {},
                             {surface}}});
      t.back().second.faces = {{"parametric", "domain=icosahedral", {}}};
    }
    // L-M06: the DEC complex of a surface (its intrinsic Delaunay triangulation, or the surface itself) and its operators
    {
      OperationSignature s{"assembleDECOperators",
                           {{"mesh", "text", "\"intrinsic\"", "intrinsic (the intrinsic Delaunay triangulation of the surface) or embedded (the surface's own triangles)"},
                            {"mollify", "number", "1e-6", "the mollification margin, relative to the mean edge length"},
                            {"flip_eps", "number", "1e-6", "an edge is flipped while its cotangent weight is below -flip_eps"}},
                           {reads("surface", "manifold", {"positions", "faces"})},
                           {givesManifold("triangulation", "surface", {"positions=surface/positions", "faces", "edges"}, {"surface_cells0", "surface_cells1", "surface_cells2"},
                                          "surface", "mesh=intrinsic")}};
      s.gives[0].name = "{surface}_{mesh}";
      for (const auto& [role, from, to] : std::vector<std::tuple<std::string, std::string, std::string>>{
               {"d0", "0", "1"}, {"d1", "1", "2"}, {"hodge0", "0", "0"}, {"hodge1", "1", "1"}, {"hodge2", "2", "2"}, {"hodge1Inverse", "1", "1"}, {"laplacian", "0", "0"},
               {"bending", "0", "0"}}) {
        s.gives.push_back(givesOperator(role, "csr", "triangulation", from, "triangulation", to));
        s.gives.back().name = "{surface}_" + role;
      }
      s.faces = {{"exterior_calculus", "", {}}};
      t.push_back({"L-M06", s});
    }
    // L-M01: the Hodge-Dirac eigensolve of a surface, its modes on the cells 0+1+2 of its intrinsic triangulation (read, made by L-M06 with the same options, or
    // made here when none is read). Names as the stored eigenmodes are found (Manifold::eigenmodes): the stem hodgeDirac__<surface>.
    {
      OperationSignature s{"hodgeDiracEigensolve",
                           {{"modes", "whole", "3000", "the modes the solve is asked for: about this many positive modes, half exact and half coexact, under one eigenvalue cut"},
                            {"keep", "whole", "null", "the lowest modes kept (refused when the solve gives fewer); not stated: every mode under the cut"},
                            {"shift", "text", "\"absolute\"", "how the shift-invert solve is shifted: absolute (sigma; the reference method) or relative (a ladder scaled to its spectrum)"},
                            {"sigma", "number", "null", "the absolute shift; not stated: the reference method's -1e-3"},
                            {"slice", "whole", "0", "spectrum slicing in windows of this many modes; 0: one solve a ladder"},
                            {"normalize", "flag", "false", "make the modes orthonormal under the mass after the solve (the reference method does not)"},
                            {"dense_limit", "whole", "3000", "the complete dense solve of a mesh of at most this many vertices and faces asked for every mode; 0: never"},
                            {"star1_floor", "number", "0", "the floor of the star of rank 1 (0: none)"},
                            {"precision", "text", "\"float32\"", "the eigenvectors' number type: float32 or float64 (the solve is in float64 either way)"},
                            {"mollify", "number", "1e-6", "the triangulation's mollification margin (as L-M06's)"},
                            {"flip_eps", "number", "1e-6", "the triangulation's flip tolerance (as L-M06's)"}},
                           {reads("surface", "manifold", {"positions", "faces"}), reads("triangulation", "manifold", {"faces", "edges"})},
                           {givesManifold("line", "points", {"positions"}, {"keep"}, "=eigenvalue:hodgeDirac__{surface}"),
                            givesField("eigenvalues", "line", "0", "scalar"),
                            givesField("kinds", "line", "0", "labelling", {"exact", "harmonic", "coexact"}),
                            givesManifold("triangulation", "surface", {"positions=surface/positions", "faces", "edges"}, {"surface_cells0", "surface_cells1", "surface_cells2"},
                                          "surface", "true"),
                            givesField("stars", "triangulation", "0+1+2", "scalar"),
                            givesOperator("eigenvectors", "dense", "line", "0", "triangulation", "0+1+2")}};
      s.reads[1].optional = true;
      s.gives[0].name = "hodgeDirac__{surface}";
      s.gives[1].name = "hodgeDirac__{surface}_eigenvalues";
      s.gives[1].unit = "1/{surface.unit}^2";
      s.gives[2].name = "hodgeDirac__{surface}_kinds";
      s.gives[3].name = "{surface}_intrinsic";
      s.gives[3].optional = true;
      s.gives[4].name = "hodgeDirac__{surface}_stars";
      s.gives[4].optional = true;
      s.gives[5].name = "hodgeDirac__{surface}_eigenvectors";
      s.gives[5].dtype = "@precision";
      s.gives[5].record = {"eigenvalue_range{smallest,largest}=eigenvalue_range"};
      s.faces = {{"eigensolve", "", {{"intrinsic", "triangulation"}}}};
      t.push_back({"L-M01", s});
    }
    // L-B05: the analysis onto the stored modes, and the synthesis from them, of a field on the cells of one rank
    t.push_back({"L-B05", {"modeAnalysis",
                           {{"rank", "whole", "", "the rank of the cells the field lies on (0, 1 or 2)"}},
                           {reads("modes", "operator", {"values"}, "", "0", "0+1+2"), reads("stars", "field", {"values"}, "modes.to", "0+1+2")},
                           {givesOperator("analysis", "dense", "modes.to", "{rank}", "modes.from", "0")}}});
    t.push_back({"L-B05", {"modeSynthesis",
                           {{"rank", "whole", "", "the rank of the cells the field is made on (0, 1 or 2)"}},
                           {reads("modes", "operator", {"values"}, "", "0", "0+1+2")},
                           {givesOperator("synthesis", "dense", "modes.from", "0", "modes.to", "{rank}")}}});
    // lane wire-spectral: L-B05 with a source operator (modeAnalysisOfComponents; face spectral.mode_analysis): the analysis rows of the chosen modes composed with an
    // operator whose rows are `components` values a vertex (a free-orientation kernel), the rows' line (mu, repeated for each component, known when the step runs)
    {
      OperationSignature s{"modeAnalysisOfComponents",
                           {{"modes", "text", "", "which modes: exact | coexact | all | exact_and_constant (the constant, then the exact modes)"},
                            {"normalisation", "text", "", "unit_mass (each mode at unit mass norm) | as_stored"},
                            {"mode_count", "whole", "null", "the first modes of the solve read; not stated: all"},
                            {"components", "whole", "3", "the values a vertex in the rows of `source` (vertex-major)"}},
                           {reads("eigenvectors", "operator", {"values"}, "", "0"), reads("eigenvalues", "field", {"values"}, "eigenvectors.from", "0"),
                            reads("kinds", "field", {"values"}, "eigenvectors.from", "0"), reads("mass", "operator", {"data", "indices", "indptr"}, "", "0", "0"),
                            reads("source", "operator", {"values"})},
                           {givesManifold("modes", "points", {"positions"}, {}, "=mu"), givesOperator("analysis", "dense", "source.from", "0", "modes", "0")}};
      s.gives[0].name = "{source} modes";
      s.gives[1].name = "{source} analysis";
      s.faces = {{"spectral.mode_analysis", "", {}}};
      t.push_back({"L-B05", s});
    }
    // L-M13: a gain of the gain library on a coordinate (a field on a line: the eigenvalues), a diagonal operator on that line
    t.push_back({"L-M13", {"gain",
                           {{"shape", "text", "", "a shape of the gain library (nxr/signal/shapes.h): heat, green, meyer_band, ..."},
                            {"parameters", "named", "{}", "the shape's parameters by name (heat: t)"}},
                           {reads("coordinates", "field", {"values"}, "", "0")},
                           {givesOperator("gain", "csr", "coordinates.on", "0", "coordinates.on", "0")}}});
    // L-B01: the Fourier transform of a field on a lattice (forward: its half spectrum on the lattice's frequencies, and the frequency radius |k| of each bin;
    // inverse: back on the lattice, or on a finer lattice of `read_shape` points); the face lattice_fourier is chosen by its argument `direction`
    {
      OperationObject frequencies = givesManifold("frequencies", "points", {"positions"}, {"x_shape0 * x_shape1 * (floor(x_shape2 / 2) + 1)"}, "=frequency");
      frequencies.name = "{x} frequencies";
      OperationObject spectrum = givesField("spectrum", "frequencies", "0", "complex");
      spectrum.name = "{x} spectrum";
      spectrum.unit = "{x.unit}";
      OperationObject radius = givesField("radius", "frequencies", "0", "scalar");
      radius.name = "{x} frequency radius";
      radius.unit = "cycles/mm";
      OperationSignature forward{"forward", {}, {reads("x", "field", {"values"}, "", "0")}, {frequencies, spectrum, radius}};
      forward.faces = {{"lattice_fourier", "direction=forward", {{"field", "x"}}}};
      t.push_back({"L-B01", forward});
      OperationObject lattice = givesManifold("lattice", "lattice", {"voxel_to_mm"}, {"read_shape0", "read_shape1", "read_shape2"}, "");
      lattice.name = "{volume} read";
      lattice.when = "read_shape";
      OperationObject values = givesField("values", "lattice|volume", "0", "scalar");
      values.name = "{spectrum} inverse";
      values.unit = "{spectrum.unit}";
      OperationSignature inverse{"inverse",
                                 {{"read_shape", "numbers", "null", "the three counts of a finer lattice to read at (each at least the volume's): the spectrum padded with zeros, band-limited interpolation; not stated: the volume's own points", 3}},
                                 {reads("spectrum", "field", {"values"}, "", "0"), reads("volume", "manifold", {})},
                                 {lattice, values}};
      inverse.faces = {{"lattice_fourier", "direction=inverse", {}}};
      t.push_back({"L-B01", inverse});
    }
    // L-F02: one real gain of lambda applied to a field on the vertices through a surface's stored modes (the constant and the exact modes at unit mass norm)
    t.push_back({"L-F02", {"eigenmode_gain",
                           {{"shape", "text", "", "a real shape of lambda of the gain library (nxr/signal/shapes.h): heat, ..."},
                            {"parameters", "named", "{}", "the shape's parameters by name (heat: t)"}},
                           {reads("field", "field", {"values"}, "", "0"), reads("eigenvalues", "field", {"values"}, "eigenvectors.from", "0"),
                            reads("kinds", "field", {"values"}, "eigenvectors.from", "0"), reads("eigenvectors", "operator", {"values"}, "", "0"),
                            reads("mass", "operator", {"data", "indices", "indptr"}, "", "0", "0")},
                           {givesField("filtered", "field.on", "0", "scalar")}}});
    t.back().second.faces = {{"eigenmode_gain", "", {}}};
    // lane grid-loop (#491): two implementations run over the pieces of a partition of a line (Step::over); the field `x` lies on the line or on a product
    // whose last factor is the line, its values a cell of the line x_cells0 / pieces_cells x its channels
    {
      // L-F02 cell form: zero-phase taps h[0..K] convolved along the line (convolveRows), each piece's own cells from its cells and its overlap (K <= overlap)
      OperationObject filtered = givesField("filtered", "x.on", "0", "scalar");
      filtered.name = "{x} filtered";
      filtered.unit = "{x.unit}";
      filtered.dtype = "float32";
      filtered.pieces = "cells";
      OperationObject x = reads("x", "field", {"values"});
      OperationSignature taps{"convolveRows",
                              {{"taps", "numbers", "", "the even taps h[0], h[1], ..., h[K] of a zero-phase filter (gainTaps), K at most the partition's overlap"},
                               {"odd", "flag", "false", "the taps are the odd taps of a Hilbert transform (g[0] = 0): the antisymmetric sum"}},
                              {x},
                              {filtered}};
      taps.pieces = "x";
      taps.piece_bytes = "16 * (pieces_width + 2 * pieces_overlap) * x_channels * x_cells0 / pieces_cells";
      t.push_back({"L-F02", taps});
      // L-ME10: the second moment S = sum over the line's cells of x x^T (sums of squares and cross-sums of the values a cell), summed over the pieces
      OperationObject moment = givesField("moment", "x.on.0*x.on.0", "0", "scalar");
      moment.name = "{x} second moment";
      moment.unit = "{x.unit}^2";
      moment.pieces = "sum";
      OperationSignature second{"secondMoment", {}, {x}, {moment}};
      second.pieces = "x";
      second.piece_bytes = "8 * (pieces_width + 2 * pieces_overlap) * x_channels * x_cells0 / pieces_cells";
      t.push_back({"L-ME10", second});
      // L-S06: the intersection of two picks of a manifold's cells: a step that reads and gives selections (their arrays: the cells picked)
      OperationObject a = reads("a", "selection", {"values"}), b = reads("b", "selection", {"values"}, "a.on");
      OperationObject both;
      both.role = "intersection";
      both.object = "selection";
      both.kind = "indices";
      both.arrays = {"values"};
      both.on = "a.on";
      both.cell = "0";
      both.name = "{a} and {b}";
      t.push_back({"L-S06", OperationSignature{"intersection_of", {}, {a, b}, {both}}});
    }
    // lane loop-wiring (#491): L-B01 and L-B02 run over the pieces of a partition of a recording's time line (the chunks): the recording's spectrum one draw a
    // piece (kept with its partition), then the shared filterbank analysis over the same pieces
    {
      OperationObject frequency = givesManifold("frequency", "line", {}, {"transform_samples / 2 + 1"}, "");
      frequency.spacing = "1 / (pieces_spacing * transform_samples)";
      frequency.origin = "0";
      frequency.unit = "Hz";
      frequency.dimension = "frequency";
      frequency.name = "{field} frequency";
      OperationObject spectrum = givesField("spectrum", "field.on.0*field.on.0*frequency", "0", "complex");
      spectrum.arrays = {"draws"};
      spectrum.pieces = "each";
      spectrum.dtype = "complex64";
      spectrum.name = "{field} spectrum";
      spectrum.unit = "{field.unit}^2";
      OperationSignature chunks{"chunkSpectraOfPieces",
                                {{"samples_a_chunk", "whole", "", "the chunk: 2^n samples of the time line's grid, the partition's pieces"},
                                 {"overlap_samples", "whole", "", "the samples a chunk takes in from each neighbour (reflected where the recording ends), the partition's overlap"},
                                 {"transform_samples", "whole", "", "the transform's length: the overlap, the chunk and at most the overlap again"}},
                                {reads("field", "field", {"values"})},
                                {frequency, spectrum}};
      chunks.pieces = "field";
      chunks.piece_bytes = "(8 * (pieces_width + 2 * pieces_overlap) + 16 * transform_samples) * field_cells0 / pieces_cells";
      chunks.faces = {{"recording_spectrum", "", {}, {}, "field.on.1", "samples_a_chunk", "overlap_samples"}};
      t.push_back({"L-B01", chunks});
      OperationObject bands = givesManifold("bands", "points", {"positions"}, {"bands_count"}, "=frequency");
      bands.name = "{spectrum} bands";
      OperationObject grid = givesManifold("grid", "line", {}, {"=count"}, "");
      grid.spacing = "=spacing";
      grid.origin = "pieces_origin";
      grid.unit = "s";
      grid.dimension = "time";
      grid.name = "{spectrum} coefficient times";
      const auto band_field = [](const std::string& role, const std::string& on, const std::string& value, const std::string& when, const std::string& name) {
        OperationObject o = givesField(role, on, "0", value);
        o.pieces = "cells";
        o.when = when;
        o.name = name;
        o.unit = "{spectrum.root_unit}";
        return o;
      };
      OperationObject per_piece = reads("spectrum", "field", {"draws"});
      per_piece.pieces = "each";
      OperationSignature analysis{"bandCoefficientsOfPieces",
                                  {{"bands", "intervals", "", "the bank's members, one a band [lo, hi] in Hz"},
                                   {"shape", "text", "", "the band shape of the gain library: morlet or power_partition"},
                                   {"decimation", "whole_or_text", "", "a whole number dividing the chunk, the overlap and the transform, or \"fit\" (the largest power of two at which every member's bins fit the decimated transform)"},
                                   {"channel", "whole", "null", "one sensor; not stated: every sensor"}},
                                  {per_piece},
                                  {bands, grid,
                                   band_field("coefficients", "spectrum.on.0*grid", "complex", "!channel", "{spectrum} filterbank analysis"),
                                   band_field("coefficients", "grid", "complex", "channel", "{spectrum} channel {channel} filterbank analysis"),
                                   band_field("envelope", "spectrum.on.0*grid", "scalar", "!channel", "{spectrum} filterbank analysis envelope"),
                                   band_field("envelope", "grid", "scalar", "channel", "{spectrum} channel {channel} filterbank analysis envelope")}};
      analysis.pieces = "spectrum";
      analysis.piece_bytes = "spectrum_factor_cells0 * (8 * spectrum_factor_cells2 + 32 * pieces_width * bands_count)";
      analysis.faces = {{"filterbank_analysis", "", {}}};
      t.push_back({"L-B02", analysis});
    }
    // lane loop-wiring-2: L-ME06 Welch's power spectral density of a recording, accumulated over the pieces of a partition of its time line (each batch's
    // sums of the segments' power, the session adding the batches; the finish divides by the summed count of segments once), and L-ME10 the covariance of
    // its rows likewise (the batches' shifted sums, the finish removing the mean)
    {
      OperationObject x = reads("x", "field", {"values"});
      OperationObject frequency = givesManifold("frequency", "line", {}, {"segment_samples / 2 + 1"}, "");
      frequency.spacing = "1 / (pieces_spacing * segment_samples)";
      frequency.origin = "0";
      frequency.unit = "Hz";
      frequency.dimension = "frequency";
      frequency.name = "{x} frequency";
      OperationObject psd = givesField("psd", "x.on.0*frequency", "0", "scalar");
      psd.pieces = "finish";
      psd.name = "{x} power spectral density";
      psd.unit = "{x.unit}^2/Hz@scaling=density|{x.unit}^2";
      OperationObject exclude = reads("exclude", "selection", {"values"});
      exclude.optional = true;
      OperationSignature power{"welchPowerOfPieces",
                               {{"segment_samples", "whole", "", "the segment's length in samples (the partition's overlap holds at least segment_samples - 1)"},
                                {"overlap", "number", "0.5", "the fraction of a segment shared with the next, in [0, 1): the hop is n - floor(n x overlap)"},
                                {"window", "text", "\"hamming\"", "the taper of each segment: hann, hamming, blackman or rectangular"},
                                {"periodic", "flag", "false", "the DFT-even form of the window rather than the symmetric one"},
                                {"detrend", "text", "\"constant\"", "what is removed from each segment before the window: none, constant or linear"},
                                {"scaling", "text", "\"density\"", "density (power per Hz), spectrum (power), chain (per sample, per bin) or brainstorm_2018 (|2 X / n|^2 at every bin)"},
                                {"samples_a_chunk", "whole", "null", "the pieces the face cuts the time line into, when no partition is given (`over`)"}},
                               {x, exclude},
                               {frequency, psd}};
      power.pieces = "x";
      power.finish = "welchPowerFinish";
      power.piece_bytes = "8 * (pieces_width + 2 * pieces_overlap) * x_channels * x_cells0 / pieces_cells + 16 * segment_samples * x_channels * x_cells0 / pieces_cells";
      power.faces = {{"welch_psd", "", {}, {}, "x.on.1", "samples_a_chunk", "segment_samples - 1"}};
      t.push_back({"L-ME06", power});
      OperationObject bands = givesManifold("bands", "points", {"positions"}, {"bands_count"}, "");
      bands.pieces = "finish";
      bands.name = "{x} bands";
      OperationObject cross = givesField("spectrum", "x.on.0*x.on.0*bands", "0", "complex");
      cross.pieces = "finish";
      cross.name = "{x} cross-spectral density";
      cross.unit = "{x.unit}^2/Hz@scaling=density|{x.unit}^2";
      cross.when = "!+weights";
      OperationObject cross_of_rows = cross;   // the spectra of an operator's rows applied to the recording (the modes' cross-spectra: a band a bin)
      cross_of_rows.on = "weights.to*weights.to*bands";
      cross_of_rows.when = "+weights";
      cross_of_rows.name = "{x} through {weights} cross-spectral density";
      OperationObject weights = reads("weights", "operator", {"values"});
      weights.optional = true;
      OperationSignature cross_of = power;
      cross_of.function = "welchCrossOfPieces";
      cross_of.finish = "welchCrossFinish";
      cross_of.parameters.insert(cross_of.parameters.begin() + 1, {"bands", "intervals", "", "the bands, one [lo, hi] in Hz each: a band holds the bins from lo to hi inclusive, its value their mean"});
      cross_of.reads.push_back(weights);
      cross_of.gives = {bands, cross, cross_of_rows};
      cross_of.piece_bytes = "8 * (pieces_width + 2 * pieces_overlap) * x_channels * x_cells0 / pieces_cells + 16 * segment_samples * x_channels * x_cells0 / pieces_cells";
      cross_of.faces = {{"welch_cross_spectrum", "", {}, {}, "x.on.1", "samples_a_chunk", "segment_samples - 1"}};
      t.push_back({"L-ME04", cross_of});
      OperationObject covariance = givesField("covariance", "x.on.0*x.on.0", "0", "scalar");
      covariance.pieces = "finish";
      covariance.name = "{x} covariance";
      covariance.unit = "{x.unit}^2";
      OperationSignature covariance_of{"covarianceOfPieces",
                                       {{"remove_mean", "flag", "true", "remove the line's mean (false: the raw second moment, divided as stated); with mean_of piece, each piece's"},
                                        {"mean_of", "text", "\"line\"", "line: one mean over the line | piece: each piece a block with its own mean removed (a noise covariance's blocks)"},
                                        {"divisor", "text", "\"samples_minus_one\"", "what the sum of squares is divided by: samples_minus_one, samples or samples_minus_blocks (N - the pieces holding samples; N - 1 for one mean over the line)"},
                                        {"samples_a_chunk", "whole", "null", "the pieces the face cuts the time line into, when no partition is given (`over`)"}},
                                       {x},
                                       {covariance}};
      covariance_of.pieces = "x";
      covariance_of.finish = "covarianceFinish";
      covariance_of.piece_bytes = "8 * (pieces_width + 2 * pieces_overlap) * x_channels * x_cells0 / pieces_cells";
      covariance_of.faces = {{"covariance", "", {}, {}, "x.on.1", "samples_a_chunk", ""}};
      t.push_back({"L-ME10", covariance_of});
      // L-ME01: a field reduced over the pieces of a partition of its line, each piece's own cells one member, a value a row (channel) a member
      OperationObject members = givesManifold("members", "line", {}, {"pieces_count"}, "");
      members.spacing = "pieces_width * pieces_spacing";
      members.origin = "pieces_origin";
      members.name = "{x} pieces";
      OperationObject measured = givesField("measure", "x.on.0*members", "0", "scalar");
      measured.pieces = "cells";
      measured.name = "{x} {measure}";
      OperationSignature reduce_of{"reduceOverPieces",
                                   {{"measure", "text", "", "the measure of the registry read of each member (mean, max, min, mean_square, abs_max, median, sd, rms, ...; no default)"},
                                    {"samples_a_chunk", "whole", "null", "the pieces the face cuts the line into, when no partition is given (`over`)"}},
                                   {x},
                                   {members, measured}};
      reduce_of.pieces = "x";
      reduce_of.piece_bytes = "8 * (pieces_width + 2 * pieces_overlap) * x_channels * x_cells0 / pieces_cells";
      reduce_of.faces = {{"reduce_over_pieces", "", {}, {}, "x.on.1", "samples_a_chunk", ""}};
      t.push_back({"L-ME01", reduce_of});
    }
    // lane loop-wiring-2: L-ME04, a cross-spectrum summed over a cell, read by region: a band of the bins of a spectrum held as its draws (`spectrum`), or a member of
    // an analysis's bank over its own time cells (`coefficients`); with `events` (spans), one cross-spectrum an event, on M x M x members
    {
      OperationObject spectrum = reads("spectrum", "field", {"draws", "right_draws?", "weights?"}, "spectrum.on.0*spectrum.on.0*spectrum.on.2");
      spectrum.optional = true;
      spectrum.regions = {"draws", "right_draws"};
      OperationObject coefficients = reads("coefficients", "field", {"values"}, "coefficients.on.0*coefficients.on.1");
      coefficients.optional = true;
      coefficients.regions = {"values"};
      OperationObject events = reads("events", "selection", {"values"});
      events.optional = true;
      OperationObject members = givesManifold("members", "points", {"positions"}, {"events_members"}, "");
      members.when = "+events";
      members.name = "the events of {events}";
      const auto band = [](const std::string& read, const std::string& unit, const std::string& name) {
        OperationObject o = givesField("band", read + ".on.0*" + read + ".on.0*members?", "0", "complex");
        o.arrays = {"draws", "right_draws?", "weights?", "members?"};
        o.when = "+" + read;
        o.unit = unit;
        o.name = name;
        return o;
      };
      OperationSignature over_cell{"crossSpectrumOverCell",
                                   {{"bin", "whole", "null", "the band: one bin of the spectrum (gain 1 there)"},
                                    {"gains", "numbers", "null", "the band: one gain a bin of the spectrum"},
                                    {"shape", "text", "null", "the band: a shape of the gain library read at each bin's frequency"},
                                    {"parameters", "named", "null", "the shape's parameters by name"},
                                    {"event_chunks", "text", "null", "with `events` and `spectrum`, the chunks an event holds: centre, overlapping or inside (no default)"},
                                    {"member", "whole", "null", "with `coefficients`, the band of the analysis's bank (no default)"}},
                                   {spectrum, coefficients, events},
                                   {members, band("spectrum", "{spectrum.unit}", "{spectrum} band"), band("coefficients", "{coefficients.unit}^2 s", "{coefficients} band")}};
      over_cell.faces = {{"cross_spectrum_band", "", {}}};
      t.push_back({"L-ME04", over_cell});
    }
    // A FIELD ON A PRODUCT M x M held as its parts: the draws, the right draws when not Hermitian, the weights when not 1 each (read and given as those arrays)
    {
      const std::vector<std::string> parts{"draws", "right_draws?", "weights?"};
      const auto product = [&](const std::string& role) {
        OperationObject o = givesField(role, "spectrum.on", "0", "complex");
        o.arrays = parts;
        return o;
      };
      const auto spectrum = [&] { return reads("spectrum", "field", parts); };
      {
        OperationObject right = reads("right_draws", "field", {"values"}, "draws.on");
        right.optional = true;
        OperationObject made = givesField("spectrum", "draws.on*draws.on", "0", "complex");
        made.arrays = parts;
        t.push_back({"L-M40", OperationSignature{"cross_spectrum", {}, {reads("draws", "field", {"values"}), right}, {made}}});
        t.back().second.faces = {{"cross_spectrum", "", {}}};
      }
      t.push_back({"L-E14", OperationSignature{"product_swap", {}, {spectrum()}, {product("swapped")}}});
      t.back().second.faces = {{"product_swap", "", {}}};
      t.push_back({"L-M41", OperationSignature{"diagonal_pullback", {}, {spectrum()}, {givesField("power", "spectrum.on.0", "0", "complex?spectrum/right_draws")}}});
      t.back().second.faces = {{"diagonal_pullback", "", {}}};
      {
        OperationObject factor = reads("factor", "manifold", {"edges?"});
        factor.on = "spectrum.on.0";   // derived: the factor of the product
        OperationObject interpolation = reads("interpolation", "operator", {"values"});
        interpolation.optional = true;
        OperationObject triangulation = reads("triangulation", "manifold", {"edges"});
        triangulation.optional = true;
        t.push_back({"L-D12", OperationSignature{"phase_current", {}, {spectrum(), factor, interpolation, triangulation}, {givesField("current", "triangulation|spectrum.on.0", "1", "scalar")}}});
        t.back().second.faces = {{"phase_current", "", {}}};
      }
      t.push_back({"L-E15", OperationSignature{"product_gain", {}, {spectrum(), reads("left_gain", "field", {"values"}, "spectrum.on.0"), reads("right_gain", "field", {"values"}, "spectrum.on.0")},
                                               {product("gained")}}});
      t.back().second.faces = {{"product_gain", "", {}}};
      t.push_back({"L-E13", OperationSignature{"product_laplacian", {}, {spectrum(), reads("eigenvalues", "field", {"values"}, "spectrum.on.0")}, {product("laplacian")}}});
      t.back().second.faces = {{"product_laplacian", "", {}}};
      // L-M42: the pairs within `rings` edges of each other on the factor's named edges (their count known when the step runs) and C there
      {
        OperationObject factor = reads("factor", "manifold", {"edges?"});
        factor.on = "spectrum.on.0";   // derived: the factor of the product
        OperationObject pairs = givesManifold("pairs", "points", {"positions"}, {}, "");
        pairs.name = "{factor} near-diagonal pairs";
        OperationObject values = givesField("values", "pairs", "0", "complex");
        values.name = "{spectrum} near the diagonal";
        values.unit = "{spectrum.unit}";
        t.push_back({"L-M42", OperationSignature{"near_diagonal",
                                                 {{"rings", "whole", "", "the pairs within this many edges of each other (both orders, the diagonal included)"}},
                                                 {spectrum(), factor},
                                                 {pairs, values}}});
        t.back().second.faces = {{"near_diagonal", "", {}}};
      }
      // L-M04: the standing part Re C of a cross-spectrum (of one member, or one a member: the part `members`) analysed apart: its leading patterns, the standing
      // and travelling parts' energies off the diagonal, per member and summed against net
      {
        OperationObject read = reads("spectrum", "field", {"draws", "right_draws?", "weights?", "members?"});
        OperationObject patterns = givesField("patterns", "spectrum.on.0", "0", "scalar");
        patterns.channels = "count";
        patterns.name = "{spectrum}: standing patterns";
        const auto line = [](const std::string& role, const std::vector<std::string>& cells, const std::string& frame, const std::string& name) {
          OperationObject o = givesManifold(role, "points", {"positions"}, cells, frame);
          o.name = name;
          return o;
        };
        const auto on = [](const std::string& role, const std::string& manifold, const std::string& name, const std::string& unit) {
          OperationObject o = givesField(role, manifold, "0", "scalar");
          o.name = name;
          o.unit = unit;
          return o;
        };
        t.push_back({"L-M04", OperationSignature{"standing_patterns",
                                                 {{"count", "whole", "", "how many leading patterns of the standing part, at least 1 and at most the factor's cells"}},
                                                 {read},
                                                 {patterns,
                                                  line("pattern_numbers", {"count"}, "=standing_patterns patterns", "{spectrum}: standing pattern numbers"),
                                                  on("eigenvalues", "pattern_numbers", "{spectrum}: standing pattern eigenvalues", "{spectrum.unit}"),
                                                  on("shares", "pattern_numbers", "{spectrum}: standing pattern shares of the trace", ""),
                                                  line("parts", {"2"}, "=standing_patterns parts", "{spectrum}: parts (standing, travelling)"),
                                                  on("energies", "parts", "{spectrum}: off-diagonal energies of the standing and travelling parts", "({spectrum.unit})^2"),
                                                  on("balance", "parts", "{spectrum}: shares of the standing and travelling parts", ""),
                                                  line("events", {}, "=standing_patterns members", "{spectrum}: members (events, or the whole run)"),
                                                  on("event_energies", "parts*events", "{spectrum}: each member's off-diagonal energies of the standing and travelling parts", "({spectrum.unit})^2"),
                                                  on("event_balance", "parts*events", "{spectrum}: each member's shares of the standing and travelling parts", ""),
                                                  line("sums", {"2"}, "=standing_patterns sums", "{spectrum}: travelling energy (summed over the members, net of their sum)"),
                                                  on("travelling_energies", "sums", "{spectrum}: the travelling part's energy summed over the members and net (of the members' sum)", "({spectrum.unit})^2")}}});
        t.back().second.faces = {{"standing_patterns", "", {}}};
      }
    }
    // L-M40: the product complex of a LIST of manifolds (points, lines as paths, surfaces), assembled for small products: counts, Betti numbers and d d by degree
    {
      OperationObject factors = reads("factors", "manifold", {"positions?", "faces?"});
      factors.count = "*";
      OperationObject degrees = givesManifold("degrees", "points", {"positions"}, {}, "");
      degrees.name = "degrees of the product complex";
      const auto integers = [](const std::string& role, const std::string& name) {
        OperationObject o = givesField(role, "degrees", "0", "integer");
        o.dtype = "int64";
        o.name = name;
        return o;
      };
      OperationObject residual = givesField("residual", "degrees", "0", "scalar");
      residual.name = "largest d d entry of the product complex";
      t.push_back({"L-M40", OperationSignature{"product_complex", {}, {factors},
                                               {degrees, integers("cells", "cells of the product complex"), integers("betti", "Betti numbers of the product complex"), residual}}});
      t.back().second.faces = {{"product_complex", "", {}}};
    }
    // L-E10: the Hodge split of an edge current on a surface's stored modes, the part beyond the kept modes by the two Poisson solves
    {
      OperationObject triangulation = reads("triangulation", "manifold", {"edges"});
      triangulation.on = "current.on";   // derived: the surface the current lies on
      OperationSignature s{"flow_split",
                           {{"mollify", "number", "1e-6", "the solve's triangulation's mollification margin (as L-M06's)"},
                            {"flip_eps", "number", "1e-6", "the solve's triangulation's flip tolerance (as L-M06's)"},
                            {"star1_floor", "number", "0", "the floor of the star of rank 1 the solve was made with (0: none)"}},
                           {reads("current", "field", {"values"}, "", "1"), reads("surface", "manifold", {"positions", "faces"}), reads("eigenvalues", "field", {"values"}, "eigenvectors.from", "0"),
                            reads("kinds", "field", {"values"}, "eigenvectors.from", "0"), reads("eigenvectors", "operator", {"values"}, "", "0", "0+1+2"), triangulation},
                           {givesField("potential", "current.on", "0", "scalar"), givesField("stream", "current.on", "0", "scalar"),
                            givesField("gradient_part", "current.on", "1", "scalar"), givesField("rotational_part", "current.on", "1", "scalar"),
                            givesField("vertex_current", "current.on", "0", "vector3"), givesField("magnitude", "current.on", "0", "scalar"),
                            givesField("coefficients", "eigenvalues.on", "0", "scalar"), givesManifold("parts", "points", {"positions"}, {"4"}, ""),
                            givesField("energies", "parts", "0", "scalar")}};
      s.faces = {{"flow_split", "", {}}};
      t.push_back({"L-E10", s});
    }
    // L-C04: values from a stated seed and distribution, and a delta, on any manifold's cells of a stated rank
    t.push_back({"L-C04", {"noise_field",
                           {{"rank", "whole", "0", "the rank of the cells the values lie on"},
                            {"seed", "whole", "", "the generator's seed (mt19937_64)"},
                            {"distribution", "text", "", "normal (mean, standard_deviation) or uniform (low, high)"},
                            {"mean", "number", "0", "the normal distribution's mean"},
                            {"standard_deviation", "number", "1", "the normal distribution's standard deviation"},
                            {"low", "number", "0", "the uniform distribution's lower end (included)"},
                            {"high", "number", "1", "the uniform distribution's upper end (excluded)"}},
                           {reads("manifold", "manifold", {})},
                           {givesField("noise", "manifold", "{rank}", "scalar")}}});
    t.back().second.faces = {{"noise_field", "", {}}};
    t.push_back({"L-C04", {"delta_field",
                           {{"rank", "whole", "0", "the rank of the cells the values lie on"},
                            {"cell", "whole", "", "the cell that holds the amplitude"},
                            {"amplitude", "number", "1", "the value at that cell"}},
                           {reads("manifold", "manifold", {})},
                           {givesField("delta", "manifold", "{rank}", "scalar")}}});
    t.back().second.faces = {{"delta_field", "", {}}};
    // ── lane wire-selection-statistics: the statistics and selection operations ──
    // L-ME10: Pearson's correlation of the rows from their covariance (a field on the product of the rows' manifold with itself, one value a pair)
    {
      OperationObject correlation = givesField("correlation", "covariance.on", "0", "scalar");
      correlation.name = "{covariance} correlation";
      correlation.unit = "1";
      t.push_back({"L-ME10", OperationSignature{"correlation_of_covariance", {}, {reads("covariance", "field", {"values"})}, {correlation}}});
      t.back().second.faces = {{"correlation", "", {}}};
    }
    // L-M04: the principal components across the members of a table (a field on members x features; the product's first factor varies fastest)
    {
      const auto named = [](OperationObject o, const std::string& name, const std::string& unit) {
        o.name = name;
        o.unit = unit;
        return o;
      };
      OperationObject axis = givesManifold("component_axis", "points", {"positions"}, {}, "");
      axis.name = "{table} components";
      OperationObject mean = named(givesField("mean", "features", "0", "scalar"), "{table} centring: mean", "{table.unit}");
      t.push_back({"L-M04", OperationSignature{"principal_components",
                                               {{"scale", "text", "\"none\"", "none: the features keep their units (the covariance's components); unit-variance: each divided by its standard deviation (the correlation's)"}},
                                               {reads("members", "manifold", {}), reads("features", "manifold", {}), reads("table", "field", {"values"}, "members*features", "0")},
                                               {axis, named(givesField("components", "component_axis*features", "0", "scalar"), "{table}: principal components (unit rows)", "1"),
                                                named(givesField("scores", "members*component_axis", "0", "scalar"), "{table}: scores on the components", "1@scale=unit-variance|{table.unit}"),
                                                named(givesField("singular_values", "component_axis", "0", "scalar"), "{table}: singular values", "{table.unit}@scale=none|1"),
                                                named(givesField("explained_variance", "component_axis", "0", "scalar"), "{table}: explained variance", ""),
                                                named(givesField("explained_variance_ratio", "component_axis", "0", "scalar"), "{table}: explained variance ratio", "1"),
                                                mean,
                                                named(givesField("divisor", "features", "0", "scalar"), "{table} centring: divisor", "{table.unit}")}}});
      t.back().second.faces = {{"principal_components", "", {}}};
    }
    // L-ME23: the stacked feature table [targets; database] from the cohort's stored features (each a field on members x the stored values' axis)
    {
      OperationObject measurements = givesManifold("measurements", "points", {"positions"}, {}, "");
      measurements.name = "{target} and {database}: the targets then the database";
      OperationObject features = givesManifold("table_features", "points", {"positions"}, {}, "");
      features.name = "{target}: feature vector";
      OperationObject table = givesField("table", "measurements*table_features", "0", "scalar");
      table.name = "{target} ; {database}";
      table.unit = "{target.unit}";
      t.push_back({"L-ME23", OperationSignature{"feature_table",
                                                {{"vector", "text", "\"flatten\"", "flatten: the values as stored, C order over member_shape; upper-triangle: per trailing slice the upper triangle with the diagonal of the leading square, the slices concatenated"},
                                                 {"member_shape", "numbers", "", "the shape of one member's stored values, in C order (their product is the stored axis's cells)"}},
                                                {reads("members", "manifold", {}), reads("values_axis", "manifold", {}), reads("target", "field", {"values"}, "members*values_axis", "0"),
                                                 reads("database", "field", {"values"}, "members*values_axis", "0")},
                                                {measurements, features, table}}});
      t.back().second.faces = {{"feature_table", "", {}}};
    }
    // L-ME23: a member's spectral feature (each band's spectrum cut to its band, side by side) and connectome feature (one matrix a band, bands last)
    {
      OperationObject spectra = reads("spectra", "field", {"values"}, "frequencies*regions", "0");
      spectra.count = "*";
      OperationObject kept = givesManifold("kept", "points", {"positions"}, {}, "");
      kept.name = "{spectra[]}: kept bins";
      OperationObject feature = givesField("feature", "kept*regions", "0", "scalar");
      feature.name = "spectral feature";
      feature.unit = "{spectra_0.unit}";
      t.push_back({"L-ME23", OperationSignature{"spectral_feature",
                                                {{"band_edges", "numbers", "", "the bands' lower and upper frequencies, Hz, both ends included: lo, hi for each spectrum in turn"}},
                                                {reads("regions", "manifold", {}), reads("frequencies", "manifold", {"positions"}), spectra},
                                                {kept, feature}}});
      t.back().second.faces = {{"spectral_feature", "", {}}};
      OperationObject matrices = reads("matrices", "field", {"values"}, "regions*regions", "0");
      matrices.count = "*";
      OperationObject axis = givesManifold("feature_axis", "points", {"positions"}, {}, "");
      axis.name = "connectome feature";
      OperationObject connectome = givesField("feature", "feature_axis", "0", "scalar");
      connectome.name = "connectome feature";
      connectome.unit = "{matrices_0.unit}";
      t.push_back({"L-ME23", OperationSignature{"connectome_feature", {}, {reads("regions", "manifold", {}), matrices}, {axis, connectome}}});
      t.back().second.faces = {{"connectome_feature", "", {}}};
    }
    // L-ME24: the identification of a cohort's members from the table [targets; database]
    {
      const auto on = [](const std::string& role, const std::string& manifold, const std::string& name, const std::string& unit) {
        OperationObject o = givesField(role, manifold, "0", "scalar");
        o.name = name;
        o.unit = unit;
        return o;
      };
      OperationObject members = givesManifold("members", "points", {"positions"}, {}, "");
      members.name = "{table}: members";
      OperationObject kinds = givesManifold("accuracy_kinds", "points", {"positions"}, {"3"}, "");
      kinds.name = "{table}: accuracies (target from database, database from target, chance)";
      t.push_back({"L-ME24", OperationSignature{"identification",
                                                {{"self_identifiability", "text", "\"all\"", "all: each correlation row z-scored over all its entries, the member included (the release's notebooks); others: the paper's formula, over the other members"}},
                                                {reads("measurements", "manifold", {}), reads("features", "manifold", {}), reads("table", "field", {"values"}, "measurements*features", "0")},
                                                {members, kinds, on("correlation", "members*members", "{table}: Pearson's r, target member by database member", "1"),
                                                 on("accuracy", "accuracy_kinds", "{table}: identification accuracy", "1"),
                                                 on("self_correlation", "members", "{table}: self-correlation", "1"), on("self_identifiability", "members", "{table}: self-identifiability", "1"),
                                                 on("icc", "features", "{table}: ICC(1,1) a feature", "1"), on("differential_power", "features", "{table}: differential power a feature", "1"),
                                                 on("group_consistency", "features", "{table}: group consistency a feature", "1")}}});
      t.back().second.faces = {{"identification", "", {}}};
    }
    // L-ME25: the identification of the PCA reconstructions at increasing numbers of components (the components, scores and centring of L-M04 on the stacked table)
    {
      const auto on = [](const std::string& role, const std::string& manifold, const std::string& name) {
        OperationObject o = givesField(role, manifold, "0", "scalar");
        o.name = name;
        o.unit = "1";
        return o;
      };
      OperationObject steps = givesManifold("steps", "points", {"positions"}, {}, "");
      steps.name = "{scores}: components asked";
      OperationObject members = givesManifold("members", "points", {"positions"}, {}, "");
      members.name = "{scores}: members";
      OperationSignature s{"identification_curve",
                           {{"steps", "numbers", "null", "the numbers of components, each from 1 to min(2n, features); not stated: the notebooks' 2, 5, then 10, 20, ... below 2n"},
                            {"self_identifiability", "text", "\"all\"", "all: each correlation row z-scored over all its entries; others: the paper's formula"}},
                           {reads("measurements", "manifold", {}), reads("component_axis", "manifold", {}), reads("features", "manifold", {}),
                            reads("components", "field", {"values"}, "component_axis*features", "0"), reads("scores", "field", {"values"}, "measurements*component_axis", "0"),
                            reads("mean", "field", {"values"}, "features", "0"), reads("divisor", "field", {"values"}, "features", "0")},
                           {steps, members, on("used", "steps", "{scores}: components used"), on("accuracy_target_from_database", "steps", "{scores}: accuracy, target from database"),
                            on("accuracy_database_from_target", "steps", "{scores}: accuracy, database from target"), on("mean_self_identifiability", "steps", "{scores}: mean self-identifiability"),
                            on("reconstructed_self_correlation", "members", "{scores}: self-correlation at the best number of components"),
                            on("reconstructed_self_identifiability", "members", "{scores}: self-identifiability at the best number of components"),
                            on("reconstructed_icc", "features", "{scores}: ICC(1,1) at the best number of components"),
                            on("reconstructed_differential_power", "features", "{scores}: differential power at the best number of components"),
                            on("reconstructed_group_consistency", "features", "{scores}: group consistency at the best number of components")}};
      s.answer = {"best_components=best_components"};
      s.faces = {{"identification_curve", "", {}}};
      t.push_back({"L-ME25", s});
    }
    // L-ME12: the aperiodic background of each row's spectrum (the power a field on frequencies x rows, the frequencies varying fastest); one field a parameter of the fit on the rows
    {
      OperationSignature s{"aperiodic_fit",
                           {{"knee", "flag", "", "true: offset - log10(knee + f^exponent); false: offset - exponent log10 f (no default)"},
                            {"fit_range", "numbers", "", "[low, high] the frequencies fitted, Hz (no default)", 2},
                            {"iterations", "whole", "", "the fit's passes, points above the fit dropped between them (no default)"},
                            {"threshold", "number", "", "a point above the fit by more than this many standard deviations is dropped (no default)"}},
                           {reads("rows", "manifold", {}), reads("frequencies", "manifold", {"positions"}), reads("power", "field", {"values"}, "frequencies*rows", "0")},
                           {}};
      for (const auto& [role, name] : std::vector<std::pair<std::string, std::string>>{{"offset", "offset"}, {"exponent", "exponent"}, {"knee", "knee"}, {"r2", "r squared"}, {"points_used", "points used"}}) {
        s.gives.push_back(givesField(role, "rows", "0", "scalar"));
        s.gives.back().name = "{power}: aperiodic " + name;
      }
      s.faces = {{"aperiodic_fit", "", {}}};
      t.push_back({"L-ME12", s});
    }
    // L-M24: the zero-lag mixing of a band: sqrt(Re C / (trace Re C / M)) of a cross-spectrum (a field on M x M held as its draws), a dense operator on the factor
    {
      OperationObject mixing = givesOperator("mixing", "dense", "spectrum.on.0", "0", "spectrum.on.0", "0");
      mixing.name = "{spectrum} zero-lag mixing";
      t.push_back({"L-M24", OperationSignature{"zero_lag_mixing", {}, {reads("spectrum", "field", {"draws", "right_draws?", "weights?"})}, {mixing}}});
      t.back().second.faces = {{"zero_lag_mixing", "", {}}};
    }
    // L-E09: the conduction of a current dipole on a lattice, its conductivity from the LIST of the cubes' inside fractions of nested surfaces (innermost
    // first), or, mixing cut_cell, from the LIST of those surfaces; every field on the volume's cells; the solve as the answer
    {
      OperationObject inside = reads("inside", "field", {"values"}, "volume", "3");
      inside.count = "*";
      OperationObject surfaces = reads("surfaces", "manifold", {"positions", "faces"});
      surfaces.count = "*";
      surfaces.optional = true;
      OperationSignature s{"conductionOnLattice",
                           {{"conductivity", "numbers", "", "S/m of each region: inside the first surface first, the outside last (one more than the inside fractions)"},
                            {"dipole_position", "numbers", "", "the dipole's position, mm", 3},
                            {"dipole_moment", "numbers", "", "the dipole's moment, A.m", 3},
                            {"tolerance", "number", "", "the relative residual the conjugate gradients stop at"},
                            {"max_iterations", "whole", "", "the most conjugate-gradient iterations"},
                            {"mixing", "text", "", "how a cube of several regions mixes them: arithmetic, harmonic, or cut_cell (each edge's conductance from the sub-points of its dual face)"},
                            {"supersampling", "whole", "null", "mixing cut_cell: the sub-points along each axis of a cube, an even whole number of at least 2"}},
                           {reads("volume", "manifold", {}), inside, surfaces},
                           {}};
      for (const auto& [role, cell, unit, name] : std::vector<std::tuple<std::string, std::string, std::string, std::string>>{
               {"conductivity", "3", "S/m", "conductivity"}, {"primary", "1", "A", "primary current"}, {"source_density", "0", "A", "source density"},
               {"potential", "0", "V", "potential"}, {"electric", "1", "V", "electric field"}, {"volume_current", "1", "A", "volume current"}, {"current", "1", "A", "total current"}}) {
        s.gives.push_back(givesField(role, "volume", cell, "scalar"));
        s.gives.back().unit = unit;
        s.gives.back().name = name;
      }
      s.answer = {"solve{iterations,relative_residual,conductor_points}=solve"};
      s.faces = {{"lattice_conduction", "", {}}};
      t.push_back({"L-E09", s});
    }
    // L-H04: the derivatives and metrics of a tetrahedral mesh (kind volume, its tetrahedra the array `volumes`)
    {
      OperationSignature s{"calculusOfTetrahedra",
                           {{"metric", "text", "", "circumcentric or barycentric (the diagonal stars of that dual) or whitney (the Whitney mass matrices)"}},
                           {reads("manifold", "manifold", {"positions", "volumes"}), reads("conductivity", "field", {"values"}, "manifold", "3")},
                           {}};
      s.reads[1].optional = true;
      s.faces = {{"volume_calculus", "", {}}};
      for (int k = 0; k < 3; ++k) {
        s.gives.push_back(givesOperator("d" + std::to_string(k), "csr", "manifold", std::to_string(k), "manifold", std::to_string(k + 1)));
        s.gives.back().name = "{manifold}_d" + std::to_string(k);
      }
      for (int k = 0; k < 4; ++k) {
        s.gives.push_back(givesOperator("metric" + std::to_string(k), "csr", "manifold", std::to_string(k), "manifold", std::to_string(k)));
        s.gives.back().name = "{manifold}_{metric}_" + std::to_string(k);
      }
      t.push_back({"L-H04", s});
    }
    // THE FIELDS ON A LATTICE: a bank of the gain library read on a lattice's frequency radius, its pointwise steps and the sheet detector's stages (L-F02, L-P12,
    // L-P13, L-T02, L-P02, L-S13, L-ME20). A bank's read is a field of [voxels x levels] values (a member a level: `members_count` channels).
    {
      const auto membersParameter = [] {
        return OperationParameter{"members", "records", "", "the bank's members, each {shape: a real shape of the gain library, parameters: its named numbers, multiplier: no default, 1 for none}"};
      };
      const auto levelsOn = [](OperationObject o, const std::string& name, const std::string& unit) {
        o.name = name;
        o.unit = unit;
        return o;
      };
      // L-F02 on a lattice's frequency radius: the bank read at the volume's points or at a finer lattice (read_shape); the roles by the Riesz order
      {
        OperationSignature s{"readBankOnLattice",
                             {{"riesz_order", "whole", "", "is 0 (the band), 1 (the band and its three Riesz parts) or 2 (the Riesz transform twice: six components); it has no default"},
                              membersParameter(),
                              {"read_shape", "numbers", "null", "the three counts of a finer lattice to read at; not stated: the volume's own points", 3}},
                             {reads("spectrum", "field", {"values"}, "", "0"), reads("volume", "manifold", {})},
                             {}};
        OperationObject lattice = givesManifold("lattice", "lattice", {"voxel_to_mm"}, {"read_shape0", "read_shape1", "read_shape2"}, "");
        lattice.name = "{volume} read";
        lattice.when = "read_shape";
        s.gives.push_back(lattice);
        const std::vector<std::pair<std::string, std::string>> components{{"band", "0"}, {"even", "1"}, {"odd_0", "1"}, {"odd_1", "1"}, {"odd_2", "1"},
                                                                         {"h_00", "2"}, {"h_11", "2"}, {"h_22", "2"}, {"h_01", "2"}, {"h_02", "2"}, {"h_12", "2"}};
        for (const auto& [role, order] : components) {
          OperationObject o = levelsOn(givesField(role, "lattice|volume", "0", "scalar"), "{spectrum} " + role, "{spectrum.unit}");
          o.channels = "members_count";
          o.when = "riesz_order=" + order;
          s.gives.push_back(o);
        }
        s.gives.push_back(levelsOn(givesManifold("levels", "points", {"positions"}, {"members_count"}, "=level"), "{spectrum} levels", ""));
        s.gives.push_back(levelsOn(givesField("noise_gain", "levels", "0", "scalar"), "{spectrum} noise gain", ""));
        s.faces = {{"lattice_bank", "", {}}};
        t.push_back({"L-F02", s});
      }
      // L-F02 on a lattice's spectrum: the spectrum times a product of factors, each {kind, ...}; a stored factor's gain is a field of one value a bin
      {
        OperationObject gains = reads("gains", "field", {"values"}, "", "0");
        gains.count = "*";
        gains.optional = true;
        OperationSignature s{"applyGainOnLattice",
                             {{"factors", "records", "", "the factors, each {kind: shape (shape, parameters, multiplier as a bank's member) | riesz (axis) | derivative (axis) | inverse_laplacian | box (width: three lengths) | power (exponent) | stored (gain: the index of a field of the list `gains`)}"}},
                             {reads("spectrum", "field", {"values"}, "", "0"), reads("volume", "manifold", {}), gains},
                             {levelsOn(givesField("spectrum", "spectrum.on", "0", "complex"), "{spectrum} with a gain", "{spectrum.unit}")}};
        s.faces = {{"lattice_gain", "", {}, {{"factors.gain", "gains"}}}};
        t.push_back({"L-F02", s});
      }
      const auto levelsGive = [&](const std::string& role, const std::string& on, const std::string& name, const std::string& unit, const std::string& channels = "") {
        OperationObject o = levelsOn(givesField(role, on, "0", "scalar"), name, unit);
        o.channels = channels;
        return o;
      };
      // L-P12: the eigenvalues and the eigenvector of the largest of a symmetric 3 x 3 field a voxel and level
      {
        const std::vector<std::string> h{"h_00", "h_11", "h_22", "h_01", "h_02", "h_12"};
        OperationSignature s{"symmetricEigenOfLevels", {}, {}, {}};
        for (std::size_t k = 0; k < h.size(); ++k) s.reads.push_back(reads(h[k], "field", {"values"}, k == 0 ? "" : "h_00.on", "0"));
        for (const char* role : {"largest", "middle", "smallest", "direction_0", "direction_1", "direction_2"}) s.gives.push_back(levelsGive(role, "h_00.on", role, "{h_00.unit}", "h_00_channels"));
        s.faces = {{"lattice_symmetric_eigen", "", {}}};
        t.push_back({"L-P12", s});
      }
      // L-P13: the best level of a bank a voxel, refined by a parabola between levels
      {
        OperationSignature s{"argmaxOverLevels",
                             {{"level_values", "numbers", "", "the value of each level, one number a level"},
                              {"logarithmic", "flag", "", "whether the refinement between levels is on the logarithm of their values (no default)"}},
                             {reads("score", "field", {"values"}, "", "0")},
                             {levelsGive("best", "score.on", "best", "{score.unit}"), levelsGive("level", "score.on", "level", ""), levelsGive("index", "score.on", "level index", "")}};
        s.faces = {{"lattice_argmax_levels", "", {}}};
        t.push_back({"L-P13", s});
      }
      // L-T02: the monogenic signal of a bank's order-1 read
      {
        OperationSignature s{"monogenicOfRieszReads", {}, {reads("even", "field", {"values"}, "", "0")}, {}};
        for (int d = 0; d < 3; ++d) s.reads.push_back(reads("odd_" + std::to_string(d), "field", {"values"}, "even.on", "0"));
        s.gives = {levelsGive("amplitude", "even.on", "amplitude", "{even.unit}", "even_channels"), levelsGive("phase", "even.on", "phase", "rad", "even_channels")};
        for (int d = 0; d < 3; ++d) s.gives.push_back(levelsGive("orientation_" + std::to_string(d), "even.on", "orientation " + std::to_string(d), "", "even_channels"));
        s.faces = {{"lattice_monogenic", "", {}}};
        t.push_back({"L-T02", s});
      }
      // L-P02: min(field, level)
      {
        OperationSignature s{"clipAbove",
                             {{"level", "number", "", "the value above which the field is cut (the grey-matter level)"}},
                             {reads("field", "field", {"values"}, "", "0")},
                             {levelsGive("clipped", "field.on", "clipped", "{field.unit}", "field_channels")}};
        s.faces = {{"lattice_clip", "", {}}};
        t.push_back({"L-P02", s});
      }
      // L-S13: where a thin dark sheet lies
      {
        OperationSignature s{"sheetPositionOfRieszReads",
                             {membersParameter(),
                              {"noise_sigma", "number", "", "the standard deviation of the volume's noise, in its own units"},
                              {"noise_multiple", "number", "", "how many noise levels an energy must exceed to count"},
                              {"regularisation", "number", "", "added to the total amplitude so that quiet places read zero, above 0"},
                              {"energy_tie_break", "number", "", "the share of the dark-even energy added to the score to order equal congruencies"},
                              {"structure_sigma", "number", "", "the width of the Gaussian that smooths the structure tensor, in the lattice's length unit"},
                              {"suppression_step", "number", "", "the distance along the normal at which a ridge is compared, in the lattice's length unit"},
                              {"congruency_threshold", "number", "", "the congruency a ridge must exceed"}},
                             {reads("even", "field", {"values"}, "", "0")},
                             {}};
        for (int d = 0; d < 3; ++d) s.reads.push_back(reads("odd_" + std::to_string(d), "field", {"values"}, "even.on", "0"));
        s.reads.push_back(reads("noise_volume", "manifold", {}));
        s.gives = {levelsGive("congruency", "even.on", "congruency", ""), levelsGive("score", "even.on", "score", ""), levelsGive("position", "even.on", "position", "")};
        for (int d = 0; d < 3; ++d) s.gives.push_back(levelsGive("normal_" + std::to_string(d), "even.on", "normal " + std::to_string(d), ""));
        s.faces = {{"sheet_position", "", {}}};
        t.push_back({"L-S13", s});
      }
      // L-ME20: the width of a sheet at its position
      {
        OperationSignature s{"sheetWidthAtPosition",
                             {{"reference_sigma", "number", "", "the width of the Gaussian the Hessian was read at, in the lattice's length unit"},
                              {"blur_sigma", "number", "", "the width of the volume's own blur (its voxel and point spread), in the same unit"},
                              {"outside_ratio", "number", "", "the intensity of the sheet's tissue over that around it (what the contrast is taken of), below 1"},
                              {"probe_distance", "number", "", "how far either side along the normal the low-passed volume is read"},
                              {"minimum_contrast", "number", "", "the smallest contrast divided by, above 0"},
                              {"lookup_points", "whole", "", "the points of the mass-to-width table, at least 2"}},
                             {reads("position", "field", {"values"}, "", "0")},
                             {levelsGive("width", "position.on", "width", "mm")}};
        for (const char* role : {"normal_0", "normal_1", "normal_2", "largest", "lowpass"}) s.reads.push_back(reads(role, "field", {"values"}, "position.on", "0"));
        s.faces = {{"sheet_width", "", {}}};
        t.push_back({"L-ME20", s});
      }
    }
    // THE LATTICE AND THE TETRAHEDRAL MESH: fill, conduction, Biot-Savart, reads at points, field lines (L-M35, L-E09, L-M33, L-M25, L-DR04, L-M45, L-M15). One row an
    // operation, an implementation by the kind of manifold it reads: finite integration on a lattice's cells, finite elements on a tetrahedral mesh (#495)
    {
      const auto named = [](OperationObject o, const std::string& name, const std::string& unit) {
        o.name = name;
        o.unit = unit;
        return o;
      };
      const auto meshRead = [](const std::string& from) { return reads("mesh", "manifold", {"positions", "volumes"}, from); };
      const auto optionalRead = [](OperationObject o) {
        o.optional = true;
        return o;
      };
      // L-M35: each surface's inside fraction a cube
      {
        OperationObject surfaces = reads("surfaces", "manifold", {"positions", "faces"});
        surfaces.count = "*";
        OperationObject inside = named(givesField("inside", "volume", "3", "scalar"), "inside fraction", "1");
        inside.count = "surfaces_count";
        OperationSignature s{"insideFractionsOnLattice",
                             {{"supersampling", "whole", "", "the sub-points along each axis of a cube (s^3 a cube), a whole number of at least 1"}},
                             {reads("volume", "manifold", {}), surfaces},
                             {inside}};
        s.faces = {{"lattice_fill", "", {}}};
        t.push_back({"L-M35", s});
      }
      // L-M33 on a lattice: the vector potential and the magnetic flux of a current on the 1-cells
      {
        OperationSignature s{"biotSavartOnLattice",
                             {{"permeability", "number", "", "mu_0, T.m/A"}},
                             {reads("current", "field", {"values"}, "", "1")},
                             {named(givesField("vector_potential", "current.on", "1", "scalar"), "vector potential", "Wb"), named(givesField("magnetic", "current.on", "2", "scalar"), "magnetic flux", "Wb")}};
        s.faces = {{"lattice_biot_savart", "", {}}};
        t.push_back({"L-M33", s});
      }
      // L-M25 on a lattice: a form read at points as its density
      {
        OperationSignature s{"readOnLattice",
                             {{"measure", "text", "", "point (trilinear on the points), or the density over the cell's measure: edge (per m), dual_face or face (per m^2)"}},
                             {reads("field", "field", {"values"}), reads("points", "manifold", {"positions"})},
                             {}};
        OperationObject point = named(givesField("values", "points", "0", "scalar"), "{field} at points", "{field.unit}");
        point.when = "measure=point";
        s.gives.push_back(point);
        for (const char* measure : {"edge", "dual_face", "face"}) {
          OperationObject o = named(givesField("values", "points", "0", "vector3"), "{field} at points", std::string("{field.unit}") + (std::string(measure) == "edge" ? "/m" : "/m^2"));
          o.when = std::string("measure=") + measure;
          s.gives.push_back(o);
        }
        s.faces = {{"lattice_read_points", "", {}}};
        t.push_back({"L-M25", s});
      }
      // L-DR04 on a lattice: the lines of a form's density from the seeds
      {
        OperationObject paths = givesManifold("paths", "points", {"positions"}, {}, "volume");
        paths.name = "{field} lines";
        OperationSignature s{"streamlinesOnLattice",
                             {{"measure", "text", "", "edge (per m), dual_face or face (per m^2): the density the lines follow"},
                              {"step", "number", "", "the step along a line, mm"},
                              {"max_steps", "whole", "", "the most steps each way from a seed"},
                              {"stop_fraction", "number", "", "a line ends where the density falls below this fraction of its seed's"}},
                             {reads("field", "field", {"values"}), reads("seeds", "manifold", {"positions"}), reads("volume", "manifold", {}, "field.on")},
                             {paths, named(givesField("line", "paths", "0", "labelling"), "{field} line", ""), named(givesField("magnitude", "paths", "0", "scalar"), "{field} density along the lines", "")}};
        s.faces = {{"lattice_streamlines", "", {}}};
        t.push_back({"L-DR04", s});
      }
      // L-M45: the conforming tetrahedral mesh cut from a lattice at nested closed surfaces
      {
        OperationObject surfaces = reads("surfaces", "manifold", {"positions", "faces"});
        surfaces.count = "*";
        OperationObject mesh = givesManifold("mesh", "volume", {"positions", "volumes"}, {}, "");
        mesh.name = "{volume} tetrahedra";
        OperationObject tissue = named(givesField("tissue", "mesh", "3", "labelling"), "tissue", "");
        tissue.labels = {"@region_names"};
        OperationObject quality = named(givesField("quality", "mesh", "3", "scalar"), "dihedral angles (least, greatest)", "degree");
        quality.channels = "2";
        OperationSignature s{"cutLatticeToTetrahedra",
                             {{"snap", "number", "", "a fraction of the least spacing in [0, 0.5): vertices nearer a surface than it move onto the surface"},
                              {"outside", "text", "", "keep or drop: the region outside the last surface"},
                              {"region_names", "texts", "null", "one name a region, inside the first surface first and the outside last"}},
                             {reads("volume", "manifold", {}), surfaces},
                             {mesh, tissue, quality}};
        s.answer = {"cut{snapped,snaps_refused,cut_vertices,cut_tetrahedra}=cut"};
        s.faces = {{"lattice_tetrahedra", "", {}}};
        t.push_back({"L-M45", s});
      }
      // L-M15: a value for each cell from the code of the part it lies in
      {
        OperationSignature s{"expandByLabelling",
                             {{"values", "numbers", "", "one value a code of the labelling, code 0 first"}, {"unit", "text", "", "the values' unit"}},
                             {reads("labelling", "field", {"values"})},
                             {named(givesField("values", "labelling.on", "=labelling", "scalar"), "{labelling} expanded", "{unit}")}};
        s.faces = {{"expand_labelling", "", {}}};
        t.push_back({"L-M15", s});
      }
      // L-E09 on a tetrahedral mesh: the conduction of a current dipole by finite elements. The head-model source models (saint_venant, partial_integration,
      // multipolar_venant, subtraction) are parameters of this operation until the neuro package takes the head model (#493)
      {
        OperationSignature s{"conductionOnTetrahedra",
                             {{"dipole_position", "numbers", "", "the dipole's position, mm", 3},
                              {"dipole_moment", "numbers", "", "the dipole's moment, A.m", 3},
                              {"tolerance", "number", "", "the relative residual the conjugate gradients stop at"},
                              {"max_iterations", "whole", "", "the most conjugate-gradient iterations"},
                              {"source", "text", "\"saint_venant\"", "the source model: saint_venant, partial_integration, multipolar_venant or subtraction"},
                              {"reference_length", "number", "20", "the Venant moments' length scale, mm"},
                              {"weighting_exponent", "whole", "1", "the exponent of the monopoles' distance weights"},
                              {"relaxation", "number", "1e-6", "the weight of the monopoles' size against the moments' misfit"},
                              {"restrict", "flag", "true", "monopoles only on the tetrahedra of the dipole's conductivity"},
                              {"moments", "whole", "3", "saint_venant: each axis's exponent below it (3: orders 0 to 2)"},
                              {"mixed_moments", "flag", "true", "saint_venant: moments of exponents on several axes at once"},
                              {"boundary_quadrature", "whole", "4", "subtraction: the Gauss points an axis on each boundary face"}},
                             {reads("manifold", "manifold", {"positions", "volumes"}), reads("conductivity", "field", {"values"}, "manifold", "3")},
                             {named(givesField("source_density", "manifold", "0", "scalar"), "source density", "A"), named(givesField("potential", "manifold", "0", "scalar"), "potential", "V"),
                              named(givesField("volume_current", "manifold", "3", "vector3"), "volume current", "A/m^2")}};
        OperationObject correction = named(givesField("correction_current", "manifold", "3", "vector3"), "correction current (subtraction: -sigma grad w)", "A/m^2");
        correction.when = "source=subtraction";
        s.gives.push_back(correction);
        s.answer = {"solve{iterations,relative_residual,conductor_vertices}=solve"};
        s.faces = {{"volume_conduction", "", {}}};
        t.push_back({"L-E09", s});
      }
      // L-M25 on a tetrahedral mesh: a 0-form read at points
      {
        OperationSignature s{"readOnTetrahedra",
                             {{"outside_distance", "number", "0", "how far outside the mesh a point is still read (at the nearest point of the nearest tetrahedron), mm; 0: NaN outside the mesh"}},
                             {reads("field", "field", {"values"}, "", "0"), reads("points", "manifold", {"positions"}), meshRead("field.on")},
                             {named(givesField("values", "points", "0", "scalar"), "{field} at points", "{field.unit}"), named(givesField("inside", "points", "0", "scalar"), "inside the mesh", "")}};
        s.faces = {{"volume_read_points", "", {}}};
        t.push_back({"L-M25", s});
      }
      // L-M33 on a tetrahedral mesh: B of a volume current at points
      {
        OperationObject conductivity = optionalRead(reads("conductivity", "field", {"values"}, "mesh", "3"));
        OperationObject normals = optionalRead(reads("normals", "field", {"values"}, "points", "0"));
        OperationSignature s{"biotSavartOnTetrahedra",
                             {{"permeability", "number", "", "mu_0, T.m/A"},
                              {"dipole_position", "numbers", "null", "the primary dipole's position, mm (with dipole_moment): added as a current element", 3},
                              {"dipole_moment", "numbers", "null", "the primary dipole's moment, A.m (with dipole_position)", 3},
                              {"boundary_quadrature", "whole", "4", "with a conductivity: the Gauss points an axis on each face where the conductivity jumps"},
                              {"field", "text", "\"direct\"", "how B is summed: grid (B once on a lattice by the FFT, then read at each point) or direct (every element at every point)"},
                              {"grid_spacing", "number", "3", "grid: the lattice's spacing, mm"},
                              {"grid_padding", "number", "20", "grid: mm of lattice round the current and the points"},
                              {"grid_exact_within", "number", "0", "grid: the tetrahedra within this many lattice spacings of a point are summed in closed form (0: none)"},
                              {"exact_within", "number", "5", "direct: the tetrahedra within this many of their longest edges of a point are summed in closed form"}},
                             {reads("current", "field", {"values"}, "", "3"), reads("points", "manifold", {"positions"}), meshRead("current.on"), conductivity, normals},
                             {named(givesField("magnetic", "points", "0", "vector3"), "magnetic field", "T")}};
        OperationObject along = named(givesField("normal_component", "points", "0", "scalar"), "magnetic field along the normals", "T");
        along.when = "+normals";
        s.gives.push_back(along);
        s.faces = {{"volume_biot_savart", "", {}}};
        t.push_back({"L-M33", s});
      }
      // L-DR04 on a tetrahedral mesh: the lines of a vector on the tetrahedra (kind current), or of the field of a volume current (kind magnetic); and the seeds round a
      // source (kind source_sphere, moment_circles)
      const auto lineGives = [&](const std::string& unit) {
        OperationObject paths = givesManifold("paths", "points", {"positions"}, {}, "mesh");
        paths.name = "{vector} lines";
        std::vector<OperationObject> gives{paths, named(givesField("line", "paths", "0", "labelling"), "line of each point", ""), named(givesField("magnitude", "paths", "0", "scalar"), "magnitude along the lines", unit),
                                           named(givesField("closed", "seeds", "0", "scalar"), "line returned to its seed", ""), named(givesField("length", "seeds", "0", "scalar"), "line length", "mm"),
                                           named(givesField("ends_undefined", "seeds", "0", "scalar"), "line ends where the field is undefined", "")};
        return gives;
      };
      const auto traceParameters = [] {
        return std::vector<OperationParameter>{{"step", "number", "", "mm of arc a Runge-Kutta step"},
                                               {"max_length", "number", "", "mm of arc a way from the seed, at most"},
                                               {"closing", "flag", "true", "a forward way that returns to its seed ends there, the line closed"}};
      };
      {
        OperationSignature s{"streamlinesOfCurrent",
                             traceParameters(),
                             {reads("field", "field", {"values"}, "", "3"), reads("seeds", "manifold", {"positions"}), meshRead("field.on"), optionalRead(reads("conductivity", "field", {"values"}, "mesh", "3"))},
                             lineGives("A/m^2")};
        s.parameters.push_back({"interpolation", "text", "\"recovered\"", "recovered (second order: the patch recovery of the vectors at the vertices, linear between them), cell (the vector of the tetrahedron) or vertex (linear between the vertices' volume-weighted means)"});
        for (auto& g : s.gives) g.name = g.name.empty() ? g.name : g.name;
        s.gives[0].name = "{field} lines";
        s.faces = {{"volume_streamlines", "kind=current", {}}};
        t.push_back({"L-DR04", s});
      }
      {
        OperationSignature s{"streamlinesOfMagneticField",
                             traceParameters(),
                             {reads("current", "field", {"values"}, "", "3"), reads("seeds", "manifold", {"positions"}), meshRead("current.on"), optionalRead(reads("conductivity", "field", {"values"}, "mesh", "3"))},
                             lineGives("T")};
        s.gives[0].name = "{current} lines";
        s.parameters.push_back({"permeability", "number", "", "mu_0, T.m/A"});
        s.parameters.push_back({"dipole_position", "numbers", "null", "the primary dipole's position, mm (with dipole_moment)", 3});
        s.parameters.push_back({"dipole_moment", "numbers", "null", "the primary dipole's moment, A.m (with dipole_position)", 3});
        s.parameters.push_back({"boundary_quadrature", "whole", "4", "with a conductivity: the Gauss points an axis on each face where the conductivity jumps"});
        s.parameters.push_back({"field", "text", "\"grid\"", "how B is summed: grid (B once on a lattice by the FFT, read at every stage) or direct (every element at every point)"});
        s.parameters.push_back({"grid_spacing", "number", "3", "grid: the lattice's spacing, mm"});
        s.parameters.push_back({"grid_padding", "number", "20", "grid: mm of lattice round the current and the seeds (at most `max_length`)"});
        s.parameters.push_back({"grid_exact_within", "number", "0", "grid: the tetrahedra within this many lattice spacings of a point are summed in closed form (0: none)"});
        s.parameters.push_back({"exact_within", "number", "5", "direct: the tetrahedra within this many of their longest edges of a point are summed in closed form"});
        s.faces = {{"volume_streamlines", "kind=magnetic", {}}};
        t.push_back({"L-DR04", s});
      }
      {
        OperationObject seeds = givesManifold("seeds", "points", {"positions"}, {}, "mesh");
        seeds.name = "seeds";
        OperationSignature s{"seedsOnSphere",
                             {{"dipole_position", "numbers", "", "the source's position, mm", 3},
                              {"radius", "number", "", "the sphere's radius, mm"},
                              {"count", "whole", "", "the seeds to take, a whole number of at least 1"},
                              {"candidates", "whole", "4096", "the points of equal area read: at least `count`"},
                              {"interpolation", "text", "\"recovered\"", "recovered, cell or vertex (as the lines')"}},
                             {reads("field", "field", {"values"}, "", "3"), meshRead("field.on"), optionalRead(reads("conductivity", "field", {"values"}, "mesh", "3"))},
                             {seeds, named(givesField("weight", "seeds", "0", "scalar"), "outflow at the seeds", "A/m^2")}};
        s.faces = {{"volume_seeds", "kind=source_sphere", {}}};
        t.push_back({"L-DR04", s});
      }
      {
        OperationObject seeds = givesManifold("seeds", "points", {"positions"}, {}, "");
        seeds.name = "seeds";
        OperationSignature s{"seedsOnCircles",
                             {{"dipole_position", "numbers", "", "the source's position, mm", 3},
                              {"dipole_moment", "numbers", "", "the moment, A.m: the circles' axis", 3},
                              {"radii", "numbers", "", "the circles' radii from the axis, mm"},
                              {"heights", "numbers", "", "the circles' heights along the axis from the source, mm"},
                              {"around", "whole", "1", "the points round each circle, at least 1"}},
                             {},
                             {seeds, named(givesField("weight", "seeds", "0", "scalar"), "outflow at the seeds", "")}};
        s.faces = {{"volume_seeds", "kind=moment_circles", {}}};
        t.push_back({"L-DR04", s});
      }
    }
    // L-ME06: the power of a Hermitian cross-spectrum on a surface's modes: the kept modes' line (its count known only when the step runs), lambda and p on it
    {
      OperationObject line = reads("line", "manifold", {});
      line.on = "eigenvectors.from";   // derived: the modes' line, whose frame the made line keeps
      OperationSignature s{"powerOnModes",
                           {},
                           {reads("spectrum", "field", {"draws", "right_draws?", "weights?"}), reads("interpolation", "operator", {"values"}, "", "", "0"),
                            reads("eigenvalues", "field", {"values"}, "eigenvectors.from", "0"), reads("kinds", "field", {"values"}, "eigenvectors.from", "0"),
                            reads("eigenvectors", "operator", {"values"}, "", "0"), reads("mass", "operator", {"data", "indices", "indptr"}, "", "0", "0"), line},
                           {givesManifold("modes", "points", {"positions"}, {}, "line"), givesField("eigenvalues", "modes", "0", "scalar"), givesField("power", "modes", "0", "scalar")}};
      s.gives[0].name = "{spectrum} modes";
      s.gives[1].name = "{spectrum} eigenvalues";
      s.gives[1].unit = "{eigenvalues.unit}";
      s.gives[2].name = "{spectrum} power per mode";
      s.gives[2].unit = "{spectrum.unit}";
      s.reads[1].on = "spectrum.on.0";   // the interpolation maps from the spectrum's factor
      s.faces = {{"mode_power", "", {}}};
      t.push_back({"L-ME06", s});
    }
    // L-M23: the sphere a manifold's points lie on: an answer (radius, centre, rms distance), no object
    {
      OperationSignature s{"sphereThroughPoints",
                           {{"cost", "text", "\"geometric\"", "geometric (the distances to the sphere) or algebraic (closed form)"}},
                           {reads("points", "manifold", {"positions"})},
                           {}};
      s.answer = {"radius=radius", "centre=centre", "rms_distance=rms_distance", "cost:={cost}", "unit:={points.unit}"};
      s.faces = {{"fit_sphere", "", {}}};
      t.push_back({"L-M23", s});
    }
    // L-M23 with L-M25: what lies in a transition's from volume carried into its to volume: a list of surfaces through the affine, a field on the from lattice
    // read at every voxel of the to lattice
    {
      OperationObject transition = reads("transition", "operator", {"values"});
      OperationObject from = reads("from", "manifold", {}, "transition.from");
      OperationObject to = reads("to", "manifold", {}, "transition.to");
      OperationObject surfaces = reads("surfaces", "manifold", {"positions", "faces"});
      surfaces.count = "*";
      surfaces.optional = true;
      OperationObject source = reads("source", "field", {"values"}, "transition.from");
      source.optional = true;
      OperationObject carried = givesManifold("surface", "surface", {"positions", "faces=surfaces[]/faces"}, {"surfaces[]_cells0", "surfaces[]_cells1", "surfaces[]_cells2"}, "to");
      carried.count = "surfaces_count";
      carried.name = "{surfaces[]} carried";
      OperationObject field = givesField("field", "to", "0", "scalar");
      field.when = "+source";
      field.name = "{source} carried";
      field.unit = "1@level|{source.unit}";
      OperationSignature s{"carryByTransition",
                           {{"interpolation", "text", "null", "of a field: nearest or trilinear (it has no default)"},
                            {"fill", "number", "null", "of a field: the value outside the from lattice (0)"},
                            {"level", "number", "null", "of a field: when stated, values at or above it are 1 and the others 0 (a mask)"}},
                           {transition, from, to, surfaces, source},
                           {carried, field}};
      s.faces = {{"carry_by_transition", "", {{"field", "source"}}}};
      t.push_back({"L-M23", s});
    }
    // lane wire-meeg-grid-rest. L-M23: the electrode montage on a scalp. The landmarks are a points manifold of their positions (rows nasion, LPA, RPA; then nasion, inion, LPA,
    // RPA), the scalp and the landmarks in one coordinate system when both name theirs; the made points lie in the scalp's frame
    {
      OperationObject surface = reads("surface", "manifold", {"positions", "faces"});
      OperationObject landmarks = reads("landmarks", "manifold", {"positions"});
      OperationObject made = givesManifold("landmarks_with_inion", "points", {"positions"}, {"4"}, "surface");
      made.name = "{landmarks} with the inion";
      OperationSignature s{"inionFromLandmarks",
                           {{"inion", "numbers", "null", "the inion [x, y, z] in the scalp's unit; not stated: the convention (the farthest point where the line from the nasion through the midpoint of the preauricular points crosses the scalp)", 3}},
                           {surface, landmarks},
                           {made}};
      s.faces = {{"inion_from_landmarks", "", {}}};
      t.push_back({"L-M23", s});
    }
    {
      OperationObject surface = reads("surface", "manifold", {"positions", "faces"});
      OperationObject landmarks = reads("landmarks", "manifold", {"positions"});
      OperationObject made = givesManifold("positions", "points", {"positions"}, {"345"}, "surface");
      made.name = "10-05 positions on {surface}";
      made.record = {"cz_iterations=cz_iterations", "cz_residual=cz_residual", "landmark_shift=landmark_shift"};
      // lane route-inputs: the positions' names, a labelling of the points (point k is code k) whose names the implementation gives (the 10-05 names)
      OperationObject point_names = givesField("names", "positions", "0", "labelling", {"&names"});
      point_names.name = "10-05 names on {surface}";
      OperationSignature s{"tenFivePositions",
                           {{"tolerance", "number", "1e-7", "when Cz stops moving: a fraction of the nasion - inion distance"},
                            {"max_iterations", "whole", "100", "the most iterations Cz takes before the step refuses"}},
                           {surface, landmarks},
                           {made, point_names}};
      s.faces = {{"eeg_montage_1005", "", {}}};
      t.push_back({"L-M23", s});
    }
    // THE SPACE-TIME VIEWS
    // L-DR01: a field on the product of a surface and a line restricted to the geodesic path between two vertices (read at the path's points, L-M14), and the
    // speed of the pattern along the path. Its path is a made points manifold, its restricted field lies on the product of that path and the line (made when the
    // step runs: its count of points is the path's)
    {
      OperationObject surface = reads("surface", "manifold", {"positions", "faces"}, "field.on.0");
      OperationObject line = reads("line", "manifold", {}, "field.on.1");
      OperationObject path = givesManifold("path", "points", {"positions"}, {}, "surface");
      path.name = "{surface} path";
      OperationObject arclength = givesField("arclength", "path", "0", "scalar");
      arclength.name = "{surface} path arclength";
      arclength.unit = "{path.unit}";
      OperationObject restricted = givesField("restricted", "path*line", "0", "scalar");
      restricted.name = "{field} along the path";
      restricted.unit = "rad@part=phase|{field.unit}";
      OperationObject record = givesManifold("record", "points", {"positions"}, {"1"}, "");
      record.name = "speed along the path";
      OperationObject speed = givesField("speed", "record", "0", "scalar");
      speed.name = "speed along the path";
      speed.unit = "{path.unit}/{line.unit}";
      OperationSignature s{"restrictToGeodesicPath",
                           {{"from", "whole", "", "the path's first vertex"},
                            {"to", "whole", "", "the path's last vertex"},
                            {"spacing", "number", "", "the equal steps of arc length the path's points are placed at, above 0 (the positions' unit)"},
                            {"part", "text", "\"values\"", "of a complex field: real, imag, abs or phase; of a real field: values"}},
                           {reads("field", "field", {"values"}), surface, line},
                           {path, arclength, restricted, record, speed}};
      s.faces = {{"restrict_to_path", "", {}}};
      t.push_back({"L-DR01", s});
    }
    // L-P04: the row of a cross-spectrum at one seed vertex, from the cross-spectrum as a field on M x M or from its draws on M
    {
      OperationObject spectrum = reads("spectrum", "field", {"values"});
      spectrum.optional = true;
      OperationObject draws = reads("draws", "field", {"values"});
      draws.optional = true;
      OperationObject surface = reads("surface", "manifold", {}, "spectrum.on.0|draws.on");
      OperationObject coherence = givesField("coherence", "surface", "0", "scalar");
      coherence.name = "coherence with the seed";
      coherence.unit = "1";
      OperationObject lag = givesField("lag", "surface", "0", "scalar");
      lag.name = "lag to the seed";
      lag.unit = "s";
      OperationObject power = givesField("power", "surface", "0", "scalar");
      power.name = "power";
      power.unit = "{spectrum.unit}|{draws.unit}^2";
      OperationSignature s{"seedRowOf",
                           {{"seed", "whole", "", "the seed vertex"}, {"frequency", "number", "", "the frequency the cross-spectrum is read at, above 0 (Hz)"}},
                           {spectrum, draws, surface},
                           {coherence, lag, power}};
      s.faces = {{"seed_row", "", {}}};
      t.push_back({"L-P04", s});
    }
    // L-R02: the sharp of an edge current on the named edges of a surface: its vector at each vertex
    {
      OperationObject surface = reads("surface", "manifold", {"positions", "faces", "edges"}, "current.on");
      OperationObject vectors = givesField("vectors", "surface", "0", "vector3");
      vectors.name = "{current} at the vertices";
      vectors.unit = "{current.unit}";
      OperationSignature s{"sharpOnNamedEdges", {}, {reads("current", "field", {"values"}, "", "1"), surface}, {vectors}};
      s.faces = {{"edge_vectors", "", {}}};
      t.push_back({"L-R02", s});
    }
    // L-M21: the local chart of a surface about a vertex: each vertex's geodesic polar coordinates, written as (r cos theta, r sin theta)
    {
      OperationObject chart = givesField("chart", "surface", "0", "vector2");
      chart.channels = "2";
      chart.name = "{surface} chart about {centre}";
      chart.unit = "{surface.unit}";
      OperationSignature s{"logMapChart",
                           {{"centre", "whole", "", "the vertex the chart is about"}, {"mesh", "text", "", "intrinsic (mollified, Delaunay flips) or embedded: the surface's own triangles"}},
                           {reads("surface", "manifold", {"positions", "faces"})},
                           {chart}};
      s.faces = {{"log_map", "", {}}};
      t.push_back({"L-M21", s});
    }
    // wire-geometry: THE STRUCTURAL CONNECTOME (L-ME11 and L-M19, compute/src/anatomy/operation_implementations.cpp). The ends of fibers are a points manifold, a
    // vertex of the end surface a code of a labelling on it, a gate a labelling on a line of the fibers' ordinals, a partition's memberships and counts and the vertex
    // matrix operators (CSR) on the surface's vertices or on a line of the regions' ordinals.
    {
      OperationObject ends = givesManifold("ends", "points", {"positions"}, {"2 * fibers_cells0 / points_per_fiber"}, "");
      ends.name = "ends of {fibers}";
      OperationSignature s{"fiberEnds",
                           {{"points_per_fiber", "whole", "", "the points of each fiber, 2 or more"},
                            {"precision", "text", "\"stored\"", "stored (the bundle's), float64 or float32: the ends in that precision, an explicit conversion of the 2nF ends"}},
                           {reads("fibers", "field", {"values"})},
                           {ends}};
      s.faces = {{"fiber_ends", "", {}}};
      t.push_back({"L-ME11", s});
    }
    {
      OperationObject vertex = givesField("vertex", "points", "0", "labelling");
      vertex.name = "nearest vertex of {points}";
      OperationObject distance = givesField("distance", "points", "0", "scalar");
      distance.name = "distance to the nearest vertex of {points}";
      distance.unit = "{points.unit}";
      OperationSignature s{"nearestVertices", {}, {reads("points", "manifold", {"positions"}), reads("positions", "manifold", {"positions"})}, {vertex, distance}};
      s.faces = {{"nearest_vertex", "", {}}};
      t.push_back({"L-M19", s});
    }
    {
      OperationObject fibers = givesManifold("fibers", "points", {"positions"}, {"distance_cells0 / 2"}, "");
      fibers.name = "fibers of {distance}";
      OperationObject keep = givesField("keep", "fibers", "0", "labelling");
      keep.name = "fibers kept";
      OperationSignature s{"withinGate",
                           {{"max_end_distance_mm", "number", "null", "the largest distance of an end from the end surface, in millimetres, at least 0; not stated: every fiber is kept"}},
                           {reads("distance", "field", {"values"}, "", "0")},
                           {fibers, keep}};
      s.answer = {"n_fibers=n_fibers", "n_left_out=n_left_out"};
      s.faces = {{"end_gate", "", {}}};
      t.push_back({"L-ME11", s});
    }
    {
      OperationObject match = givesField("match", "template_sphere", "0", "labelling");
      match.name = "subject vertex of each vertex of {template_sphere}";
      OperationSignature s{"registrationMatch",
                           {{"neighbours", "whole", "8", "the nearest template vertices of each subject vertex that share its weight, 2 or more"},
                            {"template_pieces", "numbers", "", "[first vertex, count] of each piece (hemisphere) of the template's sphere, in order"},
                            {"subject_pieces", "numbers", "", "[first vertex, count] of each piece of the subject's sphere, in the same order"}},
                           {reads("template_sphere", "manifold", {"positions"}), reads("subject_sphere", "manifold", {"positions"})},
                           {match}};
      s.answer = {"empty_columns=empty_columns"};
      s.faces = {{"registration_match", "", {}}};
      t.push_back({"L-M19", s});
    }
    {
      OperationObject carried = givesField("carried", "end_vertex.on", "0", "labelling");
      carried.name = "{end_vertex} on the subject";
      OperationSignature s{"carryEnds", {}, {reads("end_vertex", "field", {"values"}, "", "0"), reads("match", "field", {"values"}, "", "0")}, {carried}};
      s.faces = {{"carry_ends", "", {}}};
      t.push_back({"L-M19", s});
    }
    {
      OperationObject regions = givesManifold("regions", "points", {"positions"}, {"regions"}, "");
      regions.name = "regions of {label}";
      OperationObject memberships = givesOperator("memberships", "csr", "regions", "0", "surface", "0");
      memberships.name = "memberships of {label}";
      OperationSignature s{"smoothMemberships",
                           {{"regions", "whole", "null", "the number of regions, 1 or more; not stated: the largest code of the labelling + 1"},
                            {"hops", "whole", "3", "the times the mesh's smoothing step is applied, 0 or more (0: the one-hot memberships)"}},
                           {reads("surface", "manifold", {"positions", "faces"}), reads("label", "field", {"values"}, "surface", "0")},
                           {regions, memberships}};
      s.faces = {{"smooth_memberships", "", {}}};
      t.push_back({"L-ME11", s});
    }
    {
      OperationObject keep = reads("keep", "field", {"values"});
      keep.optional = true;
      OperationObject counts = givesOperator("counts", "csr", "memberships.from", "0", "memberships.from", "0");
      counts.name = "fiber counts over {memberships}";
      OperationSignature s{"partitionCounts", {}, {reads("end_vertex", "field", {"values"}, "", "0"), keep, reads("memberships", "operator", {"data", "indices", "indptr"})}, {counts}};
      s.faces = {{"partition_counts", "", {}}};
      t.push_back({"L-ME11", s});
    }
    {
      OperationObject keep = reads("keep", "field", {"values"});
      keep.optional = true;
      OperationObject counts = givesOperator("fiber_counts", "csr", "surface", "0", "surface", "0");
      counts.name = "fiber counts on {surface}";
      OperationSignature s{"endConnectome", {}, {reads("end_vertex", "field", {"values"}, "", "0"), keep, reads("surface", "manifold", {"positions"})}, {counts}};
      s.faces = {{"end_connectome", "", {}}};
      t.push_back({"L-ME11", s});
    }
    {
      OperationObject weights = givesOperator("connection_weights", "csr", "fiber_counts.from", "0", "fiber_counts.from", "0");
      weights.name = "connection weights of {fiber_counts}";
      OperationSignature s{"connectionWeights",
                           {{"smooth_hops", "whole", "3", "the times the mesh's smoothing step is applied to each side of the counts, 0 or more"}},
                           {reads("fiber_counts", "operator", {"data", "indices", "indptr"}), reads("surface", "manifold", {"faces"}, "fiber_counts.from")},
                           {weights}};
      s.faces = {{"connection_weights", "", {}}};
      t.push_back({"L-ME11", s});
    }
    {
      OperationObject pruned = givesOperator("pruned", "csr", "weights.from", "0", "weights.from", "0");
      pruned.name = "{weights} pruned";
      OperationSignature s{"pruneBelow",
                           {{"prune_below", "number", "1e-4", "the fraction of the strongest weight below which an entry is removed from the pattern, at least 0 (0: none)"}},
                           {reads("weights", "operator", {"data", "indices", "indptr"})},
                           {pruned}};
      s.faces = {{"prune_below", "", {{"connection_weights", "weights"}}}};
      t.push_back({"L-ME11", s});
    }
    {
      OperationObject component = givesField("component", "weights.from", "0", "labelling");
      component.name = "connected component of each vertex of {weights}";
      OperationObject largest = givesField("largest", "weights.from", "0", "labelling");
      largest.name = "vertices of the biggest component of {weights}";
      OperationSignature s{"largestComponent", {}, {reads("weights", "operator", {"data", "indices", "indptr"})}, {component, largest}};
      s.answer = {"component_sizes=component_sizes"};
      s.faces = {{"largest_component", "", {{"connection_weights", "weights"}}}};
      t.push_back({"L-ME11", s});
    }
    // wire-geometry: the lengths of fibers (L-ME11) and the Hodge-Dirac modes of a graph (L-M01 on a graph)
    {
      OperationObject of_fibers = givesManifold("of_fibers", "points", {"positions"}, {"fibers_cells0 / points_per_fiber"}, "");
      of_fibers.name = "fibers of {fibers}";
      OperationObject lengths = givesField("lengths", "of_fibers", "0", "scalar");
      lengths.name = "lengths of {fibers}";
      lengths.unit = "{fibers.unit}";
      OperationSignature s{"fiberLengths", {{"points_per_fiber", "whole", "", "the points of each fiber, 2 or more"}}, {reads("fibers", "field", {"values"})}, {of_fibers, lengths}};
      s.faces = {{"fiber_lengths", "", {}}};
      t.push_back({"L-ME11", s});
    }
    {
      OperationObject eigenvectors = givesOperator("eigenvectors", "dense", "line", "0", "graph", "0+1");
      eigenvectors.name = "hodgeDirac__{graph}_eigenvectors";
      OperationSignature s{"graphHodgeDirac",
                           {{"null_tolerance", "number", "", "an eigenvalue at most this fraction of the largest is a constant (one a connected component), left out"}},
                           {reads("graph", "manifold", {"edges"}), reads("area", "field", {"values"}, "graph", "0"), reads("conductance", "field", {"values"}, "graph", "1")},
                           {givesManifold("line", "points", {"positions"}, {}, "=eigenvalue:hodgeDirac__{graph}"), givesField("eigenvalues", "line", "0", "scalar"),
                            givesField("kinds", "line", "0", "labelling", {"exact", "harmonic"}), eigenvectors}};
      s.gives[0].name = "hodgeDirac__{graph}";
      s.gives[1].name = "hodgeDirac__{graph}_eigenvalues";
      s.gives[2].name = "hodgeDirac__{graph}_kinds";
      s.faces = {{"graph_hodge_dirac_eigensolve", "", {}}};
      t.push_back({"L-M01", s});
    }
    // wire-geometry: L-M07 the triangles of a point set on a cap, every point a vertex of the made surface
    {
      OperationObject surface = givesManifold("surface", "surface", {"positions=points/positions", "faces"}, {"points_cells0"}, "points");
      surface.name = "{points} mesh";
      OperationSignature s{"pointSetMesh",
                           {{"cut", "number", "2.0", "a triangle is kept when all three of its edges are shorter than this multiple of the median edge, above 0"},
                            {"pole", "numbers", "[0, 0, 1]", "the projection's pole, a direction [x, y, z] from the centroid", 3},
                            {"orientation", "text", "\"outward\"", "outward (each triangle's normal away from the centroid) or as_triangulated"},
                            {"repair_passes", "whole", "20", "the most passes the pinch repair makes before refusing, 1 or more"}},
                           {reads("points", "manifold", {"positions"})},
                           {surface}};
      s.answer = {"median_edge=median_edge", "delaunay_triangles=delaunay_triangles", "cut_triangles=cut_triangles", "pinches_closed=pinches_closed", "fans_dropped=fans_dropped",
                  "hole_triangles=hole_triangles", "edges=edges", "boundary_loops=boundary_loops", "euler_characteristic=euler_characteristic"};
      s.faces = {{"point_set_mesh", "", {}}};
      t.push_back({"L-M07", s});
    }
    // lane route-products. L-M14: A VOLUME'S SLICE, the lattice's cells with one axis at one voxel: the slice manifold and its two factor lines are io's, made from the
    // volume's attributes alone (kinds slice and factor: their ids io's, the same slice wherever it is made), the restriction a function operator whose parameters
    // are the slice's (read from the made slice's `slice_of` when planned). No array is computed.
    {
      OperationObject slice = givesManifold("manifold", "slice", {}, {}, "");
      slice.on = "volume";
      OperationObject first_line = givesManifold("first_line", "factor", {}, {}, "");
      first_line.on = "manifold.0";
      OperationObject second_line = givesManifold("second_line", "factor", {}, {}, "");
      second_line.on = "manifold.1";
      OperationObject restriction = givesOperator("operator", "function", "volume", "0", "manifold", "0");
      restriction.arrays = {};
      restriction.form = "restriction";
      restriction.name = "{manifold} restriction";
      restriction.record = {"axis=@manifold.slice_of.axis", "axis_position=@manifold.slice_of.axis_position", "index=@manifold.slice_of.index"};
      OperationSignature s{"sliceOfVolume",
                           {{"axis", "text", "", "the name of one of the volume's axes"}, {"index", "whole", "", "the voxel along the axis (whole voxel steps: moving a slice is a new index)"}},
                           {reads("volume", "manifold", {})},
                           {slice, first_line, second_line, restriction}};
      s.faces = {{"slice", "", {}}};
      t.push_back({"L-M14", s});
    }
    // lane route-products. L-T01 in its spectral form: a zero-phase filter's gain on a frequency line (its points origin + k spacing), the line a chunk transform's
    // of `transform_samples` with `overlap_samples` on each side (the sampling rate is the spacing times the transform's length). Every option of the design stated.
    {
      OperationObject gain = givesField("gain", "line", "0", "scalar");
      gain.name = "{line} filter gain";
      OperationSignature s{"filterGainOnLine",
                           {{"kind", "text", "", "lowpass, highpass, bandpass, bandstop or notch"},
                            {"lower", "number", "null", "Hz: the highpass edge, the bandpass lower passband edge, the bandstop lower stopband edge"},
                            {"upper", "number", "null", "Hz: the lowpass edge, the bandpass upper passband edge, the bandstop upper stopband edge"},
                            {"frequencies", "numbers", "null", "Hz: a notch's line frequency (and its harmonics)"},
                            {"harmonics", "whole", "0", "a notch at one frequency: its harmonics below Nyquist up to this many (-1: every one; 0: none)"},
                            {"method", "text", "null", "fir or iir; not stated: the reference's (FIR, but IIR for bandstop and notch)"},
                            {"ripple", "number", "0.001", "FIR: the passband and stopband deviation (linear)"},
                            {"transition", "number", "null", "Hz, FIR: each transition band; not stated: the reference's rule"},
                            {"design", "text", "\"brainstorm\"", "FIR: the transition rule, brainstorm (the current release) or brainstorm_2018 (the release of 2018-10-12)"},
                            {"notch_bandwidth", "number", "null", "Hz, IIR notch: each notch's 3-dB bandwidth; not stated: 1 Hz"},
                            {"bandstop_order", "whole", "4", "IIR bandstop: the Butterworth prototype's order"},
                            {"tolerance", "number", "1e-15", "IIR: the decayed tail the look-behind and look-ahead may leave out"},
                            {"transform_samples", "whole", "", "the chunk transform's length in samples (the line's spacing is the sampling rate over it)"},
                            {"overlap_samples", "whole", "", "the chunk transform's overlap on each side in samples: the design reaches no further"}},
                           {reads("line", "manifold", {})},
                           {gain}};
      s.answer = {"look_behind=look_behind", "look_ahead=look_ahead", "iir=iir"};
      s.faces = {{"filter_gain", "", {}}};
      t.push_back({"L-T01", s});
    }
    // lane route-products-2. L-ME06 THE SPEED SPECTRUM: a cross-spectrum on modes x modes x frequency (dense values, complex; its frequency line's points read as
    // an array) read through a joint bank (a graph bank over the modes' eigenvalues mu^2 x a time bank over the frequency line): per kind of mode (exact,
    // coexact) and tile its energy, speed and quadrature fraction, and the energy over log-spaced speed bins. The statistics are fields on products of the
    // made members (the kinds present, the graph members at their centre wavenumbers, the time members at their centre frequencies, the speed bins at their
    // centres), the first factor fastest. The rate is the frequency line's spacing times `transform_samples`.
    {
      OperationObject frequency = reads("frequency", "manifold", {"coordinates"});
      frequency.on = "spectra.on.2";   // derived: the cross-spectrum's frequency line
      OperationObject kinds = givesManifold("kinds", "points", {"positions"}, {"=positions"}, "");
      kinds.name = "{spectra} mode kinds";
      OperationObject graph = givesManifold("graph_members", "points", {"positions"}, {"=positions"}, "");
      graph.name = "{spectra} graph members";
      OperationObject time = givesManifold("time_members", "points", {"positions"}, {"=positions"}, "");
      time.name = "{spectra} time members";
      OperationObject speeds = givesManifold("speeds", "points", {"positions"}, {"=positions"}, "");
      speeds.name = "{spectra} speed bins";
      speeds.record = {"edges=edges"};
      const auto statistic = [](const std::string& role, const std::string& on, const std::string& name, const std::string& unit) {
        OperationObject o = givesField(role, on, "0", "scalar");
        o.name = name;
        o.unit = unit;
        return o;
      };
      OperationObject energy = statistic("energy", "time_members*graph_members*kinds", "{spectra} tile energy", "{spectra.unit}");
      energy.record = {"power=power", "modes=modes"};
      OperationSignature s{"speedSpectrumOfModes",
                           {{"graph_family", "text", "", "the graph bank over lambda = mu^2: mexhat, heat, itersine or logitersine"},
                            {"graph_voices", "whole", "3", "graph members per octave"},
                            {"graph_filters", "whole", "0", "graph member count; 0: from the voices"},
                            {"family", "text", "", "the time bank: itersine, meyer, morlet, morse, amor or bump"},
                            {"gain", "number", "", "the time bank's peak in-band gain"},
                            {"sides", "text", "", "analytic or two_sided"},
                            {"centres", "numbers", "[]", "Hz, Morlet, Morse, Amor, Bump: the members' centres"},
                            {"cycles", "number", "6", "Morlet: the width as centre / cycles"},
                            {"voices", "whole", "4", "Itersine: voices per octave"},
                            {"anchor", "number", "1", "Hz, Itersine: the anchor frequency"},
                            {"limits", "numbers", "null", "Hz, Itersine, Meyer: the bank's frequency limits [lo, hi]", 2},
                            {"half_width", "number", "null", "octaves, Meyer: the transition half-width (Meyer refuses it missing)"},
                            {"gamma", "number", "3", "Morse: gamma"},
                            {"time_bandwidth", "number", "60", "Morse: the time-bandwidth product"},
                            {"speed_bins", "whole", "40", "log-spaced speed bins"},
                            {"speed_min", "number", "0", "length/s: the lowest speed; 0: the smallest 2 pi f / mu over the modes and bins"},
                            {"speed_max", "number", "0", "length/s: the highest speed; 0: the largest 2 pi f / mu over the modes and bins"},
                            {"transform_samples", "whole", "", "the transform's length the cross-spectrum's bins come from (the rate is the line's spacing times it)"}},
                           {reads("spectra", "field", {"values"}), reads("wavenumbers", "field", {"values"}, "spectra.on.0"), reads("mode_kinds", "field", {"values"}, "spectra.on.0"),
                            frequency},
                           {kinds, graph, time, speeds, energy,
                            statistic("tile_speed", "time_members*graph_members*kinds", "{spectra} tile speed", ""),
                            statistic("quadrature", "time_members*graph_members*kinds", "{spectra} tile quadrature fraction", ""),
                            statistic("histogram", "speeds*graph_members*kinds", "{spectra} energy over speed", "{spectra.unit}")}};
      s.faces = {{"speed_spectrum", "", {}}};
      t.push_back({"L-ME06", s});
    }
    // lane route-products-2. L-ME06 THE QUADRATURE PLANES OF A MAP'S BANDS: a cross-spectrum on M x M x bands (dense values, complex) read through a dense operator
    // from M (a kernel, `orientations` rows a cell of its `to`): a band's factor S = L L^H mapped F = K L, never a matrix of the map's cells; per band the
    // quadrature fraction ||Im C||_F / ||C||_F, the factor's rank, the energy a cell (sum over the others of (Im C)^2, its rows summed), the `pairs` strongest
    // quadrature pairs (p leads q a quarter cycle: their patterns on the map's rows, p's then q's components as channels), each pair's sigma, share and rotary power,
    // and the pairs' cumulative share. A band with fewer pairs than `pairs` holds NaN in the slots left.
    {
      OperationObject slots = givesManifold("slots", "line", {}, {"pairs"}, "");
      slots.spacing = "1";
      slots.origin = "1";
      slots.dimension = "pair rank";
      slots.name = "{spectrum} quadrature pair ranks";
      const auto on_bands = [](const std::string& role, const std::string& on, const std::string& name, const std::string& channels) {
        OperationObject o = givesField(role, on, "0", "scalar");
        o.name = name;
        o.channels = channels;
        return o;
      };
      OperationObject kernel = reads("kernel", "operator", {"values"}, "spectrum.on.0");
      OperationSignature s{"quadraturePlanesOfBands",
                           {{"pairs", "whole", "3", "the strongest quadrature pairs kept a band"}},
                           {reads("spectrum", "field", {"values"}), kernel},
                           {slots,
                            on_bands("energy", "kernel.to*spectrum.on.2", "{spectrum} quadrature energy through {kernel}", ""),
                            on_bands("fraction", "spectrum.on.2", "{spectrum} quadrature fraction through {kernel}", ""),
                            on_bands("rank", "spectrum.on.2", "{spectrum} factor rank", ""),
                            on_bands("cumulative_share", "spectrum.on.2", "{spectrum} quadrature pairs' cumulative share", ""),
                            on_bands("pairs", "kernel.to*slots*spectrum.on.2", "{spectrum} quadrature pairs through {kernel}", "2 * kernel_rows / kernel_to_cells0"),
                            on_bands("pair_measures", "slots*spectrum.on.2", "{spectrum} quadrature pairs' sigma, share, rotary sense, power at +f and at -f", "5")}};
      s.faces = {{"source_planes", "", {}}};
      t.push_back({"L-ME06", s});
    }
    // lane route-products-2. L-M16 ITS APPLICATION TO A CROSS-SPECTRUM HELD AS ITS DRAWS: a dense map O [N x M] from the spectrum's first factor applied to every
    // draw, bin by bin (C' = O C O^T, never formed: the draws are mapped, compose first), over the pieces the draws were made over, one draw a piece kept; the
    // mapped field lies on map.to x map.to x the spectrum's third factor (its frequency line), complex64 as the stored draws.
    {
      OperationObject spectrum = reads("spectrum", "field", {"draws", "right_draws?", "weights?"});
      spectrum.pieces = "each";
      OperationObject mapped = givesField("mapped", "map.to*map.to*spectrum.on.2", "0", "complex");
      mapped.arrays = {"draws"};
      mapped.pieces = "each";
      mapped.dtype = "complex64";
      mapped.name = "{spectrum} through {map}";
      OperationSignature s{"mapDrawsOfPieces", {}, {spectrum, reads("map", "operator", {"values"}, "spectrum.on.0")}, {mapped}};
      s.pieces = "spectrum";
      s.piece_bytes = "spectrum_factor_cells2 * 24 * (spectrum_factor_cells0 + map_rows)";
      s.faces = {{"apply_to_spectra", "", {}}};
      t.push_back({"L-M16", s});
    }
    // lane route-products-2. L-M41 THE DIAGONAL OF A CROSS-SPECTRUM HELD AS ITS DRAWS, one draw a piece, with a frequency factor: C(x, x, f) = sum over the draws of
    // |l(x, f)|^2, summed over the pieces (a measurement over the partition: the mean over pieces is this over the partition's count, derived at read). On the
    // spectrum's first factor x its third (cells first, fastest).
    {
      OperationObject spectrum = reads("spectrum", "field", {"draws", "right_draws?", "weights?"});
      spectrum.pieces = "each";
      OperationObject power = givesField("power", "spectrum.on.0*spectrum.on.2", "0", "scalar");
      power.pieces = "sum";
      power.name = "{spectrum} power";
      power.unit = "{spectrum.unit}";
      OperationSignature s{"diagonalOfPieces", {}, {spectrum}, {power}};
      s.pieces = "spectrum";
      s.piece_bytes = "spectrum_factor_cells2 * spectrum_factor_cells0 * 24";
      s.faces = {{"spectrum_power", "", {}}};
      t.push_back({"L-M41", s});
    }
    // lane route-products-2. L-ME26 THE SIGN-FLIP CONSISTENCY OF STORED TIME CELLS (capability 5: the "stored cells" are a Field on a product of the grid's factors,
    // no class of their own): `cells` on elements x tiles x groups (tiles: a line of the time grid's tiles, its origin a whole number of tiles from 0; groups:
    // any manifold, one member a group, e.g. atom x band), the measures as its channels. Each group's own cells are 2^level consecutive tiles (`cell_levels`, a
    // field on the groups), aligned at multiples of it from tile 0 and whole on the line (the grid's roll-up, coarser_groups); the stated `channels` (one, or a
    // vector's three) are tested, the signs drawn in the groups' order from one generator. Gives per element and group R1, p and family-wise p, and per group
    // the threshold, median R1, its null 95th percentile, its p, the neighbouring cells' correlation, the cells and the sign groups.
    {
      OperationObject consistency = givesField("consistency", "cells.on.0*cells.on.2", "0", "scalar");
      consistency.channels = "3";
      consistency.name = "{cells} sign-flip consistency (R1, p, family-wise p)";
      OperationObject summary = givesField("summary", "cells.on.2", "0", "scalar");
      summary.channels = "7";
      summary.name = "{cells} sign-flip summary (threshold, median R1, median null 95th percentile, median p, neighbour correlation, cells, sign groups)";
      OperationSignature s{"signFlipOfCells",
                           {{"channels", "numbers", "", "the cells' channels tested: one (a component) or three (a vector's x y z), as whole numbers"},
                            {"patterns", "whole", "", "the random sign patterns over the cells"},
                            {"seed", "whole", "", "the seed of the generator (numpy's default_rng), created once and drawn in the groups' order"},
                            {"cells_per_flip", "whole", "", "consecutive cells one sign flips together"}},
                           {reads("cells", "field", {"values"}), reads("cell_levels", "field", {"values"}, "cells.on.2")},
                           {consistency, summary}};
      s.faces = {{"sign_flip_consistency", "", {}}};
      t.push_back({"L-ME26", s});
    }
    addRouteInputsSignatures(t);   // lane route-inputs
    addRouteInputs2Signatures(t);   // lane route-inputs-2
    return t;
  }();
  return table;
}

[[maybe_unused]] const bool kSignaturesMerged = [] {
  for (const auto& [id, signature] : signatureTable())
    for (auto& d : kLibrary)
      if (d.id == id) d.signatures.push_back(signature);
  return true;
}();

}  // namespace

const std::vector<std::string>& operationFamilies() {
  static const std::vector<std::string> v = {"basis", "manifold-op", "endomorphism", "differential", "duality", "representation", "pointwise",
                                             "map", "measure", "select", "draw", "other", "composite"};
  return v;
}

const std::vector<Toolbox>& operationToolboxes() {
  static const std::vector<Toolbox> v = {
      {"linear algebra", 0}, {"signal processing", 0}, {"statistics", 0}, {"optimisation", 0},
      {"geometry", 1}, {"exterior calculus", 1}, {"spectral geometry", 1}, {"grids and selections", 1},
      {"anatomy", 2}, {"MEG and EEG", 2},
      {"flow", 3}, {"events", 3}, {"sleep", 3}, {"fibres", 3}, {"group", 3}, {"validations", 3}, {"analyses", 3}};
  return v;
}

const std::vector<std::string>& operationTags() {
  // the toolboxes, and the uses that are not toolboxes
  static const std::vector<std::string> v = [] {
    std::vector<std::string> t;
    for (const auto& b : operationToolboxes()) t.push_back(b.name);
    for (const char* u : {"filterbank", "time-frequency", "smoothing", "eigensolve", "decomposition", "distances", "graphs", "draw", "measure", "select",
                          "nulls", "connectome", "extrema", "optical flow", "synthetic", "source imaging"})
      t.emplace_back(u);
    return t;
  }();
  return v;
}

const std::vector<std::string>& operationManifoldKinds() {
  static const std::vector<std::string> v = {"surface", "line", "points", "graph", "volume", "product", "any"};
  return v;
}

const std::vector<std::string>& operationValueTypes() {
  static const std::vector<std::string> v = {"real",     "integer",  "complex",   "vector3",  "quaternion",  "hermitian3", "monogenic", "any",
                                             "manifold", "operator", "selection", "measurements"};
  return v;
}

const std::vector<OperationDeclaration>& operationLibrary() { return kLibrary; }

void bindOperationCallable(std::string_view id, std::string_view engine, std::string_view function, std::shared_ptr<const OperationCallable> callable) {
  static std::mutex lock;
  const std::lock_guard<std::mutex> hold(lock);
  const std::string what = std::string(id) + " " + std::string(engine) + " " + std::string(function);
  if (!callable) throw std::invalid_argument("bindOperationCallable: no callable for " + what);
  OperationRealisation* entry = nullptr;
  for (auto& d : kLibrary)
    for (auto& r : d.realisations) {
      if (r.engine != engine || r.function != function) continue;
      if (d.id == id) entry = entry ? entry : &r;
      else if (r.callable) throw std::invalid_argument("bindOperationCallable: " + what + ": " + d.id + " runs that function already");
    }
  if (!entry) throw std::invalid_argument("bindOperationCallable: the library declares no implementation " + what);
  if (entry->callable && entry->callable != callable) throw std::invalid_argument("bindOperationCallable: " + what + " has another callable already");
  entry->callable = std::move(callable);
}

const OperationDeclaration* findOperation(std::string_view id) {
  for (const auto& d : kLibrary)
    if (d.id == id) return &d;
  return nullptr;
}

const OperationDeclaration* findOperationOfForm(std::string_view form) {
  for (const auto& d : kLibrary)
    for (const auto& f : d.forms)
      if (!f.name.empty() && f.name == form) return &d;
  return nullptr;
}

namespace {
template <class Keep>
std::vector<const OperationDeclaration*> where(Keep keep) {
  std::vector<const OperationDeclaration*> out;
  for (const auto& d : kLibrary)
    if (keep(d)) out.push_back(&d);
  return out;
}
}  // namespace

std::vector<const OperationDeclaration*> operationsOfFamily(std::string_view family) {
  return where([&](const OperationDeclaration& d) { return d.family == family; });
}
std::vector<const OperationDeclaration*> operationsOfToolbox(std::string_view toolbox) {
  return where([&](const OperationDeclaration& d) { return d.toolbox == toolbox; });
}
std::vector<const OperationDeclaration*> operationsTagged(std::string_view tag) {
  return where([&](const OperationDeclaration& d) {
    return d.toolbox == tag || std::find(d.tags.begin(), d.tags.end(), tag) != d.tags.end();
  });
}

namespace {

std::string csvField(const std::string& s) {
  if (s.find_first_of(",\"\n") == std::string::npos) return s;
  std::string out = "\"";
  for (char c : s) {
    if (c == '"') out += '"';
    out += c;
  }
  return out + "\"";
}

std::string endText(const OperationEnd& e) { return e.manifold + ":" + e.cells + ":" + e.value; }

const OperationForm* formIn(const OperationDeclaration& d, const char* basis) {
  for (const auto& f : d.forms)
    if (f.basis == basis) return &f;
  return nullptr;
}

std::string functionsText(const OperationForm* f) {
  std::string out;
  if (!f) return out;
  for (const auto& fn : f->functions) out += (out.empty() ? "" : "; ") + fn.function + " (" + fn.file + ")";
  return out;
}

}  // namespace

std::string libraryTable() {
  std::ostringstream o;
  o << "op_id,name,family,layer,home_toolbox,tags,from,to,linear,part_of,canonical_cell,cell_form_exact,canonical_spectral,spectral_form_exact,realisations\n";
  for (const auto& d : kLibrary) {
    std::string tags;
    for (const auto& t : d.tags) tags += (tags.empty() ? "" : "; ") + t;
    // realisations grouped by engine, in order of first appearance: "C++: a; b || TSL: c"
    std::vector<std::string> engines;
    for (const auto& r : d.realisations)
      if (std::find(engines.begin(), engines.end(), r.engine) == engines.end()) engines.push_back(r.engine);
    std::string realisations;
    for (const auto& e : engines) {
      std::string names;
      for (const auto& r : d.realisations)
        if (r.engine == e) names += (names.empty() ? "" : "; ") + r.function;
      realisations += (realisations.empty() ? "" : " || ") + e + ": " + names;
    }
    const OperationForm* cell = formIn(d, "cells");
    const OperationForm* spectral = formIn(d, "spectral");
    o << csvField(d.id) << ',' << csvField(d.name) << ',' << csvField(d.family) << ',' << d.layer << ',' << csvField(d.toolbox) << ',' << csvField(tags)
      << ',' << csvField(endText(d.from)) << ',' << csvField(endText(d.to)) << ',' << (d.linear ? "yes" : "no") << ',' << csvField(d.part_of) << ','
      << csvField(functionsText(cell)) << ',' << csvField(cell ? cell->exact : "") << ',' << csvField(functionsText(spectral)) << ','
      << csvField(spectral ? spectral->exact : "") << ',' << csvField(realisations) << '\n';
  }
  return o.str();
}

// ── implementations run as steps ──

const OperationSignature* findSignature(std::string_view id, std::string_view function) {
  const auto* d = findOperation(id);
  if (!d) return nullptr;
  for (const auto& s : d->signatures)
    if (s.function == function) return &s;
  return nullptr;
}

std::int64_t OperationArray::size() const {
  std::int64_t n = 1;
  for (const auto d : shape) n *= d;
  return n;
}

namespace {
template <class T> const char* dtypeOf();
template <> const char* dtypeOf<double>() { return "float64"; }
template <> const char* dtypeOf<float>() { return "float32"; }
template <> const char* dtypeOf<std::int32_t>() { return "int32"; }
template <> const char* dtypeOf<std::int64_t>() { return "int64"; }
template <> const char* dtypeOf<std::complex<double>>() { return "complex128"; }
template <> const char* dtypeOf<std::complex<float>>() { return "complex64"; }   // lane loop-wiring: a recording's chunk spectra, kept in single precision
template <> const char* dtypeOf<std::string>() { return "text"; }   // lane route-inputs: texts an implementation gives

template <class T>
const T& parameterOf(const OperationParameters& p, const std::string& name, const char* kind) {
  const auto it = p.find(name);
  if (it == p.end()) throw std::invalid_argument("the parameter '" + name + "' is not stated");
  const auto* v = std::get_if<T>(&it->second);
  if (!v) throw std::invalid_argument("the parameter '" + name + "' is not " + kind);
  return *v;
}
}  // namespace

template <class T>
OperationArray OperationArray::of(std::vector<T> values, std::vector<std::int64_t> shape) {
  auto held = std::make_shared<std::vector<T>>(std::move(values));
  OperationArray a;
  a.dtype = dtypeOf<T>();
  a.shape = std::move(shape);
  if (a.size() != static_cast<std::int64_t>(held->size()))
    throw std::invalid_argument("OperationArray: " + std::to_string(held->size()) + " values for a shape of " + std::to_string(a.size()));
  a.data = held->data();
  a.owner = std::move(held);
  return a;
}
template OperationArray OperationArray::of<double>(std::vector<double>, std::vector<std::int64_t>);
template OperationArray OperationArray::of<float>(std::vector<float>, std::vector<std::int64_t>);
template OperationArray OperationArray::of<std::int32_t>(std::vector<std::int32_t>, std::vector<std::int64_t>);
template OperationArray OperationArray::of<std::int64_t>(std::vector<std::int64_t>, std::vector<std::int64_t>);
template OperationArray OperationArray::of<std::complex<double>>(std::vector<std::complex<double>>, std::vector<std::int64_t>);
template OperationArray OperationArray::of<std::complex<float>>(std::vector<std::complex<float>>, std::vector<std::int64_t>);
template OperationArray OperationArray::of<std::string>(std::vector<std::string>, std::vector<std::int64_t>);   // lane route-inputs

// lane route-inputs: the texts of an array of dtype "text"
std::vector<std::string> textsOfArray(const OperationArray& a, const std::string& what) {
  if (a.dtype != "text") throw std::invalid_argument(what + " holds " + a.dtype + " values, not texts");
  const auto* p = static_cast<const std::string*>(a.data);
  return std::vector<std::string>(p, p + a.size());
}

std::vector<double> realsOf(const OperationArray& a, const std::string& what) {
  const auto n = static_cast<std::size_t>(a.size());
  if (a.dtype == "float64") { const auto* p = static_cast<const double*>(a.data); return std::vector<double>(p, p + n); }
  if (a.dtype == "float32") { const auto* p = static_cast<const float*>(a.data); return std::vector<double>(p, p + n); }
  throw std::invalid_argument(what + " holds " + a.dtype + " values, not real ones (float32 or float64)");
}

std::vector<std::int64_t> integersOf(const OperationArray& a, const std::string& what) {
  const auto n = static_cast<std::size_t>(a.size());
  if (a.dtype == "int64") { const auto* p = static_cast<const std::int64_t*>(a.data); return std::vector<std::int64_t>(p, p + n); }
  if (a.dtype == "int32") { const auto* p = static_cast<const std::int32_t*>(a.data); return std::vector<std::int64_t>(p, p + n); }
  throw std::invalid_argument(what + " holds " + a.dtype + " values, not integers (int32 or int64)");
}

// lane loop-wiring-2: a region of an array, from its values (a C-order copy, one run of the last axis at a time) or by its region reader
OperationArray readRegion(const OperationArray& a, const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) {
  if (start.size() != a.shape.size() || stop.size() != a.shape.size()) throw std::invalid_argument("a region names a start and a stop on each of the array's " + std::to_string(a.shape.size()) + " axes");
  for (std::size_t k = 0; k < a.shape.size(); ++k)
    if (start[k] < 0 || stop[k] > a.shape[k] || stop[k] < start[k]) throw std::invalid_argument("a region outside the array (axis " + std::to_string(k) + ")");
  if (!a.data) {
    if (!a.region) throw std::invalid_argument("an array with neither its values nor a reader of its regions");
    return a.region(start, stop);
  }
  std::int64_t value = 0;
  if (a.dtype == "float64" || a.dtype == "int64" || a.dtype == "complex64") value = 8;
  else if (a.dtype == "float32" || a.dtype == "int32") value = 4;
  else if (a.dtype == "complex128") value = 16;
  else throw std::invalid_argument("a region of an array of dtype '" + a.dtype + "' is not read");
  std::vector<std::int64_t> shape(a.shape.size()), stride(a.shape.size(), 1);
  std::int64_t count = 1;
  for (std::size_t k = 0; k < a.shape.size(); ++k) { shape[k] = stop[k] - start[k]; count *= shape[k]; }
  for (std::size_t k = a.shape.size(); k-- > 1;) stride[k - 1] = stride[k] * a.shape[k];
  auto held = std::make_shared<std::vector<std::uint8_t>>(static_cast<std::size_t>(count * value));
  if (count > 0) {
    const std::size_t last = a.shape.empty() ? 0 : a.shape.size() - 1;
    const std::int64_t run = a.shape.empty() ? 1 : shape[last], runs = a.shape.empty() ? 1 : count / run;
    std::vector<std::int64_t> at(a.shape.size(), 0);
    for (std::int64_t r = 0; r < runs; ++r) {
      std::int64_t offset = 0;
      for (std::size_t k = 0; k < a.shape.size(); ++k) offset += (start[k] + at[k]) * stride[k];
      std::memcpy(held->data() + r * run * value, static_cast<const std::uint8_t*>(a.data) + offset * value, static_cast<std::size_t>(run * value));
      for (std::size_t k = last; k-- > 0;) {   // the next run: the axes before the last, the slowest first to change last
        if (++at[k] < shape[k]) break;
        at[k] = 0;
      }
    }
  }
  OperationArray out;
  out.dtype = a.dtype;
  out.shape = std::move(shape);
  out.data = held->data();
  out.owner = std::move(held);
  return out;
}

double numberOf(const OperationParameters& p, const std::string& name) { return parameterOf<double>(p, name, "a number"); }
const std::string& textOf(const OperationParameters& p, const std::string& name) { return parameterOf<std::string>(p, name, "a text"); }
const std::vector<double>& numbersOf(const OperationParameters& p, const std::string& name) { return parameterOf<std::vector<double>>(p, name, "a list of numbers"); }
const std::vector<std::string>& textsOf(const OperationParameters& p, const std::string& name) { return parameterOf<std::vector<std::string>>(p, name, "a list of texts"); }
const std::map<std::string, double>& namedOf(const OperationParameters& p, const std::string& name) { return parameterOf<std::map<std::string, double>>(p, name, "numbers by name"); }
bool flagOf(const OperationParameters& p, const std::string& name) { return parameterOf<bool>(p, name, "a flag"); }
const OperationRecords& recordsOf(const OperationParameters& p, const std::string& name) { return parameterOf<OperationRecords>(p, name, "records"); }
bool hasParameter(const OperationParameters& p, const std::string& name) { return p.count(name) != 0; }

}  // namespace nxr::operators
