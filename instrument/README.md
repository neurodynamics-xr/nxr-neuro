# instrument — the sensors and forward models of MEG and EEG, and the inverse kernels made from them (`nxr_instrument`)

This library computes, from arrays (the source-imaging METHOD that applies them is the `sourceimaging` family of definitions, `pipelines/definitions/sourceimaging/`):

- the **whitener** of a noise covariance, per channel type (`whitener`; Brainstorm's and MNE-Python's conventions as named options),
- **depth weights** (`depthWeights`),
- the **unconstrained minimum-norm kernel** (imaging kernel, `unconstrainedKernel`): K [3N x M], Ĵ = K b, depth-weighted, with the SNR as Λ,
- (the sample covariance is `nxr::statistics::cov` / `CovarianceEstimate`, in `compute/include/nxr/statistics/covariance.h`: an estimate, not meeg.)

- (the cross-spectral readings that were here moved to compute: `coherency`, `phase_slope_index` in `spectral/line/crossspectral.h`; the phase-gradient sums and readout in `signal/phase_gradient.h`; `stokes` in `signal/polarisation.h`; the K C K^T blocks `sourceTensor`, `crossTensor` in `core/congruence.h`; their tests moved with them.)
- the **forward model** of sphere head models (`forward.h`, `sphere.h`; the simplex is `nxr::optimisation::fminsearch`, `nxr/optimisation/fminsearch.h`): MEG by Sarvas in one sphere or overlapping spheres, EEG by the three-shell Berg-Scherg sphere, the sphere fits, a Nelder-Mead simplex, the CTF reference correction (spec section 8).

Headers: `include/nxr/instrument/inverse.h` (with `frameKernel`), `forward.h`, `sphere.h`, `sources.h`. Maths, options and reference behaviour: `../docs/specs/2026-11-10-neuro-forward-inverse.md`.

**Dependency rule: Eigen and `nxr_core` only** (the small library of `compute/include/nxr/core/` and `optimisation/`; amended 2026-11-17). No `nxr_compute`, no `io/`, no file reading (`../io` reads and writes, `../pipelines` joins them: `noisecov compute`, `inverse compute`).
Pure: arrays in, arrays out. The code is written from the published maths (Hämäläinen & Ilmoniemi 1994; Lin et al. 2006; Gramfort et al. 2014), **not translated from Brainstorm** (GPLv3);
Brainstorm and MNE-Python (BSD) are sources of reference outputs only.

Not here yet: dSPM and sLORETA, loose and fixed orientations, BEM/FEM head models (imported), shrinkage covariances. The pipeline `headmodel compute` is in `../pipelines`.

Tests (`ctest -R instrument_`): `test_forward` (simplex, sphere fit, Sarvas and EEG-series checks), `test_forward_parity` (Brainstorm and MNE-Python goldens), `test_inverse` (closed form, invariances, errors, full-rank and rank-deficient), `test_inverse_parity` (Brainstorm and MNE-Python goldens)
Goldens in `test/golden/` are synthetic; their generators sit beside them (`gen_kernel_golden.py` + `.m`).
