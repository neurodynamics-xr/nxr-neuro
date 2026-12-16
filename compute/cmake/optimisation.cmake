# nxr_compute: optimisation, layer 0 (the general solvers are in nxr_core.cmake; the Gabor fit).
# Its headers are compute/include/nxr/optimisation/, its sources compute/src/optimisation/: the sources, their per-file flags and the tests. Included by compute/CMakeLists.txt.
# Paths are relative to compute/.

target_sources(nxr_compute PRIVATE
  src/optimisation/gabor.cpp
)
