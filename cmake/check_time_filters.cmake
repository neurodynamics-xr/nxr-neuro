# THE FILTERBANK IS THE DEFAULT. Every operation on a recording in time has a spectral form (gains on the stored spectrum, read by the shared filterbank analysis: the stored rfft
# with the gain nodes (`domain: frequency`, spectral.filter_gain, analytic_stored)). The time-domain form (convolution of samples, FIR / IIR, a Hilbert transform by taps or by the
# FFT of samples, resampling of samples) is kept, in ONE home: compute/{include,src}/nxr/spectral/line/filters*.{h,cpp} (and io/src/bst_resample.cpp, the import's resampler, and optimisation/opticalflow.{h,cpp}, the Hilbert transform: both to move into the home), and is
# used elsewhere only by name with a stated reason: the line carries `time-domain: <reason>` in a comment. A reason that starts with `debt:` names a use that has a spectral form to
# move to. Run as a test: cmake -DROOT=<repo> -P cmake/check_time_filters.cmake.
# Fails on a call of those functions in compute, pipelines, instrument, io, cli and bindings (tests excluded) outside the home, unless the line carries the marker.
file(GLOB_RECURSE files
  ${ROOT}/pipelines/src/*.cpp ${ROOT}/pipelines/include/*.h
  ${ROOT}/cli/*.cpp ${ROOT}/cli/*.h
  ${ROOT}/io/src/*.cpp ${ROOT}/io/include/*.h ${ROOT}/io/convert/*.cpp
  ${ROOT}/compute/src/*.cpp ${ROOT}/compute/include/*.h
  ${ROOT}/instrument/src/*.cpp ${ROOT}/instrument/include/*.h
  ${ROOT}/bindings/*.cpp ${ROOT}/bindings/*.h ${ROOT}/bindings/*.mm)
# the same line reader as check_layering.cmake (a `;`, `[`, `]` or `\` in a line must not split the list)
macro(read_lines file out)
  file(READ ${file} _text)
  string(REPLACE "\\" "<backslash>" _text "${_text}")
  string(REPLACE ";" "<semicolon>" _text "${_text}")
  string(REPLACE "[" "<left-bracket>" _text "${_text}")
  string(REPLACE "]" "<right-bracket>" _text "${_text}")
  string(REPLACE "\n" ";" ${out} "${_text}")
endmacro()
macro(restore_line var)
  string(REPLACE "<semicolon>" ";" ${var} "${${var}}")
  string(REPLACE "<left-bracket>" "[" ${var} "${${var}}")
  string(REPLACE "<right-bracket>" "]" ${var} "${${var}}")
  string(REPLACE "<backslash>" "\\" ${var} "${${var}}")
endmacro()
# a call (or definition) of a time-domain filter, taps, Hilbert transform or sample resampler; the Kaiser window (`kaiser(`) is a window, not a filter
set(call "(^|[^A-Za-z0-9_])(lowpass|highpass|bandpass|bandstop|notch|gainTaps|convolveRows|butter|butterSos|butterZpk|zpkToSos|fir1|kaiserord|brainstormFilterOptions|hilbert[A-Za-z]*|resample_rows|resample_poly_row|decimate[A-Za-z]*|filtfilt|sosfilt[A-Za-z]*|filters::filter|filters::design)[(]")
set(bad "")
foreach(f ${files})
  if(f MATCHES "/deps/|/spectral/line/filters[a-z_]*\\.(h|cpp)$|/io/src/bst_resample\\.cpp$|/optimisation/opticalflow\\.(h|cpp)$|/test/|/tests/")
    continue()
  endif()
  read_lines(${f} lines)
  set(i 0)
  foreach(l IN LISTS lines)
    math(EXPR i "${i} + 1")
    restore_line(l)
    if(l MATCHES "^[ \t]*(//|/\\*|\\*)")
      continue()
    endif()
    string(REGEX REPLACE "//.*$" "" code "${l}")
    if(code MATCHES "${call}" AND NOT l MATCHES "time-domain:[ \t]*[^ \t]")
      string(APPEND bad "  ${f}:${i}: a time-domain filter used from habit (the default is a gain on the stored spectrum; end the line with '// time-domain: <reason>' to keep it): ${l}\n")
    endif()
  endforeach()
endforeach()
if(bad)
  message(FATAL_ERROR "The filterbank is the default (CONTRIBUTING.md, Time-domain filters):\n${bad}")
endif()
