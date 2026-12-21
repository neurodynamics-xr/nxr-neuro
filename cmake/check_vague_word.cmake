# NO TOOLBOX AND NO PROSE CALLED "INSTRUMENT" (2026-12-15): the MEG and EEG toolbox is `meeg` (library nxr_meeg, namespace nxr::meeg, nodes `meeg.*`), and what limits a
# measurement is named for what it is (the sensors' sampling, the inverse's point spread, the Welch tile's resolution), never "the instrument". Run as a test:
# cmake -DROOT=<repo> -P cmake/check_vague_word.cmake. Fails on the word, any case, in a tracked text file of the repository, except:
#   a line naming the CTF header field nf_instruments (a file format's own field and its synthetic test value) or the typeface Instrument Sans;
#   pipelines/renamed_nodes.tsv, the map of old node names that stored records still hold (instrument.* -> meeg.*, read only for them);
#   this file and its twin's fixture (cmake/vague_word_bad/), which must name the word to catch it.
file(GLOB_RECURSE files
  ${ROOT}/*.cpp ${ROOT}/*.h ${ROOT}/*.hpp ${ROOT}/*.c ${ROOT}/*.cmake ${ROOT}/*.txt ${ROOT}/*.py ${ROOT}/*.m ${ROOT}/*.yaml ${ROOT}/*.yml ${ROOT}/*.json
  ${ROOT}/*.md ${ROOT}/*.tsv ${ROOT}/*.toml ${ROOT}/*.sh ${ROOT}/*.ts ${ROOT}/*.js ${ROOT}/*.mjs ${ROOT}/*.mts ${ROOT}/*.ipynb)
set(bad "")
set(scanned 0)
foreach(f ${files})
  file(RELATIVE_PATH rel ${ROOT} ${f})
  if(rel MATCHES "^(build[^/]*|test-results|\\.git|bindings/python/build|bindings/python/dist)/|/(deps|_deps|third_party|node_modules|\\.venv|\\.ipynb_checkpoints)/|^(compute/deps|cmake/vague_word_bad|docs/superpowers|docs/private)/")
    continue()
  endif()
  if(rel STREQUAL "pipelines/renamed_nodes.tsv" OR rel STREQUAL "cmake/check_vague_word.cmake")
    continue()
  endif()
  math(EXPR scanned "${scanned} + 1")
  file(STRINGS ${f} hits REGEX "[Ii][Nn][Ss][Tt][Rr][Uu][Mm][Ee][Nn][Tt]")
  foreach(l IN LISTS hits)
    if(l MATCHES "nf_instruments|Instrument[ _]Sans")
      continue()
    endif()
    string(SUBSTRING "${l}" 0 160 short)
    string(APPEND bad "  ${rel}: ${short}\n")
  endforeach()
endforeach()
if(NOT DEFINED MIN)
  set(MIN 500)
endif()
if(scanned LESS MIN)
  message(FATAL_ERROR "check_vague_word: scanned ${scanned} files under ${ROOT}, fewer than ${MIN}: the scan is broken")
endif()
if(bad)
  message(FATAL_ERROR "The word \"instrument\" names no toolbox and no limit (the MEG and EEG toolbox is meeg; name what limits the measurement):\n${bad}")
endif()
message(STATUS "check_vague_word: ${scanned} files, clean")
