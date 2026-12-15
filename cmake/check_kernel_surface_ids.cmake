# THE SURFACE-ID GUARD: a kernel is related to a surface (a solve's input, a glued surface, a component, tiles) by ids only, never by vertex counts. A count
# comparison of a kernel's rows with a surface is allowed only AFTER an id match, as an assertion (a mismatch there is a corrupt store); each such line is in the
# reviewed list below, with the id it follows.
# Run as a test:  cmake -DROOT=<repo> -P cmake/check_kernel_surface_ids.cmake   (-DALLOW=NONE: no reviewed list, for the twin that must fail)
#
# It fails on, in pipelines/src/*.cpp (comment lines skipped), a line comparing a kernel's rows or vertex count with another node's vertex count:
#   `rows / 3 ==|!=`, `== rows / 3`, `% nV`, `% n_vertices`, `kernelVertices ==|!=`, `shape[0] ==|!= 3 *`, `!= 3 * N`
# whose text is not in the reviewed list.
cmake_minimum_required(VERSION 3.20)
if(NOT ROOT)
  message(FATAL_ERROR "ROOT is not set")
endif()
# the reviewed post-id assertions: <file name>|<text the line holds>   (the id each follows)
set(reviewed
  "source_flow_steps.cpp|kernelVertices != inputVertices"                     # kernel.to_manifold_id == package.input_surface_id
  "source_flow_steps.cpp|kernelVertices != static_cast<std::int64_t>(keep.size())"   # kernel.to_manifold_id == package.surface_id
  "registry.cpp|shape[0] != 3 * static_cast<std::int64_t>(op->nV)"            # apply_kernel: the surface IS the kernel's target manifold
  "registry.cpp|shape[0] % nV != 0"                                           # apply_kernel: the surface IS the kernel's target manifold
  "steps_patches.cpp|kshape[0] % nV == 0"                                     # cellquadrature: the surface is read by the kernel's to_manifold_id
  "connectome_flow_steps.cpp|kernel.rows / 3 != static_cast<std::int64_t>(t.codes.size())"   # tile_operator: kernel.to_manifold_id == tiles.manifold_id
  "verb_steps.cpp|kshape[0] != 3 * N"                                         # pointspread: kernel.to_manifold_id == forward.from_manifold_id
)
if(ALLOW STREQUAL "NONE")
  set(reviewed "")
endif()
file(GLOB files ${ROOT}/pipelines/src/*.cpp)
set(bad "")
set(scanned 0)
foreach(f ${files})
  math(EXPR scanned "${scanned} + 1")
  get_filename_component(base ${f} NAME)
  file(STRINGS ${f} lines)
  set(i 0)
  foreach(l IN LISTS lines)
    math(EXPR i "${i} + 1")
    if(l MATCHES "^[ \t]*(//|/\\*|\\*)")
      continue()
    endif()
    if(l MATCHES "rows */ *3 *[!=]=|[!=]= *[A-Za-z_.]*rows */ *3|% *nV[^A-Za-z_]|% *n_vertices|kernelVertices *[!=]=|shape\\[0\\] *[!=]= *3 *\\*|!= *3 *\\* *N[^A-Za-z_]")
      set(ok FALSE)
      foreach(r IN LISTS reviewed)
        string(FIND "${r}" "|" bar)
        string(SUBSTRING "${r}" 0 ${bar} rfile)
        math(EXPR from "${bar} + 1")
        string(SUBSTRING "${r}" ${from} -1 rtext)
        string(FIND "${l}" "${rtext}" at)
        if(rfile STREQUAL base AND NOT at EQUAL -1)
          set(ok TRUE)
        endif()
      endforeach()
      if(NOT ok)
        string(APPEND bad "  ${f}:${i}: a vertex count relates a kernel to a surface (relate them by ids; a count only as an assertion after the id match, reviewed here): ${l}\n")
      endif()
    endif()
  endforeach()
endforeach()
if(scanned EQUAL 0)
  message(FATAL_ERROR "no pipeline source found under ${ROOT}")
endif()
if(bad)
  message(FATAL_ERROR "surfaces related by vertex counts:\n${bad}")
endif()
message(STATUS "surface ids: ${scanned} pipeline sources relate kernels to surfaces by ids only")
