#pragma once
// THE SERIALISED LINEAR OPERATOR: the core's composed operator (nxr/linear_algebra/linear_operator.h) written as a document another executor runs (the Cortical
// Flow Studio's WebGPU executor), typed by the type schema (io/schema/nxr.types.schema.json, $defs.linear_description; TypeScript `LinearDescription`).
//
//   operator   the form tree: each node its form's name, its domain and codomain (Spaces: manifold, cells, value type, the selection it is within, size), its
//              structure tags, its words and numbers (Form::parts), its arrays BY ID, its uniforms by name, and its children (a combinator's operators).
//   arrays     every array once, by id: {dtype, shape, layout}; the bytes are the Description's sources (memory sources, sent once under their id). A matrix is
//              column-major as the core holds it (layout "F"); a complex array complex128 (interleaved parts); a complex array whose imaginary parts are all 0
//              is written real. Indices int64.
//   uniforms   what an executor BINDS, never bakes in: an operator's own parameters (a filter's centre and width) and the selections it reads when they are
//              compact (a restriction or an embedding whose members are a contiguous RUN: its start, the run's length fixed by its space; one member is a
//              POINT), or made from a LABELLING (restrictionOfCodes / embeddingOfCodes): the labelling's codes are an array bound once ("labels"),
//              the chosen code a uniform of kind "code" (several codes below 32: kind "codes", the table code -> chosen as the bits of its value), with
//              `count` the members (fixed: a new code must choose as many cells) and `full` the space's size; its members are not sent.
//              One selection read by several forms (a restriction and its embedding) is one uniform. Changing a uniform reruns the pass: nothing is
//              rebuilt or uploaded again.
//   input      the field it is applied to (by id; its properties checked against the domain BEFORE dispatch, wherever its values are: nothing is read)
//   result     the field id the result comes back under, its size and value type; `precision` (float32 on WebGPU), the `tolerance` the executor states
//              relative to the result's peak, and `computed_where`, recorded on the result.
#include <map>
#include <memory>
#include <string>

#include "nxr/io/classes/classes.h"
#include "nxr/io/json_text.h"
#include "nxr/linear_algebra/linear_operator.h"

namespace nxr::session {

struct DescribeOptions {
  std::shared_ptr<io::classes::Field> input;   // the field it will be applied to (checked against the domain), or none
  std::string result_name = "result";
  std::string result_id;                       // empty: a new UUIDv7
  double tolerance = 1e-5;                     // relative to the result's peak
  std::string precision = "float32";
  std::string computed_where = "webgpu";
};

struct Description {
  io::Json document;                                                                  // $defs.linear_description
  std::map<std::string, std::shared_ptr<const io::classes::ArraySource>> arrays;     // by id: the bytes, sent once
};

/** the operator as a document an executor runs, with its arrays by id. Refused (std::invalid_argument): an input field that does not fit the domain */
Description describe(const operators::LinearOperator& op, const DescribeOptions& options = {});

/** THE CHECK BEFORE DISPATCH, on properties only (nothing is read, wherever the values are: memory, store or a device): the field's manifold is the space's
 *  (by id or name; a product's factors joined by ","), its count of values the space's size, and a complex field is not given to a real space.
 *  std::invalid_argument naming what does not fit. */
void check_fits(const io::classes::Field& field, const operators::Space& space);

}  // namespace nxr::session
