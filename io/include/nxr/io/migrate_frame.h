// nxr-io — `nxr-neuro migrate frame`: a subject's positions turned IN PLACE into another frame by a fixed rotation, no value interpolated and nothing solved.
//
// What turns (a rotation R, 3 x 3, orthogonal, det +1; p' = R p):
//   * the POSITIONS of every manifold whose geometry is in one of the named coordinate systems (`systems`, by name: `fsaverage`, `freesurfer-tkr`) or that is
//     named itself (`manifolds`: a curve or a points manifold stored under a wrong name, the HCP-1065 fibres of a group template); each positions array
//     once, however many geometries share it (a surface's components and its intrinsic triangulation read the surface's own positions);
//   * every stored VECTOR value on a turned manifold (or on a product with one among its factors): fields and statistics of value type `vector3`
//     (v' = R v; complex: re and im each), `matrix3` (three vectors as ROWS, as the canonical frames store e1, e2, n: M' = M Rᵀ) and `hermitian3`
//     (a tensor: T' = R T Rᵀ, re and im each).
// What does not change: every scalar, integer, complex scalar, vector2 and quaternion (values per element, or components in the surface's own tangent
// frames), every operator (eigenvectors, d0, d1, stars: intrinsic), every selection (tiles, labellings), the registered sphere (not a position in the head).
// The turned geometries are moved to the target system (`to`, a key of `coordinate_system`: `scs` by default, metres); the turned manifolds, fields and
// statistics record the turn in their producer (`frame_turn`: from, to, the rotation, the date, who). Idempotent: a manifold already carrying the turn
// to the target is left. Refused, nothing changed: a rotation that is not one; a positions array shared with a geometry of a system not turned; a
// direction-only geometry; a turned vector field with measurements over it (their values would no longer match); a source system whose unit is not the
// target's; an array of a type other than float32 / float64.
// Back the package up first: the arrays are rewritten in place (their digests follow, the content hash is made again on request).
#pragma once
#include <array>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "nxr/io/json_text.h"
#include "nxr/io/writer.h"

namespace nxr::io {

struct FrameTurn {
  std::array<double, 9> rotation{};          // row-major R: p' = R p
  std::string to = "scs";                    // the target coordinate system's key
  std::vector<std::string> systems;          // the coordinate systems (by name) whose geometries turn
  std::vector<std::string> manifolds;        // manifolds named to turn, whatever system they claim
  std::string description;                   // what the turn is, in words (recorded)
  std::string by;                            // who turned it (recorded)
  bool dry_run = false;
};

// RAS (FreeSurfer surface RAS: x right, y anterior, z superior) -> SCS (x anterior, y left, z up): x = y_ras, y = -x_ras, z = z_ras.
constexpr std::array<double, 9> kRasToScs = {0, 1, 0, -1, 0, 0, 0, 0, 1};

// Parse "a,b,c,d,e,f,g,h,i" (row-major) or the name `ras-to-scs`.
std::array<double, 9> parse_rotation(const std::string& text);

// Turn the subject's positions and vector values (above). -> {positions, manifolds, fields, statistics, skipped, dry_run}
Json migrate_frame(SubjectWriter& sub, const FrameTurn& turn, const std::function<void(const Json&)>& say = {});
// The same on a package alone (`package`: a template bundle outside any dataset) or on a dataset's subject (`dataset`, `subject`: a catalogue's member, or a
// one-database dataset's subject), opened as the writer; the one entry of the command line and of the faces.
Json migrate_frame_at(const std::optional<std::string>& package, const std::optional<std::string>& dataset, const std::optional<std::string>& subject,
                      const FrameTurn& turn, const std::function<void(const Json&)>& say = {});

// `nxr-neuro migrate transitions`: a subject's TRANSITIONS made what the importers write now (coordinate_axes.h): numbers in the target system's unit over
// indices counted from 0. Brainstorm's T1 frames written before (`scs_mm = R @ (voxel * voxsize) + T`: voxels counted from 1, millimetres into the metre SCS)
// gain the missing voxel and the target's unit; a transition whose producer states an `output_unit` other than its target's is scaled to it. The arrays are
// rewritten in place, the producer records the repair; a transition already right is left (idempotent). The column `axes` is added on the way.
struct TransitionRepair {
  std::string by;           // who repaired it (recorded)
  bool dry_run = false;     // list what would change, change nothing
};
// -> {transitions: [{name, from_unit, to_unit, voxel_from_one}], dry_run}
Json migrate_transitions(SubjectWriter& sub, const TransitionRepair& repair, const std::function<void(const Json&)>& say = {});
Json migrate_transitions_at(const std::optional<std::string>& package, const std::optional<std::string>& dataset, const std::optional<std::string>& subject,
                            const TransitionRepair& repair, const std::function<void(const Json&)>& say = {});

}  // namespace nxr::io
