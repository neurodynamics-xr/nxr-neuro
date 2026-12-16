// nxr-io — the DIRECTIONS of a head frame's axes (`coordinate_system.axes`): three letters, the positive direction of x, y and z (R/L, A/P, S/I).
// SCS (Brainstorm's subject frame: x toward the nasion, y toward the left ear, z up) is ALS; the scanner's RAS, NCS, MNI, Talairach and FreeSurfer's
// surface RAS are RAS. A system that is not a direction in the head (a lattice's indices, a line, a spectrum) has none. With the unit (the system's
// `unit`; a transition's numbers are in its target system's unit) a reader composes voxel -> any head frame from attributes alone.
#pragma once
#include <optional>
#include <string>

#include "nxr/io/database.h"

namespace nxr::io {

// the axes of the systems nxr-neuro makes, by name; nullopt for any other
std::optional<std::string> known_axes(const std::string& system_name);
// the column added in place to a database made before it (user_version unchanged, recorded in meta) and filled for the known systems; true when it changed
bool ensure_coordinate_axes(Database& db);
// a system's axes: the stored value, else (a database made before the column, read only) the known axes of its name
std::optional<std::string> coordinate_axes(const Database& db, const std::string& coordinate_system_id);

}  // namespace nxr::io
