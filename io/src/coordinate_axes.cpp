// nxr-io — the directions of a head frame's axes (coordinate_axes.h).
#include "nxr/io/coordinate_axes.h"

#include "nxr/io/statistic.h"   // has_column

namespace nxr::io {

std::optional<std::string> known_axes(const std::string& name) {
  if (name == "scs") return std::string("ALS");
  for (const char* ras : {"ncs", "mni", "scanner-ras", "freesurfer-tkr", "talairach", "nifti-aligned", "template-other"})
    if (name == ras) return std::string("RAS");
  return std::nullopt;
}

bool ensure_coordinate_axes(Database& db) {
  if (has_column(db, "coordinate_system", "axes")) return false;
  db.tx([&] {
    db.execute("ALTER TABLE coordinate_system ADD COLUMN axes TEXT CHECK (axes IS NULL OR axes GLOB '[RLAPSI][RLAPSI][RLAPSI]')");
    for (const Row& r : db.all("SELECT id, name FROM coordinate_system"))
      if (const auto a = known_axes(text(r, "name"))) db.execute("UPDATE coordinate_system SET axes = ? WHERE id = ?", {V(*a), V(text(r, "id"))});
    db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", {V("columns:coordinate_system.axes"), V(now_utc() + " added in place (additive; user_version unchanged)")});
  });
  return true;
}

std::optional<std::string> coordinate_axes(const Database& db, const std::string& id) {
  const bool stored = has_column(db, "coordinate_system", "axes");
  const auto r = db.one(std::string("SELECT name") + (stored ? ", axes" : "") + " FROM coordinate_system WHERE id = ?", {V(id)});
  if (!r) return std::nullopt;
  if (stored) return opt_text(*r, "axes");
  return known_axes(text(*r, "name"));
}

}  // namespace nxr::io
