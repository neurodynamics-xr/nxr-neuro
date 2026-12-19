// nxr-io — TEMPLATES AS PACKAGES (docs/specs/2026-11-16-subject-centred-datasets.md section 4): the anatomy every subject is measured against (surfaces, registration
// spheres, parcellations, eigenmodes, the group tree, fibres, reference maps) is a subject package of kind `template`, opened exactly as any subject is.
//
//   RELEASED AND FROZEN. `release_template` copies a template package into a templates folder as `<name>@<version>.nxr.zarr` and writes the release into its record; a
//   writer never opens a released package again (a change is a new version, a new package). It refuses a template with an item that has no ORIGIN record (source,
//   licence, attribution and whether its licence lets it be redistributed), so licences are checked before anything is shared. The content hash does not change by
//   being released: it is what every reference names.
//   TWO EDITIONS. `NAME@VERSION` is the FULL edition; `NAME@VERSION:redistributable` keeps only the items whose origin says they may be redistributed, byte for byte the
//   full edition's (their key digests are equal), and lists what it left out. As a folder name the second is `<name>@<version>+redistributable.nxr.zarr` (':' is not
//   portable in a file name).
//   FOUND BY NAME, VERSION AND HASH through the TEMPLATE SEARCH PATH, in order: the locations the command names, the environment variable NXR_TEMPLATE_PATH (a list
//   separated as PATH is), the user setting `template_path` of nxr's settings file, and the hint recorded with the reference. The path says only WHERE to look; WHICH
//   template is used is fixed by the reference, so no setting chooses data. A package with the right name and version but another hash is skipped and reported.
//   A SUBJECT names no template (format 56): the dataset's own template subject holds the cohort (each subject's registration onto it, the carried results, the
//   averages and statistics) and refers to its subjects. Released templates and registrations serve building and comparing templates only.
//   A REGISTRATION between two templates is a package of kind `registration`, released and versioned the same way. So is a MODEL, a package of kind `model` that holds a learned or
//   designed computation (docs/vocabulary.md): released, found by name, version and hash, frozen, and opened where it stands (Dataset::open of its folder; the session's `open_subject` with a `release`).
//   The datastore and its `catalog.json` are RETIRED: nothing here reads or writes them (the old calls stay for reading a dataset before it is split).
#pragma once
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "nxr/io/subject_package.h"

namespace nxr::io {

constexpr const char* kTemplatePathEnv = "NXR_TEMPLATE_PATH";
// The reserved name of the stated origin (complete_origins' roots) of a MODEL's operators of a declared form: they live in the package's object store, with no row of their
// own to carry an origin record, so the package states one origin for them all (its record's `description.origin_of_objects`); a model is not released without it.
constexpr const char* kObjectsOrigin = "objects";

struct TemplateRef {
  std::string name, version;
  std::string edition = "full";                       // "full" or "redistributable"
  std::string content_hash;                           // what the reference fixes: required to resolve
  std::optional<std::string> location_hint;           // where it was when the dataset was made (searched last)
  Json to_json() const;
  static TemplateRef from_json(const Json& j);
};
// "NAME@VERSION" or "NAME@VERSION:redistributable" (no hash: the caller adds it).
TemplateRef parse_template_ref(const std::string& text);
// `<name>@<version>.nxr.zarr`, or `<name>@<version>+redistributable.nxr.zarr`.
std::string template_package_name(const std::string& name, const std::string& version, const std::string& edition = "full");

struct TemplateSearch {
  std::vector<std::filesystem::path> command_paths;   // the locations the command names (--templates, repeatable)
  bool use_environment = true;                        // NXR_TEMPLATE_PATH
  std::optional<std::filesystem::path> settings_file; // the user settings file; default: user_settings_file()
};
// nxr's per-user settings file: $XDG_CONFIG_HOME/nxr/settings.json (~/.config/nxr/settings.json) on Linux, ~/Library/Application Support/nxr/settings.json on macOS,
// %APPDATA%\nxr\settings.json on Windows.
std::filesystem::path user_settings_file();
// The folders to look in, in order, without the hint.
std::vector<std::filesystem::path> template_search_path(const TemplateSearch& search);

struct ResolvedTemplate {
  std::filesystem::path folder;
  PackageRecord record;
};
// The released package named by `ref` whose content hash is the reference's. Refused, listing every location searched and what was found there (a name and version
// with another hash is named with both hashes), when there is none.
ResolvedTemplate resolve_template(const TemplateRef& ref, const TemplateSearch& search);

struct TemplateListing {
  std::filesystem::path folder;
  std::string name, version, edition, kind, content_hash;
};
// Every released template and registration found on the search path.
std::vector<TemplateListing> list_templates(const TemplateSearch& search);

struct ReleaseOptions {
  std::string name, version;                          // the releaser's: `name@version` must be new in `into` (or be the same hash again)
  std::string released_by;                            // the program and the releaser's stated name: recorded
  std::filesystem::path into;                         // the templates folder the released package is made in
};
struct ReleaseReport {
  std::filesystem::path folder;
  std::string content_hash;
  Json left_out = Json::array();                      // the redistributable edition: what it does not keep, "<table> <path>"
};
// THE MANIFEST of a template: every form it holds (its subject's complete nodes), each with what it derives from, by NAME (a manifold's `derived_from` and
// `component_of`, a field's or selection's `on`, an operator's `from` and `to`, a field's or operator's `derived_from`) and a digest of its bytes (the SHA-256 of
// its keys' stored digests: rows only, no array is read). Written into the release (`release.manifest`) and beside the released package
// (`<name>@<version>.manifest.json`), so a dataset that holds a copy can be compared with the standard by reading rows.
Json template_manifest(const std::filesystem::path& package);
// COMPLETE A TEMPLATE'S ORIGIN RECORDS before its release: every item without one takes the origin `roots` states for it (by the item's name), else inherits
// its sources' terms (the schema's source columns, as `template_manifest` reads them: licences and attributions joined, redistributable only when every source
// is), repeated until nothing more is settled. An item with no source that has an origin is `unresolved`: then nothing is written (refused, naming them),
// unless `dry_run`, which only reports. A stated origin that names no item without one is refused.
struct OriginCompletion {
  Json set = Json::array();          // [{item, from}]: "stated", or the items it inherited from
  Json unresolved = Json::array();   // [{item, sources_without_origin}]
  bool written = false;
};
OriginCompletion complete_origins(const std::filesystem::path& package, const std::map<std::string, OriginRecord>& roots, bool dry_run);
// WHICH BLOCK OF A MODEL'S VERTICES IS WHICH MESH. A model package holds one manifold of the vertices of several template meshes, one block after another; nothing in the
// manifold's own row says which rows are which mesh, so the package states it, in its record's `description.vertex_blocks.<manifold name>`: rows {mesh, first, count}, the
// mesh a surface of the package named by `mesh`, in the order of the vertices, together every vertex of the manifold once, each count the mesh's own number of vertices
// (#414). Refused, nothing written, when the manifold or a mesh is not in the package or the blocks do not fit; a block list stated before is replaced.
struct VertexBlock {
  std::string mesh;                // the name of a surface of the package
  std::int64_t first = 0, count = 0;   // its rows of the manifold: first .. first + count - 1
};
void record_vertex_blocks(const std::filesystem::path& package, const std::string& manifold, const std::vector<VertexBlock>& blocks);
// The blocks a package states for a manifold (in order); none when it states none.
std::vector<VertexBlock> vertex_blocks_of(const PackageRecord& record, const std::string& manifold);
// Release a template (or a registration) package: a frozen copy in `into`, with its manifest. The working package is not changed.
ReleaseReport release_package(const std::filesystem::path& package, const ReleaseOptions& opt);
// The redistributable edition of a released full edition, in `into` (the same name and version).
ReleaseReport release_redistributable(const std::filesystem::path& full_edition, const std::filesystem::path& into, const std::string& released_by);

// THE RELEASE a reference names: with its content hash, `resolve_template`; without one, the one release of that name, version and edition on the search path
// (two with different hashes: refused, naming both; none: refused, naming where it looked).
ResolvedTemplate find_release(const TemplateRef& ref, const TemplateSearch& search);

// FETCH a released template into a catalogue dataset as its template: the release copied in whole (`<subject>.nxr.zarr`), its record naming what it is a copy of
// (`copy_of`: name, edition, version, content hash; no longer frozen: the dataset may ADD forms the release lacks), registered. Refused when the dataset already
// has a template, unless `replace`: then the template it has (registered or not) is moved aside as `<package>.replaced` (kept) and its entry marked replaced; the
// members are untouched (a package holds no link to its template, format 56). Nothing is built: a template is the release, or nothing.
Json fetch_template(const std::filesystem::path& dataset_folder, const TemplateRef& ref, const TemplateSearch& search, const std::string& registered_by,
                    bool replace = false);

// A DATASET'S TEMPLATE COMPARED WITH A RELEASE, by their manifests (rows only, no array read): forms `same` (name and bytes), `differ` (same name, other
// bytes), `missing` (the release's, not in the dataset's), `extra` (the dataset's own additions), whether the template records it is a copy of this
// release (`copy_of_matches`), and each member subject's rows that are anchored on the template (`members`: [{subject, rows}]), which a migration must
// re-point. Writes nothing. What `migrate template --dry-run` reports and the template check reads.
Json compare_template(const std::filesystem::path& dataset_folder, const ResolvedTemplate& release);

// The id of a manifold of a released template, by name.
std::string template_manifold_id(const ResolvedTemplate& tmpl, const std::string& manifold_name);

// ── a registration between two templates ───────────────────────────────────────────────────────────────────────
struct RegistrationIds {
  std::string from_manifold_id, to_manifold_id;       // the two templates' manifolds the operators map between (anchored in the package)
  std::string subject_name;
};
struct RegistrationSpec {
  std::string name;                                   // the package's subject name
  TemplateRef from, to;                               // the two templates, by name, edition, version and hash
  std::string from_manifold, to_manifold;             // the manifolds (by name, e.g. each template's registration sphere) the operators map between
  TemplateSearch search;
  std::string method;                                 // what the operators are (e.g. "nearest vertex on the registered spheres"): required
  std::vector<std::string> warnings;                  // what it cannot resolve, e.g. that the correspondence is the spheres', not anatomy's
  OriginRecord origin;                                // every item of the package carries it
  CreatePackageOptions package;                       // its home dataset (provenance); its subject kind is set here
};
// CREATE a registration package at `path`: the two templates' manifolds anchored, `write_operators` writes the operators (the resampling matrices, each
// `from_manifold_id` on one template and `to_manifold_id` on the other, one per direction it supports), then it is closed with its record (both templates, the method,
// the warnings, the origin of every item).
std::filesystem::path create_registration_package(const std::filesystem::path& path, const RegistrationSpec& spec,
                                                  const std::function<void(SubjectWriter&, const RegistrationIds&)>& write_operators);

}  // namespace nxr::io
