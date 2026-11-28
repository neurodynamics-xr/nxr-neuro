// nxr-io — THE SHARED VOCABULARY across subject packages (docs/specs/2026-11-16-subject-centred-datasets.md section 2.1; issue #309).
//
// A package holds its own copy of every app- and dataset-scope dictionary it uses, each under its own id. Copies are matched by key (scope, name). Two copies
// AGREE when no code names two different entries and no name sits under two codes; one may hold entries the other lacks (a recording with fewer channel
// types). The dataset's vocabulary is the union of its members' copies, which agree with each other by construction.
//
// A copy that does not agree (the codes a montage family gets follow the order an import met its names, so two packages may give HLU two codes) is never
// merged silently. It is RENUMBERED BY NAME to the dataset's codes, only when the caller asks: each of its names takes the dataset's code for that name, a
// name the dataset lacks keeps its own code when it is free there and otherwise takes the next free one. Every stored code of that dictionary in the package
// is rewritten with it (the labels of its sets per element, a selection's code, a span's code); a dictionary that is read in a way this cannot rewrite (a
// grid's or a ladder's levels, a closed-form tiling whose ordinal is its code, a reference from another table) is refused, by name. The renumbering is
// recorded in the package (a `job` row of kind `renumber vocabulary`: each name with its old and new code) and returned to the caller.
#pragma once
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "nxr/io/database.h"
#include "nxr/io/json_text.h"

namespace nxr::io {

struct VocabularyEntry {
  std::int64_t code = 0;
  std::string name;
  std::optional<std::int64_t> ordinal;
  Json rest;                                          // every other column of the entry (colour, measurement, function, ...), as JSON
};
struct VocabularyCopy {
  std::string scope, name;                            // the key (a dataset-scope copy is the dataset's: one per package)
  std::vector<VocabularyEntry> entries;               // by code
};

// One dictionary with its entries (`schema` the name of the database it is in: "main", or an attached one's).
VocabularyCopy vocabulary_copy(const Database& db, const std::string& schema, const std::string& dictionary_id);
// The app- and dataset-scope dictionaries of a database (`schema` an attached one's name), with their entries.
std::vector<VocabularyCopy> shared_vocabulary(const Database& db, const std::string& schema = "main");
// Why `copy` cannot stand beside `have` under one key (a code naming two different entries, a name under two codes), or nothing when they agree.
std::optional<std::string> vocabulary_disagreement(const VocabularyCopy& have, const VocabularyCopy& copy);
// `copy`'s entries `have` lacks, added to it (the two agree: vocabulary_disagreement is empty).
void vocabulary_union(VocabularyCopy& have, const VocabularyCopy& copy);

struct VocabularyRenumbering {
  std::string scope, name;
  struct Code { std::string name; std::int64_t from = 0, to = 0; };
  std::vector<Code> codes;                            // every entry of the copy, with its code in the package and its code after
  Json to_json() const;
};
// The codes `copy`'s names take in `have`, by name. Refused (invalid_argument), naming the entry: a name that `have` holds with other attributes (a colour, a
// measurement, a display order that is not its code), or a copy that names one name twice.
VocabularyRenumbering renumbering_by_name(const VocabularyCopy& have, const VocabularyCopy& copy);

// RENUMBER the package's copies of these dictionaries, in one writer session: every stored code of each rewritten (see above), the entries' codes (and an ordinal
// that was its code) changed, a `job` row recording the renumbering (`by`, and `context`: what it was renumbered to). Returns what it rewrote. A dictionary read in a way
// this cannot rewrite refuses the whole call, before anything is written.
Json renumber_vocabulary(const std::filesystem::path& package, const std::vector<VocabularyRenumbering>& renumberings, const std::string& by, const Json& context);

}  // namespace nxr::io
