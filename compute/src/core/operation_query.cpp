// nxr::operators — searching the operations library (nxr/core/operation.h: searchOperations, operationCoverage, operationEngines). Reads the declarations
// only; pure data, nothing computed.
#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

#include "nxr/core/operation.h"

namespace nxr::operators {

namespace {

std::string lower(std::string s) {
  for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

/** a text split into lower-case words: at every character that is not a letter or a digit, and before an upper-case letter that follows a lower-case one */
std::vector<std::string> wordsOf(const std::string& text) {
  std::vector<std::string> words;
  std::string current;
  for (std::size_t i = 0; i < text.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    if (!std::isalnum(c)) {
      if (!current.empty()) words.push_back(lower(current)), current.clear();
      continue;
    }
    if (std::isupper(c) && !current.empty() && std::islower(static_cast<unsigned char>(current.back())))
      words.push_back(lower(current)), current.clear();
    current.push_back(static_cast<char>(c));
  }
  if (!current.empty()) words.push_back(lower(current));
  return words;
}

bool hasWord(const std::vector<std::string>& words, const std::string& asked) {
  return std::any_of(words.begin(), words.end(), [&](const std::string& w) { return w.rfind(asked, 0) == 0; });
}

bool fieldMatches(const std::string& declared, const std::string& asked) {
  return asked.empty() || declared == "any" || lower(declared) == lower(asked);
}

bool endMatches(const OperationEnd& declared, const OperationEnd& asked) {
  return fieldMatches(declared.manifold, asked.manifold) && fieldMatches(declared.cells, asked.cells) &&
         fieldMatches(declared.value, asked.value);
}

bool realisedOn(const OperationDeclaration& d, const std::string& engine) {
  return std::any_of(d.realisations.begin(), d.realisations.end(),
                     [&](const OperationRealisation& r) { return lower(r.engine) == lower(engine); });
}

/** the searchable text of a declaration other than its id and name */
std::string bodyText(const OperationDeclaration& d) {
  std::string text = d.family + " " + d.toolbox;
  for (const auto& t : d.tags) text += " " + t;
  for (const auto& f : d.forms) {
    text += " " + f.name;
    for (const auto& fn : f.functions) text += " " + fn.function;
  }
  for (const auto& r : d.realisations) text += " " + r.function;
  return text;
}

}  // namespace

std::vector<const OperationDeclaration*> searchOperations(const OperationQuery& query) {
  std::vector<std::string> asked;
  for (const auto& w : query.words)
    for (const auto& part : wordsOf(w)) asked.push_back(part);
  std::vector<std::pair<int, const OperationDeclaration*>> found;
  for (const auto& d : operationLibrary()) {
    if (query.linear >= 0 && d.linear != (query.linear == 1)) continue;
    if (query.layer >= 0 && d.layer != query.layer) continue;
    if (!query.toolbox.empty() && lower(d.toolbox) != lower(query.toolbox)) continue;
    if (!endMatches(d.from, query.from) || !endMatches(d.to, query.to)) continue;
    if (!query.engine.empty() && !realisedOn(d, query.engine)) continue;
    if (!query.lacks_engine.empty() && realisedOn(d, query.lacks_engine)) continue;
    int score = 0;
    if (!asked.empty()) {
      const auto head = wordsOf(d.id + " " + d.name);
      const auto body = wordsOf(bodyText(d));
      bool all = true;
      for (const auto& w : asked) {
        if (hasWord(head, w)) score += 2;
        else if (hasWord(body, w)) score += 1;
        else { all = false; break; }
      }
      if (!all) continue;
    }
    found.emplace_back(score, &d);
  }
  std::stable_sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  std::vector<const OperationDeclaration*> out;
  out.reserve(found.size());
  for (const auto& f : found) out.push_back(f.second);
  return out;
}

std::vector<std::string> operationEngines() {
  std::vector<std::string> engines{"C++"};
  for (const auto& d : operationLibrary())
    for (const auto& r : d.realisations)
      if (std::find(engines.begin(), engines.end(), r.engine) == engines.end()) engines.push_back(r.engine);
  return engines;
}

std::vector<OperationCoverage> operationCoverage() {
  const auto engines = operationEngines();
  std::vector<OperationCoverage> rows;
  for (const auto& d : operationLibrary()) {
    OperationCoverage row{d.id, d.name, d.toolbox, false, {}};
    row.named_form = std::any_of(d.forms.begin(), d.forms.end(), [](const OperationForm& f) { return !f.name.empty(); });
    for (const auto& e : engines)
      if (realisedOn(d, e)) row.engines.push_back(e);
    rows.push_back(std::move(row));
  }
  return rows;
}

}  // namespace nxr::operators
