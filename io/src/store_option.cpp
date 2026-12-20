// nxr-io — the store option (nxr/io/store_option.h): its values parsed and written back.
#include "nxr/io/store_option.h"

#include <algorithm>

#include "nxr/io/errors.h"

namespace nxr::io {
namespace {
[[noreturn]] void bad(const std::string& m) { throw Error(code::invalid_argument, m); }
}  // namespace

StoreOption StoreOption::parse(const std::string& text) {
  if (text == "subject") return {StoreTarget::subject, {}};
  if (text == "session") return {StoreTarget::session, {}};
  if (text == "run") return {StoreTarget::run, {}};
  if (text.rfind("file:", 0) == 0) {
    if (text.size() == 5) bad("store: file:<path> names the object file's path");
    return {StoreTarget::file, text.substr(5)};
  }
  bad("store: '" + text + "' is not a store option (subject, file:<path>, session or run)");
}

std::string StoreOption::text() const {
  switch (target) {
    case StoreTarget::subject: return "subject";
    case StoreTarget::file: return "file:" + path;
    case StoreTarget::session: return "session";
    case StoreTarget::run: return "run";
  }
  return "subject";
}

const StoreOption& StoreOptions::for_output(const std::string& name) const {
  const auto it = by_name.find(name);
  return it != by_name.end() ? it->second : outputs;
}
const StoreOption& StoreOptions::for_intermediate(const std::string& name) const {
  const auto it = by_name.find(name);
  return it != by_name.end() ? it->second : intermediates;
}

void StoreOptions::assign(const std::string& name_equals_value) {
  const auto eq = name_equals_value.find('=');
  if (eq == std::string::npos || eq == 0) bad("store: '" + name_equals_value + "' is NAME=VALUE (VALUE subject, file:<path>, session or run)");
  const std::string name = name_equals_value.substr(0, eq);
  const StoreOption v = StoreOption::parse(name_equals_value.substr(eq + 1));
  if (name == "default") outputs = v;
  else if (name == "intermediates") intermediates = v;
  else by_name[name] = v;
}

StoreOptions StoreOptions::from_json(const Json& j) {
  StoreOptions o;
  if (j.is_null()) return o;
  if (!j.is_object()) bad("store: an object {default: V, intermediates: V, NAME: V}");
  for (const auto& [k, v] : j.items()) {
    if (!v.is_string()) bad("store." + k + ": a text (subject, file:<path>, session or run)");
    o.assign(k + "=" + v.get<std::string>());
  }
  return o;
}

Json StoreOptions::to_json() const {
  Json j = Json::object();
  j["default"] = outputs.text();
  j["intermediates"] = intermediates.text();
  for (const auto& [k, v] : by_name) j[k] = v.text();
  return j;
}

std::vector<std::string> StoreOptions::unknown(const std::vector<std::string>& made) const {
  std::vector<std::string> out;
  for (const auto& [k, _] : by_name)
    if (std::find(made.begin(), made.end(), k) == made.end()) out.push_back(k);
  return out;
}

Missing missing_from(const std::string& t) {
  if (t == "recompute") return Missing::recompute;
  if (t == "refuse") return Missing::refuse;
  bad("missing: '" + t + "' is recompute or refuse");
}
std::string text(Missing m) { return m == Missing::refuse ? "refuse" : "recompute"; }

StoredState stored_state_from(const std::string& t) {
  if (t == "written") return StoredState::written;
  if (t == "recipe") return StoredState::recipe;
  bad("stored state: '" + t + "' is written or recipe");
}
std::string text(StoredState s) { return s == StoredState::recipe ? "recipe" : "written"; }

}  // namespace nxr::io
