// Issue #309, read back: a 0.5.1 package whose channel-type labelling met the types in another order than the dataset's is renumbered at registration
// (`--renumber-vocabulary`), then read through `read selection` (nn.read.selection): `values` stay the elements' member numbers, `labels` and `codes` carry the
// renumbered codes, and every element decodes, through the dictionary the read returns, to the type it had before. Synthetic packages only.
#include <unistd.h>

#include <cstring>
#include <filesystem>
#include <map>

#include "check.h"
#include "nxr/bst/entities.h"
#include "nxr/io/array_writer.h"
#include "nxr/io/catalogue.h"
#include "nxr/io/task/commands.h"
#include "nxr/pipelines/face.h"

using namespace nxr::io;
namespace face = nxr::pipelines::face;
namespace fs = std::filesystem;

namespace {
// a package as 0.5.1 made it: the app-scope `type` codes in the order the import met the names, a labelling of four channels with them
fs::path legacy_package(const Catalogue& cat, const std::string& name, const std::vector<std::string>& levels, const std::vector<std::int64_t>& codes) {
  const fs::path at = cat.folder() / (name + kPackageSuffix);
  DatasetWriter w = create_package(at, name, cat.package_options());
  SubjectWriter sub = SubjectWriter::open(w, name);
  const std::vector<double> v(12, 1.0);
  ManifoldSpec m;
  m.name = "channels"; m.path = "sensors/channels"; m.type = "points"; m.n_vertices = 4;
  m.topology = {"none", 0, 1, std::nullopt, {}};
  GeometrySpec g; g.form = "stored"; g.cs_key = "scs"; g.positions_path = "sensors/channels/vertices";
  m.geometry = g;
  m.populate = [&](Store&, const std::string&) { sub.write_array("sensors/channels/vertices", view(v, {4, 3})); };
  DictionarySpec d;
  d.name = "type";
  d.scope = "app";
  std::vector<DictionaryEntry> es;
  for (std::size_t k = 0; k < levels.size(); ++k) { DictionaryEntry e; e.code = static_cast<std::int64_t>(k); e.name = levels[k]; e.ordinal = e.code; es.push_back(e); }
  d.entries = es;
  sub.dictionary(d);
  nxr::bst::LabellingOptions lo;
  lo.manifold_id = sub.manifold(m);
  lo.dictionary = "type";
  lo.scope = "app";
  nxr::bst::labelling(sub, "sensors/channels_type", codes, levels, lo);
  sub.complete();
  return at;
}

std::vector<std::int64_t> ints(const task::CommandResult& r, const std::string& name) {
  for (const auto& a : r.arrays)
    if (a.name == name) {
      std::vector<std::int64_t> out;
      if (a.dtype == "int64") { out.resize(a.bytes.size() / 8); std::memcpy(out.data(), a.bytes.data(), a.bytes.size()); }
      else if (a.dtype == "int32") { std::vector<std::int32_t> t(a.bytes.size() / 4); std::memcpy(t.data(), a.bytes.data(), a.bytes.size()); out.assign(t.begin(), t.end()); }
      return out;
    }
  std::printf("  no array '%s'\n", name.c_str());
  return {};
}

// each element's type through the read: dictionary[codes[e]], and dictionary[labels[values[e]]]
std::vector<std::string> types_read(const fs::path& dataset, const std::string& subject) {
  face::ReadNodeRequest rq;
  rq.dataset = dataset.string();
  rq.subject = subject;
  rq.name = "channels_type";
  const task::CommandResult r = face::read_selection(rq);
  std::map<std::int64_t, std::string> dict;
  for (const auto& e : r.result["dictionary"]) dict[e["code"].get<std::int64_t>()] = e["name"].get<std::string>();
  const auto values = ints(r, "values"), labels = ints(r, "labels"), codes = ints(r, "codes");
  std::vector<std::string> out;
  CHECK_EQ(values.size(), codes.size());
  for (std::size_t e = 0; e < codes.size(); ++e) {
    CHECK_EQ(labels.at(static_cast<std::size_t>(values[e])), codes[e]);   // a member number's label is the element's code
    out.push_back(dict.count(codes[e]) ? dict[codes[e]] : "?");
  }
  return out;
}
}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / ("nxr_test_renumber_read_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  Catalogue cat = create_catalogue(root / "cohort", CreateCatalogueOptions{.name = "cohort"});
  RegisterOptions reg;
  reg.registered_by = "test";
  reg.renumber_vocabulary = true;
  // X met MEG, EEG, HLU; Y met MEG, ADC, EEG, HLU: Y's ADC 1 -> 3, EEG 2 -> 1, HLU 3 -> 2
  const fs::path X = legacy_package(cat, "X", {"MEG", "EEG", "HLU"}, {0, 1, 2, 0});
  const fs::path Y = legacy_package(cat, "Y", {"MEG", "ADC", "EEG", "HLU"}, {1, 3, 2, 0});
  const std::vector<std::string> y_types = {"ADC", "HLU", "EEG", "MEG"};
  CHECK_EQ(register_packages(cat.folder(), {X}, reg)[0].outcome, std::string("registered"));
  const auto res = register_packages(cat.folder(), {Y}, reg);
  CHECK_EQ(res[0].outcome, std::string("registered"));
  CHECK(!res[0].renumbered.empty());
  CHECK(types_read(cat.folder(), "Y") == y_types);
  CHECK(types_read(cat.folder(), "X") == (std::vector<std::string>{"MEG", "EEG", "HLU", "MEG"}));
  {   // the codes read are the dataset's: ADC 3, HLU 2, EEG 1, MEG 0
    face::ReadNodeRequest rq;
    rq.dataset = cat.folder().string();
    rq.subject = "Y";
    rq.name = "channels_type";
    CHECK(ints(face::read_selection(rq), "codes") == (std::vector<std::int64_t>{3, 2, 1, 0}));
  }
  fs::remove_all(root);
  return nxrtest::finish("renumber_read");
}
