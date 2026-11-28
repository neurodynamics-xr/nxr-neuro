// Issue #309, on synthetic packages. Packages made before 0.5.2 hold an app-scope vocabulary (the channel types) whose codes follow the order each import met the names
// (made here with `legacy`). Packages that met the
// types in different orders, and one with fewer types, all register into one catalogue (renumbered by name when asked, recorded in the package); reads give
// the right names before and after; the index holds one vocabulary; a copy that disagrees is refused without the option, and one whose names carry other
// attributes is refused with it.
#include <unistd.h>

#include <filesystem>
#include <map>

#include "check.h"
#include "nxr/bst/entities.h"
#include "nxr/io/array_writer.h"
#include "nxr/io/catalogue.h"
#include "nxr/io/dataset_index.h"
#include "nxr/io/selection_store.h"
#include "nxr/io/shared_vocabulary.h"

using namespace nxr::io;
namespace fs = std::filesystem;

namespace {
bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

// A package whose four points are labelled with channel types (the app-scope `type` vocabulary), its levels in the order given: what an import makes.
// `legacy`: the package an import made before the codes were canonical (0.5.1 and earlier): its `type` codes in the order the import met the names.
fs::path make_package(const Catalogue& cat, const std::string& name, const std::vector<std::string>& levels, const std::vector<std::int64_t>& codes,
                      const std::vector<std::optional<nxr::bst::Rgb>>& colors = {}, bool legacy = true) {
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
  if (legacy) {
    DictionarySpec d;
    d.name = "type";
    d.scope = "app";
    std::vector<DictionaryEntry> es;
    for (std::size_t k = 0; k < levels.size(); ++k) {
      DictionaryEntry e;
      e.code = static_cast<std::int64_t>(k);
      e.name = levels[k];
      e.ordinal = static_cast<std::int64_t>(k);
      if (k < colors.size() && colors[k]) e.color = *colors[k];
      es.push_back(e);
    }
    d.entries = es;
    sub.dictionary(d);
  }
  nxr::bst::LabellingOptions lo;
  lo.manifold_id = sub.manifold(m);
  lo.dictionary = "type";
  lo.scope = "app";
  lo.colors = colors;
  nxr::bst::labelling(sub, "sensors/channels_type", codes, levels, lo);
  sub.complete();
  return at;
}

// the type of each point, read from the package as any reader reads it: the element's member, its label, the label's name in the package's own dictionary
std::vector<std::string> types_of(const fs::path& package) {
  SubjectPackage p = SubjectPackage::open(package);
  OpenOptions ro;
  ro.lock = false;
  DatasetWriter w = open_package_writer(package, ro);
  SubjectWriter sub = SubjectWriter::open(w, p.record().name);
  const auto sel = sub.db().one("SELECT id FROM selection WHERE name = 'channels_type'");
  const auto em = selection::read_element_members(sub.db(), sub.store(), text(*sel, "id"));
  std::vector<std::string> out;
  for (const auto m : em.member_of) out.push_back(em.name_of(em.member_codes.at(static_cast<std::size_t>(m))));
  return out;
}
std::string hash_of(const fs::path& package) { return SubjectPackage::open(package).record().content_hash; }
}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / ("nxr_io_test_vocabulary_codes_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  Catalogue cat = create_catalogue(root / "cohort", CreateCatalogueOptions{.name = "cohort"});
  RegisterOptions reg;
  reg.registered_by = "test";

  // X met MEG, EEG, HLU; Y met MEG, ADC, EEG, HLU (HLU is 2 in X and 3 in Y); Z met fewer, in another order (HLU, MEG); P met MEG and EEG as X did
  const fs::path X = make_package(cat, "X", {"MEG", "EEG", "HLU"}, {0, 1, 2, 0});
  const fs::path Y = make_package(cat, "Y", {"MEG", "ADC", "EEG", "HLU"}, {1, 3, 2, 0});
  const fs::path Z = make_package(cat, "Z", {"HLU", "MEG"}, {1, 1, 0, 1});
  const fs::path P = make_package(cat, "P", {"MEG", "EEG"}, {1, 0, 0, 1});
  const std::vector<std::string> x_types = {"MEG", "EEG", "HLU", "MEG"}, y_types = {"ADC", "HLU", "EEG", "MEG"}, z_types = {"MEG", "MEG", "HLU", "MEG"},
                                 p_types = {"EEG", "MEG", "MEG", "EEG"};
  CHECK(types_of(Y) == y_types);

  auto res = register_packages(cat.folder(), {X}, reg);
  CHECK_EQ(res[0].outcome, std::string("registered"));
  // a copy that disagrees is refused by name, and the package is left as it was
  const std::string y_before = hash_of(Y);
  res = register_packages(cat.folder(), {Y}, reg);
  CHECK_EQ(res[0].outcome, std::string("refused"));
  CHECK(has(res[0].reason, "'type' vocabulary") && has(res[0].reason, "differs") && has(res[0].reason, "--renumber-vocabulary"));
  CHECK_EQ(hash_of(Y), y_before);
  // a copy with fewer entries that agrees registers as it is: nothing renumbered
  const std::string p_before = hash_of(P);
  res = register_packages(cat.folder(), {P}, reg);
  CHECK_EQ(res[0].outcome, std::string("registered"));
  CHECK(res[0].renumbered.empty());
  CHECK_EQ(hash_of(P), p_before);

  // renumbered by name: the dataset's codes for its names, a new name its own code when free, else the next free one
  RegisterOptions renumber = reg;
  renumber.renumber_vocabulary = true;
  res = register_packages(cat.folder(), {Y, Z}, renumber);
  CHECK_EQ(res[0].outcome, std::string("registered"));
  CHECK_EQ(res[1].outcome, std::string("registered"));
  CHECK_EQ(res[0].renumbered.size(), std::size_t(1));
  {
    const Json& r = res[0].renumbered[0];
    CHECK_EQ(r["name"].get<std::string>(), std::string("type"));
    std::map<std::string, std::pair<std::int64_t, std::int64_t>> by;
    for (const auto& c : r["codes"]) by[c["name"].get<std::string>()] = {c["from"].get<std::int64_t>(), c["to"].get<std::int64_t>()};
    CHECK((by["MEG"] == std::pair<std::int64_t, std::int64_t>{0, 0}));
    CHECK((by["ADC"] == std::pair<std::int64_t, std::int64_t>{1, 3}));   // 1 is EEG in the dataset: the next free code
    CHECK((by["EEG"] == std::pair<std::int64_t, std::int64_t>{2, 1}));
    CHECK((by["HLU"] == std::pair<std::int64_t, std::int64_t>{3, 2}));
  }
  CHECK_EQ(res[1].renumbered.size(), std::size_t(1));   // Z: HLU 0 -> 2, MEG 1 -> 0
  // the reads give the same names as before, every package
  CHECK(types_of(X) == x_types);
  CHECK(types_of(Y) == y_types);
  CHECK(types_of(Z) == z_types);
  CHECK(types_of(P) == p_types);
  // the renumbering is recorded in the package
  {
    SubjectPackage p = SubjectPackage::open(Y);
    const auto job = p.db().one("SELECT params_json, requested_by FROM job WHERE kind = 'renumber vocabulary'");
    CHECK(job.has_value());
    const Json params = Json::parse(text(*job, "params_json"));
    CHECK_EQ(params["renumbered"][0]["name"].get<std::string>(), std::string("type"));
    CHECK_EQ(params["to"]["dataset"].get<std::string>(), std::string("cohort"));
    CHECK_EQ(text(*job, "requested_by"), std::string("test"));
    CHECK(p.verify().ok);   // every key's digest and the content hash recomputed from the bytes
  }
  // a second run changes nothing
  res = register_packages(cat.folder(), {X, Y, Z, P}, renumber);
  for (const auto& r : res) { CHECK_EQ(r.outcome, std::string("unchanged")); CHECK(r.renumbered.empty()); }

  // the index holds one `type` vocabulary, the union, every member's labels read with it
  build_index(cat.folder(), true);
  {
    Database idx = Database::open(cat.folder() / kIndexFile, false, "", true);
    CHECK_EQ(integer(*idx.one("SELECT count(*) AS n FROM dictionary WHERE scope = 'app' AND name = 'type'"), "n"), std::int64_t(1));
    std::map<std::int64_t, std::string> entries;
    for (const auto& e : idx.all("SELECT code, name FROM dictionary_entry WHERE dictionary_id = (SELECT id FROM dictionary WHERE scope = 'app' AND name = 'type')"))
      entries[integer(e, "code")] = text(e, "name");
    CHECK((entries == std::map<std::int64_t, std::string>{{0, "MEG"}, {1, "EEG"}, {2, "HLU"}, {3, "ADC"}}));
  }

  // a name with other attributes (here a colour) cannot be renumbered by name: refused, the package left as it was
  const fs::path Q = make_package(cat, "Q", {"EEG", "MEG"}, {0, 1, 0, 1}, {nxr::bst::Rgb{1, 2, 3}, std::nullopt});
  const std::string q_before = hash_of(Q);
  res = register_packages(cat.folder(), {Q}, renumber);
  CHECK_EQ(res[0].outcome, std::string("refused"));
  CHECK(has(res[0].reason, "'EEG' has other attributes"));
  CHECK_EQ(hash_of(Q), q_before);

  // THE ROOT CAUSE: an import gives an app-scope family canonical codes, whatever order it meets the names in, so new packages agree with each other and
  // register with nothing renumbered
  {
    Catalogue fresh = create_catalogue(root / "fresh", CreateCatalogueOptions{.name = "fresh"});
    const fs::path A = make_package(fresh, "A", {"MEG", "EEG", "HLU"}, {0, 1, 2, 0}, {}, false);
    const fs::path B = make_package(fresh, "B", {"HLU", "ADC", "Weird type", "MEG"}, {3, 1, 0, 2}, {}, false);
    const fs::path C = make_package(fresh, "C", {"Weird type", "EEG"}, {0, 1, 1, 0}, {}, false);
    std::map<std::string, std::int64_t> codes;
    for (const auto& pk : {A, B, C})
      for (const auto& v : shared_vocabulary(SubjectPackage::open(pk).db()))
        if (v.name == "type")
          for (const auto& e : v.entries) {
            const auto [it, fresh_name] = codes.emplace(e.name, e.code);
            CHECK_EQ(it->second, e.code);   // one name, one code, in every package
            CHECK_EQ(e.ordinal.value_or(-1), e.code);
            (void)fresh_name;
          }
    CHECK_EQ(codes.size(), std::size_t(5));
    CHECK_EQ(codes["MEG"], std::int64_t(0));   // the fixed table's names: their place in it
    CHECK_EQ(codes["EEG"], std::int64_t(4));
    CHECK(codes["Weird type"] >= 1024);        // a name the table lacks: a rule of the name alone
    const auto r = register_packages(fresh.folder(), {A, B, C}, reg);   // no renumbering asked, none needed
    for (const auto& x : r) { CHECK_EQ(x.outcome, std::string("registered")); CHECK(x.renumbered.empty()); }
    CHECK(types_of(B) == (std::vector<std::string>{"MEG", "ADC", "HLU", "Weird type"}));
  }

  fs::remove_all(root);
  return nxrtest::finish("vocabulary_codes");
}
