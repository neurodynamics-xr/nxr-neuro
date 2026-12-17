// The object store's query layer (nxr/io/store/query.h): conditions on the mapped classes' columns become SQL with bound values, run on the store,
// and come back as typed rows (a class table's with its base row). Synthetic only.
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <set>

#include "check.h"
#include "nxr/io/classes/object_properties.h"
#include "nxr/io/object_store.h"
#include "nxr/io/store/query.h"

using namespace nxr::io;
namespace fs = std::filesystem;

namespace {
ObjectRecord manifold(const std::string& path, Json type) {
  ObjectRecord r;
  r.cls = "manifold";
  r.source = ImportSource{path, 1, 1, "test", "1"};
  r.type = std::move(type);
  return r;
}
}  // namespace

int main() {
  const fs::path dir = fs::temp_directory_path() / ("nxr_store_query_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);
  ObjectStore s = ObjectStore::create(dir / "store.sqlite");
  const Database& db = s.database();
  const std::string pts = s.keep(manifold("pts", Json{{"n0", 4}}));
  const std::string more = s.keep(manifold("more", Json{{"n0", 9}}));
  const std::string line = s.keep(manifold("line", Json{{"n0", 10}, {"n1", 9}}));
  const std::string tri = s.keep(manifold("tri", Json{{"n0", 3}, {"n1", 3}, {"n2", 1}}));

  using orm::Manifold;
  using orm::Object;
  // the PI's example: every manifold of rank below 1, as instances of the class with their base rows
  const auto points = orm::query<Manifold>(db).filter(Manifold::col::rank < 1).all();
  CHECK_EQ(points.size(), std::size_t(2));
  std::set<std::string> ids;
  for (const auto& m : points) {
    CHECK(m.own.rank == 0 && m.object.class_ == "manifold" && m.object.id == m.own.object_id);
    ids.insert(m.object.id);
  }
  CHECK(ids == (std::set<std::string>{pts, more}));
  // conditions combine; order and limit; count runs the same condition
  using orm::Cells;   // a manifold's cells: a table that is not a class, read on its own
  const auto vertices = Cells::col::degree == 0 && Cells::col::dual == 0;
  CHECK_EQ(orm::query<Cells>(db).filter(vertices && Cells::col::n > 5).count(), std::int64_t(2));
  CHECK(orm::query<Cells>(db).filter(vertices && Cells::col::n > 5).order_by(Cells::col::n, true).first()->manifold_id == more);
  CHECK(orm::query<Cells>(db).filter(vertices).order_by(Cells::col::n, false).first()->manifold_id == line);
  CHECK_EQ(orm::query<Manifold>(db).filter(Manifold::col::rank >= 1).count(), std::int64_t(2));
  CHECK_EQ(orm::query<Manifold>(db).filter(Manifold::col::rank.in({1, 2})).count(), std::int64_t(2));
  CHECK_EQ(orm::query<Manifold>(db).filter(!(Manifold::col::rank == 2)).count(), std::int64_t(3));
  // a condition on the base row: imported objects (no operator)
  CHECK_EQ(orm::query<Manifold>(db).filter(Object::col::operator_id.is_null()).count(), std::int64_t(4));
  CHECK_EQ(orm::query<Manifold>(db).filter(Object::col::id == tri).first()->own.rank, std::int64_t(2));
  // values are bound, never spliced into the SQL
  const auto q = orm::query<Manifold>(db).filter(Object::col::id == std::string("x' OR '1'='1"));
  CHECK(q.sql().find("OR '1'") == std::string::npos && q.count() == 0);
  // a table that is not a class: its own rows
  CHECK(orm::query<orm::ObjectClass>(db).count() == 4);

  s.close();
  fs::remove_all(dir);

  // on the real-data fixture, when one is named (NXR_FIXTURE_DATASET): example queries on one subject's kept store (read only), with their SQL, counts
  // and time, and the properties of one object of each class as they are constructed
  if (const char* fixture = std::getenv("NXR_FIXTURE_DATASET")) {
    fs::path first;
    for (const auto& e : fs::directory_iterator(fixture))
      if (e.path().extension() == ".zarr" && e.path().filename().string()[0] != '@' && (first.empty() || e.path() < first)) first = e.path();
    if (!first.empty() && fs::exists(first / "store.sqlite")) {
      ObjectStore real = ObjectStore::open(first / "store.sqlite", true);
      const Database& rdb = real.database();
      const auto name_of = [&](const std::string& id) {
        const auto r = orm::query<orm::Ref>(rdb).filter(orm::Ref::col::object_id == id).first();
        return r ? r->name : std::string("(no name)");
      };
      const auto show = [&](const char* what, const auto& q) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto n = q.count();
        const auto t1 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "\nQUERY %s\n  SQL: %s\n  rows: %lld (%.2f ms)\n", what, q.sql().c_str(), static_cast<long long>(n),
                     1000 * std::chrono::duration<double>(t1 - t0).count());
        int k = 0;
        auto first3 = q;
        for (const auto& row : first3.limit(3).all()) {
          if constexpr (orm::is_entity<std::decay_t<decltype(row)>>::value) std::fprintf(stderr, "  e.g. %s  %s\n", name_of(row.object.id).c_str(), row.own.to_json().dump().c_str());
          else std::fprintf(stderr, "  e.g. %s\n", row.to_json().dump().c_str());
          if (++k == 3) break;
        }
      };
      using orm::Field;
      using orm::Operator;
      using orm::Selection;
      show("manifolds of rank below 1 (points)", orm::query<Manifold>(rdb).filter(Manifold::col::rank < 1));
      show("manifolds with more than 10000 vertices, largest first",
           orm::query<orm::Cells>(rdb).filter(orm::Cells::col::degree == 0 && orm::Cells::col::dual == 0 && orm::Cells::col::n > 10000).order_by(orm::Cells::col::n, false));
      show("labellings (integer fields whose values are a lookup's points)", orm::query<Field>(rdb).filter(Field::col::values_in.is_not_null()));
      show("complex fields", orm::query<Field>(rdb).filter(Field::col::number_system == std::string("complex")));
      show("operators that are instances of a library operation", orm::query<Operator>(rdb).filter(Operator::col::library_id.is_not_null()));
      show("made objects (with an operator) that are selections", orm::query<Selection>(rdb).filter(Object::col::operator_id.is_not_null()));
      // properties as constructed: the base row, the class's row, and its computed properties (properties_of)
      const auto props = [&](const char* what, const std::optional<std::string>& id) {
        if (!id) return;
        std::fprintf(stderr, "\nOBJECT %s: %s\n  base row:  %s\n  computed:  %s\n", what, name_of(*id).c_str(), orm::object_key(rdb, *id)->to_json().dump().c_str(),
                     classes::properties_of(rdb, *id).dump().c_str());
      };
      const auto id_of = [](const auto& r) { return r ? std::optional<std::string>(r->object.id) : std::nullopt; };
      props("a surface", id_of(orm::query<Manifold>(rdb).filter(Manifold::col::rank == 2).first()));
      props("a line", id_of(orm::query<Manifold>(rdb).filter(Manifold::col::rank == 1).first()));
      props("a field", id_of(orm::query<Field>(rdb).filter(Field::col::number_system == std::string("real")).first()));
      props("a selection", id_of(orm::query<Selection>(rdb).first()));
      props("an operator", id_of(orm::query<Operator>(rdb).filter(Operator::col::library_id.is_not_null()).first()));
    }
  }
  return nxrtest::finish("test_store_query");
}
