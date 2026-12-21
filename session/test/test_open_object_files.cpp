// The session opens object files (nxr/io/classes/object_file.h; Session::open_file): a field and an operator saved to files of their own, opened in a
// session as made objects, are taken by check_fits and describe as the objects they were made from; their arrays come from the files. Synthetic only.
#include <cstring>
#include <filesystem>

#include "check.h"
#include "nxr/io/array_reader.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/classes/object_file.h"
#include "nxr/session/describe.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
namespace ss = nxr::session;
namespace fs = std::filesystem;
using nxr::io::Json;

int main() {
  const fs::path dir = fs::temp_directory_path() / "nxr-test-open-object-files";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const auto points = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1}, {4, 3}), "sensors");
  const auto x = cl::Field::made(points, cl::memory_source(std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, {4, 3}), "x");
  const auto weigh = cl::Operator::function("dense", points, points, {{"over", "channels"}}, {{"values", cl::memory_source(std::vector<double>{1, 0, 1, 0, 1, 0}, {2, 3})}}, "weigh");
  cl::save_object(*points, dir / "sensors.manifold.zarr");
  cl::save_object(*x, dir / "x.field.zarr", cl::SaveOptions{false});
  cl::save_object(*weigh, dir / "weigh.operator.zarr", cl::SaveOptions{false});
  const Json made_fits = ss::check_fits(ss::Composition{{x}, {{weigh, {{"x", x->id()}}, "y", ""}}, {"y"}});

  ss::Session session;
  const auto before = nxr::io::arrays_opened();
  const auto opened = session.open_file(dir);
  CHECK_EQ(opened.size(), std::size_t(3));
  CHECK(opened.front()->class_of() == cl::Class::manifold);   // what the others relate to, first
  const auto fx = std::dynamic_pointer_cast<cl::Field>(session.object(x->id()));
  const auto fop = std::dynamic_pointer_cast<cl::Operator>(session.object(weigh->id()));
  CHECK(fx && fop && fx != x && fop != weigh);
  if (!fx || !fop) return nxrtest::finish("test_open_object_files");
  CHECK_EQ(fop->form(), std::string("dense"));
  CHECK_EQ(fop->property("library"), weigh->property("library"));

  // check_fits and describe take the opened objects as they took the made ones; nothing read
  const ss::Composition c{{fx}, {{fop, {{"x", fx->id()}}, "y", ""}}, {"y"}};
  const Json fits = ss::check_fits(c);
  CHECK_EQ(fits.dump(), made_fits.dump());
  const ss::Description d = ss::describe(c);
  CHECK(d.document["operators"].size() == 1 && d.document["fields"].size() >= 1);
  CHECK_EQ(nxr::io::arrays_opened(), before);
  // the description's sources are the files': the field's values read back equal
  const auto values = d.arrays.find(fx->id());
  CHECK(values != d.arrays.end() && !values->second->in_memory());
  if (values != d.arrays.end()) {
    const auto bytes = values->second->read();
    std::vector<double> v(12);
    std::memcpy(v.data(), bytes.data(), 96);
    CHECK(v[0] == 1 && v[11] == 12);
  }

  // a recording on sensors x time saves as ONE file: the field's file embeds its product, and the product's file embeds its factors (sensors, time line)
  const auto time = cl::Manifold::line(5, 0.5, "s", 0, "clock", "time");
  const auto grid = cl::product({points, time});
  const auto recording = cl::Field::made(grid, cl::memory_source(std::vector<double>(20, 1.0), {20}), "recording");
  const fs::path one = dir / "recording.field.zarr";
  const Json saved = cl::save_object(*recording, one);
  const auto embedded = [](const Json& attributes, const std::string& relation) {
    const Json& r = attributes["references"][relation];
    return r.contains("embedded") && r["embedded"].is_string() ? r["embedded"].get<std::string>() : std::string();
  };
  const std::string product_key = embedded(saved, "manifold");
  CHECK(!product_key.empty());
  if (!product_key.empty()) {
    const Json product_attributes = cl::read_object_attributes(one / product_key);
    const Json& refs = product_attributes["references"];
    CHECK_EQ(refs.size(), std::size_t(2));
    for (const char* factor : {"factor0", "factor1"}) {
      CHECK(refs.contains(factor) && refs[factor]["embedded"].is_string());
      if (refs.contains(factor) && refs[factor]["embedded"].is_string()) CHECK(fs::exists(one / product_key / refs[factor]["embedded"].get<std::string>() / "zarr.json"));
    }
  }
  const auto reopened = std::dynamic_pointer_cast<cl::Field>(cl::open_object(one));
  CHECK(reopened != nullptr);
  if (reopened) {
    const auto on = std::get<std::shared_ptr<cl::Manifold>>(reopened->relation("manifold"));
    CHECK_EQ(on->id(), grid->id());
    CHECK_EQ(on->property("n_vertices"), Json(20));
  }
  return nxrtest::finish("test_open_object_files");
}
