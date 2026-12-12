// nxr_neuro._core, THE CLASSES (io/include/nxr/io/classes/classes.h): Dataset, Subject, Manifold, Field, Selection, Operator as Python classes, their properties
// and relations made from the generated lists (class_schema.h), so the binding cannot drift from the store either. A face only: every value is the library's.
// One instance per id: the library returns the same C++ instance while it is held, and nanobind the same Python object for it (`a is b`).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <memory>
#include <string>

#include "nxr/io/classes/classes.h"

namespace nb = nanobind;
using namespace nb::literals;
namespace cl = nxr::io::classes;

namespace nxrpy {

namespace {

nb::object py(const nxr::io::Json& j) {
  if (j.is_null()) return nb::none();
  if (j.is_boolean()) return nb::bool_(j.get<bool>());
  if (j.is_number_integer()) return nb::int_(j.get<std::int64_t>());
  if (j.is_number()) return nb::float_(j.get<double>());
  if (j.is_string()) return nb::str(j.get<std::string>().c_str());
  if (j.is_array()) {
    nb::list l;
    for (const auto& x : j) l.append(py(x));
    return std::move(l);
  }
  nb::dict d;
  for (auto it = j.begin(); it != j.end(); ++it) d[it.key().c_str()] = py(it.value());
  return std::move(d);
}

nb::object py(const cl::Related& r) {
  return std::visit(
      [](const auto& v) -> nb::object {
        using V = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<V, std::monostate>) return nb::none();
        else if constexpr (std::is_same_v<V, nxr::io::Json>) return py(v);
        else return nb::cast(v);
      },
      r);
}

// THE ARRAYS ACROSS THE BOUNDARY, without a copy: a NumPy array becomes a memory source over its own buffer (its dtype kept; the source holds a reference to
// the array), and a memory source comes back as a read-only NumPy view of the same buffer (kept alive by the object). A store source is read whole into a new array.
using AnyArray = nb::ndarray<nb::numpy, nb::ro, nb::c_contig>;   // read-only arrays too: a made object never writes the buffer it holds

std::string dtype_text(nb::dlpack::dtype d) {
  const auto code = static_cast<nb::dlpack::dtype_code>(d.code);
  const std::string bits = std::to_string(d.bits);
  if (code == nb::dlpack::dtype_code::Float) return "float" + bits;
  if (code == nb::dlpack::dtype_code::Int) return "int" + bits;
  if (code == nb::dlpack::dtype_code::UInt) return "uint" + bits;
  if (code == nb::dlpack::dtype_code::Bool) return "bool";
  throw std::invalid_argument("an array of real numbers, integers or booleans (complex values are stored as their parts)");
}
nb::dlpack::dtype dtype_of_text(const std::string& t) {
  nb::dlpack::dtype d;
  d.lanes = 1;
  if (t == "bool") { d.code = static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool); d.bits = 8; return d; }
  const auto digits = t.find_first_of("0123456789");
  const std::string kind = t.substr(0, digits);
  d.bits = static_cast<std::uint8_t>(std::stoi(t.substr(digits)));
  d.code = static_cast<std::uint8_t>(kind == "float" ? nb::dlpack::dtype_code::Float : kind == "int" ? nb::dlpack::dtype_code::Int : nb::dlpack::dtype_code::UInt);
  return d;
}

std::shared_ptr<const cl::ArraySource> source_of(const AnyArray& a) {
  std::vector<std::int64_t> shape;
  for (std::size_t k = 0; k < a.ndim(); ++k) shape.push_back(static_cast<std::int64_t>(a.shape(k)));
  // the owner: a reference to the array (its buffer lives while the source does), released with the GIL held
  auto* ref = new AnyArray(a);
  std::shared_ptr<const void> owner(ref, [](const void* p) {
    nb::gil_scoped_acquire gil;
    delete static_cast<const AnyArray*>(p);
  });
  return cl::memory_source(std::move(owner), a.data(), dtype_text(a.dtype()), std::move(shape));
}

nb::object numpy_of(const std::shared_ptr<const cl::ArraySource>& src, nb::handle holder) {
  const auto shape64 = src->shape();
  std::vector<std::size_t> shape(shape64.begin(), shape64.end());
  if (const void* data = src->data()) return nb::cast(nb::ndarray<nb::numpy, nb::ro>(data, shape.size(), shape.data(), holder, nullptr, dtype_of_text(src->dtype())));
  auto* bytes = new std::vector<std::uint8_t>(src->read());
  nb::capsule owner(bytes, [](void* p) noexcept { delete static_cast<std::vector<std::uint8_t>*>(p); });
  return nb::cast(nb::ndarray<nb::numpy>(bytes->data(), shape.size(), shape.data(), owner, nullptr, dtype_of_text(src->dtype())));
}

template <class T>
nb::object made_by(const T& m) {
  const auto made = m.made_by();
  if (!made) return nb::none();
  nb::dict d;
  d["operation"] = made->operation;
  d["of"] = nb::cast(made->of);
  if constexpr (std::is_same_v<T, cl::Selection>) d["levels"] = nb::cast(made->levels);
  return std::move(d);
}

// the generated properties and relations as read-only Python properties, and the dictionaries of both
template <class T, class Cls>
void generated(Cls& c, cl::Class k) {
  for (const auto& p : cl::schema::properties(k)) {
    bool own = false;
    for (const auto& n : cl::Instance::own_property_names(k)) own = own || n == p.name;
    if (!own) c.def_prop_ro(p.name, [name = std::string(p.name)](const T& t) { return py(t.property(name)); });
  }
  for (const auto& n : cl::Instance::own_property_names(k)) c.def_prop_ro(n.c_str(), [n](const T& t) { return py(t.property(n)); });
  for (const auto& r : cl::schema::relations(k)) c.def_prop_ro(r.name, [name = std::string(r.name)](const T& t) { return py(t.relation(name)); });
  c.def("properties", [](const T& t) { return py(t.properties()); }, "every property, by name");
  c.def(
      "relations",
      [k](const T& t) {
        nb::dict d;
        for (const auto& r : cl::schema::relations(k)) d[r.name] = py(t.relation(r.name));
        return d;
      },
      "every relation, by name: the instance (or row) it holds, or None");
  c.def("__repr__", [k](const T& t) { return "<nxr_neuro " + std::string(cl::schema::table_of(k)) + " " + t.name() + " " + t.id() + ">"; });
}

}  // namespace

void bind_classes(nb::module_& m) {
  auto instance = nb::class_<cl::Instance>(m, "_Instance")
                      .def_prop_ro("class_name", [](const cl::Instance& i) { return std::string(cl::schema::table_of(i.class_of())); })
                      .def_prop_ro("row", [](const cl::Instance& i) { return py(i.row()); }, "the row as stored, keyed by column name")
                      .def_prop_ro("stored", &cl::Instance::stored, "stored in its subject (False for one a session made and has not stored yet)");
  auto node = nb::class_<cl::Node, cl::Instance>(m, "_Node");
  node.def("array_names", &cl::Node::array_names, "the names of the arrays it has (a surface: positions, faces; a field: values)")
      .def("array", [](nb::handle self, const std::string& name) { return numpy_of(nb::cast<const cl::Node&>(self).array(name), self); }, "name"_a,
           "One of its arrays, through its source: a made object's memory as a read-only view (no copy, its own dtype), a stored one's read from the store.")
      .def("array_source", [](const cl::Node& n, const std::string& name) {
             const auto src = n.array(name);
             nb::dict d;
             d["shape"] = nb::cast(src->shape()); d["dtype"] = src->dtype(); d["in_memory"] = src->in_memory();
             return d;
           }, "name"_a, "Where array `name` comes from, without reading it: {shape, dtype, in_memory}.");

  auto dataset = nb::class_<cl::Dataset, cl::Instance>(m, "Dataset", "A dataset, read only: its properties are its row's; `subjects()` and `subject(name)` its subjects.");
  generated<cl::Dataset>(dataset, cl::Class::dataset);
  dataset.def_prop_ro("folder", [](const cl::Dataset& d) { return d.folder(); })
      .def("subjects", &cl::Dataset::subjects, "the subjects (the template too), by name")
      .def("subject", &cl::Dataset::subject, nb::arg("name_or_id"), "one subject by name or id: the same instance every time");
  m.def("open_dataset", [](const std::filesystem::path& folder) { return cl::Dataset::open(folder); }, nb::arg("folder"),
        "Open a dataset read only (no lock, nothing written): a `Dataset` instance.");

  auto subject = nb::class_<cl::Subject, cl::Instance>(m, "Subject", "A subject: identity and the unit of storage. Its stored things by name or id, one instance each.");
  generated<cl::Subject>(subject, cl::Class::subject);
  subject.def("manifold", &cl::Subject::manifold, nb::arg("name_or_id"))
      .def("field", &cl::Subject::field, nb::arg("name_or_id"))
      .def("selection", &cl::Subject::selection, nb::arg("name_or_id"))
      .def("operator", &cl::Subject::operator_, nb::arg("name_or_id"))
      .def("manifolds", &cl::Subject::manifolds)
      .def("fields", &cl::Subject::fields)
      .def("selections", &cl::Subject::selections)
      .def("operators", &cl::Subject::operators);

  auto manifold = nb::class_<cl::Manifold, cl::Node>(m, "Manifold", "A manifold: its properties, its relations, how it was made (`made_by`).");
  generated<cl::Manifold>(manifold, cl::Class::manifold);
  manifold.def_prop_ro("made_by", &made_by<cl::Manifold>, "{operation: 'product', of: [factors]} for a manifold made by a product, else None")
      .def("cells", &cl::Manifold::cells, nb::arg("rank"), "the count of its cells of a rank as stored (None: not recorded)")
      .def_static("line", &cl::Manifold::line, "count"_a, "spacing"_a, "unit"_a = "", "origin"_a = 0.0, "name"_a = "line", "dimension"_a = "time",
                  "A MADE line (runtime, no row, a new id): `count` points `spacing` apart from `origin`, in `unit`, along `dimension`.")
      .def_static("surface", [](const AnyArray& positions, const AnyArray& faces, const std::string& name) { return cl::Manifold::surface(source_of(positions), source_of(faces), name); },
                  "positions"_a, "faces"_a, "name"_a = "surface",
                  "A MADE surface from its mesh: positions [n x 3] (float32 or float64) and faces [m x 3] (int32 or int64), held without a copy; its area and bounding box "
                  "computed now.");

  auto field = nb::class_<cl::Field, cl::Node>(m, "Field", "A field: its properties and relations (the manifold it lies on, its lineage).");
  generated<cl::Field>(field, cl::Class::field);
  field.def_static("made", [](const std::shared_ptr<cl::Manifold>& on, const AnyArray& values, const std::string& name, const std::string& value_type, const std::string& unit) {
                     return cl::Field::made(on, source_of(values), name, value_type, unit);
                   }, "manifold"_a, "values"_a, "name"_a = "field", "value_type"_a = "scalar", "unit"_a = "",
                   "A MADE field on any manifold from its values [n] or [n x components ...] (n its points; a product's, the first factor fastest), held without a copy in "
                   "their own dtype.")
      .def_prop_ro("values", [](nb::handle self) { return numpy_of(nb::cast<const cl::Field&>(self).array("values"), self); },
                   "its values through its source (a made field's: a read-only view of its own buffer; a stored dense field's: read from the store)");

  auto selection = nb::class_<cl::Selection, cl::Node>(m, "StoredSelection", "A stored selection (the class; `Selection` in this module is the selection VALUE): its properties, its relations, how it was made (`made_by`).");
  generated<cl::Selection>(selection, cl::Class::selection);
  selection.def_prop_ro("made_by", &made_by<cl::Selection>, "{operation: 'product', of: [factors], levels: [...]} for a selection made by a product, else None");

  auto op = nb::class_<cl::Operator, cl::Node>(m, "Operator", "An operator: its properties and relations (from and to manifolds, selections, what it inverts).");
  generated<cl::Operator>(op, cl::Class::operator_);

  m.def("product", [](const std::shared_ptr<cl::Manifold>& a, const std::shared_ptr<cl::Manifold>& b) { return cl::product(std::vector{a, b}); }, nb::arg("a"), nb::arg("b"),
        "The manifold made by the product a × b: the stored one when the stored factors have one, else a MADE product (runtime, no row).");
  m.def("product", [](const std::shared_ptr<cl::Selection>& a, const std::shared_ptr<cl::Selection>& b) { return cl::product(std::vector{a, b}); }, nb::arg("a"),
        nb::arg("b"), "The stored selection made by the product a × b.");
  m.def("factor", [](const std::shared_ptr<cl::Manifold>& p) { return cl::factor(p); }, nb::arg("made"), "The factors of a manifold made by a product.");
  m.def("factor", [](const std::shared_ptr<cl::Selection>& p) { return cl::factor(p); }, nb::arg("made"), "The factors of a selection made by a product.");
  (void)instance;
  (void)node;
}

}  // namespace nxrpy
