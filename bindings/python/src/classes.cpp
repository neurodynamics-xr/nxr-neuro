// nxr_neuro._core, THE CLASSES (io/include/nxr/io/classes/classes.h): Dataset, Subject, Manifold, Field, Selection, Operator as Python classes, their properties
// and relations made from the generated lists (class_schema.h), so the binding cannot drift from the store either. A face only: every value is the library's.
// One instance per id: the library returns the same C++ instance while it is held, and nanobind the same Python object for it (`a is b`).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <memory>
#include <string>

#include "nxr/io/classes/classes.h"
#include "nxr/io/classes/object_file.h"
#include "nxr/io/identity.h"
#include "nxr/session/objects.h"
#include "nxr/pipelines/face.h"

namespace {
// Operator.apply is deprecated (2026-12-16): a computation is the core's operator, checked on attributes, described and run by an engine; warned once per process
void warn_apply() {
  static bool warned = false;
  if (warned) return;
  warned = true;
  PyErr_WarnEx(PyExc_DeprecationWarning, "Operator.apply is deprecated: it computes on the CPU outside the description. A computation is the core's operator, checked "
               "on attributes (check_fits), described (describe) and run by an engine.", 1);
}
}  // namespace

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
  if (code == nb::dlpack::dtype_code::Complex) return "complex" + bits;
  throw std::invalid_argument("an array of real or complex numbers, integers or booleans");
}
nb::dlpack::dtype dtype_of_text(const std::string& t) {
  nb::dlpack::dtype d;
  d.lanes = 1;
  if (t == "bool") { d.code = static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool); d.bits = 8; return d; }
  const auto digits = t.find_first_of("0123456789");
  const std::string kind = t.substr(0, digits);
  d.bits = static_cast<std::uint8_t>(std::stoi(t.substr(digits)));
  d.code = static_cast<std::uint8_t>(kind == "float" ? nb::dlpack::dtype_code::Float : kind == "int" ? nb::dlpack::dtype_code::Int
                                     : kind == "complex" ? nb::dlpack::dtype_code::Complex : nb::dlpack::dtype_code::UInt);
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

// THE GPU SOURCE from Python: an array on a device (a torch tensor on cuda or mps, a CuPy array: anything with __dlpack_device__ not on the CPU) becomes a
// DEVICE source holding the array itself (no copy); a region is read to RAM through the array's own indexing and its `cpu()` (torch) or `get()` (CuPy).
// shortcut: the read goes back through Python (an opaque owner and a read-to-RAM callback), not a native device copy; upgrade with nxr.device's readers.
bool on_a_device(nb::handle values) {
  if (!nb::hasattr(values, "__dlpack_device__")) return false;
  const auto where = nb::cast<nb::tuple>(values.attr("__dlpack_device__")());
  return nb::cast<int>(where[0]) != 1;   // kDLCPU
}
std::shared_ptr<const cl::ArraySource> device_source_of(nb::handle values) {
  const auto where = nb::cast<nb::tuple>(values.attr("__dlpack_device__")());
  const int type = nb::cast<int>(where[0]), index = nb::cast<int>(where[1]);
  std::string device = type == 2 || type == 3 ? "cuda:" + std::to_string(index) : type == 8 ? "mps" : type == 10 ? "rocm:" + std::to_string(index) : "device " + std::to_string(type);
  std::vector<std::int64_t> shape;
  for (const auto d : nb::cast<nb::tuple>(values.attr("shape"))) shape.push_back(nb::cast<std::int64_t>(d));
  std::string dtype = nb::cast<std::string>(nb::str(values.attr("dtype")));
  if (const auto dot = dtype.rfind('.'); dot != std::string::npos) dtype = dtype.substr(dot + 1);   // torch.float32 -> float32
  auto* ref = new nb::object(nb::borrow(values));
  std::shared_ptr<const void> owner(ref, [](const void* p) {
    nb::gil_scoped_acquire gil;
    delete static_cast<const nb::object*>(p);
  });
  cl::DeviceBuffer b;
  b.owner = owner;
  b.device = device;
  b.executor = "python";
  b.read = [owner](const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) {
    nb::gil_scoped_acquire gil;
    const nb::object& held = *static_cast<const nb::object*>(owner.get());
    nb::list index;
    for (std::size_t k = 0; k < start.size(); ++k) index.append(nb::steal(PySlice_New(nb::int_(start[k]).ptr(), nb::int_(stop[k]).ptr(), nullptr)));
    nb::object part = held[nb::tuple(index)];
    part = nb::hasattr(part, "cpu") ? part.attr("cpu")() : part.attr("get")();
    nb::object host = nb::module_::import_("numpy").attr("ascontiguousarray")(part);
    const auto raw = nb::cast<nb::bytes>(host.attr("tobytes")());
    const auto* data = static_cast<const std::uint8_t*>(static_cast<const void*>(raw.c_str()));
    return std::vector<std::uint8_t>(data, data + raw.size());
  };
  return cl::device_source(std::move(b), dtype, std::move(shape));
}

nb::object numpy_of(const std::shared_ptr<const cl::ArraySource>& src, nb::handle holder) {
  const auto shape64 = src->shape();
  std::vector<std::size_t> shape(shape64.begin(), shape64.end());
  if (const void* data = src->data()) return nb::cast(nb::ndarray<nb::numpy, nb::ro>(data, shape.size(), shape.data(), holder, nullptr, dtype_of_text(src->dtype())));
  auto* bytes = new std::vector<std::uint8_t>(src->read());
  nb::capsule owner(bytes, [](void* p) noexcept { delete static_cast<std::vector<std::uint8_t>*>(p); });
  return nb::cast(nb::ndarray<nb::numpy>(bytes->data(), shape.size(), shape.data(), owner, nullptr, dtype_of_text(src->dtype())));
}

// A REGION of an array, read through its source (only the chunks it touches, for a stored one): `start` and `stop` an int (along the first axis, the
// rest whole) or one per axis; a new array of the region's shape.
nb::object region_of(const std::shared_ptr<const cl::ArraySource>& src, nb::handle start, nb::handle stop) {
  const auto shape = src->shape();
  std::vector<std::int64_t> a(shape.size(), 0), b = shape;
  auto take = [&](nb::handle h, std::vector<std::int64_t>& out) {
    if (h.is_none()) return;
    if (nb::isinstance<nb::int_>(h)) { if (!shape.empty()) out[0] = nb::cast<std::int64_t>(h); return; }
    const auto v = nb::cast<std::vector<std::int64_t>>(h);
    if (v.size() != shape.size()) throw std::invalid_argument("a region names a start and a stop on each of the array's " + std::to_string(shape.size()) + " axes (or an int: along the first)");
    out = v;
  };
  take(start, a);
  take(stop, b);
  for (std::size_t k = 0; k < shape.size(); ++k)
    if (a[k] < 0 || b[k] > shape[k] || a[k] > b[k]) throw std::invalid_argument("the region is outside the array's shape");
  auto* bytes = new std::vector<std::uint8_t>(src->read(a, b));
  std::vector<std::size_t> out;
  for (std::size_t k = 0; k < shape.size(); ++k) out.push_back(static_cast<std::size_t>(b[k] - a[k]));
  nb::capsule owner(bytes, [](void* p) noexcept { delete static_cast<std::vector<std::uint8_t>*>(p); });
  return nb::cast(nb::ndarray<nb::numpy>(bytes->data(), out.size(), out.data(), owner, nullptr, dtype_of_text(src->dtype())));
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
      .def("array", [](nb::handle self, const std::string& name, nb::handle start, nb::handle stop) {
             const auto src = nb::cast<const cl::Node&>(self).array(name);
             return start.is_none() && stop.is_none() ? numpy_of(src, self) : region_of(src, start, stop);
           }, "name"_a, "start"_a = nb::none(), "stop"_a = nb::none(),
           "One of its arrays, through its source: a made object's memory as a read-only view (no copy, its own dtype), a stored one's read from the store. "
           "With `start` / `stop` (an int along the first axis, or one per axis): only that region, read lazily (a stored array's touched chunks only).")
      .def("array_source", [](const cl::Node& n, const std::string& name) {
             const auto src = n.array(name);
             nb::dict d;
             d["shape"] = nb::cast(src->shape()); d["dtype"] = src->dtype(); d["in_memory"] = src->in_memory();
             if (const auto* b = cl::device_buffer(*src)) { d["device"] = b->device; d["layout"] = b->layout; d["executor"] = b->executor; }
             return d;
           }, "name"_a, "Where array `name` comes from, without reading it: {shape, dtype, in_memory} (and a device source's device, layout, executor).");

  auto dataset = nb::class_<cl::Dataset, cl::Instance>(m, "Dataset", "A dataset, read only: its properties are its row's; `subjects()` and `subject(name)` its subjects.");
  generated<cl::Dataset>(dataset, cl::Class::dataset);
  dataset.def_prop_ro("folder", [](const cl::Dataset& d) { return d.folder(); })
      .def("subjects", &cl::Dataset::subjects, "the subjects (the template too), by name")
      .def("absent_subjects", &cl::Dataset::absent_subjects, "the names of the catalogued subjects whose package is not on disk (`subjects()` lists the present ones)")
      .def("subject", &cl::Dataset::subject, nb::arg("name_or_id"), "one subject by name or id: the same instance every time");
  m.def("open_dataset", [](const std::filesystem::path& folder) { return cl::Dataset::open(folder); }, nb::arg("folder"),
        "Open a dataset read only (no lock, nothing written): a `Dataset` instance.");

  // OBJECT FILES (nxr/io/classes/object_file.h): thin faces over io
  const auto json_of = [](nb::handle value) {
    return value.is_none() ? nxr::io::Json::object() : nxr::io::Json::parse(nb::cast<std::string>(nb::module_::import_("json").attr("dumps")(value)));
  };
  m.def("save_object", [json_of](const cl::Node& object, const std::filesystem::path& path, bool embed, nb::handle labels, bool replace) {
          return py(cl::save_object(object, path, cl::SaveOptions{embed, json_of(labels), replace}));
        }, "object"_a, "path"_a, "embed"_a = true, "labels"_a = nb::none(), "replace"_a = false,
        "Save a manifold, field, selection or operator to an object file (a Zarr group: its rows in zarr.json, its arrays beside them); what it relates to "
        "embedded unless `embed` is False. Returns the file's attributes.");
  m.def("open_object", [](const std::filesystem::path& path) { return cl::open_object(path); }, "path"_a,
        "Open an object file alone: the object made from its rows, its arrays read from the file when first read.");
  nb::class_<cl::ObjectFolder>(m, "ObjectFolder", "A folder of object files and its index (each file's attributes, no array read).")
      .def_prop_ro("folder", [](const cl::ObjectFolder& f) { return f.folder(); })
      .def("rows", [](const cl::ObjectFolder& f) { nb::list out; for (const auto& r : f.rows()) out.append(py(r)); return out; }, "the index's rows")
      .def("list", [json_of](const cl::ObjectFolder& f, const std::string& cls, nb::handle labels) {
             nb::list out;
             for (const auto& r : f.list(cls, json_of(labels))) out.append(py(r));
             return out;
           }, "cls"_a = "", "labels"_a = nb::none(), "rows of a class (empty: any) carrying every one of the grouping labels")
      .def("find", [](const cl::ObjectFolder& f, const std::string& key) -> nb::object {
             const auto row = f.find(key);
             return row ? py(*row) : nb::none();
           }, "key"_a, "the index row of an object by id, else by content hash, else by name; None when the folder holds none")
      .def("open_object", &cl::ObjectFolder::open_object, "key"_a, "an object of the folder by id, content hash or name (what it names found in the folder)");
  m.def("open_object_folder", [](const std::filesystem::path& folder) { return cl::ObjectFolder::open(folder); }, "folder"_a,
        "Open a folder of object files: its index.");

  auto subject = nb::class_<cl::Subject, cl::Instance>(m, "Subject", "A subject: identity and the unit of storage. Its stored things by name or id, one instance each.");
  generated<cl::Subject>(subject, cl::Class::subject);
  subject.def("manifold", &cl::Subject::manifold, nb::arg("name_or_id"))
      .def("field", &cl::Subject::field, nb::arg("name_or_id"))
      .def("selection", &cl::Subject::selection, nb::arg("name_or_id"))
      .def("operator", &cl::Subject::operator_, nb::arg("name_or_id"))
      .def("manifolds", &cl::Subject::manifolds)
      .def("fields", &cl::Subject::fields)
      .def("selections", &cl::Subject::selections)
      .def("operators", &cl::Subject::operators)
      .def("measurements", &cl::Subject::measurements, "selection"_a, "measure"_a, "field"_a = nullptr, "rows_on"_a = nullptr,
           "The stored measurements of `measure` of a selection's parts, a FIELD on them (of `field`, else of no field; on `rows_on`'s rows when one measure is stored on several manifolds' rows): one instance per key.");

  // a made manifold's frame from Python: None, a dict {name, unit, ...}, or a Manifold whose coordinate system it inherits (refused when that one has none)
  using Json = nxr::io::Json;
  static const auto frame_of = [](nb::handle given) -> Json {
    if (given.is_none()) return Json();
    if (nb::isinstance<cl::Manifold>(given)) {
      const auto& over = nb::cast<const cl::Manifold&>(given);
      const Json cs = over.property("coordinate_system");
      if (!cs.is_object()) throw std::invalid_argument("coordinate_system: '" + over.name() + "' has no coordinate system to inherit");
      return cs;
    }
    if (!nb::isinstance<nb::dict>(given)) throw std::invalid_argument("coordinate_system: a dict {name, unit, ...} or a Manifold");
    return nxr::io::Json::parse(nb::cast<std::string>(nb::module_::import_("json").attr("dumps")(given)));
  };
  auto manifold = nb::class_<cl::Manifold, cl::Node>(m, "Manifold", "A manifold: its properties, its relations, how it was made (`made_by`).");
  generated<cl::Manifold>(manifold, cl::Class::manifold);
  manifold.def_prop_ro("made_by", &made_by<cl::Manifold>, "{operation: 'product', of: [factors]} for a manifold made by a product, else None")
      .def("cells", nb::overload_cast<int>(&cl::Manifold::cells, nb::const_), nb::arg("rank"), "the count of its cells of a rank as stored (None: not recorded)")
      .def_static("line", &cl::Manifold::line, "count"_a, "spacing"_a, "unit"_a = "", "origin"_a = 0.0, "name"_a = "line", "dimension"_a = "time",
                  "A MADE line (runtime, no row, a new id): `count` points `spacing` apart from `origin`, in `unit`, along `dimension`.")
      .def_static("surface", [](const AnyArray& positions, const AnyArray& faces, const std::string& name, std::optional<nb::dict> tree, nb::handle coordinate_system, const std::string& id) {
             const Json frame = frame_of(coordinate_system);
             if (!tree) return cl::Manifold::surface(source_of(positions), source_of(faces), name, nullptr, Json(), frame, id);
             // the record crosses as JSON text (the face converts, no maths)
             const auto record = nxr::io::Json::parse(nb::cast<std::string>(nb::module_::import_("json").attr("dumps")((*tree)["record"])));
             return cl::Manifold::surface(source_of(positions), source_of(faces), name, source_of(nb::cast<AnyArray>((*tree)["codes"])), record, frame, id);
           },
                  "positions"_a, "faces"_a, "name"_a = "surface", "tree"_a = nb::none(), "coordinate_system"_a = nb::none(), "id"_a = "",
                  "A MADE surface from its mesh: positions [n x 3] (float32 or float64) and faces [m x 3] (int32 or int64), held without a copy; its area and bounding box "
                  "computed now; `id` its id (a derived one, `made_id`; empty: a new id). "
                  "computed now. `tree` (optional) its grid tree as `SurfaceGrid.tree()` gives it, {codes [n] int32 or int64, record {method, version, depth, slots}}: "
                  "the grid is then read from it, not made again. `coordinate_system` (optional) the frame its positions are in: a dict {name, unit ('m', 'mm' or none), ...}, "
                  "or a Manifold whose frame it inherits (the manifold it is made over); none by default.")
      .def_static("points", [](const AnyArray& positions, const std::string& name, nb::handle coordinate_system) {
             return cl::Manifold::points(source_of(positions), name, frame_of(coordinate_system));
           }, "positions"_a, "name"_a = "points", "coordinate_system"_a = nb::none(),
                  "MADE points from their positions [n x 3] (or [n], one coordinate each), float32 or float64, held without a copy; `coordinate_system` as a surface's: {name, unit, axes}, the axes (three letters of R L A P S I, the positive directions of x, y and z) kept when given, else filled for a known frame name (scs is ALS).")
      .def_static("volume", [](const std::vector<std::int64_t>& shape, nb::handle voxel_to_mm, const std::vector<std::string>& axes, const std::string& name,
                               nb::handle coordinate_system) {
             std::vector<double> m;
             if (!voxel_to_mm.is_none()) {
               nb::object flat = nb::module_::import_("numpy").attr("asarray")(voxel_to_mm, "dtype"_a = "float64").attr("ravel")();
               for (const auto v : flat) m.push_back(nb::cast<double>(v));
             }
             return cl::Manifold::volume(shape, m, axes, name, frame_of(coordinate_system));
           }, "shape"_a, "voxel_to_mm"_a = nb::none(), "axes"_a = std::vector<std::string>{"i", "j", "k"}, "name"_a = "volume", "coordinate_system"_a = nb::none(),
                  "A MADE VOLUME: a lattice of voxels (i, j, k), the last axis fastest, with its voxel-to-mm transform (4 x 4, world_mm = M [i, j, k, 1]; none: the "
                  "identity) and its axes' names; a field on it is [i j k] or [i j k x channels] (Field.made). Its properties are a stored volume's.")
      .def("factor_manifolds", &cl::Manifold::factor_manifolds,
           "A VOLUME'S FACTORS: the three lines whose product is its lattice (its axes in order), made from its attributes alone (no array is read), each named for its axis, "
           "with the volume's id and the axis as its id (the same volume, the same lines). `factors` lists their ids. Refused for a manifold that is no volume.")
      .def("eigenmodes", &cl::Manifold::eigenmodes, "The stored Hodge-Dirac eigenmodes of this surface, one object (rows only; never solved here).");

  auto field = nb::class_<cl::Field, cl::Node>(m, "Field", "A field: its properties and relations (the manifold it lies on, its lineage).");
  generated<cl::Field>(field, cl::Class::field);
  field.def_static("labelling", [](const std::shared_ptr<cl::Manifold>& on, const AnyArray& codes, std::vector<std::string> names, int rank, const std::string& name, std::vector<int> bidegree) {
                     return cl::Field::labelling(on, source_of(codes), std::move(names), rank, name, "", std::move(bidegree));
                   }, "manifold"_a, "codes"_a, "names"_a = std::vector<std::string>{}, "rank"_a = 0, "name"_a = "labelling", "bidegree"_a = std::vector<int>{},
                   "A MADE labelling: a code a cell [n] (int32 or int64, -1 none) and the codes' names; an integer field into its lookup table (`parts`). `bidegree` (a "
                   "product only): the codes are one each of the product's cells of that bidegree, one rank a factor (a volume x a line's [3, 1]: rank 4, above 3 named only so).")
      .def_prop_ro("parts", &cl::Field::parts, "a labelling's parts: its lookup table, a points manifold whose point k is code k (what its parts' measurements lie on)")
      .def_static("made", [](const std::shared_ptr<cl::Manifold>& on, nb::handle values, const std::string& name, const std::string& value_type, const std::string& unit, int rank, std::vector<int> bidegree,
                             const std::string& id) {
                     return cl::Field::made(on, on_a_device(values) ? device_source_of(values) : source_of(nb::cast<AnyArray>(values)), name, value_type, unit, id, rank, std::move(bidegree));
                   }, "manifold"_a, "values"_a, "name"_a = "field", "value_type"_a = "scalar", "unit"_a = "", "rank"_a = 0, "bidegree"_a = std::vector<int>{}, "id"_a = "",
                   "A MADE field (`id` its id: a derived one, `made_id`; empty: a new id) on any manifold from its values [n] or [n x components ...] (n its points, or the cells of `rank` (0 to 3), or of `bidegree` (a "
                   "product only: one rank a factor, a volume x a line's [3, 1], above rank 3); a product's, the first factor fastest), held without a copy in "
                   "their own dtype. Values on a device (a torch tensor on cuda or mps) stay there: THE GPU SOURCE, read to RAM by region only when asked; "
                   "`values_on(device)` gives the same tensor back, and a store copies it down once.")
      .def("values_on", [](nb::handle self, const std::string& device) -> nb::object {
             const auto src = nb::cast<const cl::Field&>(self).array("values");
             const auto* d = cl::device_buffer(*src);
             if (device == "cpu" && !d) return numpy_of(src, self);
             if (!d || d->device != device || d->executor != "python")
               throw std::invalid_argument("the values are on " + (d ? d->device : std::string("the host")) + ", not on " + device + " (nothing is moved here)");
             return *static_cast<const nb::object*>(d->owner.get());
           }, "device"_a, "Its values on `device` as the object that holds them (the same torch tensor it was made from; 'cpu': a host array), refused elsewhere.")
      .def_prop_ro("values", [](nb::handle self) { return numpy_of(nb::cast<const cl::Field&>(self).array("values"), self); },
                   "its values through its source (a made field's: a read-only view of its own buffer; a stored dense field's: read from the store; a complex field's as complex)")
      .def("time_line", &cl::Field::time_line, "a time-resolved field's (a recording's) time line, else None (rows only)")
      .def("channels", &cl::Field::channels, "a time-resolved field's other manifold (its channels), else None (rows only)");

  auto selection = nb::class_<cl::Selection, cl::Node>(m, "StoredSelection", "A stored selection (the class; `Selection` in this module is the selection VALUE): its properties, its relations, how it was made (`made_by`).");
  generated<cl::Selection>(selection, cl::Class::selection);
  selection.def_prop_ro("made_by", &made_by<cl::Selection>, "{operation: 'product', of: [factors], levels: [...]} for a selection made by a product, else None")
      .def_static("cells", [](const std::shared_ptr<cl::Manifold>& on, const AnyArray& cells, int rank, const std::string& name, std::vector<int> bidegree) {
                    return cl::Selection::cells(on, source_of(cells), rank, name, "", std::move(bidegree));
                  }, "manifold"_a, "cells"_a, "rank"_a = 0, "name"_a = "selection", "bidegree"_a = std::vector<int>{},
                  "A MADE selection of cells [k] (int32 or int64) of a rank of a manifold; `bidegree` (a product only): cells of that bidegree, one rank a factor (a volume x a line's [3, 1]).")
      .def_static("spans", [](const std::shared_ptr<cl::Manifold>& on, const AnyArray& spans, std::vector<std::string> names, const std::string& name) {
                    return cl::Selection::spans(on, source_of(spans), std::move(names), name);
                  }, "line"_a, "spans"_a, "names"_a = std::vector<std::string>{}, "name"_a = "spans",
                  "MADE spans on a line: [k x 2] (start, stop) or [k x 3] (with a code), float32 or float64, in the line's unit.")
      .def("measurements", &cl::Selection::measurements, "measure"_a, "field"_a = nullptr, "its stored measurements of `measure`")
      .def("__or__", [](const std::shared_ptr<cl::Selection>& a, const std::shared_ptr<cl::Selection>& b) { return nxr::session::union_of(a, b); })
      .def("__and__", [](const std::shared_ptr<cl::Selection>& a, const std::shared_ptr<cl::Selection>& b) { return nxr::session::intersection_of(a, b); })
      .def("__sub__", [](const std::shared_ptr<cl::Selection>& a, const std::shared_ptr<cl::Selection>& b) { return nxr::session::difference_of(a, b); })
      .def("__xor__", [](const std::shared_ptr<cl::Selection>& a, const std::shared_ptr<cl::Selection>& b) { return nxr::session::toggle(a, b); })
      .def("toggle", [](const std::shared_ptr<cl::Selection>& a, const std::shared_ptr<cl::Selection>& b, const std::string& name) { return nxr::session::toggle(a, b, name); },
           "other"_a, "name"_a = "", "the cells (or stretches) of `other` flipped in this one: a made selection");

  auto op = nb::class_<cl::Operator, cl::Node>(m, "Operator", "An operator: its properties and relations (from and to manifolds, selections, what it inverts).");
  generated<cl::Operator>(op, cl::Class::operator_);
  op.def_static("made", [](const std::shared_ptr<cl::Manifold>& from, const std::shared_ptr<cl::Manifold>& to, const AnyArray& values, const std::string& name,
                           const std::string& to_value_type) { return cl::Operator::made(from, to, source_of(values), name, "0", "0", to_value_type); },
                "source"_a, "target"_a, "matrix"_a, "name"_a = "operator", "to_value_type"_a = "scalar",
                "A MADE operator from `source` to `target`: a dense matrix [target cells (x 3) x source cells], real or complex, held without a copy.")
      .def_static("csr", [](const std::shared_ptr<cl::Manifold>& from, const std::shared_ptr<cl::Manifold>& to, const AnyArray& data, const AnyArray& indices, const AnyArray& indptr,
                            const std::string& name, const std::string& to_value_type) {
                    return cl::Operator::csr(from, to, source_of(data), source_of(indices), source_of(indptr), name, "0", "0", to_value_type);
                  }, "source"_a, "target"_a, "data"_a, "indices"_a, "indptr"_a, "name"_a = "operator", "to_value_type"_a = "scalar",
                  "A MADE sparse operator from scipy.sparse.csr_matrix's arrays (rows the target's cells).")
      .def_static("function", [](const std::string& form, const std::shared_ptr<cl::Manifold>& from, const std::shared_ptr<cl::Manifold>& to, nb::handle params,
                                 const nb::dict& arrays, const std::string& name, const std::string& id) {
                    std::map<std::string, std::shared_ptr<const cl::ArraySource>> sources;
                    for (auto [role, values] : arrays) sources[nb::cast<std::string>(role)] = source_of(nb::cast<AnyArray>(values));
                    const auto p = params.is_none() ? nxr::io::Json::object() : nxr::io::Json::parse(nb::cast<std::string>(nb::module_::import_("json").attr("dumps")(params)));
                    return cl::Operator::function(form, from, to, p, std::move(sources), name, "0", "0", id);
                  }, "form"_a, "source"_a, "target"_a, "params"_a = nb::none(), "arrays"_a = nb::dict(), "name"_a = "", "id"_a = "",
                  "AN OPERATOR OF A DECLARED FORM (convolution, dense, add, multiply, maximum, neighbour_sum, sample_at_points, channel_map, reduce, ...): its numbers `params` and its "
                  "arrays by role, held without a copy; its library id and linearity are its declaration's (`library`, `linear`). ValueError: a form no operation "
                  "declares, a manifold whose kind does not fit.")
      .def("apply", [](const cl::Operator& o, const cl::Field& f, const std::string& name) { warn_apply(); return nxr::session::apply(o, f, name); }, "field"_a, "name"_a = "",
           "DEPRECATED: the operator applied to a field on the CPU, outside the description. Describe it (operations.describe) and run it on an engine.")
      .def("__matmul__", [](const cl::Operator& o, const cl::Field& f) { warn_apply(); return nxr::session::apply(o, f); });

  using Over = nxr::session::ApplyOverTime;
  auto chunk_of = [](const Over::Chunk& c) {
    nb::dict d;
    d["index"] = c.index; d["first_sample"] = c.first_sample; d["samples"] = c.samples; d["output"] = c.output; d["norm"] = c.norm;
    return d;
  };
  nb::class_<Over>(m, "ApplyOverTime",
                   "An operator applied to a time-resolved field chunk by chunk (with an inverse kernel: source mapping), compiled from the objects' attributes: refused at "
                   "construction when they do not meet; the selection of channels composed into the operator once; each chunk one product. Nothing is stored.")
      .def(nb::init<std::shared_ptr<cl::Operator>, std::shared_ptr<cl::Field>, std::shared_ptr<cl::Selection>, std::int64_t, std::int64_t>(), "operator"_a, "field"_a, "channels"_a,
           "samples_a_chunk"_a = 1024, "budget_bytes"_a = std::int64_t(1) << 30)
      .def_prop_ro("plan", [](const Over& o) { return py(o.plan()); }, "the compiled graph: its nodes with what each makes, the composition's record, the memory plan")
      .def_prop_ro("chunks", &Over::chunks)
      .def_prop_ro("samples_a_chunk", &Over::samples_a_chunk)
      .def_prop_ro("chunks_a_batch", &Over::chunks_a_batch)
      .def("chunk_at", &Over::chunk_at, "sample"_a, "the chunk holding a sample of the time line")
      .def("batch", [chunk_of](const Over& o, std::int64_t first, std::int64_t count) {
             std::vector<Over::Chunk> chunks;
             { nb::gil_scoped_release free; chunks = o.batch(first, count); }
             nb::list out;
             for (const auto& c : chunks) out.append(chunk_of(c));
             return out;
           }, "first"_a, "count"_a = 1, "the chunks [first, first + count) (at most chunks_a_batch): one read, one product; each {index, first_sample, samples, output, norm}")
      .def("walk", [chunk_of](const Over& o, std::int64_t first, std::int64_t stop, nb::callable each) {
             o.walk(first, stop, [&](const Over::Chunk& c) { each(chunk_of(c)); });
           }, "first"_a, "stop"_a, "each"_a, "every chunk of [first, stop) in batches; `each(chunk)` gets each");

  nb::class_<cl::Eigenmodes>(m, "Eigenmodes", "The stored Hodge-Dirac eigenmodes of a surface (Manifold.eigenmodes()): one object over the solve's stored nodes.")
      .def_prop_ro("stem", &cl::Eigenmodes::stem)
      .def_prop_ro("of", &cl::Eigenmodes::of, "the surface it was asked of")
      .def_prop_ro("eigenvectors", &cl::Eigenmodes::eigenvectors, "the eigenvectors operator (eigenvalue line -> the triangulation's cells 0+1+2)")
      .def_prop_ro("line", &cl::Eigenmodes::line, "the eigenvalue line (mu, ascending)")
      .def_prop_ro("triangulation", &cl::Eigenmodes::triangulation)
      .def_prop_ro("surface", &cl::Eigenmodes::surface, "the surface the solve is made from")
      .def_prop_ro("eigenvalues", &cl::Eigenmodes::eigenvalues, "the eigenvalues field on the line")
      .def_prop_ro("kinds", &cl::Eigenmodes::kinds, "the kinds labelling: 0 exact, 2 coexact")
      .def("properties", [](const cl::Eigenmodes& e) { return py(e.properties()); }, "stem, modes, the triangulation's counts, the solve's parameters and options (rows only)")
      .def_prop_ro("largest_eigenvalue", &cl::Eigenmodes::largest_eigenvalue, "the largest eigenvalue mu^2 (two values read)")
      .def("synthesis", &cl::Eigenmodes::synthesis, "kinds"_a = "exact_and_constant", "normalisation"_a = "unit_mass",
           "the synthesis (coefficients -> the surface) as an operator")
      .def("analysis", &cl::Eigenmodes::analysis, "kinds"_a = "exact_and_constant", "normalisation"_a = "unit_mass",
           "the analysis (the surface -> coefficients) as an operator")
      .def("__repr__", [](const cl::Eigenmodes& e) { return "<nxr_neuro eigenmodes " + e.stem() + ">"; });

  m.def("product", [](const std::shared_ptr<cl::Manifold>& a, const std::shared_ptr<cl::Manifold>& b) { return cl::product(std::vector{a, b}); }, nb::arg("a"), nb::arg("b"),
        "The manifold made by the product a × b: the stored one when the stored factors have one, else a MADE product (runtime, no row).");
  m.def("product", [](const std::shared_ptr<cl::Selection>& a, const std::shared_ptr<cl::Selection>& b) { return cl::product(std::vector{a, b}); }, nb::arg("a"),
        nb::arg("b"), "The stored selection made by the product a × b.");
  m.def("factor", [](const std::shared_ptr<cl::Manifold>& p) { return cl::factor(p); }, nb::arg("made"), "The factors of a manifold made by a product.");
  m.def("derivation_id", [](const std::string& operation, const std::map<std::string, std::vector<std::string>>& inputs, const std::string& parameters, const std::string& version) {
          return nxr::io::derivation_id(operation, inputs, nxr::io::Json::parse(parameters), version);
        }, "operation"_a, "inputs"_a, "parameters"_a, "version"_a,
        "The id of a derivation (identity by derivation): `operation` applied to `inputs` (slot: [object ids]) with `parameters` (JSON text) by `version`; the same recipe "
        "gives the same id on every host.");
  m.def("made_id", &nxr::io::made_id, "derivation"_a, "output"_a, "The id of the object a derivation makes at its output slot `output`.");
  m.def("factor", [](const std::shared_ptr<cl::Selection>& p) { return cl::factor(p); }, nb::arg("made"), "The factors of a selection made by a product.");
  (void)instance;
  (void)node;
}

}  // namespace nxrpy
