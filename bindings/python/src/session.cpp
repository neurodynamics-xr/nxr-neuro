// nxr_neuro._core, THE SESSION (session/include/nxr/session/session.h): `_Session`, its operations, state and log as JSON text (the package's
// nxr_neuro/session.py makes them dictionaries and gives each operation its method). A face: arguments and results converted, the library called.
#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "handle.h"
#include "nxr/session/session.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace nxrpy {

namespace {

namespace ss = nxr::session;
namespace cl = nxr::io::classes;
using Json = nxr::io::Json;

ss::Operation operation_of(const std::string& text) {
  const Json j = Json::parse(text);
  ss::Operation op;
  op.sequence = j.value("sequence", std::int64_t(0));
  op.origin = j.value("origin", std::string());
  op.name = j.value("name", std::string());
  op.arguments = j.value("arguments", Json::object());
  op.arrays = j.value("arrays", std::vector<std::string>());
  op.result = j.value("result", std::string());
  op.note = j.value("note", std::string());
  op.gesture = j.value("gesture", std::string());
  return op;
}

}  // namespace

void bind_session(nb::module_& m) {
  nb::class_<ss::Session>(m, "_Session")
      .def(nb::init<std::string, nxr::grid::GridMode>(), "origin"_a = "", "grid_mode"_a = nxr::grid::GridMode{})
      .def_prop_ro("origin", &ss::Session::origin)
      .def_prop_ro("grid_mode", &ss::Session::grid_mode)
      .def("propose", [](const ss::Session& s, const std::string& name, const std::string& args) { return s.propose(name, Json::parse(args)).to_json().dump(); }, "name"_a, "arguments"_a)
      .def("resolve", [](ss::Session& s, const std::string& op) {   // the operations to send for one: a screen-preset move resolved into set_address + set_heading
        Json l = Json::array();
        for (const auto& o : s.resolve(operation_of(op))) l.push_back(o.to_json());
        return l.dump();
      }, "operation"_a)
      .def("apply", [](ss::Session& s, const std::string& op) { return s.apply(operation_of(op)).to_json().dump(); }, "operation"_a)
      .def("put_array", &ss::Session::put_array, "id"_a, "values"_a)
      .def("put_made", &ss::Session::put_made, "made"_a)
      .def("state", [](const ss::Session& s) { return s.state_json().dump(); })
      .def("camera", [](const ss::Session& s) {   // this copy's camera (local, not in the state): {right, up, view} or null
        const auto& c = s.camera();
        if (!c) return Json().dump();
        auto v = [](const Eigen::Vector3d& x) { return Json::array({x[0], x[1], x[2]}); };
        return Json{{"right", v(c->right)}, {"up", v(c->up)}, {"view", v(c->view)}}.dump();
      })
      .def("log", [](const ss::Session& s) {
        Json l = Json::array();
        for (const auto& op : s.log()) l.push_back(op.to_json());
        return l.dump();
      })
      .def("object", [](const ss::Session& s, const std::string& id) { return s.object(id); }, "id"_a)
      .def("value", [](const ss::Session& s, const std::string& id) -> std::optional<Eigen::Matrix<std::int32_t, Eigen::Dynamic, 1>> {
        const auto v = s.value(id);
        if (!v) return std::nullopt;
        return Eigen::Map<const Eigen::Matrix<std::int32_t, Eigen::Dynamic, 1>>(v->indices.data(), static_cast<Eigen::Index>(v->indices.size()));
      }, "id"_a)
      .def("grid", [](ss::Session& s, const std::string& manifold_id, std::optional<std::pair<std::shared_ptr<cl::Manifold>, std::vector<std::int64_t>>> through) {
        std::optional<ss::Through> t;
        if (through) t = ss::Through{through->first, through->second};
        return std::const_pointer_cast<nxr::grid::ProductGrid>(s.grid(manifold_id, t));
      }, "manifold"_a, "through"_a = nb::none())
      .def("cell", &ss::Session::cell)
      .def("trace_geodesic", [](ss::Session& s, double length) { return s.trace_geodesic(length).dump(); }, "length"_a)
      .def("trace_field", [](ss::Session& s, int steps, int sense) { return s.trace_field(steps, sense).dump(); }, "steps"_a, "sense"_a = 1)
      .def("shortest_path", [](ss::Session& s, std::int64_t to) { return s.shortest_path(to).dump(); }, "to"_a)
      .def("cell_record", [](ss::Session& s, const std::string& manifold_id) { return s.cell_record(manifold_id).dump(); }, "manifold"_a)
      .def("subscribe", [](ss::Session& s, nb::callable callback) {
        auto unsubscribe = s.subscribe([callback](const ss::Operation& op) {
          nb::gil_scoped_acquire gil;
          callback(op.to_json().dump());
        });
        return nb::cpp_function([unsubscribe] { unsubscribe(); });
      }, "callback"_a)
      .def("be_sequencer", [](ss::Session& s, HandlePtr h) { s.be_sequencer(h && h->handle ? h->handle.get() : nullptr); }, "handle"_a = nb::none(), nb::keep_alive<1, 2>());
}

}  // namespace nxrpy
