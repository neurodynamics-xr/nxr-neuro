// nxr_neuro._core, THE SESSION (session/include/nxr/session/session.h): `_Session`, its operations, state and log as JSON text (the package's
// nxr_neuro/session.py makes them dictionaries and gives each operation its method). A face: arguments and results converted, the library called.
#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "handle.h"
#include "nxr/session/replica.h"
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

// a message across: its structured part as JSON text, its buffers as bytes
nb::list buffers_of(const ss::Message& m) {
  nb::list out;
  for (const auto& b : m.buffers) out.append(nb::bytes(reinterpret_cast<const char*>(b.data()), b.size()));
  return out;
}
ss::Message message_of(const std::string& structured, const nb::list& buffers) {
  ss::Message m;
  m.structured = Json::parse(structured);
  for (nb::handle h : buffers) {
    const auto b = nb::cast<nb::bytes>(h);
    const auto* p = static_cast<const std::uint8_t*>(b.data());
    m.buffers.emplace_back(p, p + b.size());
  }
  return m;
}
std::function<void(const ss::Message&)> callback_of(nb::callable f) {
  return [f](const ss::Message& m) {
    nb::gil_scoped_acquire gil;
    f(m.structured.dump(), buffers_of(m));
  };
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
      .def_prop_rw("history_limit", &ss::Session::history_limit, &ss::Session::set_history_limit)
      .def("put_made", &ss::Session::put_made, "made"_a)
      .def("open_file", [](ss::Session& s, const std::filesystem::path& path) { return s.open_file(path); }, "path"_a)
      .def("set_device_budget", &ss::Session::set_device_budget, "device"_a, "bytes"_a.none())
      .def("device_plan", [](const ss::Session& s) { return s.device_plan().dump(); })
      .def("admit_run", [](const ss::Session& s, const std::string& device, const std::string& description) { return s.admit_run(device, nxr::io::Json::parse(description)).dump(); },
           "device"_a, "description"_a)
      .def("state", [](const ss::Session& s) { return s.state_json().dump(); })
      .def("log", [](const ss::Session& s) {
        Json l = Json::array();
        for (const auto& op : s.log()) l.push_back(op.to_json());
        return l.dump();
      })
      .def("subject", &ss::Session::subject, "subject"_a)
      .def("object", [](const ss::Session& s, const std::string& id) { return s.object(id); }, "id"_a)
      // what reading an object that was not written (kept as a recipe) does: "recompute" (the default) or "refuse"
      .def_prop_rw("missing", [](const ss::Session& s) { return nxr::io::text(s.missing()); },
                   [](ss::Session& s, const std::string& missing) { s.set_missing(nxr::io::missing_from(missing)); })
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
      .def("extent", &ss::Session::extent)
      .def("chunk", [](const ss::Session& s, const std::string& field, const std::string& name, std::optional<std::int64_t> index) { return s.chunk(field, name, index).dump(); },
           "field"_a, "name"_a = "values", "index"_a = nb::none())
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

  // THE REPLICA PROTOCOL (nxr/session/replica.h): a transport is the host's send and the messages it hands in; the replica keeps a session copy identical
  nb::class_<ss::Transport>(m, "_Transport")
      .def("send", [](ss::Transport& t, const std::string& structured, const nb::list& buffers) { t.send(message_of(structured, buffers)); }, "structured"_a, "buffers"_a)
      .def("receive", [](ss::Transport& t, const std::string& structured, const nb::list& buffers) { t.receive(message_of(structured, buffers)); }, "structured"_a, "buffers"_a)
      .def("closed", &ss::Transport::closed)
      .def_prop_ro("open", &ss::Transport::open);
  nb::class_<ss::CallbackTransport, ss::Transport>(m, "_CallbackTransport")
      .def("__init__", [](ss::CallbackTransport* t, nb::callable send) { new (t) ss::CallbackTransport(callback_of(std::move(send))); }, "send"_a);
  nb::class_<ss::Loopback>(m, "_Loopback")
      .def(nb::init<>())
      .def_ro("a", &ss::Loopback::a)
      .def_ro("b", &ss::Loopback::b)
      .def("pump", &ss::Loopback::pump)
      .def("close", &ss::Loopback::close);
  nb::class_<ss::Replica>(m, "_Replica")
      .def("__init__", [](ss::Replica* r, ss::Session& s, const std::string& role, bool datasets) {
        if (role != "sequencer" && role != "follower") throw std::invalid_argument("a replica is a sequencer or a follower, not '" + role + "'");
        new (r) ss::Replica(s, role == "sequencer" ? ss::Replica::Role::sequencer : ss::Replica::Role::follower, datasets);
      }, "session"_a, "role"_a, "datasets"_a = true, nb::keep_alive<1, 2>())
      .def("connect", &ss::Replica::connect, "transport"_a, nb::keep_alive<1, 2>())
      .def("read", [](ss::Replica& r, const std::string& object, const std::string& name, std::vector<std::int64_t> start, std::vector<std::int64_t> stop, nb::callable done) {
        r.read(object, name, std::move(start), std::move(stop), callback_of(std::move(done)));
      }, "object"_a, "name"_a, "start"_a, "stop"_a, "done"_a)
      .def("read_cells", [](ss::Replica& r, const std::string& field, int space_level, int time_level, const std::vector<std::pair<std::int64_t, std::int64_t>>& cells,
                            nb::callable done, const std::string& name) { r.read_cells(field, space_level, time_level, cells, callback_of(std::move(done)), name); },
           "field"_a, "space_level"_a, "time_level"_a, "cells"_a, "done"_a, "name"_a = "values")
      .def("read_chunk", [](ss::Replica& r, const std::string& field, const std::string& name, std::int64_t index, nb::callable done) {
        r.read_chunk(field, name, index, callback_of(std::move(done)));
      }, "field"_a, "name"_a, "index"_a, "done"_a)
      .def_prop_rw("resident_chunks", &ss::Replica::resident_chunks, &ss::Replica::set_resident_chunks)
      .def_prop_ro("role", [](const ss::Replica& r) { return std::string(r.role() == ss::Replica::Role::sequencer ? "sequencer" : "follower"); })
      .def_prop_ro("connected", &ss::Replica::connected)
      .def_prop_ro("diverged", &ss::Replica::diverged)
      .def_prop_ro("refusals", [](const ss::Replica& r) { return Json(r.refusals()).dump(); });
}

}  // namespace nxrpy
