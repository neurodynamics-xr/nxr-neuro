#include "nxr/session/replica.h"
#include "makes.h"
#include "dispatch.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "nxr/io/errors.h"
#include "nxr/io/uuid.h"
#include "nxr/session/grid_of.h"

namespace nxr::session {

namespace cl = nxr::io::classes;
namespace g = nxr::grid;

// ── transports ──
void Transport::receive(Message message) {
  if (!open_) return;
  if (!receiver_) { held_.push_back(std::move(message)); return; }
  receiver_(std::move(message));
}
void Transport::closed() {
  if (!open_) return;
  open_ = false;
  held_.clear();
  if (on_close_) on_close_();
}
void Transport::on_receive(std::function<void(Message)> receiver) {
  receiver_ = std::move(receiver);
  while (receiver_ && !held_.empty()) {
    Message m = std::move(held_.front());
    held_.pop_front();
    receiver_(std::move(m));
  }
}
void CallbackTransport::send(const Message& message) {
  if (open()) send_(message);
}

struct Loopback::End : Transport {
  std::weak_ptr<Transport> peer;
  std::shared_ptr<std::deque<std::pair<std::weak_ptr<Transport>, Message>>> queue;
  void send(const Message& message) override {
    if (open()) queue->emplace_back(peer, message);   // a copy, as any transport carries
  }
};
Loopback::Loopback() : queue_(std::make_shared<std::deque<std::pair<std::weak_ptr<Transport>, Message>>>()) {
  auto x = std::make_shared<End>(), y = std::make_shared<End>();
  x->peer = y; y->peer = x;
  x->queue = y->queue = queue_;
  a = x; b = y;
}
std::size_t Loopback::pump() {
  std::size_t n = 0;
  while (!queue_->empty()) {
    auto [to, m] = std::move(queue_->front());
    queue_->pop_front();
    if (const auto t = to.lock()) { t->receive(std::move(m)); ++n; }
  }
  return n;
}
void Loopback::close() {
  queue_->clear();
  a->closed();
  b->closed();
}

// ── the replica ──
namespace {

std::size_t bytes_of(const std::string& dtype) {
  static const std::map<std::string, std::size_t> size{{"bool", 1}, {"int8", 1}, {"uint8", 1}, {"int16", 2}, {"uint16", 2}, {"int32", 4}, {"uint32", 4}, {"float32", 4},
                                                       {"int64", 8}, {"uint64", 8}, {"float64", 8}, {"complex64", 8}, {"complex128", 16}};
  const auto it = size.find(dtype);
  if (it == size.end()) throw std::invalid_argument("no byte size for dtype " + dtype);
  return it->second;
}
std::vector<std::uint8_t> bytes_of(const std::vector<std::int64_t>& v) {
  std::vector<std::uint8_t> b(v.size() * sizeof(std::int64_t));
  if (!b.empty()) std::memcpy(b.data(), v.data(), b.size());
  return b;
}
std::vector<std::int64_t> integers_of(const Message& m) {
  if (m.structured.value("dtype", std::string()) != "int64" || m.buffers.size() != 1 || m.buffers[0].size() % sizeof(std::int64_t))
    throw std::invalid_argument("an operation's elements arrive as one int64 buffer");
  std::vector<std::int64_t> v(m.buffers[0].size() / sizeof(std::int64_t));
  if (!v.empty()) std::memcpy(v.data(), m.buffers[0].data(), m.buffers[0].size());
  return v;
}
Json without_origin(Json state) {
  state.erase("origin");
  return state;
}
// every text in a JSON value (an operation's arguments, a state): the candidates for ids of objects
void texts(const Json& j, std::vector<std::string>& out) {
  if (j.is_string()) out.push_back(j.get<std::string>());
  else if (j.is_structured()) for (const auto& v : j) texts(v, out);
}
// AN ARRAY READ THROUGH THE SEQUENCER: its dtype and shape from its description; its bytes once read whole (Replica::fetched). A read before they are here is
// refused with the way to read it (a copy's reads go through messages: Replica::read, read_cells).
// shortcut: no blocking read on a host that could wait for the reply; add one (a wait hook) when a host needs a stored array mid-operation.
class RemoteSource final : public cl::ArraySource {
 public:
  RemoteSource(std::shared_ptr<std::map<std::string, std::shared_ptr<const cl::ArraySource>>> held, std::string key, std::string dtype, std::vector<std::int64_t> shape)
      : held_(std::move(held)), key_(std::move(key)), dtype_(std::move(dtype)), shape_(std::move(shape)) {}
  std::vector<std::int64_t> shape() const override { return shape_; }
  std::string dtype() const override { return dtype_; }
  std::string device() const override {   // where this copy holds it: a device when its values were put in a buffer there (Replica::hold), else the host
    const auto it = held_->find(key_);
    return it == held_->end() ? std::string() : it->second->device();
  }
  std::vector<std::uint8_t> read(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const override {
    const auto it = held_->find(key_);
    if (it == held_->end()) throw nxr::io::Error(nxr::io::code::not_found, key_ + " is not on this copy: it reads no dataset; read it through its sequencer (read, read_cells)");
    return it->second->read(start, stop);
  }
  bool in_memory() const override {   // in RAM: read whole into this copy (a device holds it in a buffer: read back by region, not in RAM)
    const auto it = held_->find(key_);
    return it != held_->end() && it->second->in_memory();
  }

 private:
  std::shared_ptr<std::map<std::string, std::shared_ptr<const cl::ArraySource>>> held_;
  std::string key_, dtype_;
  std::vector<std::int64_t> shape_;
};
std::shared_ptr<const cl::ArraySource> bytes_source(std::vector<std::uint8_t> bytes, const std::string& dtype, std::vector<std::int64_t> shape) {
  auto held = std::make_shared<const std::vector<std::uint8_t>>(std::move(bytes));
  const void* data = held->data();
  return cl::memory_source(std::move(held), data, dtype, std::move(shape));
}

}  // namespace

Replica::Replica(Session& session, Role role, bool reads_datasets)
    : session_(session), role_(role), reads_datasets_(reads_datasets), fetched_(std::make_shared<std::map<std::string, std::shared_ptr<const cl::ArraySource>>>()) {
  if (role_ == Role::sequencer) {
    unsubscribe_ = session_.subscribe([this](const Operation& op) { echo(op); });
    return;
  }
  session_.follow(Follow{
      [this](const Operation& op) {
        const std::string id = io::uuid7();
        unacked_.emplace_back(id, op);
        if (connected()) {
          send_made(*links_.front(), op);
          Message m = message("propose");
          m.structured["id"] = id;
          m.structured["operation"] = op.to_json();
          send(*links_.front(), std::move(m));
        }
      },
      [this](const std::string& id, const std::vector<std::int64_t>& values) {
        own_arrays_[id] = values;
        if (connected()) {
          Message m = message("array");
          m.structured.update(Json{{"object", id}, {"name", "elements"}, {"dtype", "int64"}, {"shape", Json::array({static_cast<std::int64_t>(values.size())})}});
          m.buffers.push_back(bytes_of(values));
          send(*links_.front(), std::move(m));
        }
      }});
}

Replica::~Replica() {
  if (unsubscribe_) unsubscribe_();
  if (role_ == Role::follower) session_.follow({});
  for (auto& l : links_) { l->transport->on_receive({}); l->transport->on_close({}); }
}

bool Replica::connected() const { return !links_.empty() && links_.front()->transport->open(); }

Message Replica::message(const std::string& kind) const {
  Message m;
  m.structured = Json{{"kind", kind}, {"id", io::uuid7()}, {"copy", session_.origin()}};
  return m;
}
void Replica::send(Link& link, Message m) {
  if (link.transport->open()) link.transport->send(m);
}

void Replica::connect(std::shared_ptr<Transport> transport) {
  if (!transport) throw std::invalid_argument("connect: no transport");
  auto link = std::make_shared<Link>();
  link->transport = std::move(transport);
  if (role_ == Role::follower) {   // one link: a new one replaces the old
    for (auto& l : links_) { l->transport->on_receive({}); l->transport->on_close({}); }
    links_.clear();
  }
  links_.push_back(link);
  std::weak_ptr<Link> weak = link;
  link->transport->on_close([this, weak] {
    const auto l = weak.lock();
    links_.erase(std::remove(links_.begin(), links_.end(), l), links_.end());
  });
  link->transport->on_receive([this, weak](Message m) { if (const auto l = weak.lock()) receive(l, std::move(m)); });
  if (role_ == Role::follower) {
    hello_sent_ = false;
    hello();
    for (const auto& [id, op] : unacked_) {   // not echoed yet: sent again (with their arrays), applied once by their id
      send_made(*link, op);
      for (const auto& a : op.arrays)
        if (const auto it = own_arrays_.find(a); it != own_arrays_.end()) {
          Message m = message("array");
          m.structured.update(Json{{"object", a}, {"name", "elements"}, {"dtype", "int64"}, {"shape", Json::array({static_cast<std::int64_t>(it->second.size())})}});
          m.buffers.push_back(bytes_of(it->second));
          send(*link, std::move(m));
        }
      Message m = message("propose");
      m.structured["id"] = id;
      m.structured["operation"] = op.to_json();
      send(*link, std::move(m));
    }
  }
}

void Replica::hello() {
  if (!connected() || hello_sent_) return;
  Message m = message("hello");
  m.structured["protocol"] = 1;
  m.structured["sequence"] = session_.sequence();
  if (!reads_datasets_) m.structured["datasets"] = false;
  send(*links_.front(), std::move(m));
  hello_sent_ = true;
}

void Replica::receive(const std::shared_ptr<Link>& link, Message m) {
  try {
    if (role_ == Role::sequencer) sequencer_receive(*link, m);
    else follower_receive(m);
  } catch (const std::exception& e) {
    Message r = message("refused");
    r.structured["reply_to"] = m.structured.value("id", Json());
    r.structured["reason"] = e.what();
    send(*link, std::move(r));
  }
}

// ── the sequencer ──
void Replica::echo(const Operation& op) {
  for (auto& link : links_) {
    if (!link->joined) continue;
    if (op.applied())
      for (const auto& id : op.arrays)   // once a copy, before the operation that needs it: an operation's elements, or a made object a store takes
        if (link->arrays.insert(id).second) send(*link, session_.kept_.count(id) ? made_of(id) : array_of(id));
    Message m = message("echo");
    m.structured["sequence"] = op.sequence;
    m.structured["proposal"] = proposal_.empty() ? Json() : Json(proposal_);
    m.structured["operation"] = op.to_json();
    if (link->rows) describe(*link, &op, nullptr, m.structured);
    send(*link, std::move(m));
  }
}

Message Replica::made_of(const std::string& id) {
  const auto& k = session_.kept_.at(id);
  Message m = message("made");
  Json names = Json::array();
  for (const auto& [name, src] : k.arrays) {
    names.push_back(name);
    m.buffers.push_back(src->read());
  }
  m.structured.update(Json{{"object", id}, {"description", k.description}, {"arrays", names}});
  return m;
}

// a follower's made objects an operation names (Session::apply listed them, needs first): sent once a link, before the proposal
void Replica::send_made(Link& link, const Operation& op) {
  for (const auto& id : op.arrays)
    if (session_.kept_.count(id) && link.arrays.insert(id).second) send(link, made_of(id));
}

Replica::Made Replica::made_in(const Message& m) {
  const Json& d = m.structured.at("description");
  const Json& names = m.structured.at("arrays");
  if (names.size() != m.buffers.size()) throw std::invalid_argument("a made object's message has one buffer an array");
  Made made{d, {}};
  for (std::size_t k = 0; k < names.size(); ++k) {
    const std::string name = names[k].get<std::string>();
    const Json meta = d.at("arrays").at(name);
    made.arrays[name] = bytes_source(m.buffers[k], meta.at("dtype").get<std::string>(), meta.at("shape").get<std::vector<std::int64_t>>());
  }
  return made;
}

// the rows a copy that reads no dataset needs: the subjects open, and every stored object named (by the operation, or the state and every operation missed),
// with what it relates to, each described once a link
void Replica::describe(Link& link, const Operation* op, const Json* state, Json& structured) {
  Json subjects = Json::array(), objects = Json::array();
  for (const auto& o : session_.state().subjects)
    if (link.described.insert(o.subject->id()).second) subjects.push_back(cl::Subject::describe(*o.subject));
  std::vector<std::string> ids;
  if (op) { texts(op->arguments, ids); ids.insert(ids.end(), op->arrays.begin(), op->arrays.end()); }
  if (state) texts(*state, ids);
  for (const auto& id : ids) {
    if (link.described.count(id)) continue;
    std::shared_ptr<cl::Instance> o;
    try { o = session_.object(id); } catch (const std::exception&) {}
    describe(link, o, objects);
  }
  if (!subjects.empty()) structured["subjects"] = subjects;
  if (!objects.empty()) structured["objects"] = objects;
}

void Replica::describe(Link& link, const std::shared_ptr<cl::Instance>& o, Json& objects) {
  const auto node = std::dynamic_pointer_cast<cl::Node>(o);
  if (!node || !o->stored() || !link.described.insert(o->id()).second) return;
  auto each = [&](const cl::Related& r) {
    std::visit([&](const auto& p) {
      if constexpr (std::is_convertible_v<decltype(p), std::shared_ptr<cl::Instance>>) describe(link, p, objects);
    }, r);
  };
  for (const auto& r : cl::schema::relations(o->class_of())) {   // what it relates to, first
    try { each(node->relation(r.name)); } catch (const std::exception&) {}
  }
  try {
    if (const auto m = std::dynamic_pointer_cast<cl::Manifold>(o)) {
      if (const auto by = m->made_by()) for (const auto& f : by->of) describe(link, f, objects);
    } else if (const auto sl = std::dynamic_pointer_cast<cl::Selection>(o)) {
      if (const auto by = sl->made_by()) for (const auto& f : by->of) describe(link, f, objects);
    }
    objects.push_back(cl::Subject::describe(*o));
  } catch (const std::exception&) {}   // not describable: the copy that needs it reports the difference (diverged)
}

Message Replica::array_of(const std::string& id) {   // an operation's elements: the selection's value it made
  const auto v = session_.value(id);
  if (!v) throw std::invalid_argument("no elements under id " + id);
  Message m = message("array");
  const std::vector<std::int64_t> values(v->indices.begin(), v->indices.end());
  m.structured.update(Json{{"object", id}, {"name", "elements"}, {"dtype", "int64"}, {"shape", Json::array({static_cast<std::int64_t>(values.size())})}});
  m.buffers.push_back(bytes_of(values));
  return m;
}

Message Replica::answer_read(const Json& s) {
  const std::string object = s.at("object").get<std::string>(), name = s.value("name", std::string("elements"));
  if ((name == "elements" || name == "made") && session_.kept_.count(object)) return made_of(object);   // a copy asks for what an operation lists
  if ((name == "elements" || name == "made") && session_.value(object)) return array_of(object);
  const auto node = std::dynamic_pointer_cast<cl::Node>(session_.object(object));
  if (!node) throw std::invalid_argument("no object " + object + " in play or stored in the subjects open");
  const auto src = node->array(name);
  auto shape = src->shape();
  std::vector<std::int64_t> start = s.value("start", std::vector<std::int64_t>()), stop = s.value("stop", std::vector<std::int64_t>());
  if (start.empty()) start.assign(shape.size(), 0);
  if (stop.empty()) stop = shape;
  std::optional<std::int64_t> chunk;
  bool resident = false;
  std::vector<std::uint8_t> bytes;
  if (s.contains("chunk")) {   // a time chunk by the array's own chunking: served from the resident chunks, else read and kept
    chunk = s.at("chunk").get<std::int64_t>();
    const Json c = session_.chunk(object, name, chunk);
    start = c.at("start").get<std::vector<std::int64_t>>(); stop = c.at("stop").get<std::vector<std::int64_t>>();
    const std::string key = object + "/" + name + "/" + std::to_string(*chunk);
    const auto it = std::find_if(resident_.begin(), resident_.end(), [&](const auto& r) { return r.first == key; });
    if ((resident = it != resident_.end())) {
      auto kept = std::move(*it);
      resident_.erase(it);
      resident_.push_back(std::move(kept));
    } else {
      resident_.emplace_back(key, src->read(start, stop));
    }
    bytes = resident_.back().second;
    while (resident_.size() > resident_limit_) resident_.pop_front();   // after the copy: a limit of 0 keeps none
  }
  if (start.size() != shape.size() || stop.size() != shape.size()) throw std::invalid_argument("start and stop have one entry an axis");
  for (std::size_t k = 0; k < shape.size(); ++k) shape[k] = stop[k] - start[k];
  Message r = message("array");
  r.structured.update(Json{{"object", object}, {"name", name}, {"dtype", src->dtype()}, {"shape", shape}, {"start", start}, {"stop", stop}});
  if (chunk) { r.structured["chunk"] = *chunk; r.structured["resident"] = resident; }
  r.buffers.push_back(chunk ? std::move(bytes) : src->read(start, stop));
  return r;
}

void Replica::sequencer_receive(Link& link, const Message& m) {
  const Json& s = m.structured;
  const std::string kind = s.value("kind", std::string());
  if (const std::string reply_to = s.contains("reply_to") && s["reply_to"].is_string() ? s["reply_to"].get<std::string>() : std::string();
      !reply_to.empty() && (kind == "array" || kind == "refused")) {   // a copy's answer to this sequencer's read
    const auto it = reads_.find(reply_to);
    if (it == reads_.end()) return;   // answered already by another copy
    if (kind == "refused" && --asked_[reply_to] > 0) return;   // another copy may hold it
    const auto done = std::move(it->second);
    reads_.erase(it);
    asked_.erase(reply_to);
    done(m);
    return;
  }
  if (kind == "hello") {
    const std::int64_t last = s.value("sequence", std::int64_t(0));
    if (last > session_.sequence()) throw std::invalid_argument("this copy has applied operation " + std::to_string(last) + ", past the sequencer's last (" +
                                                                std::to_string(session_.sequence()) + "): start a new copy");
    Message r = message("state");
    r.structured["reply_to"] = s.value("id", Json());
    r.structured["sequence"] = session_.sequence();
    r.structured["state"] = session_.state_json();
    Json missed = Json::array();
    for (const auto& op : session_.log())
      if (op.sequence > last) missed.push_back(op.to_json());
    r.structured["operations"] = std::move(missed);
    link.rows = !s.value("datasets", true);
    if (link.rows) {
      link.described.clear();
      Json named = r.structured["state"];
      named["operations"] = r.structured["operations"];
      describe(link, nullptr, &named, r.structured);
    }
    send(link, std::move(r));
    link.joined = true;
    return;
  }
  if (kind == "propose") {
    const std::string id = s.at("id").get<std::string>();
    if (const auto seen = proposals_.find(id); seen != proposals_.end()) {   // sent again: echoed again to this copy only, never applied twice
      for (const auto& op : session_.log())
        if (op.sequence == seen->second) {
          Message e = message("echo");
          e.structured["sequence"] = op.sequence;
          e.structured["proposal"] = id;
          e.structured["operation"] = op.to_json();
          send(link, std::move(e));
        }
      return;
    }
    Operation op = Operation::from_json(s.at("operation"));
    op.sequence = 0;
    op.result.clear();
    proposal_ = id;
    const Operation done = session_.apply(op);
    proposal_.clear();
    if (done.sequence == 0) {   // not numbered: refused to its sender only
      Message r = message("refused");
      r.structured["reply_to"] = id;
      r.structured["reason"] = done.result;
      send(link, std::move(r));
      return;
    }
    proposals_[id] = done.sequence;
    return;
  }
  if (kind == "array") {
    if (s.value("name", std::string()) != "elements") throw std::invalid_argument("a copy sends the sequencer an operation's elements only");
    const std::string object = s.at("object").get<std::string>();
    session_.arrays_[object] = integers_of(m);
    link.arrays.insert(object);   // that copy has it
    return;
  }
  if (kind == "made") {   // a follower's made object, before the proposal that names it: ADOPTED under the proposer's id, kept for the other copies
    const std::string object = s.at("object").get<std::string>();
    link.arrays.insert(object);   // that copy has it
    if (session_.object(object)) return;   // sent again (a rejoin): adopted once
    Made made = made_in(m);
    session_.put_made(cl::Subject::made_from(made.description, made.arrays, [this](const std::string& id) { return session_.object(id); }));
    session_.kept_.emplace(object, Session::Kept{made.description, made.arrays});
    return;
  }
  if (kind == "read") {
    Message r = answer_read(s);
    r.structured["reply_to"] = s.value("id", Json());
    send(link, std::move(r));
    return;
  }
  if (kind == "region") {
    Message r = region(session_, s);
    r.structured["id"] = io::uuid7();
    r.structured["copy"] = session_.origin();
    send(link, std::move(r));
    return;
  }
  throw std::invalid_argument("the sequencer takes hello, propose, array, made, read and region (and its reads' replies), not '" + kind + "'");
}

Message Replica::region(Session& session, const Json& s) {
  const std::string object = s.at("object").get<std::string>(), name = s.value("name", std::string("values"));
  const auto field = std::dynamic_pointer_cast<cl::Field>(session.object(object));
  if (!field) throw std::invalid_argument("grid cells are read of a field (" + object + " is not one in play or stored in the subjects open)");
  const auto manifold = std::get<std::shared_ptr<cl::Manifold>>(field->relation("manifold"));
  const auto joint = session.grid(manifold->id());
  const auto src = field->array(name);
  const auto shape = src->shape();
  const g::FactorGrid& space = joint->space();
  std::shared_ptr<const g::ProductGrid> line;   // a time-resolved field [vertices x samples ...]: its time from its time line's grid
  const std::int64_t S = space.elements();
  bool split = false;
  if (shape.empty()) throw std::invalid_argument("a field's values have at least one axis");
  if (const auto along = field->time_line(); along && shape.size() >= 2 && shape[0] == S && along->id() != manifold->id()) {
    line = session.grid(along->id());
    if (shape[1] != line->time().elements()) throw std::invalid_argument("the field's samples are not its time line's");
    split = true;
  }
  const g::FactorGrid& time = split ? line->time() : joint->time();
  const std::int64_t T = time.elements();
  if (!split && shape[0] != S * T) throw std::invalid_argument("the field's first axis (" + std::to_string(shape[0]) + ") is not its manifold's elements (" + std::to_string(S * T) + ")");
  std::size_t row = bytes_of(src->dtype());
  for (std::size_t k = split ? 2 : 1; k < shape.size(); ++k) row *= static_cast<std::size_t>(shape[k]);
  const int sl = s.at("space_level").get<int>(), tl = s.value("time_level", 0);

  std::vector<std::uint8_t> out;
  Json counts = Json::array(), cells = Json::array();
  std::int64_t total = 0;
  for (const auto& c : s.at("cells")) {
    const std::int64_t sc = c.at(0).get<std::int64_t>(), tc = c.size() > 1 ? c.at(1).get<std::int64_t>() : 0;
    if (sc < 0 || sc >= space.cells(sl) || tc < 0 || tc >= time.cells(tl))
      throw std::invalid_argument("cell [" + std::to_string(sc) + ", " + std::to_string(tc) + "] is not one of level (" + std::to_string(sl) + ", " + std::to_string(tl) + ")'s");
    const auto [sb, se] = space.range(sl, sc);
    const auto [tb, te] = time.range(tl, tc);
    std::vector<std::int64_t> vertices, samples;
    for (auto p = sb; p < se; ++p) vertices.push_back(space.order().at(p));
    for (auto q = tb; q < te; ++q) samples.push_back(time.order().at(q));
    const std::int64_t count = static_cast<std::int64_t>(vertices.size() * samples.size());
    cells.push_back(Json::array({sc, tc}));
    counts.push_back(count);
    total += count;
    if (!count) continue;
    const auto [vmin, vmax] = std::minmax_element(vertices.begin(), vertices.end());
    const auto [tmin, tmax] = std::minmax_element(samples.begin(), samples.end());
    std::vector<std::int64_t> start(shape.size(), 0), stop = shape;   // ONE read a cell: the box (split) or the span of rows (first factor fastest) that holds it
    if (split) { start[0] = *vmin; stop[0] = *vmax + 1; start[1] = *tmin; stop[1] = *tmax + 1; }
    else { start[0] = *vmin + S * *tmin; stop[0] = *vmax + S * *tmax + 1; }
    const auto box = src->read(start, stop);
    const std::int64_t width = *tmax - *tmin + 1;
    for (const auto t : samples)
      for (const auto v : vertices) {
        const std::int64_t at = split ? (v - *vmin) * width + (t - *tmin) : v + S * t - start[0];
        out.insert(out.end(), box.begin() + static_cast<std::ptrdiff_t>(at * row), box.begin() + static_cast<std::ptrdiff_t>((at + 1) * row));
      }
  }
  Message r;
  Json rshape = Json::array({total});
  for (std::size_t k = split ? 2 : 1; k < shape.size(); ++k) rshape.push_back(shape[k]);
  r.structured = Json{{"kind", "array"}, {"reply_to", s.value("id", Json())}, {"object", object}, {"name", name}, {"dtype", src->dtype()}, {"shape", rshape},
                      {"space_level", sl}, {"time_level", tl}, {"cells", cells}, {"counts", counts}};
  r.buffers.push_back(std::move(out));
  return r;
}

// ── a follower ──
void Replica::read(const std::string& object, const std::string& name, std::vector<std::int64_t> start, std::vector<std::int64_t> stop,
                   std::function<void(const Message&)> done) {
  Message m = message("read");
  m.structured.update(Json{{"object", object}, {"name", name}});
  if (!start.empty()) m.structured["start"] = start;
  if (!stop.empty()) m.structured["stop"] = stop;
  const std::string id = m.structured["id"].get<std::string>();
  if (role_ == Role::sequencer) {   // what a copy holds: asked of every copy that joined
    std::vector<Link*> joined;
    for (auto& l : links_)
      if (l->joined && l->transport->open()) joined.push_back(l.get());
    if (joined.empty()) throw std::invalid_argument("a sequencer reads a copy's array through a copy that joined: none has");
    reads_[id] = std::move(done);
    asked_[id] = joined.size();
    for (auto* l : joined) send(*l, m);
    return;
  }
  if (!connected()) throw std::invalid_argument("a follower connected to its sequencer reads through it");
  reads_[id] = std::move(done);
  send(*links_.front(), std::move(m));
}

void Replica::read_chunk(const std::string& field, const std::string& name, std::int64_t index, std::function<void(const Message&)> done) {
  if (role_ != Role::follower || !connected()) throw std::invalid_argument("a follower connected to its sequencer reads through it");
  Message m = message("read");
  m.structured.update(Json{{"object", field}, {"name", name}, {"chunk", index}});
  reads_[m.structured["id"].get<std::string>()] = std::move(done);
  send(*links_.front(), std::move(m));
}

void Replica::set_resident_chunks(std::size_t chunks) {
  resident_limit_ = chunks;
  while (resident_.size() > resident_limit_) resident_.pop_front();
}

void Replica::read_cells(const std::string& field, int space_level, int time_level, const std::vector<std::pair<std::int64_t, std::int64_t>>& cells,
                         std::function<void(const Message&)> done, const std::string& name) {
  if (role_ != Role::follower || !connected()) throw std::invalid_argument("a follower connected to its sequencer reads through it");
  Message m = message("region");
  Json c = Json::array();
  for (const auto& [s, t] : cells) c.push_back(Json::array({s, t}));
  m.structured.update(Json{{"object", field}, {"name", name}, {"space_level", space_level}, {"time_level", time_level}, {"cells", c}});
  reads_[m.structured["id"].get<std::string>()] = std::move(done);
  send(*links_.front(), std::move(m));
}

void Replica::follower_receive(const Message& m) {
  const Json& s = m.structured;
  const std::string kind = s.value("kind", std::string());
  const std::string reply_to = s.contains("reply_to") && s["reply_to"].is_string() ? s["reply_to"].get<std::string>() : std::string();
  if (!reply_to.empty())
    if (const auto it = reads_.find(reply_to); it != reads_.end()) {   // a read's reply (array or refused)
      const auto done = std::move(it->second);
      reads_.erase(it);
      done(m);
      return;
    }
  if (kind == "echo") {
    if (s.contains("proposal") && s["proposal"].is_string()) {
      const std::string id = s["proposal"].get<std::string>();
      unacked_.erase(std::remove_if(unacked_.begin(), unacked_.end(), [&](const auto& u) { return u.first == id; }), unacked_.end());
    }
    take(s);
    Operation op = Operation::from_json(s.at("operation"));
    if (op.sequence > session_.sequence()) pending_[op.sequence] = std::move(op);
    process();
    return;
  }
  if (kind == "state") {
    hello_sent_ = false;
    take(s);
    for (const auto& j : s.at("operations")) {
      Operation op = Operation::from_json(j);
      if (op.sequence > session_.sequence()) pending_[op.sequence] = std::move(op);
    }
    snapshot_ = s.at("state");
    snapshot_sequence_ = s.at("sequence").get<std::int64_t>();
    process();
    return;
  }
  if (kind == "array") {
    const std::string object = s.at("object").get<std::string>();
    session_.arrays_[object] = integers_of(m);
    requested_.erase(object);
    process();
    return;
  }
  if (kind == "made") {   // a made object an operation names (or a store takes): its description and its arrays, once
    const std::string object = s.at("object").get<std::string>();
    made_[object] = made_in(m);
    requested_.erase(object);
    process();
    return;
  }
  if (kind == "read") {   // the sequencer reads what this copy holds (a made object's array: a result computed here)
    Message r = answer_read(s);
    r.structured["reply_to"] = s.value("id", Json());
    send(*links_.front(), std::move(r));
    return;
  }
  if (kind == "refused") {
    if (!reply_to.empty())
      unacked_.erase(std::remove_if(unacked_.begin(), unacked_.end(), [&](const auto& u) { return u.first == reply_to; }), unacked_.end());
    refusals_.push_back(s);
    return;
  }
  throw std::invalid_argument("a follower takes echo, state, array, made, read and refused, not '" + kind + "'");
}

void Replica::take(const Json& s) {
  for (const auto& d : s.value("subjects", Json::array())) {
    const std::string id = d.at("id").get<std::string>();
    if (remote_.count(id)) continue;
    auto subject = cl::Subject::remote(d, [held = fetched_](const std::string& object, const std::string& name, const Json& meta) -> std::shared_ptr<const cl::ArraySource> {
      return std::make_shared<RemoteSource>(held, object + "/" + name, meta.at("dtype").get<std::string>(), meta.at("shape").get<std::vector<std::int64_t>>());
    });
    const std::string folder = d.at("dataset").value("folder", std::string());
    session_.remote_subjects_[folder + "\n" + subject->name()] = subject;
    session_.remote_subjects_[folder + "\n" + id] = subject;
    remote_[id] = subject;
  }
  for (const auto& d : s.value("objects", Json::array())) {
    const Json sid = d.at("row").value("subject_id", Json());
    if (sid.is_string() && remote_.count(sid.get<std::string>())) remote_.at(sid.get<std::string>())->give(d);
    else for (const auto& [id, subject] : remote_) subject->give(d);   // a row naming no subject: every remote subject may read it
  }
}

bool Replica::fetched(const Operation& op) {
  if (remote_.empty() || !op.applied() || op.name == "store" || op.name == "release") return true;   // a store grids nothing (its made objects arrive whole); a release reads nothing
  // a display operation reads no grid and no array: what it shows comes into play by its rows; its arrays are read by whoever draws it (read, hold)
  static const std::set<std::string> display{"add_display_layer", "remove_display_layer", "update_display_layer", "set_visible", "move_display_layer",
                                             "set_look", "set_slot", "set_active_display_layer"};
  if (display.count(op.name)) return true;
  if (dispatch::is_face_name(op.name) || op.name == "run_stored_composition" || !makes::roles(op.name, op.arguments).empty()) return true;   // an operation that makes objects: its made objects arrive whole (Replica::build_made), nothing is read here
  std::vector<std::shared_ptr<cl::Node>> need;
  auto add = [&](const std::shared_ptr<cl::Node>& n) {
    if (n && n->stored() && n->holder() && n->holder()->remote()) need.push_back(n);
  };
  std::vector<std::string> ids;
  texts(op.arguments, ids);
  for (const auto& id : ids) {
    std::shared_ptr<cl::Instance> o;
    try { o = session_.object(id); } catch (const std::exception&) {}
    if (const auto m = std::dynamic_pointer_cast<cl::Manifold>(o)) {   // a manifold an operation names: what its grid reads
      add(m);
      try {
        if (const auto by = m->made_by()) for (const auto& f : by->of) add(f);
      } catch (const std::exception&) {}
    } else if (const auto f = std::dynamic_pointer_cast<cl::Field>(o); f && op.name == "set_navigation_preset") {
      add(f);   // the field the preset follows
    }
  }
  bool here = true;
  for (const auto& n : need)
    for (const auto& name : n->array_names()) {
      const std::string key = n->id() + "/" + name;
      if (fetched_->count(key)) continue;
      here = false;
      if (!requested_.insert(key).second || !connected()) continue;
      Message r = message("read");
      r.structured.update(Json{{"object", n->id()}, {"name", name}});
      reads_[r.structured["id"].get<std::string>()] = [this, key](const Message& reply) {
        requested_.erase(key);
        if (reply.structured.value("kind", std::string()) == "array" && reply.buffers.size() == 1)
          (*fetched_)[key] = bytes_source(reply.buffers[0], reply.structured.at("dtype").get<std::string>(), reply.structured.at("shape").get<std::vector<std::int64_t>>());
        else refusals_.push_back(reply.structured);
        process();
      };
      send(*links_.front(), std::move(r));
    }
  return here;
}

void Replica::hold(const std::string& object, const std::string& name, std::shared_ptr<const cl::ArraySource> source) {
  if (!source) throw std::invalid_argument("hold: no source");
  const auto node = std::dynamic_pointer_cast<cl::Node>(session_.object(object));
  if (!node || !node->stored() || !node->holder() || !node->holder()->remote())
    throw std::invalid_argument("hold: " + object + " is not a stored object described to this copy (a made object is put with its source: Session::put_made)");
  const auto described = node->array(name);   // its dtype and shape as described: the source must be that array, nothing read to learn it
  if (source->dtype() != described->dtype() || source->shape() != described->shape())
    throw std::invalid_argument("hold: " + node->name() + "/" + name + " is " + described->dtype() + " " + Json(described->shape()).dump() + ", the source " +
                                source->dtype() + " " + Json(source->shape()).dump());
  if (const auto d = source->device(); !d.empty()) {   // within the device's budget, as a made object's
    const auto budget = session_.device_budgets_.find(d);
    const Json plan = session_.device_plan();
    const std::int64_t resident = plan.contains(d) ? plan[d]["resident"].get<std::int64_t>() : 0;
    const auto key = object + "/" + name;
    const std::int64_t before = fetched_->count(key) && fetched_->at(key)->device() == d ? fetched_->at(key)->bytes() : 0;
    if (budget != session_.device_budgets_.end() && resident - before + source->bytes() > budget->second)
      throw std::invalid_argument("hold: " + node->name() + "/" + name + " takes " + std::to_string(source->bytes()) + " bytes on " + d + ", which holds " +
                                  std::to_string(resident - before) + " of its budget of " + std::to_string(budget->second) + ": over budget");
  }
  (*fetched_)[object + "/" + name] = std::move(source);
  session_.held_[object] = node;
}

void Replica::build_made(const Operation& op) {
  if (!op.applied() || op.arrays.empty()) return;
  std::map<std::string, std::shared_ptr<cl::Instance>> built;
  auto related = [&](const std::string& id) -> std::shared_ptr<cl::Instance> {
    if (const auto it = built.find(id); it != built.end()) return it->second;
    return session_.object(id);
  };
  for (const auto& id : op.arrays) {   // its needs first, itself last (Session::keep_made); what this copy holds already (its own: the proposer) is not made again
    if (session_.made_objects_.count(id) || !made_.count(id)) continue;   // held, or an operation's elements
    const auto& k = made_.at(id);
    built[id] = cl::Subject::made_from(k.description, k.arrays, related);
  }
  if (op.name == "store") {   // the store adopts the last; its needs are stored with it
    if (built.count(op.arrays.back())) session_.put_made(built.at(op.arrays.back()));
    return;
  }
  for (const auto& id : op.arrays)   // in play here as on the copy that made them
    if (built.count(id)) session_.put_made(built.at(id));
}

void Replica::process() {
  while (!pending_.empty()) {
    auto it = pending_.begin();
    if (it->first <= session_.sequence()) { pending_.erase(it); continue; }
    if (it->first != session_.sequence() + 1) { hello(); break; }   // a gap: what was missed is asked for again
    const std::int64_t number = it->first;
    const Operation& op = it->second;
    bool waiting = false;
    const bool made = op.name == "store";   // a store's arrays are the made objects it takes; else an operation's elements or made objects it names
    if (op.applied())
      for (const auto& a : op.arrays)
        if (!made_.count(a) && !session_.arrays_.count(a) && !session_.made_objects_.count(a)) {
          waiting = true;
          if (requested_.insert(a).second && connected()) {
            Message r = message("read");
            r.structured.update(Json{{"object", a}, {"name", made ? "made" : "elements"}});
            send(*links_.front(), std::move(r));
          }
        }
    if (waiting || !fetched(op)) break;
    const std::string expected = op.result;
    try { build_made(op); } catch (const std::exception& e) {
      if (diverged_.empty()) diverged_ = "operation " + std::to_string(op.sequence) + " (" + op.name + "): its made objects could not be made here: " + e.what();
    }
    const Operation done = session_.apply(op);
    if (done.result != expected && diverged_.empty())
      diverged_ = "operation " + std::to_string(op.sequence) + " (" + op.name + "): the sequencer's result '" + expected + "', this copy's '" + done.result + "'";
    pending_.erase(number);
  }
  if (pending_.empty() && snapshot_ && session_.sequence() >= snapshot_sequence_) {
    if (session_.sequence() == snapshot_sequence_ && without_origin(session_.state_json()) != without_origin(*snapshot_) && diverged_.empty())
      diverged_ = "the state after catching up to operation " + std::to_string(snapshot_sequence_) + " differs from the sequencer's";
    snapshot_.reset();
  }
}

}  // namespace nxr::session
