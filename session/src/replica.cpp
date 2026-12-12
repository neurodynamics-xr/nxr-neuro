#include "nxr/session/replica.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "nxr/io/uuid.h"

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

}  // namespace

Replica::Replica(Session& session, Role role) : session_(session), role_(role) {
  if (role_ == Role::sequencer) {
    unsubscribe_ = session_.subscribe([this](const Operation& op) { echo(op); });
    return;
  }
  session_.follow(Follow{
      [this](const Operation& op) {
        const std::string id = io::uuid7();
        unacked_.emplace_back(id, op);
        if (connected()) {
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
      for (const auto& id : op.arrays)
        if (link->arrays.insert(id).second) send(*link, array_of(id));   // once a copy, before the operation that needs it
    Message m = message("echo");
    m.structured["sequence"] = op.sequence;
    m.structured["proposal"] = proposal_.empty() ? Json() : Json(proposal_);
    m.structured["operation"] = op.to_json();
    send(*link, std::move(m));
  }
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

void Replica::sequencer_receive(Link& link, const Message& m) {
  const Json& s = m.structured;
  const std::string kind = s.value("kind", std::string());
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
    if (done.sequence == 0) {   // not numbered (a camera is local to each copy): refused to its sender only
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
  if (kind == "read") {
    const std::string object = s.at("object").get<std::string>(), name = s.value("name", std::string("elements"));
    Message r;
    if (name == "elements" && session_.value(object)) {
      r = array_of(object);
    } else {
      const auto node = std::dynamic_pointer_cast<cl::Node>(session_.object(object));
      if (!node) throw std::invalid_argument("no object " + object + " in play or stored in the subjects open");
      const auto src = node->array(name);
      auto shape = src->shape();
      std::vector<std::int64_t> start = s.value("start", std::vector<std::int64_t>()), stop = s.value("stop", std::vector<std::int64_t>());
      if (start.empty()) start.assign(shape.size(), 0);
      if (stop.empty()) stop = shape;
      if (start.size() != shape.size() || stop.size() != shape.size()) throw std::invalid_argument("start and stop have one entry an axis");
      for (std::size_t k = 0; k < shape.size(); ++k) shape[k] = stop[k] - start[k];
      r = message("array");
      r.structured.update(Json{{"object", object}, {"name", name}, {"dtype", src->dtype()}, {"shape", shape}, {"start", start}, {"stop", stop}});
      r.buffers.push_back(src->read(start, stop));
    }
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
  throw std::invalid_argument("the sequencer takes hello, propose, array, read and region, not '" + kind + "'");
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
  if (role_ != Role::follower || !connected()) throw std::invalid_argument("a follower connected to its sequencer reads through it");
  Message m = message("read");
  m.structured.update(Json{{"object", object}, {"name", name}});
  if (!start.empty()) m.structured["start"] = start;
  if (!stop.empty()) m.structured["stop"] = stop;
  reads_[m.structured["id"].get<std::string>()] = std::move(done);
  send(*links_.front(), std::move(m));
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
    Operation op = Operation::from_json(s.at("operation"));
    if (op.sequence > session_.sequence()) pending_[op.sequence] = std::move(op);
    process();
    return;
  }
  if (kind == "state") {
    hello_sent_ = false;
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
  if (kind == "refused") {
    if (!reply_to.empty())
      unacked_.erase(std::remove_if(unacked_.begin(), unacked_.end(), [&](const auto& u) { return u.first == reply_to; }), unacked_.end());
    refusals_.push_back(s);
    return;
  }
  throw std::invalid_argument("a follower takes echo, state, array and refused, not '" + kind + "'");
}

void Replica::process() {
  while (!pending_.empty()) {
    auto it = pending_.begin();
    if (it->first <= session_.sequence()) { pending_.erase(it); continue; }
    if (it->first != session_.sequence() + 1) { hello(); break; }   // a gap: what was missed is asked for again
    const std::int64_t number = it->first;
    const Operation& op = it->second;
    bool waiting = false;
    if (op.applied())
      for (const auto& a : op.arrays)
        if (!session_.arrays_.count(a)) {
          waiting = true;
          if (requested_.insert(a).second && connected()) {
            Message r = message("read");
            r.structured.update(Json{{"object", a}, {"name", "elements"}});
            send(*links_.front(), std::move(r));
          }
        }
    if (waiting) break;
    const std::string expected = op.result;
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
