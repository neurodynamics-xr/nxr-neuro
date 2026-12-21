// nxr::session::Replica — THE REPLICA PROTOCOL: copies of one session (a notebook's kernel, a browser's Stage, a worker) kept identical by MESSAGES over
// TRANSPORTS. Nothing here knows what carries the messages (a Jupyter comm, a MessagePort, a pipe, a socket, the in-process loopback): a transport is
// `send(message)` and the messages it delivers. The protocol is written down in docs/specs/2026-12-12-replica-protocol.md and typed by the type schema
// (io/schema/nxr.types.schema.json, $defs.replica_message).
//
//   Session kernel, stage;                                    // two copies
//   Replica orders(kernel, Replica::Role::sequencer);         // the copy that orders the operations (it holds the dataset's write handle)
//   Replica follows(stage, Replica::Role::follower);          // a copy that proposes and applies the sequencer's echoes
//   Loopback link;  orders.connect(link.a);  follows.connect(link.b);  link.pump();   // hello, state
//   stage.run("set_address", {...});  link.pump();            // proposed by the stage, numbered and echoed by the kernel, applied by both
//   follows.read_cells(field_id, 3, 0, {{5, 0}}, [](const Message& reply) { ... reply.buffers[0] ... });  link.pump();
//
// A MESSAGE is a structured part (JSON) and binary buffers. Its kinds: propose (follower -> sequencer: an operation, not numbered), echo (sequencer -> every
// copy: the operation numbered, applied or refused with the reason), array (one array's bytes: a made object's array once under its id, or the reply to a
// read), read and region (a follower asks for an array's region, or a field's values at grid cells of a level), hello and state (a copy joins or rejoins: the
// operations it missed, then the state to check against), refused (a message that could not be taken, to its sender only).
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "nxr/session/session.h"

namespace nxr::session {

/** one message: its structured part ($defs.replica_message) and its binary buffers (C order, little-endian) */
struct Message {
  Json structured = Json::object();
  std::vector<std::vector<std::uint8_t>> buffers;
};

/** A MESSAGE TRANSPORT (not the geometry's parallel transport): sends a copy's messages, in order, and delivers what arrives to its receiver. A host
 *  implements `send` and calls `receive` for each message that arrives and `closed` when the link goes down. */
class Transport {
 public:
  virtual ~Transport() = default;
  virtual void send(const Message& message) = 0;
  /** a message arrived (the host calls it): delivered to the receiver; held, in order, until one is set */
  void receive(Message message);
  /** the link went down (the host calls it): the receiver's close callback runs; nothing is sent after */
  void closed();
  bool open() const { return open_; }
  void on_receive(std::function<void(Message)> receiver);
  void on_close(std::function<void()> callback) { on_close_ = std::move(callback); }

 private:
  std::function<void(Message)> receiver_;
  std::function<void()> on_close_;
  std::deque<Message> held_;
  bool open_ = true;
};

/** a transport whose send is a function: a host's (a Python callable, a JavaScript MessagePort's postMessage) */
class CallbackTransport : public Transport {
 public:
  explicit CallbackTransport(std::function<void(const Message&)> send) : send_(std::move(send)) {}
  void send(const Message& message) override;

 private:
  std::function<void(const Message&)> send_;
};

/** THE IN-PROCESS LOOPBACK (tests, two copies in one process): two ends; a message sent at one end waits in one queue until `pump` delivers it, in order,
 *  at the other end. Copies of the message's bytes travel, as over any transport. */
class Loopback {
 public:
  Loopback();
  std::shared_ptr<Transport> a, b;
  /** deliver until the queue is empty (what a delivery sends is delivered too); returns the count delivered */
  std::size_t pump();
  /** the link goes down: both ends closed (each receiver told), the queue dropped */
  void close();

 private:
  struct End;
  std::shared_ptr<std::deque<std::pair<std::weak_ptr<Transport>, Message>>> queue_;
};

class Replica {
 public:
  enum class Role { sequencer, follower };
  /** `session` kept identical with the other copies; a follower's session is set to follow (Session::follow). A follower that cannot read the datasets
   *  (`reads_datasets` false: a browser with no folder) says so in its hello: its sequencer then sends the ROWS of what comes into play (the subjects
   *  opened, every stored object an operation names and what it relates to, as Subject::describe gives them) in the echo or the state, and the copy makes
   *  those objects from them (Subject::remote); their arrays are read through the sequencer (`read`, `read_cells`), a manifold's whole before an operation
   *  that grids it is applied. */
  Replica(Session& session, Role role, bool reads_datasets = true);
  ~Replica();
  Replica(const Replica&) = delete;
  Replica& operator=(const Replica&) = delete;

  /** a link: a sequencer echoes to every copy that joined through one (a copy joins with hello); a follower has one link, to its sequencer, and joins at once
   *  (hello with the last number it applied; its proposals not yet echoed are sent again: the sequencer applies a proposal once, by its id) */
  void connect(std::shared_ptr<Transport> transport);

  /** an array of an object (the elements put for an operation: name "elements"; else a stored or made object's array by name), its region [start, stop)
   *  per axis (empty: the whole array); `done` gets the reply (kind array, one buffer; or refused). A follower reads through its sequencer. A SEQUENCER
   *  reads what a copy made and holds (a result an executor computed on a browser's GPU): it asks every copy that joined; the first array answers, and
   *  `done` gets a refusal only when every copy refused */
  void read(const std::string& object, const std::string& name, std::vector<std::int64_t> start, std::vector<std::int64_t> stop,
            std::function<void(const Message&)> done);
  /** a follower: a field's values at joint grid cells (space cell, time cell) of the levels given, of the grid of the manifold it lies on (Session::grid):
   *  the reply's buffer holds each cell's elements in turn, in the grid's order (time positions, then the space positions of each), one row of the field's
   *  trailing axes an element; `counts` the elements of each cell */
  void read_cells(const std::string& field, int space_level, int time_level, const std::vector<std::pair<std::int64_t, std::int64_t>>& cells,
                  std::function<void(const Message&)> done, const std::string& name = "values");

  /** a follower: CHUNK `index` of a time-resolved field's array along its time axis, by the array's own chunking (Session::chunk), read through its
   *  sequencer; the sequencer keeps the last chunks read RESIDENT (`set_resident_chunks`) and serves one asked again from memory. The reply (kind array)
   *  carries the chunk's start and stop, `chunk` its index and `resident` whether it was served from memory */
  void read_chunk(const std::string& field, const std::string& name, std::int64_t index, std::function<void(const Message&)> done);
  /** a sequencer: the chunks it keeps resident (default 4; 0: none, every chunk read from the store) */
  void set_resident_chunks(std::size_t chunks);
  std::size_t resident_chunks() const { return resident_limit_; }
  /** a follower: THIS COPY HOLDS a stored object's array in `source` (the GPU source: a device buffer an executor filled with the values it read through
   *  `read`). Its dtype and shape must be the ones described (they are attributes: nothing is read to check them). From then on the object's array reads
   *  through it (by region, through the executor's read back), its `device` is the source's, and the session's device memory plan counts its bytes under
   *  the object's id, within the device's budget. Nothing is fetched for it. */
  void hold(const std::string& object, const std::string& name, std::shared_ptr<const io::classes::ArraySource> source);
  Role role() const { return role_; }
  bool connected() const;
  /** empty while this copy agrees with its sequencer; else what differed (an operation's result, or the state after catching up) */
  const std::string& diverged() const { return diverged_; }
  /** the refusals this copy received for its own messages (a proposal never numbered, a read refused without a callback), in order */
  const std::vector<Json>& refusals() const { return refusals_; }

  /** the sequencer's reply to a region request (public: the same bytes a direct read gives, for checks) */
  static Message region(Session& session, const Json& request);

 private:
  struct Link {
    std::shared_ptr<Transport> transport;
    bool joined = false;
    std::set<std::string> arrays;      // the elements and made objects it holds
    bool rows = false;                 // it reads no dataset: the rows of what comes into play are sent to it
    std::set<std::string> described;   // the subjects and stored objects described to it
  };
  Message message(const std::string& kind) const;
  void send(Link& link, Message m);
  void receive(const std::shared_ptr<Link>& link, Message m);
  void sequencer_receive(Link& link, const Message& m);
  Message answer_read(const Json& request);                 // a read's reply from this copy's session: an operation's elements, a made object kept, an array
  void follower_receive(const Message& m);
  void echo(const Operation& op);
  Message array_of(const std::string& id);
  Message made_of(const std::string& id);                  // a made object kept (a store took it, a follower's proposal names it): its description and arrays, once under its id
  void describe(Link& link, const Operation* op, const Json* state, Json& structured);   // the rows of what comes into play, for a link that reads no dataset
  void describe(Link& link, const std::shared_ptr<io::classes::Instance>& object, Json& objects);
  void take(const Json& structured);                       // a follower: the subjects and objects described in an echo or a state
  bool fetched(const Operation& op);                       // a follower with remote subjects: the arrays an operation's manifolds need, asked for; true when here
  void build_made(const Operation& op);                    // a follower: the made objects an operation names or a store takes, made from their descriptions and arrays, put
  void process();          // a follower applies the echoes it holds, in order, once their arrays are here
  void hello();

  Session& session_;
  Role role_;
  std::vector<std::shared_ptr<Link>> links_;
  std::function<void()> unsubscribe_;
  // sequencer
  std::map<std::string, std::int64_t> proposals_;   // a proposal's id -> the number it was given (a proposal sent again is not applied again)
  std::string proposal_;                            // the proposal being applied
  // follower
  std::vector<std::pair<std::string, Operation>> unacked_;   // its proposals, by id, not echoed yet
  std::map<std::string, std::vector<std::int64_t>> own_arrays_;
  std::map<std::int64_t, Operation> pending_;       // echoes held until their turn and their arrays
  std::set<std::string> requested_;                 // arrays asked for
  std::map<std::string, std::function<void(const Message&)>> reads_;   // a read's id -> its callback (a follower's, or a sequencer's of its copies)
  std::map<std::string, std::size_t> asked_;        // a sequencer's read: the copies not answered yet
  std::optional<Json> snapshot_;                    // the sequencer's state to check against after catching up
  std::int64_t snapshot_sequence_ = 0;
  bool hello_sent_ = false;
  bool reads_datasets_ = true;
  struct Made { Json description; std::map<std::string, std::shared_ptr<const io::classes::ArraySource>> arrays; };
  std::map<std::string, Made> made_;                                       // made objects received, by id
  static Made made_in(const Message& m);                                    // a `made` message's description and arrays
  void send_made(Link& link, const Operation& op);                          // a follower: the made objects its proposal names, once a link, before it
  std::map<std::string, std::shared_ptr<io::classes::Subject>> remote_;    // remote subjects, by id
  std::shared_ptr<std::map<std::string, std::shared_ptr<const io::classes::ArraySource>>> fetched_;   // "<object>/<array>" -> its bytes, read whole
  std::string diverged_;
  std::vector<Json> refusals_;
  std::deque<std::pair<std::string, std::vector<std::uint8_t>>> resident_;   // a sequencer's chunks read, "<object>/<name>/<index>", the last at the back
  std::size_t resident_limit_ = 4;
};

}  // namespace nxr::session
