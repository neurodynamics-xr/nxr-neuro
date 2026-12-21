# The replica protocol: copies of one session kept identical by messages over a transport (2026-12-12)

**Status:** built, with made objects and copies that read no dataset (section 7) (`session/include/nxr/session/replica.h`, `session/src/replica.cpp`; the Python face `nxr_neuro.Replica`, `Transport`, `Loopback`; the
JavaScript face `nxr.Replica`, `nxr.transport`, `nxr.loopback`, `nxr.message_port`). The message is typed by the type schema
(`io/schema/nxr.types.schema.json`, `$defs.replica_message`; TypeScript `ReplicaMessage` in `bindings/wasm-io/js/session_types.d.ts`, generated).

**Searched first** (`tools/what_exists.py`): "replica", "transport", "sequencer", "follower", "loopback", "message_port". Found: the session
(`nxr/session/session.h`: `propose`, `resolve`, `apply`, `subscribe`, `put_array`, `be_sequencer`, numbered operations, a refusal leaves the state unchanged) and,
under the name, only the geometry's parallel transport (`nxr::geometry::Transport`), which is unrelated: here a transport carries messages.

## 1. What it is for

A session has copies: a notebook's kernel, a browser's Stage, a worker, later a MATLAB figure or an Electron window. Every copy holds the same state (the
subjects open, the objects in play, the made selections, the address, the clock, the display layers, the undo history) and changes it only by operations.
One copy ORDERS the operations (the **sequencer**: the copy holding the dataset's write handle; with a kernel, the kernel; a standalone browser's own copy
otherwise); every other copy is a **follower**. The protocol is MESSAGES plus a TRANSPORT INTERFACE: nothing in it knows what carries the messages, so each
host is a binding plus a transport (a Jupyter comm, a MessagePort, a pipe, a socket, the in-process loopback).

## 2. A message

A structured part (JSON, `$defs.replica_message`) and zero or more binary buffers (C order, little-endian; complex values as interleaved parts). Every
message carries `kind`, `id` (a UUIDv7 made by its sender) and `copy` (the sender's origin).

| kind | from → to | structured part | buffers |
|---|---|---|---|
| `propose` | follower → sequencer | `operation` (sequence 0, result empty) | none |
| `echo` | sequencer → every copy that joined | `sequence`, `operation` (numbered; result `applied` or `refused: <why>`, with its note), `proposal` (the proposal's id; null for the sequencer's own) | none |
| `array` | either way | `object` (the id), `name`, `dtype`, `shape`; a reply's `reply_to`; a region reply's `space_level`, `time_level`, `cells`, `counts`; a read's `start`, `stop`; a chunk's `chunk`, `resident` | one: the bytes |
| `read` | follower → sequencer; sequencer → the copies that joined (what a copy made and holds) | `object`, `name`, optional `start`, `stop` (a region per axis), or `chunk` (a time chunk of a time-resolved field, by the array's own chunking) | none |
| `region` | follower → sequencer | `object` (a field), `name` (default `values`), `space_level`, `time_level`, `cells` ([space cell, time cell] each) | none |
| `made` | sequencer → a copy; follower → sequencer (its made objects, before the proposal naming them) | `object` (the id), `description` (the made object's properties, `Subject::describe`), `arrays` (their names, in buffer order); a reply's `reply_to` | one an array |
| `hello` | follower → sequencer | `protocol` (1), `sequence` (the last number this copy applied; 0: none), `datasets` (false: this copy reads no dataset) | none |
| `state` | sequencer → the copy that said hello | `reply_to`, `sequence` (the sequencer's last), `operations` (every operation numbered after the copy's last, in order), `state` (`$defs.session_state`) | none |
| `refused` | to the sender only | `reply_to`, `reason` | none |

An operation is never refused by a `refused` message: a refusal of an operation is an `echo` whose result says why, numbered and logged by every copy
alike. `refused` answers a message that could not be taken (malformed, a kind the receiver does not take, a read of something absent, a proposal never
numbered).

## 3. Ordering, numbers, ids

- **One order.** The sequencer numbers every operation it applies or refuses (1, 2, ...) and echoes it to every copy that joined. A follower applies echoes
  strictly in number order; an echo it has (number at or below its last) is ignored; a gap (a number beyond its last + 1) makes it say `hello` again.
- **A follower never applies its own operation before the echo.** Its `apply` (and every method that applies: `make_selection`, `seek`, ...) SENDS the
  operation and returns it with result `proposed`; it is applied when echoed, like anyone's. Subscribers hear the echoed operation.
- **Resolved before it is sent.** A move under the screen preset is given the screen's directions (`right`, `up`, `view`: the host's camera, which no
  session holds) in its arguments, so the proposer resolves it (`Session::resolve`: a `set_address` and a `set_heading`) and proposes those; every copy
  applies the same operations, which carry no screen directions (a change to the screen preset keeps those it was given, which it reads).
- **Ids.** The proposer makes a created object's id (a made selection, a combination, a display layer: UUIDv7) in `propose`, so every copy uses it. A
  proposal's message id makes it idempotent: the sequencer applies a proposal id once and answers a repeat with the same echo, to that copy only.

## 4. Arrays: once under their id

- **An operation's elements** (`make_selection`'s cells) travel as one `array` message, name `elements`, dtype int64, BEFORE the proposal that names them
  (`operation.arrays` lists the ids). The sequencer relays them to every other copy before the echo, once a copy; a copy that already has them (the
  proposer) is not sent them again. A copy missing an operation's elements (it joined later) asks with `read` (`name: elements`) and applies the operation
  when they arrive.
- **Stored and made objects' arrays are not pushed.** A copy reads what it needs: `read` (an array's region, per axis) or `region` (below). The reply is an
  `array` message with `reply_to`; its one buffer holds the bytes.
- **Time chunks.** A follower that draws a time-resolved field (a recording) asks for the chunk under the playhead: `Session::chunk` (no `index`) says
  which, from the clock and the field's attributes (its time line's origin and spacing, its array's `chunk_shape`; no array read), and `read_chunk`
  sends a `read` with `chunk`. The sequencer reads that chunk's region (every other axis whole) and keeps the last chunks read RESIDENT
  (`set_resident_chunks`, default 4); a chunk asked again is served from memory (`resident` true in the reply).
- **What a copy made and holds** (a result an executor computed on a browser's GPU, a made field over its device buffer) is read by the SEQUENCER the
  same way: `read` sent to every copy that joined; the copy that holds the object answers with an `array` (its source read: a device source's prepared
  bytes), the others refuse; the first `array` answers the read, and a refusal answers it only when every copy refused.
- **Arrays by grid cell.** `region` names a field and joint cells of the grid of the manifold it lies on (the session's grid: the same mode and levels on
  every copy). The sequencer reads each cell with ONE region read through the field's array source (a field on a manifold: the span of rows that holds the
  cell, the first factor fastest; a time-resolved field [vertices x samples ...]: the box of the cell's vertices and samples, its time cells the time line's
  grid) and gathers the cell's elements in the grid's order: its time positions in turn, the space positions of each. The reply's `shape` is [the elements
  of every cell, the field's trailing axes ...] and `counts` gives each cell's share. A follower holds the bytes as an array of its own (C++: the reply's
  buffer; Python: bytes; JavaScript: a typed array, `nxr.array`), ready to be a memory source.

## 5. Joining, disconnect, rejoin

- **A copy joins** by connecting a transport: it sends `hello` with the last number it applied; the sequencer answers `state` (the operations after that
  number, the state now) and echoes to it from then on. The joining copy applies the operations in order (asking for missing elements by `read`), then
  checks its state against the sequencer's: any difference (or an echo whose result it could not reproduce) is reported by `diverged()` (the copy stays
  as it is; nothing is silently corrected).
- **A disconnect** (the transport's `closed`): the sequencer stops echoing to it; the follower keeps its state and queues its proposals (each with its id
  and elements).
- **Rejoin**: a new transport, `hello` with its last number, the operations it missed; then its queued proposals are sent again with their elements. A
  proposal the sequencer had applied before the link dropped is not applied twice (its id).
- **A copy whose last number is past the sequencer's** (the sequencer was restarted) is refused: it starts as a new copy.
- **Store.** Only the sequencer writes: an echoed `store` makes a follower ADOPT the object from the dataset (it reads the row the sequencer wrote under the
  same id). A follower that cannot read the dataset (a browser with no folder) needs the row in the echo: see section 7.
  A standalone browser's copy is a sequencer that writes too: its dataset lies in a folder the user granted (the browser module's `grant`), and the
  operations that reach it (`open_subject`, `store`) are applied through their awaited forms (`apply_io`, `open_subject_io`, `store_io`); the messages
  and their order are unchanged.

## 6. The transport interface

| | C++ (`nxr/session/replica.h`) | Python (`nxr_neuro`) | JavaScript (`nxr`) |
|---|---|---|---|
| a transport | `class Transport { virtual void send(const Message&); void receive(Message); void closed(); }` | `Transport(send)`, `.receive(structured, buffers)`, `.closed()` | `nxr.transport(send)`, `.receive(structured, buffers)`, `.closed()` |
| the host's send | override `send` / `CallbackTransport(fn)` | `send(structured: dict, buffers: list[bytes])` | `send(structured: object, buffers: Uint8Array[])` |
| in-process | `Loopback` (`a`, `b`, `pump()`, `close()`) | `Loopback()` | `nxr.loopback()` |
| a port | | | `nxr.message_port(port)`: `postMessage({structured, buffers}, transfer)`; `onmessage`; `close` |
| a copy | `Replica(session, Role::sequencer \| follower)`, `connect(transport)` | `Replica(session, "sequencer" \| "follower")` | `new nxr.Replica(session, 'sequencer' \| 'follower')` |
| reads | `read(...)`, `read_cells(field, space_level, time_level, cells, done)`, `read_chunk(field, name, index, done)` | `read(...)`, `read_cells(..., done)`, `read_chunk(...)` | `read(...)`, `read_cells(...)`, `read_chunk(...)`: promises |
| agreement | `diverged()`, `refusals()` | `.diverged`, `.refusals` | `.diverged`, `.refusals` |

A sequencer connects to any number of transports; a follower to one (a new one replaces the old). A transport delivers in order while open; a message
that arrives before the replica is attached waits. Messages are delivered whole (the structured part and its buffers together).

## 7. Made objects and copies that read no dataset

- **Made manifolds, fields, products, selections, operators and measurements** put for storing (`put_made`) travel when a `store` takes them: the store
  lists them in `operation.arrays` (what each needs first: a product's made factors, a made field's made manifold; itself last) and the sequencer sends a
  `made` message for each, once a copy, before the echo: its description (`Subject::describe`: class, id, row, a manifold's own properties, its made
  relations by id, its arrays' dtype and shape) and one buffer an array. The follower makes the same object from them (`Subject::made_from`: same id,
  properties and values), puts it, and applies the echoed `store` as an ADOPTION (it never writes). A copy that joins later asks with `read`, name `made`.
- **A follower's made objects** (the Stage's own manifold, a layer's made field, a made product or selection with arrays) travel when an operation it
  proposes names them: its session lists them in `operation.arrays` (needs first, as a store does) and its replica sends a `made` message for each,
  once a link, BEFORE the proposal. The sequencer makes the object from it (`Subject::made_from`, the proposer's id), puts it (`put_made`) and keeps it;
  the echo then relays it to every other copy as for a store (`made`, once a copy, before the echo), and each puts it. The proposer keeps its own object.
  A later `store` of it by the sequencer writes it under that id; every copy adopts it.
- **A follower that reads no dataset** (the standalone Studio's worker, a remote browser) says so in its `hello` (`datasets: false`). Its sequencer then
  puts in every echo and `state` the ROWS of what comes into play: `subjects` (each subject open, with its dataset's row and folder) and `objects` (every
  stored object the operation names, or the state and the operations missed name, and what it relates to, first; each described once a link). The copy
  makes a REMOTE SUBJECT from a subject's description (`Subject::remote`: no database; its stored objects made from the descriptions it is given) and
  `open_subject` opens it in place of the dataset; a store is adopted from the rows in the echo. Arrays still come only by request: before an operation
  that names a manifold is applied, the copy asks (`read`, whole) for the arrays its grid reads (the manifold's, its stored grid's among them, and its factors';
  a field preset's field), and applies it when they are here; any other array is read by `read` or `read_cells`.
- **The browser module** (`bindings/wasm-io`, target `nxr_session_web`; `web.mjs`, `nxrSession()`): the session and classes alone, for a page, a worker or
  Node, with no disk (its file system is in memory and empty). It is such a copy, or a standalone sequencer whose store is refused (storage in a browser
  is not built: `storage.mjs`). A manifold it makes is put in it (`Session.put_made`) and is then in play for its own operations (an address, selections).
- Not yet: measurements and products of selections of a remote subject (refused: not described); a blocking read of a stored array mid-operation on a
  copy that reads no dataset (the operations that need one ask before they are applied).
- **The notebook widget's transport** (nxr, after the move of nxr onto the core's objects): a `Transport` whose send is the comm's `send(data, buffers)`
  and whose `receive` is called from the comm's message handler.
