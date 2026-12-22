// nxr-io — THE CHUNK SERVICE: the one place a recording is loaded and looped over. The Studio's design, ported (`backend/src/db/chunk.ts`,
// `studio/src/studio/engine/chunkLoop.ts`, `ports.ts` ChunkSource; nxr's `nxr/io/chunks.py`), so the toolkit makes the same architectural decision once:
//
//   THE CHUNK  2^15 samples of a recording's time axis, every channel: what is LOADED and computed on. Chunk k is samples
//                                    [k·2^15, min((k+1)·2^15, n)); the last is partial. A shard (2^17, four chunks) is storage, never a chunk. A recording's chunk
//                                    width is its row's `chunk_shape_json[1]`, never more than 2^15 (as nxr's chunk_width).
//   THE SPAN of a run  which samples a run loads: `chunks` "k", "a-b" (inclusive) or "all" (the whole recording, as a loop over its chunks), or an
//                                    explicit [start, stop) in seconds (both given). Neither: an Error — the span is always stated by the caller. NOT the FFT window:
//                                    a computation's own windows (a Welch segment's length, taper, overlap) are its choice and are carried across chunk edges.
//   THE OVERLAP (the Studio's `overlapOf`, `OVERLAP`)  samples of CONTEXT a computation needs on each side of its span so its edges are computed with the samples beyond
//                                    them (a wavelet's or a filter's margin), never with a reflection: read from the neighbouring chunks, clipped where the recording
//                                    ends (what to do at a recording's end is the computation's). Its size is the computation's (`with_overlap`); a Welch spectrum needs none.
//   ChunkSource                      a recording read one WHOLE chunk at a time (the Studio's residency: never a part), only the rows (channels) asked for, as float64
//                                    [rows x n] row-major, with the chunk's good-sample mask when bad spans are given; `reads` counts what was read.
//   chunk_loop                       THE JOB (the Studio's `chunkLoop`): walks the chunks of the span and its overlap in order, each read once, chunk k + 1 read WHILE
//                                    chunk k is folded (read-ahead), each handed to `visit` cut to what was asked; progress after each chunk; cancellable (a cancelled job
//                                    throws `code::cancelled`, so nothing of it is stored); one job at a time (a QUEUE: a lock file, so two jobs never share the disk).
//                                    Never a whole-recording buffer: the memory held is two chunks (the one folded, the one read ahead).
//   THE PROJECTORS                   a recording is stored AS RECORDED; its ACTIVE projectors (status 1, Operators of kind `projector` on its channels) are applied to every
//                                    block the service loads, BY DEFAULT, as Brainstorm's in_fread applies the channel file's active projectors and MNE-Python applies
//                                    info['projs'] on load: the selected SSP vectors stacked and re-orthogonalised, the others in the file's order (nxr::bst::joint_projector).
//                                    `Projectors::none` reads the samples as recorded; a NAMED choice applies exactly those projectors, whatever their status. Which were applied is the run's provenance and in its cache key (`load_projection`).
//                                    An SSP or ICA projector is idempotent (P P = P), so samples that already carry one come out the same up to rounding: no guard is kept.
//   defaults                         the process's progress, cancel and queue (`set_chunk_loop_defaults`), set once by the command line; pipelines pass nothing.
//
// COMPUTE NEVER SEES THIS: a pipeline declares the recording, its rows and its span and passes `visit`; the maths (nxr_compute, nxr_meeg) receives a matrix and
// does not know how big it is or where it came from. No pipeline opens a recording's array or loops over its samples itself (ARCHITECTURE.md, the layout rule;
// enforced by the test `layering_recordings_read_by_chunk_service`).
#pragma once
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "nxr/io/database.h"
#include "nxr/io/json_text.h"
#include "nxr/io/store.h"

namespace nxr::core { struct LowRankComplement; }   // compute's factored projection (nxr/linear_algebra/projection.h)
namespace nxr::io::classes { class ArraySource; }

namespace nxr::io {

constexpr std::int64_t kChunk = std::int64_t(1) << 15;

/** a recording's chunk width from its Field row (nxr's chunk_width) */
std::int64_t chunk_width(const Row& recording);
/** the same from the Field's chunk shape (its `chunk_shape_json` as JSON; null: the default) */
std::int64_t chunk_width(const Json& chunk_shape);
/** chunk k's samples [a, b); a chunk outside the recording is an Error (invalid_argument) */
std::pair<std::int64_t, std::int64_t> chunk_span(std::int64_t k, std::int64_t n_samples, std::int64_t width);

/** what a run asks for: chunks ("k", "a-b", "all") or [start, stop) seconds; REQUIRED: the caller always states its range (nothing given is an Error). `level`: the TILE LEVEL the run measures on: both ends of the span snap to the NEAREST multiple of
 *  2^level, clamped to the recording (an end at the recording's end stays there: the last tile may be partial). 0 (a sample) is the old rounding. A
 *  chunk span is level-15 tiles already, so it moves only when level > 15. The level is the pipeline's (its window, its segment), never compute's. */
struct SpanRequest {
  std::optional<std::string> chunks;
  std::optional<double> start, stop;
  int level = 0;
};
struct Span {
  std::int64_t s0 = 0, s1 = 0;      // samples [s0, s1): the span proper
  std::string what;                 // "chunk 0" · "chunks 2-5" · "all 7 chunks" · "[2, 25) s": for the producer record
  std::int64_t before = 0, after = 0;   // the overlap read on each side (clipped at the recording's ends): samples [s0 - before, s1 + after) are read
  std::int64_t first_chunk = 0, last_chunk = -1;   // the chunks read (the span with its overlap): every one of them is read when a result is stored
  int level = 0;                    // the tile level the span was snapped to (2^level samples)
  std::optional<std::pair<double, double>> asked;   // the [start, stop) seconds asked, when the span was given in seconds (the snapped extent is s0, s1)
};
/** the span of a run (the rule above); an invalid request is an Error (invalid_argument) naming the valid forms */
Span resolve_span(const SpanRequest& r, std::int64_t n_samples, double sfreq, double t0, std::int64_t width);
/** the span with an overlap of `before` and `after` samples, clipped at the recording's ends (`span.before`/`after` say how much was there) */
Span with_overlap(const Span& span, std::int64_t before, std::int64_t after, std::int64_t n_samples, std::int64_t width);
/** the span as a producer record states it: samples, seconds, the chunks read, the overlap, the tile level and the seconds asked */
Json span_record(const Span& span, double sfreq, double t0);

/** one chunk's part of a span, as handed to `visit` */
struct Chunk {
  std::int64_t k = 0;                         // the chunk's index
  std::int64_t first = 0, n = 0;              // its samples [first, first + n) (the span's part of the chunk)
  std::vector<double> data;                   // [rows x n] row-major, the rows in the order asked for ([rows x n x components] when the source reads components)
  std::vector<std::uint8_t> good;             // [n] 1 = a good sample; empty when no bad spans were given
};

/** a recording that is NOT in the store: read in place from the file it was imported from (`import recording --in-place`). `read` fills `out` with samples [s0, s0 + n) of ALL channels,
 *  float32, row after row ([channels x n]); the same samples a copy would hold. The chunk service reads it exactly as it reads a stored array. */
struct LinkedBlocks {
  std::int64_t n_channels = 0, n_samples = 0;
  std::function<void(std::int64_t s0, std::int64_t n, float* out)> read;
};

/** THE PROJECTION a load applies: [n x n] row-major over all the recording's channels */
struct LoadProjection {
  std::int64_t n = 0;
  std::vector<double> matrix;
};
/** which of the recording's projectors a reading applies: `active` (the default: its status-1 projectors, every block is P x), `none` (the samples as recorded), or `named`
 *  (exactly the projectors named, by their Operator names on the channels, WHATEVER THEIR STORED STATUS: the caller chose them; an unknown name is refused, naming the valid ones) */
struct Projectors {
  enum class Choice { active, none, named };
  Choice choice = Choice::active;
  std::vector<std::string> names;          // named: the projectors applied (composed in the file's order, not the order given)
  static const Projectors active;
  static const Projectors none;
  static Projectors named(std::vector<std::string> names) { return Projectors{Choice::named, std::move(names)}; }
  bool operator==(const Projectors& o) const { return choice == o.choice && names == o.names; }
  bool operator!=(const Projectors& o) const { return !(*this == o); }
};
inline const Projectors Projectors::active{};
inline const Projectors Projectors::none{Projectors::Choice::none, {}};
/** a `named` choice checked against the names of the projectors stored with the channels (`stored`, in the file's order): a name that is not one of them is an Error naming the valid ones */
void check_projector_names(const Projectors& option, const std::vector<std::string>& stored);
/** the projection of `recording` (a Field row) under `option`, and its record: {option, active: [the status-1 projectors' names, in the file's order], applied: [those applied]}
 *  (and, for a named choice, chosen: [the names given]); the record is null when the recording's channels carry no active projector and none is named (nothing to apply or skip). */
struct ProjectionOf {
  std::shared_ptr<const LoadProjection> projection;   // null: nothing is applied
  Json record;
};
ProjectionOf load_projection(const Database& db, const Store& store, const Row& recording, Projectors option);
/** the option as text and back: "active" | "none" | "NAME[,NAME...]" (a named choice, the names comma-separated); empty text or an empty name is an Error */
std::string to_string(const Projectors& p);
Projectors projectors_from(const std::string& text);

class ChunkSource {
 public:
  /** what a chunk carries: its samples (the default), or the recording's SHAPE only (its channels, samples and chunk grid, and the good-sample mask), never a sample: a run that makes its own
   *  values from the sample index (a surrogate's draw; spec docs/specs/2026-11-17-surrogates.md, section 6). The array's header gives the shape. */
  enum class Reading { samples, shape };
  /** `array`: the recording's key in `store` ([channels x samples]; unused when `linked` is given: a recording read in place from its file); `rows`: the channels handed over, in order (empty: all); `bad`: spans [a, b) in seconds on
   *  the recording's clock (a sample at t0 + i / sfreq is bad when a <= t < b, nxr.pipelines.parameters.bad_mask). */
  ChunkSource(const Store& store, std::string array, std::int64_t width, double sfreq, double t0, std::vector<std::int32_t> rows = {},
              std::optional<std::vector<std::pair<double, double>>> bad = std::nullopt, std::shared_ptr<const LinkedBlocks> linked = nullptr, Reading reading = Reading::samples);
  /** false for a shape-only source: its chunks carry no data (`Chunk::data`, `OverlappedChunk::data` empty) */
  bool reads_samples() const { return reading_ == Reading::samples; }
  std::int64_t width() const { return width_; }
  std::int64_t n_channels() const { return n_channels_; }
  std::int64_t n_samples() const { return n_samples_; }
  std::int64_t rows() const { return static_cast<std::int64_t>(rows_.size()); }
  /** the values a sample holds: 1 for a recording [channels x samples]; c for a field [rows x samples x c] (a value type's components: complex 2, vector3 3 …) */
  std::int64_t components() const { return components_; }
  /** a reader that handles the components (each chunk's data [rows x n x components]) says so; every other reader refuses a field with components */
  void read_components() { components_read_ = true; }
  std::int64_t count() const { return (n_samples_ + width_ - 1) / width_; }
  /** chunk k, WHOLE (its first sample in out.first, its length in out.n) */
  void read(std::int64_t k, Chunk& out) const;
  /** apply `p` (over all the recording's channels) to every chunk read; `record` is what the run's provenance says of it (see load_projection) */
  void project(std::shared_ptr<const LoadProjection> p, Json record);
  const Json& projection_record() const { return projection_record_; }
  /** the matrix applied to every chunk read [n x n] over all the recording's channels; null: nothing is applied */
  std::shared_ptr<const LoadProjection> projection() const { return projection_; }
  /** the chunks read so far (each read once per job: what a test counts); a shape-only source reads none (0) */
  std::int64_t reads() const;

 private:
  const Store* store_ = nullptr;   // the store must outlive the source (null: a linked recording)
  std::shared_ptr<const LinkedBlocks> linked_;
  std::string array_;    // the recording's key in it
  std::int64_t width_ = kChunk, n_channels_ = 0, n_samples_ = 0, components_ = 1;
  bool components_read_ = false;
  double sfreq_ = 0, t0_ = 0;
  std::vector<std::int32_t> rows_;
  std::optional<std::vector<std::pair<double, double>>> bad_;
  std::shared_ptr<std::atomic<std::int64_t>> reads_ = std::make_shared<std::atomic<std::int64_t>>(0);
  Reading reading_ = Reading::samples;
  std::shared_ptr<const LoadProjection> projection_;
  Json projection_record_;
  // THE PROJECTION FACTORED (made by `project`, by compute: nxr/linear_algebra/projection.h `low_rank_complement`): what P takes away, D = I - P, as Q R; a chunk is
  // read as x - Q (R x) (`apply_low_rank_projection`), rank x C + rows x rank operations a sample instead of C x C
  std::shared_ptr<const nxr::core::LowRankComplement> projection_factor_;
};

/** a job's state, as `progress` sees it after each chunk (the Studio's ChunkJob) */
struct ChunkJob {
  std::int64_t done = 0, count = 0;           // chunks folded, of count
  double seconds = 0;                         // since the job started (waiting in the queue excluded)
  std::vector<std::int64_t> visited;          // the chunks, in order, each once
  std::string state = "running";              // running · done · cancelled
};
struct ChunkLoopOptions {
  std::function<void(const ChunkJob&)> progress;   // after each chunk
  std::function<bool()> cancelled;                 // asked before each chunk: true stops the job (code::cancelled)
  std::optional<std::filesystem::path> queue;      // a lock file: one job at a time across processes (waits for the running job)
};
/** the process's options, used by a loop given none (the command line sets them once) */
void set_chunk_loop_defaults(ChunkLoopOptions o);
const ChunkLoopOptions& chunk_loop_defaults();

struct ChunkRun {
  std::vector<std::int64_t> visited;          // the chunks, in order, each once
  std::int64_t samples = 0, bad_samples = 0;  // samples handed over (span and overlap); of them, bad
};
/** THE JOB: walk the chunks of the span with its overlap in order; `visit` each once, cut to [s0 - before, s1 + after); `opt` (null: the process's defaults) */
ChunkRun chunk_loop(const ChunkSource& src, const Span& span, const std::function<void(const Chunk&)>& visit, const ChunkLoopOptions* opt = nullptr);

/** one chunk of a span WITH ITS OVERLAP, as `overlapped_loop` hands it over: the chunk's own samples [first, first + n) (the span's part of chunk k) and `left` /
 *  `right` samples of context before and after them, read from the neighbouring chunks (fewer only where the recording ends: what to do there is the
 *  computation's, as the Studio's convolveRows reflects) */
struct OverlappedChunk {
  std::int64_t k = 0, first = 0, n = 0, left = 0, right = 0;
  std::vector<double> data;                   // [rows x (left + n + right)] row-major
  std::vector<std::uint8_t> good;             // [left + n + right]; empty when no bad spans were given
};
/** THE JOB WITH An OVERLAP (the Studio's `#overlapped`: a window read with H samples of context on each side from the neighbouring chunks, "read apart, kept
 *  nowhere"; nxr's runner, chunk k read as [s0 − H, s1 + H)): each chunk of the span handed to `visit` once, in order, with `overlap` samples on each side.
 *  Every chunk is still read once (`chunk_loop` underneath: read-ahead, progress, cancel, the queue); the memory held is one chunk and its two overlaps. */
ChunkRun overlapped_loop(const ChunkSource& src, const Span& span, std::int64_t overlap, const std::function<void(const OverlappedChunk&)>& visit, const ChunkLoopOptions* opt = nullptr);

/** THE CELLS OF A LINE A PIECE READS (the session's run over a partition Selection, #491): the values of a field whose LAST factor (its values' slowest
 *  axis) is a line of `line_cells` cells, at the line's cells [first, stop) clipped to [0, line_cells): ONE region read of the array (the first axis of
 *  `values` holds line_cells x its other cells; the other axes whole), raw bytes in C order. The cells outside the line are not read (the caller places the
 *  bytes at `first` clipped). std::invalid_argument when the array's first axis is not a multiple of the line's cells. */
std::vector<std::uint8_t> read_line_cells(const classes::ArraySource& values, std::int64_t line_cells, std::int64_t first, std::int64_t stop);

}  // namespace nxr::io
