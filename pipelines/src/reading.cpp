// nxr-pipelines — the one door to the chunk service (reading.h).
#include "nxr/pipelines/reading.h"

#include <cstring>

#include "nxr/signal/fourier.h"

#include "nxr/convert/recording.h"

namespace nxr::pipelines {

namespace {
nxr::io::Span span_with(std::int64_t width, std::int64_t n_samples, double sfreq, double t0, const std::optional<std::string>& chunks, const std::optional<double>& start,
                        const std::optional<double>& stop, int level) {
  return nxr::io::resolve_span({chunks, start, stop, level}, n_samples, sfreq, t0, width);
}
// a recording imported in place has no array of samples: its producer record holds a `link` to the file, which the chunk service reads (and refuses when the file changed)
std::shared_ptr<const nxr::io::LinkedBlocks> link_of(const nxr::io::Json& producer) {
  const nxr::io::Json link = nxr::convert::link_of(producer);
  return link.is_null() ? nullptr : nxr::convert::open_linked(link);
}
nxr::io::ChunkSource source_with(nxr::io::SubjectWriter& sub, const std::string& path, std::int64_t width, double sfreq, double t0, std::vector<std::int32_t> rows,
                                 const std::optional<std::vector<std::pair<double, double>>>& bad, std::shared_ptr<const nxr::io::LinkedBlocks> linked,
                                 nxr::io::ChunkSource::Reading reading = nxr::io::ChunkSource::Reading::samples) {
  return nxr::io::ChunkSource(sub.store(), path, width, sfreq, t0, std::move(rows), bad, std::move(linked), reading);
}
}  // namespace

nxr::io::Span span_of(const nxr::io::Row& field, std::int64_t n_samples, double sfreq, double t0, const std::optional<std::string>& chunks,
                      const std::optional<double>& start, const std::optional<double>& stop, int level) {
  return span_with(nxr::io::chunk_width(field), n_samples, sfreq, t0, chunks, start, stop, level);
}

nxr::io::Span span_of(const task::Node& field, std::int64_t n_samples, double sfreq, double t0, const std::optional<std::string>& chunks,
                      const std::optional<double>& start, const std::optional<double>& stop, int level) {
  return span_with(nxr::io::chunk_width(field.fact("chunk_shape_json")), n_samples, sfreq, t0, chunks, start, stop, level);
}

nxr::io::Span sample_span(const nxr::io::ChunkSource& src, std::int64_t start, std::int64_t stop) {
  const std::int64_t n = src.n_samples();
  if (start < 0 || stop < start || stop > n)
    throw nxr::io::Error(nxr::io::code::invalid_argument, "the samples [" + std::to_string(start) + ", " + std::to_string(stop) + ") are not within the field's " + std::to_string(n) + " samples");
  nxr::io::Span s{start, stop, "samples [" + std::to_string(start) + ", " + std::to_string(stop) + ")"};
  return nxr::io::with_overlap(s, 0, 0, n, src.width());   // no overlap: the chunks the samples lie in
}

nxr::io::ChunkSource source_of(nxr::io::SubjectWriter& sub, const nxr::io::Row& field, double sfreq, double t0, std::vector<std::int32_t> rows,
                               const std::optional<std::vector<std::pair<double, double>>>& bad, nxr::io::Projectors projectors) {
  const auto p = nxr::io::opt_text(field, "producer_json");
  nxr::io::ChunkSource src = source_with(sub, nxr::io::text(field, "path"), nxr::io::chunk_width(field), sfreq, t0, std::move(rows), bad, p ? link_of(nxr::io::Json::parse(*p, nullptr, false)) : nullptr);
  nxr::io::ProjectionOf pr = nxr::io::task::Subject::of(sub).projection_of(field, projectors);
  src.project(std::move(pr.projection), std::move(pr.record));
  return src;
}

nxr::io::ChunkSource shape_source_of(nxr::io::SubjectWriter& sub, const nxr::io::Row& field, double sfreq, double t0, const std::optional<std::vector<std::pair<double, double>>>& bad) {
  const auto p = nxr::io::opt_text(field, "producer_json");
  return source_with(sub, nxr::io::text(field, "path"), nxr::io::chunk_width(field), sfreq, t0, {}, bad, p ? link_of(nxr::io::Json::parse(*p, nullptr, false)) : nullptr, nxr::io::ChunkSource::Reading::shape);
}

nxr::io::ChunkSource source_of(nxr::io::SubjectWriter& sub, const task::Node& field, double sfreq, double t0, std::vector<std::int32_t> rows,
                               const std::optional<std::vector<std::pair<double, double>>>& bad, nxr::io::Projectors projectors) {
  nxr::io::ChunkSource src = source_with(sub, field.path.value_or(std::string()), nxr::io::chunk_width(field.fact("chunk_shape_json")), sfreq, t0, std::move(rows), bad, link_of(field.producer));
  if (auto pr = nxr::io::task::Subject::of(sub).projection_of(field, projectors)) src.project(std::move(pr->projection), std::move(pr->record));
  return src;
}

ChunkSpectraRegion chunk_spectra_region(const nxr::io::Store& store, const std::string& path, const nxr::io::Json& pr, const nxr::io::Json& region,
                                        const std::optional<nxr::io::Span>& span, const std::string& who) {
  using nxr::io::Error;
  namespace code = nxr::io::code;
  const nxr::io::ArrayReader ar = nxr::io::ArrayReader::open(store, path);
  const std::vector<std::int64_t> full = ar.shape();
  if (ar.dtype() != nxr::io::DType::Float32 || full.size() != 4 || full[3] != 2 || !pr.is_object() || !pr.contains("chunks") || !pr.contains("first_bin") || !pr.contains("sfreq") ||
      !pr.contains("transform_samples"))
    throw Error(code::invalid_argument, who + ": a region is read of a stored chunk spectrum ([chunks x bins x cells x 2] float32 with its chunks and bins recorded)");
  std::int64_t c0 = 0, c1 = full[0];
  if (region.value("chunks", std::string()) == "run") {
    if (!span) throw Error(code::invalid_argument, who + ": region chunks `run` needs a run over a span");
    c0 = -1; c1 = -1;
    for (std::size_t k = 0; k < pr["chunks"].size(); ++k) {
      const std::int64_t f = pr["chunks"][k].value("first", std::int64_t(0));
      if (f >= span->s0 && f < span->s1) { if (c0 < 0) c0 = static_cast<std::int64_t>(k); c1 = static_cast<std::int64_t>(k) + 1; }
    }
    if (c0 < 0) throw Error(code::no_such_row, who + ": the stored chunk spectrum holds no chunk of the run's span");
  }
  const std::int64_t first = pr["first_bin"].get<std::int64_t>(), N = pr["transform_samples"].get<std::int64_t>();
  const double fs = pr["sfreq"].get<double>();
  std::int64_t k0 = 0, k1 = full[1];
  if (const nxr::io::Json fspan = region.value("frequency_span", nxr::io::Json()); fspan.is_array() && fspan.size() == 2) {
    const auto [a0, count] = nxr::spectral::rfftBinsIn(fspan[0].get<double>(), fspan[1].get<double>(), fs, N);   // the first bin and the COUNT of bins in the span
    const std::int64_t a1 = a0 + count;
    if (a0 < first || a1 > first + full[1])
      throw Error(code::invalid_argument, who + ": the stored chunk spectrum holds bins " + std::to_string(first) + " to " + std::to_string(first + full[1]) + ", not the " + fspan.dump() +
                                              " Hz asked (store it at full resolution: the pipeline rfft's default)");
    k0 = a0 - first; k1 = a1 - first;
  }
  ChunkSpectraRegion out;
  const std::vector<std::uint8_t> bytes = ar.read({c0, k0, 0, 0}, {c1, k1, full[2], 2});
  out.values.resize(bytes.size() / sizeof(float));
  std::memcpy(out.values.data(), bytes.data(), bytes.size());
  out.shape = {c1 - c0, k1 - k0, full[2], 2};
  out.first_chunk = c0; out.end_chunk = c1;
  out.producer = pr;
  out.producer["first_bin"] = first + k0; out.producer["bins"] = k1 - k0;
  nxr::io::Json ch = nxr::io::Json::array();
  for (std::int64_t k = c0; k < c1; ++k) ch.push_back(pr["chunks"][static_cast<std::size_t>(k)]);
  out.producer["chunks"] = ch;
  out.producer["region"] = nxr::io::Json{{"chunks", nxr::io::Json::array({c0, c1})}, {"bins", nxr::io::Json::array({first + k0, first + k1})}, {"of", nxr::io::Json::array({full[0], full[1]})}};
  return out;
}

}  // namespace nxr::pipelines
