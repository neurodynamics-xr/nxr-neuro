// nxr::spectral over pocketfft (deps/pocketfft). Single-threaded: no pthreads, so it is safe in the wasm and N-API builds.
#define POCKETFFT_NO_MULTITHREADING
#include "nxr/signal/fourier.h"
#include "nxr/signal/chunk_transform.h"
#include "../deps/pocketfft/pocketfft_hdronly.h"
#include <cmath>
#include <stdexcept>
#include <string>
#include <algorithm>

namespace nxr::spectral {
namespace {

pocketfft::stride_t rowMajorStrides(const Shape& shape, std::size_t elemBytes) {
    pocketfft::stride_t s(shape.size());
    std::ptrdiff_t acc = static_cast<std::ptrdiff_t>(elemBytes);
    for (std::size_t i = shape.size(); i-- > 0;) { s[i] = acc; acc *= static_cast<std::ptrdiff_t>(shape[i]); }
    return s;
}

void checkAxis(const Shape& shape, std::size_t axis, const char* who) {
    if (shape.empty() || axis >= shape.size()) throw std::invalid_argument(std::string(who) + ": axis out of range");
}

double scale(Norm norm, std::size_t n, bool forward) {
    if (n == 0) return 1.0;
    switch (norm) {
        case Norm::Backward: return forward ? 1.0 : 1.0 / static_cast<double>(n);
        case Norm::Ortho:    return 1.0 / std::sqrt(static_cast<double>(n));
        case Norm::Forward:  return forward ? 1.0 / static_cast<double>(n) : 1.0;
    }
    return 1.0;
}

std::size_t total(const Shape& s) { std::size_t p = 1; for (auto v : s) p *= v; return p; }

}  // namespace

void c2c(const cd* in, cd* out, const Shape& shape, std::size_t axis, bool forward, Norm norm) {
    checkAxis(shape, axis, "fft::c2c");
    if (total(shape) == 0) return;
    const auto st = rowMajorStrides(shape, sizeof(cd));
    pocketfft::c2c(shape, st, st, pocketfft::shape_t{axis}, forward, in, out, scale(norm, shape[axis], forward));
}

void r2c(const double* in, cd* out, const Shape& shape, std::size_t axis, Norm norm) {
    checkAxis(shape, axis, "fft::r2c");
    if (total(shape) == 0) return;
    Shape so = shape; so[axis] = shape[axis] / 2 + 1;
    pocketfft::r2c(shape, rowMajorStrides(shape, sizeof(double)), rowMajorStrides(so, sizeof(cd)), axis, true, in, out,
                   scale(norm, shape[axis], true));
}

void c2r(const cd* in, double* out, const Shape& shape, std::size_t axis, Norm norm) {
    checkAxis(shape, axis, "fft::c2r");
    if (total(shape) == 0) return;
    Shape si = shape; si[axis] = shape[axis] / 2 + 1;
    pocketfft::c2r(shape, rowMajorStrides(si, sizeof(cd)), rowMajorStrides(shape, sizeof(double)), axis, false, in, out,
                   scale(norm, shape[axis], false));
}

Eigen::VectorXd fftfreq(std::size_t n, double d) {
    Eigen::VectorXd f(static_cast<Eigen::Index>(n));
    const double v = 1.0 / (static_cast<double>(n) * d);
    const std::size_t half = (n - 1) / 2 + 1;   // numpy: N = (n-1)//2 + 1 non-negative bins
    for (std::size_t i = 0; i < n; ++i)
        f(static_cast<Eigen::Index>(i)) = (i < half ? static_cast<double>(i) : static_cast<double>(i) - static_cast<double>(n)) * v;
    return f;
}

Eigen::VectorXd fftshift(const Eigen::VectorXd& x) {
    const std::size_t n = static_cast<std::size_t>(x.size()), neg = n / 2;   // the last n/2 elements (the negative bins) come first
    Eigen::VectorXd out(x.size());
    for (std::size_t k = 0; k < n; ++k) out[static_cast<Eigen::Index>(k)] = x[static_cast<Eigen::Index>((k + n - neg) % n)];
    return out;
}

Eigen::VectorXd rfftfreq(std::size_t n, double d) {
    const std::size_t m = n / 2 + 1;
    Eigen::VectorXd f(static_cast<Eigen::Index>(m));
    const double v = 1.0 / (static_cast<double>(n) * d);
    for (std::size_t i = 0; i < m; ++i) f(static_cast<Eigen::Index>(i)) = static_cast<double>(i) * v;
    return f;
}

std::size_t next_fast_len(std::size_t n, bool real) {
    if (n <= 6) return n == 0 ? 1 : n;
    const std::size_t primes[] = {2, 3, 5, 7, 11};
    const std::size_t np = real ? 3 : 5;
    for (std::size_t m = n;; ++m) {
        std::size_t r = m;
        for (std::size_t i = 0; i < np; ++i) while (r % primes[i] == 0) r /= primes[i];
        if (r == 1) return m;
    }
}

// Column-major [n x m] = row-major {m, n}; the transform axis is the last. axis 1 transforms the rows: the transpose is the same array read the other way.
namespace {
void checkAxis(int axis, const char* who) { if (axis != 0 && axis != 1) throw std::invalid_argument(std::string("fft::") + who + ": axis is 0 (down the columns) or 1 (along the rows)"); }

Eigen::MatrixXcd c2cMatrix(const Eigen::MatrixXcd& x, int axis, bool forward, Norm norm) {
    if (axis == 1) return c2cMatrix(Eigen::MatrixXcd(x.transpose()), 0, forward, norm).transpose();
    Eigen::MatrixXcd y(x.rows(), x.cols());
    if (x.size()) c2c(x.data(), y.data(), {static_cast<std::size_t>(x.cols()), static_cast<std::size_t>(x.rows())}, 1, forward, norm);
    return y;
}
}  // namespace

std::pair<std::int64_t, std::int64_t> rfftBinsIn(double lo, double hi, double fs, std::int64_t n) {
  if (!(lo >= 0) || !(hi > lo) || !(fs > 0) || n < 1) throw std::invalid_argument("rfftBinsIn: a span [lo, hi) with 0 <= lo < hi, a positive rate and length");
  const double df = fs / static_cast<double>(n);
  const std::int64_t first = static_cast<std::int64_t>(std::ceil(lo / df - 1e-9));
  const std::int64_t end = std::min<std::int64_t>(n / 2 + 1, static_cast<std::int64_t>(std::ceil(hi / df - 1e-9)));
  if (end - first < 1) throw std::invalid_argument("rfftBinsIn: the frequency span holds no bin (spacing " + std::to_string(df) + " Hz)");
  return {first, end - first};
}

Eigen::MatrixXd padReflect(const Eigen::MatrixXd& x, std::int64_t before, std::int64_t after) {
  if (before < 0 || after < 0) throw std::invalid_argument("padReflect: a side is negative");
  const std::int64_t n = x.cols();
  if (before == 0 && after == 0) return x;
  if (n < 2) throw std::invalid_argument("padReflect: a reflection needs at least two samples, the row holds " + std::to_string(n));
  const std::int64_t period = 2 * (n - 1);
  Eigen::MatrixXd out(x.rows(), before + n + after);
  for (std::int64_t j = 0; j < out.cols(); ++j) {
    std::int64_t m = (j - before) % period;
    if (m < 0) m += period;
    out.col(j) = x.col(m < n ? m : period - m);
  }
  return out;
}

Eigen::MatrixXcd rfft(const Eigen::MatrixXd& x, int axis, Norm norm) {
    checkAxis(axis, "rfft");
    if (axis == 1) return rfft(Eigen::MatrixXd(x.transpose()), 0, norm).transpose();
    const std::size_t n = static_cast<std::size_t>(x.rows()), m = static_cast<std::size_t>(x.cols());
    Eigen::MatrixXcd X(static_cast<Eigen::Index>(rfftBins(n)), x.cols());
    if (n && m) r2c(x.data(), X.data(), {m, n}, 1, norm);
    return X;
}

Eigen::MatrixXd irfft(const Eigen::MatrixXcd& X, std::size_t n, int axis, Norm norm) {
    checkAxis(axis, "irfft");
    if (axis == 1) return irfft(Eigen::MatrixXcd(X.transpose()), n, 0, norm).transpose();
    if (static_cast<std::size_t>(X.rows()) != rfftBins(n)) throw std::invalid_argument("fft::irfft: the transformed axis must hold n/2 + 1 bins");
    Eigen::MatrixXd x(static_cast<Eigen::Index>(n), X.cols());
    if (n && X.cols()) c2r(X.data(), x.data(), {static_cast<std::size_t>(X.cols()), n}, 1, norm);
    return x;
}

Eigen::MatrixXcd fft(const Eigen::MatrixXcd& x, int axis, Norm norm) { checkAxis(axis, "fft"); return c2cMatrix(x, axis, true, norm); }
Eigen::MatrixXcd ifft(const Eigen::MatrixXcd& X, int axis, Norm norm) { checkAxis(axis, "ifft"); return c2cMatrix(X, axis, false, norm); }

Eigen::MatrixXcd bandSignal(const Eigen::MatrixXcd& X, std::int64_t firstBin, const Eigen::VectorXd& gain, std::int64_t transform, std::int64_t overlap, std::int64_t samples,
                            bool analytic) {
  const std::int64_t B = X.rows(), R = X.cols(), nyquist = transform / 2;
  if (gain.size() != B) throw std::invalid_argument("bandSignal: the gain has " + std::to_string(gain.size()) + " values, the stored bins are " + std::to_string(B));
  if (firstBin < 0 || firstBin + B > nyquist + 1) throw std::invalid_argument("bandSignal: bins " + std::to_string(firstBin) + " to " + std::to_string(firstBin + B) + " pass the Nyquist bin " + std::to_string(nyquist));
  if (overlap < 0 || samples < 0 || overlap + samples > transform) throw std::invalid_argument("bandSignal: the chunk's samples after its overlap pass the transform");
  Eigen::MatrixXcd full = Eigen::MatrixXcd::Zero(transform, R);   // one-sided: DC and Nyquist once, every other bin twice (the analytic signal)
  for (std::int64_t b = 0; b < B; ++b) {
    const std::int64_t k = firstBin + b;
    if (gain(b) == 0.0) continue;
    const double w = (k == 0 || (transform % 2 == 0 && k == nyquist)) ? 1.0 : 2.0;
    full.row(k) = X.row(b) * (w * gain(b));
  }
  const Eigen::MatrixXcd z = ifft(full, 0);                              // [transform x rows], numpy's 1/n
  Eigen::MatrixXcd out = z.block(overlap, 0, samples, R).transpose();    // [rows x samples]
  if (!analytic) out = out.real().cast<std::complex<double>>();
  return out;
}

Eigen::MatrixXcd chunkTransform(const Eigen::MatrixXd& present, std::int64_t takenLeft, std::int64_t own, std::int64_t overlap, std::int64_t transform) {
  if (transform < overlap + own) throw std::invalid_argument("the transform (" + std::to_string(transform) + " samples) does not hold the overlap and the chunk (" + std::to_string(own) + ")");
  const std::int64_t takenRight = present.cols() - takenLeft - own;
  if (takenLeft < 0 || takenRight < 0 || takenLeft > overlap || takenRight > transform - overlap - own) throw std::invalid_argument("chunkTransform: the samples given do not fit the overlap and the transform");
  return rfft(padReflect(present, overlap - takenLeft, transform - overlap - own - takenRight), 1);
}

}  // namespace nxr::spectral
