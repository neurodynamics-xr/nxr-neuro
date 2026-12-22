#pragma once
// nxr::spectral::filters — standard temporal filters of sensor recordings, STREAMING: a state fed chunk after chunk.
//
// PURE MATHS (arrays in, arrays out; the transform is nxr::signal). No file I/O.
//
// THE VERBS (MATLAB Signal Processing Toolbox names; `notch` for line noise):
//     lowpass   remove everything above an edge            highpass  remove everything below an edge
//     bandpass  keep one band                              bandstop  remove one band
//     notch     remove line noise at a frequency and its harmonics
// Each takes [channels x samples] and the options of a named reference. Every filter is ZERO PHASE and has no delay: the output sample n is the input sample n filtered.
//
// THE NAMED OPTION SET (the reference whose OUTPUT it reproduces):
//   brainstormFilterOptions(sfreq)  Brainstorm's filters (process_bandpass / process_notch / process_bandstop):
//       lowpass · highpass · bandpass   an even-order linear-phase FIR, Kaiser window, designed with kaiserord + fir1: ripple 1e-3 (60 dB stopband attenuation), the
//                                       transition band 0.5 Hz (1 Hz when the high-pass edge is above 5 Hz; 1 Hz for a low-pass alone), the delay (order/2) compensated;
//                                       the record's mean is removed before filtering and added back only when the filter has no high-pass part; the two ends of the record are
//                                       padded with the mean of its first / last K samples, K = the "99 % energy" duration of the impulse response (the transient).
//       notch                           the 2nd-order IIR notch of Mitra and Kuo with the given 3-dB bandwidth (default 1 Hz), forward and backward (filtfilt: zero phase),
//                                       one frequency after the other.
//       bandstop                        Butterworth (4th order: butter(4, [lower upper]/(fs/2), 'stop')), forward and backward, MATLAB filtfilt's ends.
//     IIR ends = MATLAB's filtfilt: the signal extended by an odd reflection of 3 x (the filter length - 1) samples, the filter started from its steady state.
// (MNE-Python's filter_data option set: not done.)
//
// WINDOWS ARE THE CALLER'S. `filter` takes one window of a record with its overlap and returns the window's own samples: a caller that streams a recording (the chunk service, the
// `spectral.filter` node) hands it each chunk with design.lookBehind samples before and design.lookAhead after (or the record's end), and the output is the whole record's there, for any
// chunk size; a whole array in memory is one window (`lowpass` ... `notch`). Stateless: windows in any order.
//   FIR  look-behind = look-ahead = order/2: the whole-record filter to rounding (~1e-12).
//   IIR  forward-backward filters have an infinite impulse response, so the overlap is the sum over the stages of the length after which the impulse response has decayed to
//        `tolerance` (relative to its L1 norm; default 1e-15); each stage starts from its steady state at the window's start. The whole-record filter to ~`tolerance` x the
//        signal's variation; at the record's ends it is exact.
// Brainstorm's mean removal needs the RECORD's channel means: the caller passes them (a measurement over the record's span; the whole-array verbs take the array's own means).
#include <Eigen/Dense>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace nxr::spectral::filters {

enum class Kind { Lowpass, Highpass, Bandpass, Bandstop, Notch };
enum class Method { Fir, Iir };
enum class Edge { MeanOfTransient, Zeros };   // FIR: the two ends of the record are padded with the mean of the first / last K samples (Brainstorm) · nothing
/** FIR: how the transition bands are set when `transitionBandwidth` is not stated.
 *  Brainstorm      the current release's rule: 0.5 Hz (1 Hz when the high-pass edge is above 5 Hz; 1 Hz for a low-pass alone), the same width at both edges.
 *  Brainstorm2018  the rule of Brainstorm's release of 2018-10-12 (bst_bandpass_hfilter of that release, the version the MEG fingerprinting paper used): the high-pass stop edge at
 *                  0.5 x the edge (0.85 x when the edge is above 5 Hz), the low-pass stop edge at 1.15 x the edge (1.05 x for a low-pass alone); kaiserord on the narrower transition,
 *                  the cut-offs at the transitions' midpoints. With it the release pads the record's ends with zeros (Edge::Zeros) after removing its mean. */
enum class TransitionRule { Brainstorm, Brainstorm2018 };

struct FilterOptions {
    Kind kind = Kind::Bandpass;
    double sfreq = 1.0;                       // Hz
    double lowerEdge = 0;                     // Hz: highpass edge · bandpass lower passband edge · bandstop lower stopband edge
    double upperEdge = 0;                     // Hz: lowpass edge · bandpass upper passband edge · bandstop upper stopband edge
    std::vector<double> frequencies;          // notch: the line frequency and its harmonics, Hz
    std::optional<Method> method;             // unset: the reference's (FIR, but IIR for bandstop and notch)
    // ---- FIR
    double ripple = 1e-3;                     // Kaiser: the passband and stopband deviation (linear); the stopband attenuation is -20 log10(ripple) = 60 dB  (Brainstorm "relax": 1e-2)
    std::optional<double> transitionBandwidth;    // Hz, each transition band (the lower edge's with Firwin); unset: the reference's rule
    TransitionRule transitionRule = TransitionRule::Brainstorm;   // the reference's rule when `transitionBandwidth` is unset
    Edge edge = Edge::MeanOfTransient;
    double transientEnergy = 0.99;            // MeanOfTransient: K = the shortest one-sided impulse response holding this fraction of its energy
    std::optional<std::size_t> transientSamples;    // MeanOfTransient: K stated (samples), instead of the energy rule (Brainstorm's own rule for K is not published: ours agrees to within 1 sample)
    bool removeMean = true;                   // subtract the record's mean before filtering; added back only when the filter has no high-pass part (Brainstorm)
    // ---- IIR
    std::optional<double> notchBandwidth;     // Hz: Brainstorm the 3-dB bandwidth of each notch (default 1 Hz) · MNE the width of each stop band (default f / 200)
    int bandstopOrder = 4;                    // Butterworth prototype order N (the filter has 2N poles) (Brainstorm: fieldtrip's 'but', N = 4)
    double tolerance = 1e-15;                 // chunked IIR: the impulse response's decayed tail, relative to its L1 norm, that the look-behind / look-ahead may leave out
    std::size_t maxMargin = std::size_t(1) << 22;     // chunked IIR: the longest look-behind / look-ahead allowed (samples)
};

/** Brainstorm's filters as documented (see the top of this file). Set `kind`, the edges (or `frequencies`) afterwards, or use the verbs. */
FilterOptions brainstormFilterOptions(double sfreq);

struct Section { double b0, b1, b2, a1, a2; };          // one biquad, direct form II transposed, a0 = 1

struct Design {
    Method method = Method::Fir;
    Eigen::VectorXd b;                        // FIR: the coefficients (odd length, symmetric)
    std::vector<std::vector<Section>> stages; // IIR: one forward-backward stage per entry (a notch each; one for the band-stop), each a cascade of biquads
    std::size_t transient = 0;                // FIR: K, the one-sided impulse response holding `transientEnergy` of its energy (samples; at least 1)
    std::size_t lookBehind = 0, lookAhead = 0;    // L, R, samples
    double order() const { return method == Method::Fir ? static_cast<double>(b.size() - 1) : 0.0; }
    /** The frequency response at f Hz: FIR complex H (delay compensated: real, linear phase removed); IIR the zero-phase gain |H|^2 (real). */
    std::complex<double> response(double freqHz, double sfreq) const;
};

/** The filter the options describe. Invalid edges (not 0 < edge < Nyquist, lower >= upper, ...) throw std::invalid_argument. */
Design design(const FilterOptions& options);

/** A NOTCH AT A LINE FREQUENCY AND ITS HARMONICS: k `line` for k = 1 .. `harmonics` (-1: every one) while k line < sfreq / 2 - `bandwidth` (each notch's width
 *  inside Nyquist); `harmonics` 0: the line alone. Cost: O(harmonics). */
std::vector<double> notchHarmonics(double line, int harmonics, double sfreq, double bandwidth);

/** THE ZERO-PHASE GAIN of a design on the bins of a frequency line (the spectral form of `filter`): at f_k = origin + k spacing, k < bins, the response's real
 *  part (FIR: the delay-compensated H(f_k); IIR forward-backward: |H(f_k)|^2). A reader multiplies a chunk's bins by it and inverts. Cost: O(bins x taps). */
std::vector<double> gainOnLine(const Design& design, double sfreq, double origin, double spacing, std::int64_t bins);

/** THE PURE FILTER (zero-phase: forward-backward IIR, centred FIR; Brainstorm's process_bandpass / process_notch): one window of a record, `w` [channels x width], whose OWN columns
 *  are [left, left + own); returns those own columns filtered. `atStart` / `atEnd`: the window reaches the record's first / last sample (its ends are padded as the option set says).
 *  With an overlap of design.lookBehind on the left and design.lookAhead on the right (or an end of the record) the own columns are what the whole record gives there (FIR: to rounding of the
 *  FFT; IIR: to the `tolerance` of the design); the overlap is what the calling node declares. STATELESS: windows in any order. `mean`: the record's channel means (read only when
 *  options.removeMean on a FIR design: removed first, restored unless the filter has a high-pass part); empty otherwise.
 *  A whole record in one call is `lowpass` ... `notch` below. */
Eigen::MatrixXd filter(const Eigen::MatrixXd& w, const FilterOptions& options, const Design& design, const Eigen::VectorXd& mean, std::size_t left, std::size_t own, bool atStart, bool atEnd);
/** The same, designing from `options` first (design(options) costs: a node designs once and passes it to the form above). */
Eigen::MatrixXd filter(const Eigen::MatrixXd& w, const FilterOptions& options, const Eigen::VectorXd& mean, std::size_t left, std::size_t own, bool atStart, bool atEnd);

// The whole record in one call (two windows of `filter` at most: the record, then its tail); the record's own channel means are used when options.removeMean.
Eigen::MatrixXd lowpass(const Eigen::MatrixXd& x, double upperEdge, FilterOptions options);
Eigen::MatrixXd highpass(const Eigen::MatrixXd& x, double lowerEdge, FilterOptions options);
Eigen::MatrixXd bandpass(const Eigen::MatrixXd& x, double lowerEdge, double upperEdge, FilterOptions options);
Eigen::MatrixXd bandstop(const Eigen::MatrixXd& x, double lowerEdge, double upperEdge, FilterOptions options);
Eigen::MatrixXd notch(const Eigen::MatrixXd& x, const std::vector<double>& frequencies, FilterOptions options);

/** The Kaiser window of n samples (symmetric, scipy / MATLAB kaiser(n, beta)). */
Eigen::VectorXd kaiser(std::size_t n, double beta);
/** MATLAB kaiserord for a transition of width `transition` Hz at sfreq and a deviation `ripple`: the (not yet even) order and beta. */
std::pair<std::size_t, double> kaiserord(double transitionHz, double sfreq, double ripple);

}  // namespace nxr::spectral::filters
