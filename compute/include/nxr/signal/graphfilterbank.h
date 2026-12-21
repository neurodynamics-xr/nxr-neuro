#pragma once
// nxr::spectral::graphfilterbank — spectral filterbanks on a self-adjoint operator (the graph filterbank).
//
// PURE MATHS: gains are functions of an eigenvalue λ; a field is filtered either through the operator's EIGENBASIS (exact:
// coefficients g(λ_k)·⟨φ_k, f⟩_M) or by a CHEBYSHEV series in the PENCIL (L, M) (no eigenvectors). Arrays and operators in,
// arrays out; no file I/O, no mesh. Matches Rheome's @graphfilterbank + +graphtransform and nxr's filters.frames.graph_bank
// (the four Rheome families), and the Studio's / nxr's Meyer dyadic frame (wavelets/dyadicFrame.ts).
// Design note and where the three implementations differ: docs/specs/2026-11-10-filterbanks.md.
//
// A BANK is a list of M members g_m(λ). Its FRAME OPERATOR is S(λ) = Σ_m g_m(λ)²; the frame bounds are A = min S, B = max S, and
// the bank is TIGHT when A = B (then synthesis∘analysis = A·identity). Analysis: W_m = g_m(L) f. Synthesis: f = Σ_m w_m(L) W_m with
// w_m = g_m / S (the canonical DUAL: exact for any bank that covers the spectrum) or w_m = g_m (TIGHT: exact when S = const).
//
// Part 2 (time / continuous-wavelet and joint time–vertex banks) reuses GraphFilterbank, Member, gains/bounds and the Coefficients layout:
// a joint bank is a product of a time GraphFilterbank (gains on FFT bins, nxr::signal) and a graph GraphFilterbank.
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <complex>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "nxr/signal/shapes.h"
#include "nxr/signal/graphtransforms.h"

namespace nxr::spectral::graphfilterbank {

// ── the bank ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

enum class Family {
    MexHat,        // GSPBox's quartic scaling function + Mexican hats tλ·e^(−tλ) at log-spaced t.   Rheome · nxr   (not tight)
    Heat,          // low-pass e^(−tλ) at log-spaced t, coarse → fine (a diffusion scale-space).     Rheome · nxr   (not tight)
    Itersine,      // half-cosine windows, LINEAR in λ, Nf members.                                  Rheome · nxr   (tight in the interior)
    LogItersine,   // itersine windows on the log-wavenumber axis, low- and high-pass completing it. Rheome · nxr   (tight: Σg² = 1)
};
enum class FineLimit { Basis, Usable };   // t_min = 1/λmax (tiles the whole spectrum) or 4.744/λmax (every member responds fully)

/** The spectral range a bank is built on: λmax; [λmin, λmax]; or the whole λ vector (keeps it for exact frame bounds). */
struct Range {
    double lmax = 0;
    double lmin = std::numeric_limits<double>::quiet_NaN();   // NaN: unknown (then λmax / lpFactor is used)
    Eigen::VectorXd lambda;                                   // the exact spectrum; empty unless given
    static Range fromLmax(double lmax);
    static Range fromLimits(double lmin, double lmax);
    static Range fromSpectrum(const Eigen::VectorXd& lambda);   // λmin = smallest λ > λmax·1e-12
};

struct DesignOptions {
    int numFilters = 0;                  // wavelet count; 0 derives it from `voices` (Rheome's NumFilters = [])
    int voices = 3;                      // members per octave when derived (VoicesPerOctave)
    double lpFactor = 20;                // λmin = λmax / lpFactor when λmin is unknown (GSPBox's constant)
    FineLimit fineLimit = FineLimit::Basis;
    std::optional<std::pair<double, double>> scaleLimits;   // (t_min, t_max) overrides the policy above
};

enum class Role { Member, Scaling, Wavelet, Top };

struct Member {
    Role role = Role::Member;
    double scale = std::numeric_limits<double>::quiet_NaN();   // t (Mexican hat / heat); NaN where the family has none
    double lo = std::numeric_limits<double>::quiet_NaN();      // nominal band (Meyer edges); NaN otherwise
    double hi = std::numeric_limits<double>::quiet_NaN();
    double level = std::numeric_limits<double>::quiet_NaN();   // Meyer: the tiling level (Weyl: j)
    graphtransforms::Gain gain;
    std::string shape;                   // the gain library's shape the member IS (nxr/signal/shapes.h), with its parameters; empty where the gain is a
    shapes::Parameters parameters;        // shape on a warped coordinate (itersine, logitersine) or a Meyer band with two edge half-widths
};

struct GraphFilterbank {
    std::string kind;                    // "mexhat" · "heat" · "itersine" · "logitersine" · "meyer"
    std::vector<Member> members;
    double total = std::numeric_limits<double>::quiet_NaN();   // Σ g² where the design makes it constant (1), else NaN
    double lmax = 0;                     // the spectral range the bank was designed on (Meyer: 0 — no range)
    double lmin = std::numeric_limits<double>::quiet_NaN();   // λmin as supplied (NaN: unknown)
    double lpFactor = 20;
    Eigen::VectorXd lambda;              // the exact spectrum when one was given
    double halfWidth = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> edges;           // Meyer
    std::vector<double> halfWidths;      // Meyer: each edge's transition half-width, octaves
    int size() const { return static_cast<int>(members.size()); }
};

/** Rheome's `designbank` on a range: Family::MexHat · Heat · Itersine · LogItersine. Throws on a signed or empty range. */
GraphFilterbank design(Family family, const Range& range, const DesignOptions& options = {});

// The shapes (meyerNu, mexicanHat, mexicanHatReach, meyerBand, heat, mexhat_scale, ...) are the gain library's: nxr/signal/shapes.h.
/** A BANK OF LIBRARY SHAPES: one member a parameter set of the shape `shape` (nxr/signal/shapes.h, real, of one coordinate), its gain that shape there.
 *  One member is a filter (heat at t, the wave at t, the Green's function, a spatial band's Mexican hat); a ladder of times is a bank (heat over the t_j).
 *  Applied as any bank: gwt (one member: the filter; every member: the analysis), igwt (the synthesis), on the stored modes or by the Chebyshev series. */
GraphFilterbank shapeBank(const std::string& shape, const std::vector<shapes::Parameters>& members);
/** The Studio's / nxr's DYADIC (Meyer) frame over ascending edges: scaling [0,e₀], a wavelet per [e_{k−1},e_k], top [e_last,∞); Σ g² = 1. No edge: the one-member bank, the all-pass filter
 *  [0,∞) (a filterbank with one member is a filter). */
GraphFilterbank dyadic(const std::vector<double>& edges, double halfWidth);
/** The same frame with each edge's own transition half-width (octaves): edges closer than two stated half-widths take narrower ones there and the frame
 *  stays tight (the filterbank of a manifold, whose grid levels need not be an octave apart). Refused where two neighbouring transitions overlap. */
GraphFilterbank dyadic(const std::vector<double>& edges, const std::vector<double>& halfWidths);
/** The surface's frame by Weyl's law: edges 4π·2^j / area, j = 0 … levels − 1 (`area` in the units of 1/λ). */
GraphFilterbank weyl(double area, int levels, double halfWidth);
/** A basis Weyl does not fit (the relative Dirac): edges 2^j + ½ on the RANK coordinate (`rankCoordinates`), never on λ. */
GraphFilterbank rank(int levels, double halfWidth);
/** Each mode's pattern index (1-based) among |λ|, counted in groups of `mult` (4: a quaternion quadruplet), in the modes' own order. */
Eigen::VectorXd rankCoordinates(const Eigen::VectorXd& lambdas, int mult = 1);

/** A bank DESCRIBED IN DATA (by a binding, a definition): the family by name and the settings it takes.
 *    "mexhat" · "heat" · "itersine" · "logitersine"  → design(family, range, options)         (range: lmax, or lmin and lmax, or the spectrum lambda)
 *    "meyer"                                          → dyadic(edges, halfWidth)               (edges ascending, in λ)
 *    "weyl"                                           → weyl(area, levels, halfWidth)          (one octave a level: edges 4π·2^j / area)
 *    "rank"                                           → rank(levels, halfWidth)
 *  Every other name is refused, naming the valid ones; a setting the family needs and lacks is refused by the design function. */
struct NamedBank {
    std::string family;
    Range range;                         // mexhat · heat · itersine · logitersine
    DesignOptions options;               // the same four
    std::vector<double> edges;           // meyer
    double area = 0;                     // weyl, in the units of 1/λ
    int levels = 0;                      // weyl · rank
    std::optional<double> halfWidth;     // meyer · weyl · rank: the transition half-width in octaves (no default: refused when one of them lacks it)
};
GraphFilterbank graphBank(const NamedBank& spec);
/** "mexhat" | "heat" | "itersine" | "logitersine" → Family; throws naming the valid ones. */
Family familyOf(const std::string& name);

// ── the frame ────────────────────────────────────────────────────────────────────────────────────────────────────────────

/** Every member's gain at each λ → [K × M]. */
Eigen::MatrixXd gains(const GraphFilterbank& bank, const Eigen::VectorXd& lambda);
/** The canonical dual's gains g_m / S → [K × M]; 0 where S ≤ 1e-12·max S (uncovered). */
Eigen::MatrixXd dualGains(const GraphFilterbank& bank, const Eigen::VectorXd& lambda);

struct Bounds {
    double A = 0, B = 0;       // min and max of S(λ) = Σ g²
    double tightness = 0;      // B / max(A, eps); 1 for a tight frame
    double uncovered = 0;      // fraction of the λ with S ≈ 0
};
/** Frame bounds on `lambda` (the spectrum the transform will see). */
Bounds framebounds(const GraphFilterbank& bank, const Eigen::VectorXd& lambda);
/** Frame bounds on the bank's own spectrum if it has one, else on 512 points of [0, λmax] (the continuum's, not the transform's). */
Bounds framebounds(const GraphFilterbank& bank);
/** |B/A − 1| ≤ tol (Rheome's isframetight, tol 1e-6). */
bool isframetight(const GraphFilterbank& bank, double tol = 1e-6);

// ── the frame arithmetic every bank shares (graph, time, joint, domain): a bank's member gains on a grid of points, one row a point, one column a member ───────
/** The canonical dual's gains g_m / S, S(row) = Σ_m g_m(row)²; the rows where S ≤ 1e-12 · (the largest S) are uncovered and take 0. THE one dual: the graph, time and domain banks call it. */
Eigen::MatrixXd dualOfGains(const Eigen::MatrixXd& gainsOnPoints);
/** The floor of the dual on a frame operator laid out as any array: a point whose S is above it is covered, 1e-12 · max S. THE one floor (the joint bank's plane uses it, point by point). */
double dualFloor(const Eigen::MatrixXd& frameOperatorOnPoints);
/** The frame bounds of a frame operator S laid out as an array: A = min S, B = max S over the points `counted` (all when `counted` is empty; an array of S's shape otherwise), tightness B / max(A, eps),
 *  and the fraction of those points with S ≤ `uncoveredAbsolute` + `uncoveredRelative` · B. THE one bounds arithmetic: the graph, time and joint banks give it their S and the points that do not count. */
Bounds boundsOfFrameOperator(const Eigen::MatrixXd& frameOperatorOnPoints, const Eigen::Array<bool, Eigen::Dynamic, Eigen::Dynamic>& counted, double uncoveredAbsolute, double uncoveredRelative);
/** |B/A − 1| ≤ tol on a bank's bounds (the test of isframetight, one place for every bank). */
bool isTight(const Bounds& bounds, double tolerance);

/** Member descriptors (Rheome: scales, widths = √(2t), centerWavenumbers, MassLost, Usable). NaN where a family has none. */
Eigen::VectorXd scales(const GraphFilterbank& bank);
Eigen::VectorXd widths(const GraphFilterbank& bank);
Eigen::VectorXd centerWavenumbers(const GraphFilterbank& bank);   // gain-weighted centroid of √λ over [λmin, λmax], 512 points
/** Fraction of each member's spectral mass beyond λmax (the coi analogue): mexhat (1+u)e^(−u), u = tλmax; heat e^(−u); itersine 0. */
Eigen::VectorXd massLost(const GraphFilterbank& bank);
inline bool usable(double massLost) { return massLost <= 0.05; }
/** Each member's COVERAGE by modes solved up to `solvedTop` (often truncated): the fraction of its gain energy, the integral of g² over [0, top] (on a surface
 *  Weyl's density is uniform in λ), that lies within [0, solvedTop]. 1: the eigen route stands for the member exactly; less: it needs the Chebyshev series
 *  (or more modes). Integrated over the member's support (Meyer: its edges widened by their half-widths; other families: [0, top]). */
std::vector<double> coverage(const GraphFilterbank& bank, double top, double solvedTop);

// ── coefficients and synthesis weights (the transforms are gwt / igwt: nxr/spectral_geometry/graphwavelet.h) ──

/** One [n × nT] block per member. Trailing time/trial columns pass through untouched. */
using Coefficients = std::vector<Eigen::MatrixXd>;
using CoefficientsC = std::vector<Eigen::MatrixXcd>;
/** Synthesis weights: the canonical Dual g/S (exact wherever the bank covers) or the Tight g (the frame operator: A·f). */
enum class Synthesis { Dual, Tight };

// A bank on an operator's spectrum without solving it: graphtransforms::ChebyshevOperator(L, mass, 0, order) estimates λmax (Lanczos); design(family, Range::fromLmax(transform.lmax())).

// THE ENERGIES (scaleEnergy, memberEnergy, bandMoments, bandPower) are measurements: nxr/signal/band_energy.h.

}  // namespace nxr::spectral::graphfilterbank
