// nxr::signal on the INTRINSIC complex of a sphere (IntrinsicSurface of an icosphere whose vertices are jittered, so edges flip):
//   d1·d0 = 0; ⋆1 ≥ 0 (Delaunay); an unflipped edge's direction at each end is the mesh edge's (the signposts embedded through the input's edges);
//   flat of a GRADIENT field ∇f (f = z, its tangential part) ≈ d0 f, the exact edge differences (the field integrated along each edge);
//   sharp(flat(J)) ≈ J for smooth tangent fields (a gradient and a rotation n × ẑ), away from nothing (a closed sphere);
//   area2form / vertexDensity: a constant density integrates to the area and comes back constant;
//   on an OPEN grid: flat and sharp exact for a constant field at every edge and vertex, the boundary included.
#include <cmath>
#include <iostream>
#include <complex>
#include <random>

#include <Eigen/Eigenvalues>

#include "mesh_helpers.h"
#include "nxr/geometry/intrinsic_surface.h"
#include "nxr/selection/measures.h"
#include "nxr/spectral/surface/intrinsic_forms.h"
#include "nxr/geometry/dirac.h"
#include "nxr/geometry/eigen.h"

static int failures = 0;
#define EXPECT(cond, msg) do { if (cond) std::cout << "  [PASS] " << msg << "\n"; else { std::cout << "  [FAIL] " << msg << "\n"; ++failures; } } while (0)

int main() {
    std::cout << "test_intrinsic_forms\n";
    std::vector<double> V; std::vector<int32_t> F;
    icosphere(4, V, F, 1.0);
    std::mt19937 rng(5); std::normal_distribution<double> nd(0, 0.15);
    const int nV = static_cast<int>(V.size() / 3);
    // jitter along the sphere (tangentially, then back onto it): thin and obtuse triangles, so the construction flips edges
    for (int v = 0; v < nV; ++v) {
        Eigen::Vector3d p(V[3 * v], V[3 * v + 1], V[3 * v + 2]);
        p += Eigen::Vector3d(nd(rng), nd(rng), nd(rng)) * 0.06;
        p.normalize();
        for (int k = 0; k < 3; ++k) V[3 * v + k] = p(k);
    }
    nxr::geometry::IntrinsicSurface m(V.data(), nV, F.data(), static_cast<int>(F.size() / 3));
    const nxr::spectral::IntrinsicComplex c = nxr::spectral::intrinsicComplex(nxr::geometry::surfaceArrays(V.data(), nV, F.data(), static_cast<int>(F.size() / 3)));
    std::printf("  %d vertices, %d edges, %d faces; %d flips\n", c.nV, c.nE, c.nF, m.record().flips);
    EXPECT(m.record().flips > 0, "the jittered sphere needed flips");
    EXPECT(Eigen::SparseMatrix<double>(c.d1 * c.d0).norm() == 0.0, "d1 d0 = 0");
    EXPECT(c.star1.minCoeff() >= -1e-9, "every cotan weight >= 0 (Delaunay)");
    {
        double worst0 = 0, worst1 = 0; int n = 0;
        for (int e = 0; e < c.nE; ++e) {
            const int a = c.edges[2 * e], b = c.edges[2 * e + 1];
            Eigen::Vector3d ch = c.positions.row(b) - c.positions.row(a);
            if (std::abs(ch.norm() - c.length(e)) > 1e-6 * c.length(e)) continue;   // a flipped edge: its chord is not its path
            const Eigen::Vector3d na = c.normals.row(a), nb = c.normals.row(b);
            const Eigen::Vector3d ca = (ch - ch.dot(na) * na).normalized(), cb = (ch - ch.dot(nb) * nb).normalized();
            worst0 = std::max(worst0, 1 - nxr::spectral::tangentAt(c, e, false).dot(ca));
            worst1 = std::max(worst1, 1 - nxr::spectral::tangentAt(c, e, true).dot(cb));
            ++n;
        }
        EXPECT(worst0 < 1e-4 && worst1 < 1e-4, "an unflipped edge's direction at each end is the mesh edge's (" << n << " edges; worst 1 - cos " << std::max(worst0, worst1) << ")");
    }
    // fields: f = z; its tangential gradient; a rotation about z (n × ẑ)
    Eigen::VectorXd f(nV);
    Eigen::MatrixXd G(3 * nV, 1), R(3 * nV, 1);
    for (int v = 0; v < nV; ++v) {
        const Eigen::Vector3d n = c.normals.row(v), z(0, 0, 1);
        f(v) = c.positions(v, 2);
        G.middleRows(3 * v, 3) = z - z.dot(n) * n;
        R.middleRows(3 * v, 3) = n.cross(z);
    }
    const Eigen::VectorXd w = nxr::spectral::flat(c, G).col(0), df = c.d0 * f;
    const double eFlat = (w - df).norm() / df.norm();
    EXPECT(eFlat < 0.03, "flat(∇z) = d0 z, the exact edge differences (relative error " << eFlat << ")");
    auto roundTrip = [&](const Eigen::MatrixXd& J) {
        const Eigen::MatrixXd back = nxr::spectral::sharp(c, nxr::spectral::flat(c, J));
        double num = 0, den = 0;
        for (int v = 0; v < nV; ++v) { num += c.star0(v) * (back.middleRows(3 * v, 3) - J.middleRows(3 * v, 3)).squaredNorm(); den += c.star0(v) * J.middleRows(3 * v, 3).squaredNorm(); }
        return std::sqrt(num / den);
    };
    const double eG = roundTrip(G), eR = roundTrip(R);
    EXPECT(eG < 0.02 && eR < 0.02, "sharp(flat(J)) = J for a gradient (" << eG << ") and a rotation (" << eR << ")");
    {   // THE ONE SHARP: the sparse operator, built once, is the map `sharp` applies
        Eigen::MatrixXd oneForms(c.nE, 2);
        oneForms.col(0) = w; oneForms.col(1) = nxr::spectral::flat(c, R).col(0);
        const Eigen::SparseMatrix<double> sharpWeights = nxr::spectral::sharpOperator(c);
        const Eigen::MatrixXd byOperator = sharpWeights * oneForms, bySharp = nxr::spectral::sharp(c, oneForms);
        const double gap = (byOperator - bySharp).cwiseAbs().maxCoeff() / bySharp.cwiseAbs().maxCoeff();
        EXPECT(sharpWeights.rows() == 3 * nV && sharpWeights.cols() == c.nE && gap < 1e-12, "sharpOperator(c) w = sharp(c, w) (relative gap " << gap << ")");
    }
    const Eigen::MatrixXd one = Eigen::MatrixXd::Ones(nV, 1);
    const Eigen::MatrixXd s = nxr::spectral::area2form(c, one), back = nxr::spectral::vertexDensity(c, s);
    EXPECT(std::abs(s.sum() - c.star2.cwiseInverse().sum()) < 1e-9 && (back.array() - 1).abs().maxCoeff() < 1e-12, "a constant density: integrates to the area, comes back constant");
    {   // THE CURRENT DIPOLES: the normal operator is ⋆0 vertexDensity n, the tangential ⋆0 sharp; a unit outward normal current on the closed sphere has moments
        // ⋆0_v n_v (outward: along the position), summing to ~0 (a closed surface's normals); a tangent current's moments are tangent
        const nxr::spectral::CurrentDipoles dip = nxr::spectral::currentDipoles(c);
        const Eigen::MatrixXd normalMoments = dip.normal * s, tangentMoments = dip.tangential * w;
        const Eigen::MatrixXd sharpened = nxr::spectral::sharp(c, w.replicate(1, 1));
        double gapN = 0, gapT = 0, along = 1, tangency = 0;
        Eigen::Vector3d total = Eigen::Vector3d::Zero();
        for (int v = 0; v < nV; ++v) {
            const Eigen::Vector3d n = c.normals.row(v), mN = normalMoments.middleRows(3 * v, 3), mT = tangentMoments.middleRows(3 * v, 3);
            gapN = std::max(gapN, (mN - c.star0(v) * n).norm() / c.star0(v));
            gapT = std::max(gapT, (mT - c.star0(v) * Eigen::Vector3d(sharpened.middleRows(3 * v, 3))).norm() / c.star0(v));
            along = std::min(along, n.dot(c.positions.row(v).normalized()));
            tangency = std::max(tangency, std::abs(mT.dot(n)) / std::max(mT.norm(), 1e-300));
            total += mN;
        }
        EXPECT(dip.normal.rows() == 3 * nV && dip.normal.cols() == c.nF && dip.tangential.cols() == c.nE && gapN < 1e-12 && gapT < 1e-12,
               "currentDipoles: normal = ⋆0 vertexDensity n (gap " << gapN << "), tangential = ⋆0 sharp (gap " << gapT << ")");
        EXPECT(along > 0.99 && total.norm() < 1e-3 * c.star0.sum(), "a unit normal current on the sphere: outward moments (worst cos " << along << "), summing to ~0 (" << total.norm() << ")");
        EXPECT(tangency < 1e-12, "a tangent current's moments are tangent (worst |n . m| / |m| " << tangency << ")");
    }
    // THE WEIGHTED POTENTIAL FITS: a smooth potential's exact edge differences, with large errors on 5 % of the edges weighted down: both fits recover it;
    // weighting every edge alike does not. The modes fit on a smaller sphere whose exact modes (the intrinsic Laplacian's) are solved densely here.
    {
        std::vector<double> V3; std::vector<int32_t> F3;
        icosphere(3, V3, F3, 1.0);
        const int n3 = static_cast<int>(V3.size() / 3);
        for (int v = 0; v < n3; ++v) {
            Eigen::Vector3d p(V3[3 * v], V3[3 * v + 1], V3[3 * v + 2]);
            p += Eigen::Vector3d(nd(rng), nd(rng), nd(rng)) * 0.06; p.normalize();
            for (int k = 0; k < 3; ++k) V3[3 * v + k] = p(k);
        }
        nxr::geometry::IntrinsicSurface m3(V3.data(), n3, F3.data(), static_cast<int>(F3.size() / 3));
        const nxr::spectral::IntrinsicComplex c3 = nxr::spectral::intrinsicComplex(nxr::geometry::surfaceArrays(V3.data(), n3, F3.data(), static_cast<int>(F3.size() / 3)));
        const Eigen::MatrixXd Lap = Eigen::MatrixXd(c3.d0.transpose() * c3.star1.asDiagonal() * c3.d0);
        Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> ges(Lap, Eigen::MatrixXd(c3.star0.asDiagonal()));
        const int K = 40;
        nxr::spectral::Modes md;
        md.P = ges.eigenvectors().middleCols(1, K) / std::sqrt(2.0);          // ψ/√2, the constant left out
        md.X2 = Eigen::MatrixXd::Zero(c3.nF, K);
        md.mu = ges.eigenvalues().segment(1, K).cwiseSqrt();
        md.kind.assign(K, 0);
        Eigen::VectorXd a = Eigen::VectorXd::Zero(K);
        for (int k = 0; k < 12; ++k) a(k) = nd(rng);
        const Eigen::VectorXd f0 = md.P * a;
        Eigen::VectorXd om = c3.d0 * f0, wgt = Eigen::VectorXd::Ones(c3.nE);
        std::uniform_real_distribution<double> ud(0, 1);
        for (int e = 0; e < c3.nE; ++e) if (ud(rng) < 0.05) { om(e) += 3.0 * nd(rng) / 0.15; wgt(e) = 1e-4; }
        auto corr = [&](const Eigen::VectorXd& x) { const Eigen::VectorXd p = x.array() - x.mean(), q = f0.array() - f0.mean(); return p.dot(q) / (p.norm() * q.norm()); };
        const double rMesh = corr(nxr::spectral::weightedPotentialMesh(c3, wgt, om));
        const double rModes = corr(nxr::spectral::weightedPotentialModes(c3, md, std::vector<char>(K, 1), wgt, om));
        const double rEqual = corr(nxr::spectral::weightedPotentialMesh(c3, Eigen::VectorXd::Ones(c3.nE), om));
        std::printf("  weighted fits with 5 %% of edges corrupted and weighted down: mesh r %.5f, modes r %.5f; every edge alike r %.3f\n", rMesh, rModes, rEqual);
        EXPECT(rMesh > 0.9999 && rModes > 0.9999, "the weighted fits recover the potential (mesh " << rMesh << ", modes " << rModes << ")");
        EXPECT(rEqual < 0.99, "weighting every edge alike does not (" << rEqual << ")");
    }
    // patternFields on a small sphere's intrinsic Laplacian modes (solved densely here): a coexact mode's tangent coefficient c gives S = c P_k / μ_k, an
    // exact one's gives A, a normal coefficient gives its density; a normal row of an exact mode is refused
    {
        std::vector<double> V2; std::vector<int32_t> F2;
        icosphere(2, V2, F2, 1.0);
        const int n2 = static_cast<int>(V2.size() / 3);
        nxr::geometry::IntrinsicSurface m2(V2.data(), n2, F2.data(), static_cast<int>(F2.size() / 3));
        const nxr::spectral::IntrinsicComplex c2 = nxr::spectral::intrinsicComplex(nxr::geometry::surfaceArrays(V2.data(), n2, F2.data(), static_cast<int>(F2.size() / 3)));
        const Eigen::MatrixXd Lap = Eigen::MatrixXd(c2.d0.transpose() * c2.star1.asDiagonal() * c2.d0);
        Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> ges(Lap, Eigen::MatrixXd(c2.star0.asDiagonal()));
        const int K = 12;
        nxr::spectral::Modes mp;
        mp.P = ges.eigenvectors().middleCols(1, K) / std::sqrt(2.0);
        mp.mu = ges.eigenvalues().segment(1, K).cwiseSqrt();
        mp.kind.assign(K, 0);
        mp.kind[3] = 2;                                                        // treated as coexact: its 2-form part a density's area form
        mp.X2 = Eigen::MatrixXd::Zero(c2.nF, K);
        mp.X2.col(3) = nxr::spectral::area2form(c2, Eigen::MatrixXd(mp.P.col(5))).col(0);
        const std::complex<double> cA(0.4, -1.2), cB(2.0, 0.5), cN(-0.3, 0.8);
        const auto pf = nxr::spectral::patternFields(c2, mp, {{3, 1}, {7, 1}, {3, 2}}, Eigen::Vector3cd(cA, cB, cN));
        const Eigen::MatrixXd d3 = nxr::spectral::vertexDensity(c2, Eigen::MatrixXd(mp.X2.col(3)));
        const double eS = (pf.S - cA * mp.P.col(3).cast<std::complex<double>>() / mp.mu(3)).norm(), eA = (pf.A - cB * mp.P.col(7).cast<std::complex<double>>() / mp.mu(7)).norm();
        const double eN = (pf.rho - cN * d3.col(0).cast<std::complex<double>>()).norm();
        EXPECT(eS < 1e-12 && eA < 1e-12 && eN < 1e-12, "patternFields: S from a coexact tangent coefficient, A from an exact one, rho from a normal one");
        bool bad = false;
        try { nxr::spectral::patternFields(c2, mp, {{7, 2}}, Eigen::VectorXcd::Ones(1)); } catch (const std::invalid_argument&) { bad = true; }
        EXPECT(bad, "patternFields refuses a normal row of an exact mode");
    }
    {   // the Hodge–Dirac modes read through modesOf: projection and synthesis invert each other on the modes' span, d0 of the exact potential is the
        // exact part, coexactStream is splitPhase's stream, phaseCurrent is |z_tail||z_tip| sin of the phase step; mismatched modes are refused
        std::vector<double> V2; std::vector<int32_t> F2;
        icosphere(2, V2, F2, 1.0);
        const int n2 = static_cast<int>(V2.size() / 3), f2 = static_cast<int>(F2.size() / 3);
        const auto s2 = nxr::geometry::surfaceArrays(V2.data(), n2, F2.data(), f2);
        const auto h = nxr::geometry::hodgedirac::assemble(s2);
        nxr::geometry::HodgeSolveOptions o; o.limit = 30;
        const auto r = nxr::geometry::hodgeDiracModes(h, 40, false, o);
        const nxr::spectral::Modes md = nxr::spectral::modesOf(r, h.nV, h.nE, h.nF);
        const nxr::spectral::IntrinsicComplex c2 = nxr::spectral::intrinsicComplex(s2);
        EXPECT((c2.star1 - h.star1).cwiseAbs().maxCoeff() == 0.0, "the complex's star1 is the pencil's");
        const int K = static_cast<int>(md.mu.size());
        int nEx = 0; for (int k : md.kind) nEx += k == 0;
        EXPECT(K == 30 && md.P.rows() == n2 && md.X2.rows() == c2.nF && nEx > 0 && nEx < K, "modesOf: 30 modes, both kinds, the 0- and 2-form rows");
        Eigen::MatrixXd coef = Eigen::MatrixXd::Zero(K, 2);
        for (int k = 0; k < K; ++k) { coef(k, 0) = nd(rng); coef(k, 1) = nd(rng); }
        const Eigen::MatrixXd w = nxr::spectral::synthesizeOneForm(c2, md, coef);
        const double eRT = (nxr::spectral::projectOneForm(c2, md, w) - coef).cwiseAbs().maxCoeff();
        EXPECT(eRT < 1e-8, "projectOneForm(synthesizeOneForm(c)) = c (" << eRT << ")");
        Eigen::MatrixXd ce = coef;
        for (int k = 0; k < K; ++k) if (md.kind[k] != 0) ce.row(k).setZero();
        const double eP = (c2.d0 * nxr::spectral::exactPotential(md, coef) - nxr::spectral::synthesizeOneForm(c2, md, ce)).cwiseAbs().maxCoeff();
        EXPECT(eP < 1e-10, "d0 exactPotential = the exact part (" << eP << ")");
        const auto sp = nxr::spectral::splitPhase(c2, md, w.col(0));
        EXPECT((nxr::spectral::coexactStream(c2, md, coef).col(0) - sp.stream).cwiseAbs().maxCoeff() < 1e-12, "coexactStream = splitPhase's stream");
        {   // the energies are pointwise: vertexEnergy sums to the ⋆1 energy over the complex; the shares are DERIVED measures of the sums over any member (here the whole complex and one vertex)
            Eigen::VectorXd wr = w.col(0);
            for (int e = 0; e < c2.nE; ++e) wr(e) += 0.05 * nd(rng);                    // a part outside the modes
            const auto sr = nxr::spectral::splitPhase(c2, md, wr);
            Eigen::MatrixXd parts(c2.nE, 4);
            parts << wr, sr.exact, sr.coexact, wr - sr.exact;
            const Eigen::MatrixXd ev = nxr::spectral::vertexEnergy(c2, parts);
            const double E = wr.dot(c2.star1.asDiagonal() * wr), Eex = sr.exact.dot(c2.star1.asDiagonal() * sr.exact), Eco = sr.coexact.dot(c2.star1.asDiagonal() * sr.coexact);
            EXPECT(ev.rows() == n2 && std::abs(ev.col(0).sum() - E) < 1e-10 * E && std::abs(ev.col(1).sum() - Eex) < 1e-10 * E, "vertexEnergy: the vertices' values sum to the ⋆1 energy");
            const auto& reg = nxr::selection::Registry::standard();
            auto over = [&](const Eigen::VectorXd& sums) { return [sums](const std::string& n) { return n == "one_form_energy" ? sums(0) : n == "exact_energy" ? sums(1) : n == "coexact_energy" ? sums(2) : sums(3); }; };
            const Eigen::VectorXd whole = ev.colwise().sum().transpose();
            const double ts = reg.derive("exact_share", over(whole)), rs = reg.derive("coexact_share", over(whole)), res = reg.derive("residual_share", over(whole));
            EXPECT(std::abs(ts - Eex / E) < 1e-12 && std::abs(rs - Eco / E) < 1e-12 && std::abs(ts + rs + res - 1) < 1e-9 && res > 0, "timing, rotation and residual shares derived from the sums");
            double num = 0, den = 0;                                                     // vertex 0's inconsistency over its edges, as splitPhase gave it
            for (int e = 0; e < c2.nE; ++e) if (c2.edges[2 * e] == 0 || c2.edges[2 * e + 1] == 0) { num += c2.star1(e) * std::pow(wr(e) - sr.exact(e), 2); den += c2.star1(e) * wr(e) * wr(e); }
            EXPECT(std::abs(reg.derive("exact_misfit_share", over(ev.row(0).transpose())) - num / den) < 1e-12, "exact_misfit_share on one vertex = the share over its edges");
            EXPECT(std::isnan(reg.derive("exact_share", over(Eigen::VectorXd::Zero(4)))), "no energy: no share (NaN)");
        }
        Eigen::MatrixXcd z(n2, 2);
        for (int v = 0; v < n2; ++v) {
            z(v, 0) = std::polar(1.0 + 0.5 * V2[3 * v + 2], 3.0 * V2[3 * v]);
            z(v, 1) = std::polar(2.0, -V2[3 * v + 1]);
        }
        const Eigen::MatrixXd J = nxr::spectral::phaseCurrent(c2, z);
        double eJ = 0;
        for (int col = 0; col < 2; ++col) {
            const Eigen::VectorXd dphi = nxr::spectral::phaseGradient(c2, Eigen::MatrixXcd(z.col(col))).col(0);
            for (int e = 0; e < c2.nE; ++e) {
                const double want = std::abs(z(c2.edges[2 * e], col)) * std::abs(z(c2.edges[2 * e + 1], col)) * std::sin(dphi(e));
                eJ = std::max(eJ, std::abs(J(e, col) - want));
            }
        }
        EXPECT(J.rows() == c2.nE && J.cols() == 2 && eJ < 1e-12, "phaseCurrent = |z_tail||z_tip| sin(phase step), one column a frame (" << eJ << ")");
        {   // the modes' 1-form parts: made by oneFormParts = the solve's own 1-form block; the readings with the stored (float32) parts = the readings that make them
            const Eigen::MatrixXd X1 = nxr::spectral::oneFormParts(c2, md);
            const Eigen::MatrixXd block = r.eigenvectors.middleRows(h.nV, h.nE);
            const double scale = block.cwiseAbs().maxCoeff();
            EXPECT(X1.rows() == c2.nE && X1.cols() == K && (X1 - block).cwiseAbs().maxCoeff() < 1e-8 * scale, "oneFormParts = the solve's 1-form block (" << (X1 - block).cwiseAbs().maxCoeff() << ")");
            nxr::spectral::Modes stored = md;
            stored.X1 = X1.cast<float>();
            EXPECT(stored.hasOneFormParts() && !md.hasOneFormParts(), "the stored parts are seen");
            const Eigen::MatrixXd w2 = nxr::spectral::synthesizeOneForm(c2, md, coef);
            const double eS = (nxr::spectral::synthesizeOneForm(c2, stored, coef) - w2).cwiseAbs().maxCoeff() / w2.cwiseAbs().maxCoeff();
            const double eC = (nxr::spectral::projectOneForm(c2, stored, w2) - nxr::spectral::projectOneForm(c2, md, w2)).cwiseAbs().maxCoeff() / coef.cwiseAbs().maxCoeff();
            EXPECT(eS < 1e-5 && eC < 1e-5, "projectOneForm and synthesizeOneForm with the stored parts = those that make them (" << eS << ", " << eC << ")");
            stored.X1.conservativeResize(c2.nE - 1, K);
            bool badParts = false;
            try { (void)nxr::spectral::projectOneForm(c2, stored, w2); } catch (const std::invalid_argument&) { badParts = true; }
            EXPECT(badParts, "stored parts of another triangulation are refused");
        }
        bool refused = false;
        try { (void)nxr::spectral::modesOf(nxr::geometry::hodgeDiracModes(h, 40, true, o), h.nV, h.nE, h.nF); } catch (const std::invalid_argument&) { refused = true; }
        EXPECT(refused, "modesOf refuses a both-signs solve (negative mu)");
        std::vector<double> V1; std::vector<int32_t> F1;
        icosphere(1, V1, F1, 1.0);
        const nxr::spectral::IntrinsicComplex c1 = nxr::spectral::intrinsicComplex(nxr::geometry::surfaceArrays(V1.data(), static_cast<int>(V1.size() / 3), F1.data(), static_cast<int>(F1.size() / 3)));
        refused = false;
        try { (void)nxr::spectral::projectOneForm(c1, md, Eigen::MatrixXd::Zero(c1.nE, 1)); } catch (const std::invalid_argument&) { refused = true; }
        EXPECT(refused, "modes of another triangulation are refused");
    }
    {   // an OPEN surface (a flat grid, one boundary loop): every edge's direction at both ends, the boundary edges included, is the mesh edge's,
        // so flat of a constant field is the exact edge difference and sharp recovers it at every vertex, the boundary vertices included
        const int n = 7;
        std::vector<double> P; std::vector<int32_t> T;
        // positions as j * (1 / (n - 1)) (NumPy's linspace), not j / (n - 1): at some rim vertices the input's angle sum then lands one ulp under the
        // intrinsic cone angle, the case where a boundary edge's direction once wrapped round through the exterior
        const double step = 1.0 / (n - 1);
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) { P.push_back(j * step); P.push_back(i * step); P.push_back(0.0); }
        for (int i = 0; i + 1 < n; ++i) for (int j = 0; j + 1 < n; ++j) { const int a = i * n + j, b = a + 1, cc = a + n, d = cc + 1; T.insert(T.end(), {a, b, d, a, d, cc}); }
        const auto sg = nxr::geometry::surfaceArrays(P.data(), n * n, T.data(), static_cast<int>(T.size() / 3));
        const nxr::spectral::IntrinsicComplex g = nxr::spectral::intrinsicComplex(sg);
        {   // the grid's boundary edges face right angles: a raw weight of 0 (or -1e-16); the complex holds the pencil's raised weights, so the coexact
            // parts of the modes are finite (a raw 0 gave inf, then NaN, on one platform)
            const auto hg = nxr::geometry::hodgedirac::assemble(sg);
            EXPECT(hg.star1Clamped > 0 && (g.star1 - hg.star1).cwiseAbs().maxCoeff() == 0.0 && g.star1.minCoeff() > 0, "open grid: the complex's star1 is the pencil's, raised above 0");
        }
        const Eigen::Vector3d u(0.3, -0.7, 0.0);
        Eigen::MatrixXd J(3 * g.nV, 1);
        for (int v = 0; v < g.nV; ++v) J.middleRows(3 * v, 3) = u;
        const Eigen::MatrixXd w = nxr::spectral::flat(g, J);
        double worstFlat = 0;
        for (int e = 0; e < g.nE; ++e) {
            const Eigen::Vector3d ch = g.positions.row(g.edges[2 * e + 1]) - g.positions.row(g.edges[2 * e]);
            worstFlat = std::max(worstFlat, std::abs(w(e, 0) - ch.dot(u)));
        }
        EXPECT(worstFlat < 1e-6, "open grid: flat of a constant field = the edge differences, boundary edges included (worst " << worstFlat << ")");
        const Eigen::MatrixXd back = nxr::spectral::sharp(g, w);
        EXPECT((back - J).cwiseAbs().maxCoeff() < 1e-6, "open grid: sharp recovers the constant field at every vertex, boundary included");
    }
    std::cout << (failures ? "FAIL" : "PASS") << " test_intrinsic_forms (" << failures << " failures)\n";
    return failures ? 1 : 0;
}
