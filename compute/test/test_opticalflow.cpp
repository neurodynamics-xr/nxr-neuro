// nxr::flow: (1) parity with Rheome (golden: tangent_basis, flow_readout, activation on a tiny irregular sphere);
// (2) Horn–Schunck on a bump rotating on a sphere gives a velocity in the bump's direction;
// (3) the Hodge–Dirac reading of a velocity field: a pure-divergence flow (-grad of an exact mode) reads only exact coefficients, a pure rotational one
//     (n x grad of a coexact mode) only coexact ones, and the divergence / curl readouts agree in sign.
#include <algorithm>
#include <cmath>
#include <iostream>

#include "golden_io.h"
#include "mesh_helpers.h"
#include "nxr/geometry/frames.h"
#include "nxr/spectral_geometry/opticalflow.h"

using namespace nxr::spectral; using namespace nxr::optimisation;
using Eigen::MatrixXd;
using Eigen::VectorXd;

static double rel(const MatrixXd& a, const MatrixXd& b) { return a.rows() != b.rows() || a.cols() != b.cols() ? 1e9 : (a - b).cwiseAbs().maxCoeff() / std::max(1e-300, b.cwiseAbs().maxCoeff()); }

int main() {
    Golden g(std::string(NXR_TEST_GOLDEN_DIR) + "/opticalflow_golden.txt");
    EXPECT(g.good(), "golden file");
    const MatrixXd Vg = g.mat("positions"), Fg = g.mat("faces"), N = g.mat("normals"), A = g.mat("A"), e1 = g.mat("e1"), e2 = g.mat("e2"), v1 = g.mat("v1"), v2 = g.mat("v2"),
                   dv = g.mat("div"), cu = g.mat("curl"), sp = g.mat("speed"), J = g.mat("J"), an = g.mat("act_analytic"), nm = g.mat("act_norm");
    {   // the shared vertex normals: rheomeVertexNormals IS nxr::geometry::vertexNormals with the area weight, on a fan whose faces around the centre differ in size, where the weight matters
        RowMat3 fan(6, 3); fan << 0, 0, 0.3,  1, 0, 0,  0, 0.2, 0,  -3, 0, 0,  0, -0.2, 0,  0.5, 0.5, 0.1;
        nxr::spectral::FaceMat ff(5, 3); ff << 0, 1, 2,  0, 2, 3,  0, 3, 4,  0, 4, 1,  1, 5, 2;
        const RowMat3 shared = nxr::geometry::vertexNormals(fan.data(), 6, ff.data(), 5, nxr::geometry::VertexNormalWeight::area);
        const RowMat3 byAngle = nxr::geometry::vertexNormals(fan.data(), 6, ff.data(), 5);
        EXPECT(rel(rheomeVertexNormals(fan, ff), shared) < 1e-14, "rheomeVertexNormals is the shared area-weighted vertexNormals");
        EXPECT(rel(nxr::spectral::FaceOperators(fan, ff, false).normals, shared) < 1e-14, "the face operators' normals are the shared area-weighted vertexNormals");
        EXPECT((shared.row(0) - byAngle.row(0)).norm() > 1e-3, "on this fan the area weight differs from the corner-angle weight (the comparison is not vacuous)");
    }
    const RowMat3 pos = Vg;
    const nxr::spectral::FaceMat faces = Fg.cast<std::int32_t>();
    const RowMat3 nrm = N;
    {
        const TangentBasis tb = rheomeTangentBasis(nrm);
        std::printf("  tangent basis vs Rheome: %.2e\n", std::max(rel(tb.e1, e1), rel(tb.e2, e2)));
        EXPECT(std::max(rel(tb.e1, e1), rel(tb.e2, e2)) < 1e-12, "tangentBasis matches Rheome");
        EXPECT(rel(rheomeVertexNormals(pos, faces), N) < 1e-12, "vertexNormals are Rheome's area-weighted normals");
    }
    const FlowReadout r = flowReadout(v1, pos, faces);
    std::printf("  flowReadout vs Rheome: div %.2e curl %.2e speed %.2e\n", rel(r.divergence, dv), rel(r.vorticity, cu), rel(r.speed, sp));
    EXPECT(rel(r.divergence, dv) < 1e-10 && rel(r.vorticity, cu) < 1e-10 && rel(r.speed, sp) < 1e-10, "flowReadout matches Rheome to 1e-10");
    EXPECT(rel(activation(J.cast<std::complex<double>>(), ActivationMethod::Analytic, false), an) < 1e-10, "activation (analytic envelope) matches Rheome");
    EXPECT(rel(activation(J.cast<std::complex<double>>(), ActivationMethod::Norm), nm) < 1e-12, "activation (norm) matches Rheome");
    const Apparent ap = apparent(A, pos, faces, {300.0, 1.0});
    EXPECT(rel(ap.speed, ap.speedPerFrame * 300.0) < 1e-12 && ap.velocity.cols() == A.cols() - 1, "apparent: speed = per-frame speed x rate");

    // (2) a bump rotating about z on an icosphere: the velocity points the way it moves
    std::vector<double> Vv; std::vector<int32_t> Ff;
    icosphere(3, Vv, Ff);
    RowMat3 P = Eigen::Map<RowMat3>(Vv.data(), Vv.size() / 3, 3);
    nxr::spectral::FaceMat Fm = Eigen::Map<nxr::spectral::FaceMat>(Ff.data(), Ff.size() / 3, 3);
    const double theta = 0.06;
    MatrixXd bump(P.rows(), 3);
    const Eigen::Vector3d c0 = Eigen::Vector3d(1, 0.3, 0.5).normalized();
    for (int t = 0; t < 3; ++t) {
        const Eigen::Vector3d c = Eigen::AngleAxisd(theta * t, Eigen::Vector3d::UnitZ()) * c0;
        for (Eigen::Index i = 0; i < P.rows(); ++i) bump(i, t) = 0.1 + std::exp(-(P.row(i).transpose() - c).squaredNorm() / 0.3);
    }
    const MatrixXd v = opticalflowScalar(bump, P, Fm, rheomeVertexNormals(P, Fm), 0.01);
    double num = 0, den = 0, cosSum = 0, wsum = 0;
    for (Eigen::Index i = 0; i < P.rows(); ++i) {
        const Eigen::Vector3d x = P.row(i), truth = Eigen::Vector3d::UnitZ().cross(x) * theta, est = v.block<3, 1>(3 * i, 0);
        const double wgt = (bump(i, 1) - bump(i, 0)) * (bump(i, 1) - bump(i, 0));   // where the pattern changes
        if (truth.norm() < 1e-9 || est.norm() < 1e-12) continue;
        num += wgt * est.dot(truth); den += wgt * truth.squaredNorm();
        cosSum += wgt * est.dot(truth) / (est.norm() * truth.norm()); wsum += wgt;
    }
    std::printf("  bump: weighted cosine %.3f, speed ratio %.3f\n", cosSum / wsum, num / den);
    EXPECT(cosSum / wsum > 0.8, "Horn-Schunck velocity of a moving bump points in the bump's direction");
    EXPECT(num / den > 0.2 && num / den < 2.0, "and has the order of its speed (aperture-limited)");

    // (3) the Hodge–Dirac reading, on the glued icosphere of the hodge-weights golden
    Golden h(std::string(NXR_TEST_GOLDEN_DIR) + "/hodge_weights_golden.txt");
    nxr::spectral::Basis b;
    const MatrixXd V2 = h.mat("positions"), F2 = h.mat("faces"), P2 = h.mat("P"), mu = h.mat("mu"), kind = h.mat("kind"), mass = h.mat("mass"), keep = h.mat("keep");
    b.P = P2; b.positions = V2; b.faces = F2.cast<std::int32_t>(); b.mu = mu.row(0).transpose(); b.mass = mass.row(0).transpose();
    for (int i = 0; i < kind.cols(); ++i) b.kind.push_back(static_cast<int>(kind(0, i)));
    for (int i = 0; i < keep.cols(); ++i) b.keep.push_back(static_cast<std::int64_t>(keep(0, i)));
    const nxr::spectral::FaceOperators ops(b.positions, b.faces);
    const int K = static_cast<int>(P2.rows()), V = static_cast<int>(P2.cols());
    int ex = -1, co = -1, exs = 0, cos_ = 0;
    for (int k = 0; k < K; ++k) {
        if (b.kind[k] == 2) { if (co < 0 && b.mu[k] > 1e-8) co = k; ++cos_; } else { if (ex < 0 && b.mu[k] > 1e-8) ex = k; ++exs; }
    }
    std::printf("  basis: %d modes (%d exact, %d coexact); using exact %d, coexact %d\n", K, exs, cos_, ex, co);
    auto flowOf = [&](int k, bool rotational) {
        MatrixXd g[3];
        ops.meanFaceGradient(P2.row(k).transpose(), g);
        MatrixXd vel(3 * V, 1);
        for (int i = 0; i < V; ++i) {
            const Eigen::Vector3d gr(g[0](i, 0), g[1](i, 0), g[2](i, 0)), n = ops.normals.row(i), f = rotational ? Eigen::Vector3d(n.cross(gr)) : Eigen::Vector3d(-gr);
            vel.block<3, 1>(3 * i, 0) = f;
        }
        return vel;
    };
    for (int pass = 0; pass < 2; ++pass) {
        const int k = pass == 0 ? ex : co;
        const MatrixXd c = flowCoefficients(b, flowOf(k, pass == 1));
        double same = 0, other = 0;
        for (int j = 0; j < K; ++j) { const bool isCo = b.kind[j] == 2; if ((pass == 1) == isCo) same += c(j, 0) * c(j, 0); else other += c(j, 0) * c(j, 0); }
        std::printf("  %s flow: power on its own kind %.3e, on the other %.3e, mode %d coefficient %.3f\n", pass == 0 ? "pure divergence" : "pure rotation", same, other, k, c(k, 0));
        EXPECT(other < 1e-12 * same, (pass == 0 ? "a pure-divergence flow reads only exact coefficients" : "a pure rotational flow reads only coexact coefficients"));
        EXPECT(std::abs(std::abs(c(k, 0)) - 1) < 1e-8, "and reads the mode it was made of (unit coefficient)");
    }
    // (4) the streaming forms equal the all-at-once ones: OpticalflowScalar::step, FlowReader::read, WeightsReader::flow
    {
        OpticalflowScalar st(P, Fm, rheomeVertexNormals(P, Fm), 0.01, bump.cwiseAbs().maxCoeff());
        const FlowReader fr(P, Fm);
        const nxr::spectral::WeightsReader wr(b);
        const FlowReadout full = flowReadout(v, P, Fm);
        double e1 = 0, e2 = 0, e3 = 0;
        const MatrixXd rnd = MatrixXd::Random(3 * V, 3);
        const MatrixXd all = nxr::spectral::hodgeWeights(b, rnd);
        for (int t = 0; t < 2; ++t) {
            const VectorXd vt = st.step(bump.col(t), bump.col(t + 1));
            e1 = std::max(e1, (vt - v.col(t)).cwiseAbs().maxCoeff());
            VectorXd d, c, s;
            fr.read(vt, d, c, s);
            e2 = std::max({e2, (d - full.divergence.col(t)).cwiseAbs().maxCoeff(), (c - full.vorticity.col(t)).cwiseAbs().maxCoeff(), (s - full.speed.col(t)).cwiseAbs().maxCoeff()});
        }
        for (int j = 0; j < 3; ++j) e3 = std::max(e3, (wr.flow(rnd.col(j)).col(0) - all.col(j).tail(K)).cwiseAbs().maxCoeff());
        std::printf("  streaming vs all at once: step %.1e, readout %.1e, flow weights %.1e\n", e1, e2, e3);
        EXPECT(e1 < 1e-12 && e2 < 1e-12 && e3 < 1e-12, "the streaming steps equal the all-at-once versions");
    }
    // (5) hilbert: the Spectral method is MATLAB's (a tone gives its quadrature); the Fir method gives the same where the whole filter lies inside the block, and depends on `halfLength` samples each side only
    {
        const int T = 2000; const double fs = 250.0;
        MatrixXd x(2, T);
        for (int t = 0; t < T; ++t) { x(0, t) = std::cos(2 * M_PI * 10.0 * t / fs); x(1, t) = std::cos(2 * M_PI * 23.0 * t / fs + 0.4); }
        const Eigen::MatrixXcd sp = hilbert(x), fir = hilbert(x, HilbertMethod::Fir, 100);
        double e = 0;
        for (int r = 0; r < 2; ++r) for (int t = 100; t < T - 100; ++t) e = std::max(e, std::abs(sp(r, t) - fir(r, t)));
        std::printf("  hilbert Fir vs Spectral inside the block: %.1e\n", e);
        EXPECT(e < 5e-3, "the FIR Hilbert equals the spectral one inside the block");
        EXPECT(std::abs(sp(0, 400) - std::exp(std::complex<double>(0, 2 * M_PI * 10.0 * 400 / fs))) < 1e-9, "the spectral Hilbert of a cosine is its complex exponential");
        const Eigen::MatrixXcd piece = hilbert(MatrixXd(x.middleCols(500, 300)), HilbertMethod::Fir, 100);
        double d = 0;
        for (int t = 100; t < 200; ++t) d = std::max(d, std::abs(piece(0, t) - fir(0, 500 + t)));
        EXPECT(d == 0, "the FIR Hilbert of a sample depends on its overlap alone: any cut of the record gives it bit for bit");
        EXPECT(piece(0, 50) == std::complex<double>(x(0, 550), 0.0), "inside the first halfLength samples the quadrature part is not computed (0)");
    }
    std::cout << (g_failures ? "FAILED\n" : "ok\n");
    return g_failures ? 1 : 0;
}
