// nxr::geometry::logMap (the local chart, L-M21) on a FLAT regular grid: how far the radius is from the Euclidean distance, and how that error falls under refinement.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

#include "mesh_helpers.h"
#include "nxr/geometry/charts.h"

namespace {
// an n x n grid of vertices on the square [0, 1]^2, each cell split by the same diagonal
void flat_grid(int n, std::vector<double>& V, std::vector<int32_t>& F) {
    V.clear(); F.clear();
    const double h = 1.0 / (n - 1);
    for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) { V.push_back(i * h); V.push_back(j * h); V.push_back(0.0); }
    for (int j = 0; j + 1 < n; ++j) for (int i = 0; i + 1 < n; ++i) {
        const int a = j * n + i, b = a + 1, c = a + n, d = c + 1;
        F.insert(F.end(), {a, b, d, a, d, c});
    }
}
}  // namespace

int main() {
    std::cout << "=== logMap on a flat grid ===\n";
    // THE LOG MAP'S RADIUS IS THE HEAT DISTANCE (chart.cpp), and the heat method's error near a point source is the method's own: the first step out along a grid axis is
    // 0.844 of its distance at EVERY resolution (the same number of steps out has the same relative error), so at a FIXED distance the error falls with the step, but slowly
    // (measured: 12.3, 7.1, 4.6, 3.4, 2.9 % for 8, 16, 32, 64, 128 steps across; each halving of the step removes less): the 16-18 % two to three steps out on a coarse
    // grid is the heat method's discretisation error near its point source, not a defect of the wrapper (#417).
    double previous = 0;
    for (int n : {9, 17, 33, 65, 129}) {
        std::vector<double> V; std::vector<int32_t> F;
        flat_grid(n, V, F);
        nxr::geometry::ChartKit kit(V.data(), n * n, F.data(), static_cast<int>(F.size() / 3));
        const int c = (n / 2) * n + n / 2;
        const nxr::geometry::LogMap lm = nxr::geometry::logMap(kit, c);
        const double h = 1.0 / (n - 1);
        const double first_step = lm.r[c + 1] / h;                      // one step out along a grid axis, in units of its distance
        double at_distance = 0;                                         // the worst relative error between 0.2 and 0.375 from the centre (the same places at every resolution)
        for (int v = 0; v < n * n; ++v) {
            const double d = std::hypot(V[3 * v] - V[3 * c], V[3 * v + 1] - V[3 * c + 1]);
            if (d >= 0.2 && d <= 0.375) at_distance = std::max(at_distance, std::abs(lm.r[v] - d) / d);
        }
        std::cout << "  n=" << n << "  first step " << first_step << " of its distance; error at 0.2..0.375 from the centre " << at_distance << "\n";
        EXPECT(std::abs(first_step - 0.8437) < 0.002, "n=" << n << ": one step out along an axis is at 0.8437 of its distance whatever the step (the method's own near-source error)");
        if (previous > 0) EXPECT(at_distance < 0.9 * previous, "n=" << n << ": the error at a fixed distance falls under refinement (" << at_distance << " from " << previous << ")");
        previous = at_distance;
    }
    EXPECT(previous < 0.03, "at 129 x 129 the radius is within 3 % of the distance between 0.2 and 0.375 from the centre");
    return g_failures;
}
