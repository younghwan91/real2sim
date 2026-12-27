// Reads "cover shear gathered(+ 1/4 when pressed yarns push nothing) rest(3x2) beyond(3x2) now(3x3)" line by line, writes "energy force(9) stiffness(81) stiffness
// projected(81)" of one triangle of a woven cloth. Used by woven.check.
#include <mochi_core/element_operations/fem_shell.h>
#include <mochi_core/utils/batch_config.h>

#include <cstdio>

using namespace mochi;

int main() {
  constexpr int kBatch = kDefaultFemBatchSize;
  using V = BatchReal<kBatch>;
  constexpr int kDofs = fem::kBendingStencilDofs;
  float v[24];
  while (true) {
    for (float& x : v) {
      if (std::scanf("%f", &x) != 1) {
        return 0;
      }
    }
    real const mu = 1e-6_r; // so little that the even cloth and the barrier vanish
    Real3 nodes[6];
    NdArray<V, kDofs> disp;
    for (int n = 0; n < 6; ++n) {
      nodes[n] = {v[3 + 2 * n], v[4 + 2 * n], 0_r};
      for (int d = 0; d < 3; ++d) {
        disp[3 * n + d] = V{n < 3 ? v[15 + 3 * n + d] - nodes[n][d] : 0_r};
      }
    }
    NdArray<int, fem::kBendingStencilNodes, kBatch> stencil;
    for (int n = 0; n < 6; ++n) {
      for (int b = 0; b < kBatch; ++b) {
        stencil[n][b] = n;
      }
    }
    BatchDouble<kBatch> W{0.0};
    NdArray<V, kDofs> force;
    NdArray<V, kDofs * kDofs> plain, projected;
    for (int i = 0; i < kDofs; ++i) {
      force[i] = V{0_r};
    }
    for (int i = 0; i < kDofs * kDofs; ++i) {
      plain[i] = projected[i] = V{0_r};
    }
    auto const work = [&](auto* energy, auto* res, auto* dres, bool project) {
      fem::ShellWork<kBatch>(
          stencil, Span<Real3 const>(nodes, 6), disp, energy, res, dres, -mu * (0.5_r + v[2]), mu, 0_r, 0_r, 2_r * v[1], v[0], project);
    };
    work(&W, &force, &plain, false);
    work(static_cast<BatchDouble<kBatch>*>(nullptr), static_cast<NdArray<V, kDofs>*>(nullptr), &projected, true);
    std::printf("%.12g", W[0]);
    for (int i = 0; i < 9; ++i) {
      std::printf(" %.9g", force[i][0]);
    }
    for (auto const* K : {&plain, &projected}) {
      for (int i = 0; i < 9; ++i) {
        for (int j = 0; j < 9; ++j) {
          std::printf(" %.9g", (*K)[i * kDofs + j][0]);
        }
      }
    }
    std::printf("\n");
  }
}
