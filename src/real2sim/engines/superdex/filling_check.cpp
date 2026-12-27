// Reads "young poisson exponent tension smallest F(9)" line by line, writes "energy P(9) dP/dF(81) dP/dF projected(81)". Used by filling.check.
#include <mochi_core/materials/batched_active_neo_hookean.h>

#include <cstdio>

using namespace mochi;

int main() {
  constexpr int kBatch = 8;
  float v[14];
  while (true) {
    for (float& x : v) {
      if (std::scanf("%f", &x) != 1) {
        return 0;
      }
    }
    ActiveNeoHookeanMaterialParams p;
    p.passiveIsotropic.youngsModulus = v[0];
    p.passiveIsotropic.poissonRatio = v[1];
    p.activeAnisotropic.alpha = 0;
    p.activeAnisotropic.length = v[2];
    p.activeAnisotropic.anisoDir[0] = v[3];
    p.activeAnisotropic.anisoDir[1] = v[4];
    auto const batch = materials::BuildBatchParams<kBatch>(p);
    BatchReal3x3<kBatch> F, P;
    for (int i = 0; i < 9; ++i) {
      F[i / 3][i % 3] = BatchReal<kBatch>{v[5 + i]};
    }
    BatchDouble<kBatch> W;
    NdArray<BatchReal3x3<kBatch>, 3, 3> plain, projected;
    materials::BatchedActiveNeoHookeanConstitutiveResponse<kBatch>(batch, F, &W, &P, &plain, false);
    materials::BatchedActiveNeoHookeanConstitutiveResponse<kBatch>(batch, F, nullptr, nullptr, &projected, true);
    std::printf("%.12g", W[0]);
    for (int i = 0; i < 9; ++i) {
      std::printf(" %.9g", P[i / 3][i % 3][0]);
    }
    for (auto const* C : {&plain, &projected}) {
      for (int i = 0; i < 81; ++i) {
        std::printf(" %.9g", (*C)[i / 27][i / 9 % 3][i / 3 % 3][i % 3][0]);
      }
    }
    std::printf("\n");
  }
}
