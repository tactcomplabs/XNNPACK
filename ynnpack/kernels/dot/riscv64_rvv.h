#ifndef XNNPACK_YNNPACK_KERNELS_DOT_RISCV64_RVV_H_
#define XNNPACK_YNNPACK_KERNELS_DOT_RISCV64_RVV_H_

#include <cstddef>

namespace ynn {

size_t rvv_vl(float);
size_t rvv_vl(double);

inline constexpr size_t rvv_max_tile_bytes = 256;

size_t rvv_tile_k(float, size_t lmul);
size_t rvv_tile_k(double, size_t lmul);

}  // namespace ynn

#endif  // XNNPACK_YNNPACK_KERNELS_DOT_RISCV64_RVV_H_
