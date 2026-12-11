#ifndef XNNPACK_YNNPACK_KERNELS_DOT_RISCV64_RVV_H_
#define XNNPACK_YNNPACK_KERNELS_DOT_RISCV64_RVV_H_

#include <cstddef>

namespace ynn {

size_t rvv_vl(float);
size_t rvv_vl(double);

}  // namespace ynn

#endif  // XNNPACK_YNNPACK_KERNELS_DOT_RISCV64_RVV_H_
