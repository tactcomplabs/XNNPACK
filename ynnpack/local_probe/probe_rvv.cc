// Compiled only for the riscv64_rvv arch. If the arch copts didn't reach this
// file, it fails to build here rather than miscompiling later.
#ifndef __riscv_vector
#error "riscv64_rvv copts (-march=rv64gcv) did not reach this per-arch file"
#endif
#ifndef YNN_ARCH_RISCV64_RVV
#error "YNN_ARCH_RISCV64_RVV is not defined in its own per-arch file"
#endif

#include <riscv_vector.h>

#include <cstddef>

namespace ynn {

// VLEN in bits, measured with an RVV instruction. Only call when the CPU has V.
size_t probe_rvv_vlen_bits() { return __riscv_vsetvlmax_e8m1() * 8; }

// The minimum VLEN the compiler assumed for this file (from -march's zvl*b).
size_t probe_rvv_min_vlen() { return __riscv_v_min_vlen; }

}  // namespace ynn
