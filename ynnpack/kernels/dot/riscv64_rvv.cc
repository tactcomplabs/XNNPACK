#include "ynnpack/kernels/dot/riscv64_rvv.h"

#include <riscv_vector.h>

#include <algorithm>
#include <cassert>
#include <cstddef>

#include "ynnpack/base/arch.h"
#include "ynnpack/base/arithmetic.h"
#include "ynnpack/base/base.h"
#include "ynnpack/kernels/dot/dot.h"
#include "ynnpack/kernels/dot/riscv64_rvv_internal.h"

namespace ynn {

size_t rvv_vl(float) {
  if (is_arch_supported(arch_flag::rvv)) {
    return __riscv_vlenb() / sizeof(float);
  } else {
    return 0;
  }
}

size_t rvv_vl(double) {
  if (is_arch_supported(arch_flag::rvv)) {
    return __riscv_vlenb() / sizeof(double);
  } else {
    return 0;
  }
}

namespace {

template <typename V>
YNN_ALWAYS_INLINE void store_row(size_t m, V c, size_t vl, size_t C_in_stride_m,
                                 const void* C_in, size_t C_out_stride_m,
                                 void* C_out) {
  if (C_in) {
    c = __riscv_vfadd(
        c, rvv_load<V>(offset_bytes(C_in, m * C_in_stride_m), vl), vl);
  }
  rvv_store(offset_bytes(C_out, m * C_out_stride_m), c, vl);
}

template <typename T, typename V, size_t block_m>
void rvv_dot(size_t M, size_t N, size_t K3, size_t K2, size_t K1,
             size_t A_stride_m, size_t A_stride_k3, size_t A_stride_k2,
             const void* A, size_t B_stride_k3, size_t B_stride_k2,
             size_t B_stride_k1, const void* B, size_t C_in_stride_m,
             const void* C_in, size_t C_out_stride_m, void* C_out) {
  static_assert(1 <= block_m && block_m <= 8);
  assert(M > 0);
  assert(N > 0);
  assert(K3 > 0);
  assert(K2 > 0);
  assert(K1 > 0);
  assert(M <= block_m);    

  // Rows past M read the last row of A. They compute results that are never
  // stored, which avoids branches in the inner loop.
  const size_t A_offset_1 = std::min<size_t>(1, M - 1) * A_stride_m;
  const size_t A_offset_2 = std::min<size_t>(2, M - 1) * A_stride_m;
  const size_t A_offset_3 = std::min<size_t>(3, M - 1) * A_stride_m;
  const size_t A_offset_4 = std::min<size_t>(4, M - 1) * A_stride_m;
  const size_t A_offset_5 = std::min<size_t>(5, M - 1) * A_stride_m;
  const size_t A_offset_6 = std::min<size_t>(6, M - 1) * A_stride_m;
  const size_t A_offset_7 = std::min<size_t>(7, M - 1) * A_stride_m;

  size_t n = N;
  while (n > 0) {
    const size_t vl = rvv_setvl<V>(n);
    V c_0 = rvv_zero<V>(vl);
    V c_1 = c_0, c_2 = c_0, c_3 = c_0, c_4 = c_0, c_5 = c_0, c_6 = c_0,
      c_7 = c_0;
    const void* B_k3 = B;
    const void* A_k3 = A;
    size_t k3 = K3;
    do {
      const void* B_k2 = B_k3;
      const void* A_k2 = A_k3;
      size_t k2 = K2;
      do {
        const T* A_0 = static_cast<const T*>(A_k2);
        const T* A_1 = offset_bytes(A_0, A_offset_1);
        const T* A_2 = offset_bytes(A_0, A_offset_2);
        const T* A_3 = offset_bytes(A_0, A_offset_3);
        const T* A_4 = offset_bytes(A_0, A_offset_4);
        const T* A_5 = offset_bytes(A_0, A_offset_5);
        const T* A_6 = offset_bytes(A_0, A_offset_6);
        const T* A_7 = offset_bytes(A_0, A_offset_7);
        const void* B_k1 = B_k2;
        
        for (size_t k1 = 0; k1 < K1; ++k1) {
          V b = rvv_load<V>(B_k1, vl);
          c_0 = __riscv_vfmacc(c_0, A_0[k1], b, vl);
          if constexpr (block_m > 1) c_1 = __riscv_vfmacc(c_1, A_1[k1], b, vl);
          if constexpr (block_m > 2) c_2 = __riscv_vfmacc(c_2, A_2[k1], b, vl);
          if constexpr (block_m > 3) c_3 = __riscv_vfmacc(c_3, A_3[k1], b, vl);
          if constexpr (block_m > 4) c_4 = __riscv_vfmacc(c_4, A_4[k1], b, vl);
          if constexpr (block_m > 5) c_5 = __riscv_vfmacc(c_5, A_5[k1], b, vl);
          if constexpr (block_m > 6) c_6 = __riscv_vfmacc(c_6, A_6[k1], b, vl);
          if constexpr (block_m > 7) c_7 = __riscv_vfmacc(c_7, A_7[k1], b, vl);
          B_k1 = offset_bytes(B_k1, B_stride_k1);
        }
        k2 -= 1;
        B_k2 = offset_bytes(B_k2, B_stride_k2);
        A_k2 = offset_bytes(A_k2, A_stride_k2);
      } while (k2 > 0);
      k3 -= 1;
      B_k3 = offset_bytes(B_k3, B_stride_k3);
      A_k3 = offset_bytes(A_k3, A_stride_k3);
    } while (k3 > 0);
    // C_in may alias C_out: each element is read before it is written.
    store_row(0, c_0, vl, C_in_stride_m, C_in, C_out_stride_m, C_out);
    if (block_m > 1 && M > 1) {
      store_row(1, c_1, vl, C_in_stride_m, C_in, C_out_stride_m, C_out);
    }
    if (block_m > 2 && M > 2) {
      store_row(2, c_2, vl, C_in_stride_m, C_in, C_out_stride_m, C_out);
    }
    if (block_m > 3 && M > 3) {
      store_row(3, c_3, vl, C_in_stride_m, C_in, C_out_stride_m, C_out);
    }
    if (block_m > 4 && M > 4) {
      store_row(4, c_4, vl, C_in_stride_m, C_in, C_out_stride_m, C_out);
    }
    if (block_m > 5 && M > 5) {
      store_row(5, c_5, vl, C_in_stride_m, C_in, C_out_stride_m, C_out);
    }
    if (block_m > 6 && M > 6) {
      store_row(6, c_6, vl, C_in_stride_m, C_in, C_out_stride_m, C_out);
    }
    if (block_m > 7 && M > 7) {
      store_row(7, c_7, vl, C_in_stride_m, C_in, C_out_stride_m, C_out);
    }
    C_in = C_in ? offset_bytes(C_in, vl * sizeof(T)) : nullptr;
    C_out = offset_bytes(C_out, vl * sizeof(T));
    B = offset_bytes(B, vl * sizeof(T));
    n -= vl;
  }
}

} // namespace

void dot_fp32_7x4vx1_1xvx1_rvv(size_t M, size_t N, size_t K3, size_t K2,
                               size_t K1, size_t A_stride_m,
                               size_t A_stride_k3, size_t A_stride_k2,
                               const void* A, size_t B_stride_k3,
                               size_t B_stride_k2, size_t B_stride_k1,
                               const void* B, size_t C_in_stride_m,
                               const void* C_in, size_t C_out_stride_m,
                               void* C_out, dot_kernel_state* /*state*/) {
  rvv_dot<float, vfloat32m4_t, 7>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}

void dot_fp32_3x8vx1_1xvx1_rvv(size_t M, size_t N, size_t K3, size_t K2,
                               size_t K1, size_t A_stride_m,
                               size_t A_stride_k3, size_t A_stride_k2,
                               const void* A, size_t B_stride_k3,
                               size_t B_stride_k2, size_t B_stride_k1,
                               const void* B, size_t C_in_stride_m,
                               const void* C_in, size_t C_out_stride_m,
                               void* C_out, dot_kernel_state* /*state*/) {
  rvv_dot<float, vfloat32m8_t, 3>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}

void dot_fp32_1x8vx1_1xvx1_rvv(size_t M, size_t N, size_t K3, size_t K2,
                               size_t K1, size_t A_stride_m,
                               size_t A_stride_k3, size_t A_stride_k2,
                               const void* A, size_t B_stride_k3,
                               size_t B_stride_k2, size_t B_stride_k1,
                               const void* B, size_t C_in_stride_m,
                               const void* C_in, size_t C_out_stride_m,
                               void* C_out, dot_kernel_state* /*state*/) {
  rvv_dot<float, vfloat32m8_t, 1>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}

#ifdef YNN_ENABLE_FP64

void dot_fp64_7x4vx1_1xvx1_rvv(size_t M, size_t N, size_t K3, size_t K2,
                               size_t K1, size_t A_stride_m,
                               size_t A_stride_k3, size_t A_stride_k2,
                               const void* A, size_t B_stride_k3,
                               size_t B_stride_k2, size_t B_stride_k1,
                               const void* B, size_t C_in_stride_m,
                               const void* C_in, size_t C_out_stride_m,
                               void* C_out, dot_kernel_state* /*state*/) {
  rvv_dot<double, vfloat64m4_t, 7>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}

void dot_fp64_3x8vx1_1xvx1_rvv(size_t M, size_t N, size_t K3, size_t K2,
                               size_t K1, size_t A_stride_m,
                               size_t A_stride_k3, size_t A_stride_k2,
                               const void* A, size_t B_stride_k3,
                               size_t B_stride_k2, size_t B_stride_k1,
                               const void* B, size_t C_in_stride_m,
                               const void* C_in, size_t C_out_stride_m,
                               void* C_out, dot_kernel_state* /*state*/) {
  rvv_dot<double, vfloat64m8_t, 3>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}

void dot_fp64_1x8vx1_1xvx1_rvv(size_t M, size_t N, size_t K3, size_t K2,
                               size_t K1, size_t A_stride_m,
                               size_t A_stride_k3, size_t A_stride_k2,
                               const void* A, size_t B_stride_k3,
                               size_t B_stride_k2, size_t B_stride_k1,
                               const void* B, size_t C_in_stride_m,
                               const void* C_in, size_t C_out_stride_m,
                               void* C_out, dot_kernel_state* /*state*/) {
  rvv_dot<double, vfloat64m8_t, 1>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}

#endif // YNN_ENABLE_FP64
} // namespace ynn
