// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <riscv_vector.h>

#include <algorithm>
#include <cassert>
#include <cstddef>

#include "ynnpack/base/arithmetic.h"
#include "ynnpack/base/base.h"
#include "ynnpack/kernels/dot/dot.h"
#include "ynnpack/kernels/dot/riscv64_rvv.h"
#include "ynnpack/kernels/dot/riscv64_rvv_internal.h"

namespace ynn {

size_t rvv_tile_k(float, size_t lmul) {
  return std::min(lmul * rvv_vl(float{}), rvv_max_tile_bytes / sizeof(float));
}

size_t rvv_tile_k(double, size_t lmul) {
  return std::min(lmul * rvv_vl(double{}), rvv_max_tile_bytes / sizeof(double));
}

namespace {

template <typename T>
YNN_ALWAYS_INLINE void store_element(size_t m, T c, size_t C_in_stride_m,
                                     const void* C_in, size_t C_out_stride_m,
                                     void* C_out) {
  if (C_in) {
    c += *static_cast<const T*>(offset_bytes(C_in, m * C_in_stride_m));
  }
  *static_cast<T*>(offset_bytes(C_out, m * C_out_stride_m)) = c;
}

// Multiplies one tile of B by one tile of each row of A, and adds the products
// to one accumulator for each row.
template <size_t block_m, typename T, typename V>
YNN_ALWAYS_INLINE void accumulate_tile(const T* A_0, const T* A_1, const T* A_2,
                                       const T* A_3, const void* B, size_t vl,
                                       V& c_0, V& c_1, V& c_2, V& c_3) {
  V b = rvv_load<V>(B, vl);
  c_0 = __riscv_vfmacc(c_0, rvv_load<V>(A_0, vl), b, vl);
  if constexpr (block_m > 1) {
    c_1 = __riscv_vfmacc(c_1, rvv_load<V>(A_1, vl), b, vl);
  }
  if constexpr (block_m > 2) {
    c_2 = __riscv_vfmacc(c_2, rvv_load<V>(A_2, vl), b, vl);
  }
  if constexpr (block_m > 3) {
    c_3 = __riscv_vfmacc(c_3, rvv_load<V>(A_3, vl), b, vl);
  }
}

// Returns the sum of all the elements of the first `unroll_k` accumulators.
template <size_t unroll_k, typename V>
YNN_ALWAYS_INLINE auto reduce_accumulators(V c_0, V c_1, V c_2, V c_3,
                                           size_t vl) {
  if constexpr (unroll_k > 1) {
    c_0 = __riscv_vfadd(c_0, c_1, vl);
  }
  if constexpr (unroll_k > 2) {
    c_0 = __riscv_vfadd(c_0, c_2, vl);
  }
  if constexpr (unroll_k > 3) {
    c_0 = __riscv_vfadd(c_0, c_3, vl);
  }
  return rvv_reduce_sum(c_0, vl);
}

// Computes up to `block_m` rows of C, for any N, one column at a time. Unlike
// the kernels in riscv64_rvv.cc, this kernel vectorizes along K: B is packed so
// that `tile_k` values of k are contiguous for each column, and a row of A is
// contiguous in k. Each row has `unroll_k` accumulators of type `V`, which are
// used for consecutive tiles of k, so that the FMAs do not have to wait for
// each other. They are added together at the end. This is efficient when N is
// small (e.g. vector dot products and matrix-vector products).
template <typename T, typename V, size_t block_m, size_t unroll_k>
void rvv_dot_k(size_t M, size_t N, size_t K3, size_t K2, size_t K1,
               size_t A_stride_m, size_t A_stride_k3, size_t A_stride_k2,
               const void* A, size_t B_stride_k3, size_t B_stride_k2,
               size_t B_stride_k1, const void* B, size_t C_in_stride_m,
               const void* C_in, size_t C_out_stride_m, void* C_out) {
  static_assert(1 <= block_m && block_m <= 4);
  static_assert(1 <= unroll_k && unroll_k <= 4);
  static_assert(rvv_lmul<V> > 0, "rvv_lmul is missing a specialization for V");
  // Each unrolled tile needs an accumulator and a vector of A for each row, and
  // a vector of B. Compilers load all of the unrolled tiles at once, so these
  // must all fit in the 32 vector registers to avoid spills in the inner loop.
  static_assert(unroll_k * (2 * block_m + 1) * rvv_lmul<V> <= 32);
 
  const size_t tile_k = rvv_tile_k(T{}, rvv_lmul<V>);
  const size_t vl = rvv_setvl<V>(tile_k);
 
  assert(M > 0);
  assert(N > 0);
  assert(K3 > 0);
  assert(K2 > 0);
  assert(K1 > 0);
  assert(M <= block_m);
  assert(K1 % tile_k == 0);
 
  // The distance between tiles of B that are consecutive in k.
  const size_t B_stride_tile = tile_k * B_stride_k1;
 
  // Rows past M read the last row of A. They compute results that are never
  // stored, which avoids branches in the inner loop.
  const size_t A_offset_1 = std::min<size_t>(1, M - 1) * A_stride_m;
  const size_t A_offset_2 = std::min<size_t>(2, M - 1) * A_stride_m;
  const size_t A_offset_3 = std::min<size_t>(3, M - 1) * A_stride_m;
 
  while (N > 0) {
    // `c_i_u` is accumulator `u` of row `i`.
    V c_0_0 = rvv_zero<V>(vl);
    V c_0_1 = c_0_0, c_0_2 = c_0_0, c_0_3 = c_0_0;
    V c_1_0 = c_0_0, c_1_1 = c_0_0, c_1_2 = c_0_0, c_1_3 = c_0_0;
    V c_2_0 = c_0_0, c_2_1 = c_0_0, c_2_2 = c_0_0, c_2_3 = c_0_0;
    V c_3_0 = c_0_0, c_3_1 = c_0_0, c_3_2 = c_0_0, c_3_3 = c_0_0;
 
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
        const void* B_k1 = B_k2;
        size_t k1 = 0;
        if constexpr (unroll_k > 1) {
          for (; k1 + unroll_k * tile_k <= K1; k1 += unroll_k * tile_k) {
            accumulate_tile<block_m>(&A_0[k1], &A_1[k1], &A_2[k1], &A_3[k1],
                                     B_k1, vl, c_0_0, c_1_0, c_2_0, c_3_0);
            const size_t k1_1 = k1 + tile_k;
            accumulate_tile<block_m>(&A_0[k1_1], &A_1[k1_1], &A_2[k1_1],
                                     &A_3[k1_1],
                                     offset_bytes(B_k1, B_stride_tile), vl,
                                     c_0_1, c_1_1, c_2_1, c_3_1);
            if constexpr (unroll_k > 2) {
              const size_t k1_2 = k1 + 2 * tile_k;
              accumulate_tile<block_m>(&A_0[k1_2], &A_1[k1_2], &A_2[k1_2],
                                       &A_3[k1_2],
                                       offset_bytes(B_k1, 2 * B_stride_tile),
                                       vl, c_0_2, c_1_2, c_2_2, c_3_2);
            }
            if constexpr (unroll_k > 3) {
              const size_t k1_3 = k1 + 3 * tile_k;
              accumulate_tile<block_m>(&A_0[k1_3], &A_1[k1_3], &A_2[k1_3],
                                       &A_3[k1_3],
                                       offset_bytes(B_k1, 3 * B_stride_tile),
                                       vl, c_0_3, c_1_3, c_2_3, c_3_3);
            }
            B_k1 = offset_bytes(B_k1, unroll_k * B_stride_tile);
          }
        }
        for (; k1 < K1; k1 += tile_k) {
          accumulate_tile<block_m>(&A_0[k1], &A_1[k1], &A_2[k1], &A_3[k1], B_k1,
                                   vl, c_0_0, c_1_0, c_2_0, c_3_0);
          B_k1 = offset_bytes(B_k1, B_stride_tile);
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
    store_element<T>(
        0, reduce_accumulators<unroll_k>(c_0_0, c_0_1, c_0_2, c_0_3, vl),
        C_in_stride_m, C_in, C_out_stride_m, C_out);
    if (block_m > 1 && M > 1) {
      store_element<T>(
          1, reduce_accumulators<unroll_k>(c_1_0, c_1_1, c_1_2, c_1_3, vl),
          C_in_stride_m, C_in, C_out_stride_m, C_out);
    }
    if (block_m > 2 && M > 2) {
      store_element<T>(
          2, reduce_accumulators<unroll_k>(c_2_0, c_2_1, c_2_2, c_2_3, vl),
          C_in_stride_m, C_in, C_out_stride_m, C_out);
    }
    if (block_m > 3 && M > 3) {
      store_element<T>(
          3, reduce_accumulators<unroll_k>(c_3_0, c_3_1, c_3_2, c_3_3, vl),
          C_in_stride_m, C_in, C_out_stride_m, C_out);
    }
 
    // The tiles of B for consecutive columns are contiguous.
    C_in = C_in ? offset_bytes(C_in, sizeof(T)) : nullptr;
    C_out = offset_bytes(C_out, sizeof(T));
    B = offset_bytes(B, tile_k * sizeof(T));
    N -= 1;
  }
}

}  // namespace

void dot_fp32_1x1xv_1x1xv_rvv(size_t M, size_t N, size_t K3, size_t K2,
                              size_t K1, size_t A_stride_m, size_t A_stride_k3,
                              size_t A_stride_k2, const void* A,
                              size_t B_stride_k3, size_t B_stride_k2,
                              size_t B_stride_k1, const void* B,
                              size_t C_in_stride_m, const void* C_in,
                              size_t C_out_stride_m, void* C_out,
                              dot_kernel_state* /*state*/) {
  rvv_dot_k<float, vfloat32m1_t, 1, 4>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}
 
void dot_fp32_2x1xv_1x1xv_rvv(size_t M, size_t N, size_t K3, size_t K2,
                              size_t K1, size_t A_stride_m, size_t A_stride_k3,
                              size_t A_stride_k2, const void* A,
                              size_t B_stride_k3, size_t B_stride_k2,
                              size_t B_stride_k1, const void* B,
                              size_t C_in_stride_m, const void* C_in,
                              size_t C_out_stride_m, void* C_out,
                              dot_kernel_state* /*state*/) {
  rvv_dot_k<float, vfloat32m1_t, 2, 2>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}
 
void dot_fp32_4x1xv_1x1xv_rvv(size_t M, size_t N, size_t K3, size_t K2,
                              size_t K1, size_t A_stride_m, size_t A_stride_k3,
                              size_t A_stride_k2, const void* A,
                              size_t B_stride_k3, size_t B_stride_k2,
                              size_t B_stride_k1, const void* B,
                              size_t C_in_stride_m, const void* C_in,
                              size_t C_out_stride_m, void* C_out,
                              dot_kernel_state* /*state*/) {
  rvv_dot_k<float, vfloat32m1_t, 4, 1>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}
 
void dot_fp32_1x1x2v_1x1x2v_rvv(size_t M, size_t N, size_t K3, size_t K2,
                                size_t K1, size_t A_stride_m,
                                size_t A_stride_k3, size_t A_stride_k2,
                                const void* A, size_t B_stride_k3,
                                size_t B_stride_k2, size_t B_stride_k1,
                                const void* B, size_t C_in_stride_m,
                                const void* C_in, size_t C_out_stride_m,
                                void* C_out, dot_kernel_state* /*state*/) {
  rvv_dot_k<float, vfloat32m2_t, 1, 4>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}
 
void dot_fp32_2x1x2v_1x1x2v_rvv(size_t M, size_t N, size_t K3, size_t K2,
                                size_t K1, size_t A_stride_m,
                                size_t A_stride_k3, size_t A_stride_k2,
                                const void* A, size_t B_stride_k3,
                                size_t B_stride_k2, size_t B_stride_k1,
                                const void* B, size_t C_in_stride_m,
                                const void* C_in, size_t C_out_stride_m,
                                void* C_out, dot_kernel_state* /*state*/) {
  rvv_dot_k<float, vfloat32m2_t, 2, 2>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}
 
void dot_fp32_4x1x2v_1x1x2v_rvv(size_t M, size_t N, size_t K3, size_t K2,
                                size_t K1, size_t A_stride_m,
                                size_t A_stride_k3, size_t A_stride_k2,
                                const void* A, size_t B_stride_k3,
                                size_t B_stride_k2, size_t B_stride_k1,
                                const void* B, size_t C_in_stride_m,
                                const void* C_in, size_t C_out_stride_m,
                                void* C_out, dot_kernel_state* /*state*/) {
  rvv_dot_k<float, vfloat32m2_t, 4, 1>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}
 
void dot_fp32_1x1x4v_1x1x4v_rvv(size_t M, size_t N, size_t K3, size_t K2,
                                size_t K1, size_t A_stride_m,
                                size_t A_stride_k3, size_t A_stride_k2,
                                const void* A, size_t B_stride_k3,
                                size_t B_stride_k2, size_t B_stride_k1,
                                const void* B, size_t C_in_stride_m,
                                const void* C_in, size_t C_out_stride_m,
                                void* C_out, dot_kernel_state* /*state*/) {
  rvv_dot_k<float, vfloat32m4_t, 1, 2>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}
 
void dot_fp32_2x1x4v_1x1x4v_rvv(size_t M, size_t N, size_t K3, size_t K2,
                                size_t K1, size_t A_stride_m,
                                size_t A_stride_k3, size_t A_stride_k2,
                                const void* A, size_t B_stride_k3,
                                size_t B_stride_k2, size_t B_stride_k1,
                                const void* B, size_t C_in_stride_m,
                                const void* C_in, size_t C_out_stride_m,
                                void* C_out, dot_kernel_state* /*state*/) {
  rvv_dot_k<float, vfloat32m4_t, 2, 1>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}
 
#ifdef YNN_ENABLE_FP64
void dot_fp64_1x1xv_1x1xv_rvv(size_t M, size_t N, size_t K3, size_t K2,
                              size_t K1, size_t A_stride_m, size_t A_stride_k3,
                              size_t A_stride_k2, const void* A,
                              size_t B_stride_k3, size_t B_stride_k2,
                              size_t B_stride_k1, const void* B,
                              size_t C_in_stride_m, const void* C_in,
                              size_t C_out_stride_m, void* C_out,
                              dot_kernel_state* /*state*/) {
  rvv_dot_k<double, vfloat64m1_t, 1, 4>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}
 
void dot_fp64_2x1xv_1x1xv_rvv(size_t M, size_t N, size_t K3, size_t K2,
                              size_t K1, size_t A_stride_m, size_t A_stride_k3,
                              size_t A_stride_k2, const void* A,
                              size_t B_stride_k3, size_t B_stride_k2,
                              size_t B_stride_k1, const void* B,
                              size_t C_in_stride_m, const void* C_in,
                              size_t C_out_stride_m, void* C_out,
                              dot_kernel_state* /*state*/) {
  rvv_dot_k<double, vfloat64m1_t, 2, 2>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}
 
void dot_fp64_4x1xv_1x1xv_rvv(size_t M, size_t N, size_t K3, size_t K2,
                              size_t K1, size_t A_stride_m, size_t A_stride_k3,
                              size_t A_stride_k2, const void* A,
                              size_t B_stride_k3, size_t B_stride_k2,
                              size_t B_stride_k1, const void* B,
                              size_t C_in_stride_m, const void* C_in,
                              size_t C_out_stride_m, void* C_out,
                              dot_kernel_state* /*state*/) {
  rvv_dot_k<double, vfloat64m1_t, 4, 1>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}
 
void dot_fp64_1x1x2v_1x1x2v_rvv(size_t M, size_t N, size_t K3, size_t K2,
                                size_t K1, size_t A_stride_m,
                                size_t A_stride_k3, size_t A_stride_k2,
                                const void* A, size_t B_stride_k3,
                                size_t B_stride_k2, size_t B_stride_k1,
                                const void* B, size_t C_in_stride_m,
                                const void* C_in, size_t C_out_stride_m,
                                void* C_out, dot_kernel_state* /*state*/) {
  rvv_dot_k<double, vfloat64m2_t, 1, 4>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}
 
void dot_fp64_2x1x2v_1x1x2v_rvv(size_t M, size_t N, size_t K3, size_t K2,
                                size_t K1, size_t A_stride_m,
                                size_t A_stride_k3, size_t A_stride_k2,
                                const void* A, size_t B_stride_k3,
                                size_t B_stride_k2, size_t B_stride_k1,
                                const void* B, size_t C_in_stride_m,
                                const void* C_in, size_t C_out_stride_m,
                                void* C_out, dot_kernel_state* /*state*/) {
  rvv_dot_k<double, vfloat64m2_t, 2, 2>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}
 
void dot_fp64_4x1x2v_1x1x2v_rvv(size_t M, size_t N, size_t K3, size_t K2,
                                size_t K1, size_t A_stride_m,
                                size_t A_stride_k3, size_t A_stride_k2,
                                const void* A, size_t B_stride_k3,
                                size_t B_stride_k2, size_t B_stride_k1,
                                const void* B, size_t C_in_stride_m,
                                const void* C_in, size_t C_out_stride_m,
                                void* C_out, dot_kernel_state* /*state*/) {
  rvv_dot_k<double, vfloat64m2_t, 4, 1>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}
 
void dot_fp64_1x1x4v_1x1x4v_rvv(size_t M, size_t N, size_t K3, size_t K2,
                                size_t K1, size_t A_stride_m,
                                size_t A_stride_k3, size_t A_stride_k2,
                                const void* A, size_t B_stride_k3,
                                size_t B_stride_k2, size_t B_stride_k1,
                                const void* B, size_t C_in_stride_m,
                                const void* C_in, size_t C_out_stride_m,
                                void* C_out, dot_kernel_state* /*state*/) {
  rvv_dot_k<double, vfloat64m4_t, 1, 2>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}
 
void dot_fp64_2x1x4v_1x1x4v_rvv(size_t M, size_t N, size_t K3, size_t K2,
                                size_t K1, size_t A_stride_m,
                                size_t A_stride_k3, size_t A_stride_k2,
                                const void* A, size_t B_stride_k3,
                                size_t B_stride_k2, size_t B_stride_k1,
                                const void* B, size_t C_in_stride_m,
                                const void* C_in, size_t C_out_stride_m,
                                void* C_out, dot_kernel_state* /*state*/) {
  rvv_dot_k<double, vfloat64m4_t, 2, 1>(
      M, N, K3, K2, K1, A_stride_m, A_stride_k3, A_stride_k2, A, B_stride_k3,
      B_stride_k2, B_stride_k1, B, C_in_stride_m, C_in, C_out_stride_m, C_out);
}
#endif  // YNN_ENABLE_FP64

} // namespace ynn

