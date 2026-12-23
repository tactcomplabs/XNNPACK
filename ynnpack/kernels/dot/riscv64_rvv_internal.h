#ifndef XNNPACK_YNNPACK_KERNELS_DOT_RISCV64_RVV_INTERNAL_H_
#define XNNPACK_YNNPACK_KERNELS_DOT_RISCV64_RVV_INTERNAL_H_

#include <riscv_vector.h>

#include <cstddef>

#include "ynnpack/base/base.h"

namespace ynn {

template <typename V>
inline constexpr size_t rvv_lmul = 0;
template <>
inline constexpr size_t rvv_lmul<vfloat32m1_t> = 1;
template <>
inline constexpr size_t rvv_lmul<vfloat32m2_t> = 2;
template <>
inline constexpr size_t rvv_lmul<vfloat32m4_t> = 4;
template <>
inline constexpr size_t rvv_lmul<vfloat32m8_t> = 8;
template <>
inline constexpr size_t rvv_lmul<vfloat64m1_t> = 1;
template <>
inline constexpr size_t rvv_lmul<vfloat64m2_t> = 2;
template <>
inline constexpr size_t rvv_lmul<vfloat64m4_t> = 4;
template <>
inline constexpr size_t rvv_lmul<vfloat64m8_t> = 8;

// Helpers to call the right RVV intrinsics for the vector type `V`. The
// arithmetic and store intrinsics are overloaded already.
template <typename V>
size_t rvv_setvl(size_t n);
template <>
YNN_ALWAYS_INLINE size_t rvv_setvl<vfloat32m1_t>(size_t n) {
  return __riscv_vsetvl_e32m1(n);
}
template <>
YNN_ALWAYS_INLINE size_t rvv_setvl<vfloat32m2_t>(size_t n) {
  return __riscv_vsetvl_e32m2(n);
}
template <>
YNN_ALWAYS_INLINE size_t rvv_setvl<vfloat32m4_t>(size_t n) {
  return __riscv_vsetvl_e32m4(n);
}
template <>
YNN_ALWAYS_INLINE size_t rvv_setvl<vfloat32m8_t>(size_t n) {
  return __riscv_vsetvl_e32m8(n);
}
template <>
YNN_ALWAYS_INLINE size_t rvv_setvl<vfloat64m1_t>(size_t n) {
  return __riscv_vsetvl_e64m1(n);
}
template <>
YNN_ALWAYS_INLINE size_t rvv_setvl<vfloat64m2_t>(size_t n) {
  return __riscv_vsetvl_e64m2(n);
}
template <>
YNN_ALWAYS_INLINE size_t rvv_setvl<vfloat64m4_t>(size_t n) {
  return __riscv_vsetvl_e64m4(n);
}
template <>
YNN_ALWAYS_INLINE size_t rvv_setvl<vfloat64m8_t>(size_t n) {
  return __riscv_vsetvl_e64m8(n);
}

template <typename V>
size_t rvv_setvlmax();
template <>
YNN_ALWAYS_INLINE size_t rvv_setvlmax<vfloat32m1_t>() {
  return __riscv_vsetvlmax_e32m1();
}
template <>
YNN_ALWAYS_INLINE size_t rvv_setvlmax<vfloat32m2_t>() {
  return __riscv_vsetvlmax_e32m2();
}
template <>
YNN_ALWAYS_INLINE size_t rvv_setvlmax<vfloat32m4_t>() {
  return __riscv_vsetvlmax_e32m4();
}
template <>
YNN_ALWAYS_INLINE size_t rvv_setvlmax<vfloat32m8_t>() {
  return __riscv_vsetvlmax_e32m8();
}
template <>
YNN_ALWAYS_INLINE size_t rvv_setvlmax<vfloat64m1_t>() {
  return __riscv_vsetvlmax_e64m1();
}
template <>
YNN_ALWAYS_INLINE size_t rvv_setvlmax<vfloat64m2_t>() {
  return __riscv_vsetvlmax_e64m2();
}
template <>
YNN_ALWAYS_INLINE size_t rvv_setvlmax<vfloat64m4_t>() {
  return __riscv_vsetvlmax_e64m4();
}
template <>
YNN_ALWAYS_INLINE size_t rvv_setvlmax<vfloat64m8_t>() {
  return __riscv_vsetvlmax_e64m8();
}



template <typename V>
V rvv_zero(size_t vl);
template <>
YNN_ALWAYS_INLINE vfloat32m1_t rvv_zero<vfloat32m1_t>(size_t vl) {
  return __riscv_vfmv_v_f_f32m1(0.0f, vl);
}
template <>
YNN_ALWAYS_INLINE vfloat32m2_t rvv_zero<vfloat32m2_t>(size_t vl) {
  return __riscv_vfmv_v_f_f32m2(0.0f, vl);
}
template <>
YNN_ALWAYS_INLINE vfloat32m4_t rvv_zero<vfloat32m4_t>(size_t vl) {
  return __riscv_vfmv_v_f_f32m4(0.0f, vl);
}
template <>
YNN_ALWAYS_INLINE vfloat32m8_t rvv_zero<vfloat32m8_t>(size_t vl) {
  return __riscv_vfmv_v_f_f32m8(0.0f, vl);
}
template <>
YNN_ALWAYS_INLINE vfloat64m1_t rvv_zero<vfloat64m1_t>(size_t vl) {
  return __riscv_vfmv_v_f_f64m1(0.0, vl);
}
template <>
YNN_ALWAYS_INLINE vfloat64m2_t rvv_zero<vfloat64m2_t>(size_t vl) {
  return __riscv_vfmv_v_f_f64m2(0.0, vl);
}
template <>
YNN_ALWAYS_INLINE vfloat64m4_t rvv_zero<vfloat64m4_t>(size_t vl) {
  return __riscv_vfmv_v_f_f64m4(0.0, vl);
}
template <>
YNN_ALWAYS_INLINE vfloat64m8_t rvv_zero<vfloat64m8_t>(size_t vl) {
  return __riscv_vfmv_v_f_f64m8(0.0, vl);
}

template <typename V>
V rvv_load(const void* ptr, size_t vl);
template <>
YNN_ALWAYS_INLINE vfloat32m1_t rvv_load<vfloat32m1_t>(const void* ptr,
                                                      size_t vl) {
  return __riscv_vle32_v_f32m1(static_cast<const float*>(ptr), vl);
}
template <>
YNN_ALWAYS_INLINE vfloat32m2_t rvv_load<vfloat32m2_t>(const void* ptr,
                                                      size_t vl) {
  return __riscv_vle32_v_f32m2(static_cast<const float*>(ptr), vl);
}
template <>
YNN_ALWAYS_INLINE vfloat32m4_t rvv_load<vfloat32m4_t>(const void* ptr,
                                                      size_t vl) {
  return __riscv_vle32_v_f32m4(static_cast<const float*>(ptr), vl);
}
template <>
YNN_ALWAYS_INLINE vfloat32m8_t rvv_load<vfloat32m8_t>(const void* ptr,
                                                      size_t vl) {
  return __riscv_vle32_v_f32m8(static_cast<const float*>(ptr), vl);
}
template <>
YNN_ALWAYS_INLINE vfloat64m1_t rvv_load<vfloat64m1_t>(const void* ptr,
                                                      size_t vl) {
  return __riscv_vle64_v_f64m1(static_cast<const double*>(ptr), vl);
}
template <>
YNN_ALWAYS_INLINE vfloat64m2_t rvv_load<vfloat64m2_t>(const void* ptr,
                                                      size_t vl) {
  return __riscv_vle64_v_f64m2(static_cast<const double*>(ptr), vl);
}
template <>
YNN_ALWAYS_INLINE vfloat64m4_t rvv_load<vfloat64m4_t>(const void* ptr,
                                                      size_t vl) {
  return __riscv_vle64_v_f64m4(static_cast<const double*>(ptr), vl);
}
template <>
YNN_ALWAYS_INLINE vfloat64m8_t rvv_load<vfloat64m8_t>(const void* ptr,
                                                      size_t vl) {
  return __riscv_vle64_v_f64m8(static_cast<const double*>(ptr), vl);
}

YNN_ALWAYS_INLINE void rvv_store(void* ptr, vfloat32m1_t v, size_t vl) {
  __riscv_vse32(static_cast<float*>(ptr), v, vl);
}
YNN_ALWAYS_INLINE void rvv_store(void* ptr, vfloat32m2_t v, size_t vl) {
  __riscv_vse32(static_cast<float*>(ptr), v, vl);
}
YNN_ALWAYS_INLINE void rvv_store(void* ptr, vfloat32m4_t v, size_t vl) {
  __riscv_vse32(static_cast<float*>(ptr), v, vl);
}
YNN_ALWAYS_INLINE void rvv_store(void* ptr, vfloat32m8_t v, size_t vl) {
  __riscv_vse32(static_cast<float*>(ptr), v, vl);
}
YNN_ALWAYS_INLINE void rvv_store(void* ptr, vfloat64m1_t v, size_t vl) {
  __riscv_vse64(static_cast<double*>(ptr), v, vl);
}
YNN_ALWAYS_INLINE void rvv_store(void* ptr, vfloat64m2_t v, size_t vl) {
  __riscv_vse64(static_cast<double*>(ptr), v, vl);
}
YNN_ALWAYS_INLINE void rvv_store(void* ptr, vfloat64m4_t v, size_t vl) {
  __riscv_vse64(static_cast<double*>(ptr), v, vl);
}
YNN_ALWAYS_INLINE void rvv_store(void* ptr, vfloat64m8_t v, size_t vl) {
  __riscv_vse64(static_cast<double*>(ptr), v, vl);
}

// Returns the sum of the first `vl` elements of `v`.
YNN_ALWAYS_INLINE float rvv_reduce_sum(vfloat32m1_t v, size_t vl) {
  return __riscv_vfmv_f(
      __riscv_vfredusum(v, __riscv_vfmv_s_f_f32m1(0.0f, 1), vl));
}
YNN_ALWAYS_INLINE float rvv_reduce_sum(vfloat32m2_t v, size_t vl) {
  return __riscv_vfmv_f(
      __riscv_vfredusum(v, __riscv_vfmv_s_f_f32m1(0.0f, 1), vl));
}
YNN_ALWAYS_INLINE float rvv_reduce_sum(vfloat32m4_t v, size_t vl) {
  return __riscv_vfmv_f(
      __riscv_vfredusum(v, __riscv_vfmv_s_f_f32m1(0.0f, 1), vl));
}
YNN_ALWAYS_INLINE double rvv_reduce_sum(vfloat64m1_t v, size_t vl) {
  return __riscv_vfmv_f(
      __riscv_vfredusum(v, __riscv_vfmv_s_f_f64m1(0.0, 1), vl));
}
YNN_ALWAYS_INLINE double rvv_reduce_sum(vfloat64m2_t v, size_t vl) {
  return __riscv_vfmv_f(
      __riscv_vfredusum(v, __riscv_vfmv_s_f_f64m1(0.0, 1), vl));
}
YNN_ALWAYS_INLINE double rvv_reduce_sum(vfloat64m4_t v, size_t vl) {
  return __riscv_vfmv_f(
      __riscv_vfredusum(v, __riscv_vfmv_s_f_f64m1(0.0, 1), vl));
}

}  // namespace ynn

#endif  // XNNPACK_YNNPACK_KERNELS_DOT_RISCV64_RVV_INTERNAL_H_
