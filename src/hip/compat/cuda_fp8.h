// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Minimal CUDA FP8 shim for AMD ROCm HIP (-DYSKN_HIP=ON).
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

struct __nv_fp8_e4m3 {
  unsigned char __x;
  __host__ __device__ __nv_fp8_e4m3() = default;
  __host__ __device__ explicit __nv_fp8_e4m3(float f);   // round to nearest even, saturating (defined below)
  __host__ __device__ explicit operator float() const {
    const unsigned s = (__x >> 7) & 1u;
    const unsigned e = (__x >> 3) & 15u;
    const unsigned m = __x & 7u;
    if (e == 0u) {
      const float v = static_cast<float>(m) * (1.0f / 512.0f);
      return s ? -v : v;
    }
    if (e == 15u && m == 7u) return __uint_as_float(0x7FC00000u);
    const unsigned fbits = (s << 31) | ((e + 120u) << 23) | (m << 20);
    return __uint_as_float(fbits);
  }
};

struct __nv_fp8_e5m2 {
  unsigned char __x;
  __host__ __device__ __nv_fp8_e5m2() = default;
};

// Conversions used by the Qwen4 engine (src/qwen4): E4M3 (bias 7, max 448, NaN = S.1111.111) <-> half / float, in software.
typedef unsigned char __nv_fp8_storage_t;
typedef unsigned short __nv_fp8x2_storage_t;
enum __nv_fp8_interpretation_t { __NV_E4M3, __NV_E5M2 };
enum __nv_saturation_t { __NV_NOSAT, __NV_SATFINITE };
__host__ __device__ inline float yskn_e4m3_to_float(unsigned char x) {
  const unsigned s = (x >> 7) & 1u, e = (x >> 3) & 15u, m = x & 7u;
  float v;
  if (e == 15u && m == 7u) v = __uint_as_float(0x7FC00000u);
  else if (e == 0u) v = static_cast<float>(m) * (1.0f / 512.0f);
  else v = __uint_as_float(((e + 120u) << 23) | (m << 20));
  return s ? -v : v;
}
__host__ __device__ inline __half_raw __nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t x, __nv_fp8_interpretation_t) {
  __half_raw r; r.data = static_cast<_Float16>(yskn_e4m3_to_float(x)); return r;
}
__host__ __device__ inline __half2_raw __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t x, __nv_fp8_interpretation_t k) {
  __half2_raw r; r.x = __nv_cvt_fp8_to_halfraw((unsigned char)(x & 0xFFu), k); r.y = __nv_cvt_fp8_to_halfraw((unsigned char)(x >> 8), k); return r;
}
// float -> E4M3, round to nearest even; with __NV_SATFINITE values beyond 448 become +-448 (NaN stays NaN).
__host__ __device__ inline __nv_fp8_storage_t __nv_cvt_float_to_fp8(float f, __nv_saturation_t sat, __nv_fp8_interpretation_t) {
  const unsigned u = __float_as_uint(f), s = (u >> 31) << 7;
  const float a = fabsf(f);
  if (a != a) return (unsigned char)(s | 0x7Fu);
  if (a >= 464.0f) return (unsigned char)(s | (sat == __NV_SATFINITE ? 0x7Eu : 0x7Fu));   // 464 rounds past 448
  if (a < 0.015625f) {                                     // subnormal: multiples of 2^-9
    const float q = rintf(a * 512.0f);                     // rintf: round half to even
    return (unsigned char)(s | (unsigned)q);               // q == 8 is the smallest normal (e = 1, m = 0)
  }
  const unsigned au = __float_as_uint(a);
  unsigned e = (au >> 23) - 127u + 7u, m = (au >> 20) & 7u;
  const unsigned rest = au & 0xFFFFFu, half = 0x80000u;
  if (rest > half || (rest == half && (m & 1u))) { if (++m == 8u) { m = 0u; ++e; } }
  if (e > 15u || (e == 15u && m == 7u)) return (unsigned char)(s | (sat == __NV_SATFINITE ? 0x7Eu : 0x7Fu));
  return (unsigned char)(s | (e << 3) | m);
}
__host__ __device__ inline __nv_fp8_e4m3::__nv_fp8_e4m3(float f) : __x(__nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3)) {}
