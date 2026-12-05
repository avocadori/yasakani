// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Minimal CUDA FP4 (E2M1) shim for AMD ROCm HIP: the conversions the Qwen4 engine uses, in software.
// E2M1 values: 0, 0.5, 1, 1.5, 2, 3, 4, 6 (sign in bit 3); a byte holds two values, the low nibble first.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "cuda_fp8.h"

enum __nv_fp4_interpretation_t { __NV_E2M1 };
typedef unsigned char __nv_fp4x2_storage_t;
#ifndef cudaRoundNearest
#define cudaRoundNearest 0
#endif

__host__ __device__ inline unsigned short yskn_e2m1_to_half_bits(unsigned nib) {
  // half bits of 0, 0.5, 1, 1.5, 2, 3, 4, 6
  const unsigned short t[8] = {0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600};
  return (unsigned short)(t[nib & 7u] | ((nib & 8u) << 12));
}
__host__ __device__ inline __half2_raw __nv_cvt_fp4x2_to_halfraw2(__nv_fp4x2_storage_t x, __nv_fp4_interpretation_t) {
  __half2_raw r; r.x.x = yskn_e2m1_to_half_bits(x & 0xFu); r.y.x = yskn_e2m1_to_half_bits(x >> 4); return r;
}
// float -> E2M1, round to nearest even, saturating at +-6.
__host__ __device__ inline unsigned yskn_float_to_e2m1(float f) {
  const unsigned s = (__float_as_uint(f) >> 31) << 3;
  const float a = fabsf(f);
  unsigned q;
  if (!(a > 0.25f)) q = 0u;                 // ties to even: 0.25 -> 0 (also NaN -> 0)
  else if (a < 0.75f) q = 1u;               // 0.5
  else if (a <= 1.25f) q = 2u;              // 1 (1.25 tie -> 1.0, even mantissa)
  else if (a < 1.75f) q = 3u;               // 1.5
  else if (a <= 2.5f) q = 4u;               // 2 (2.5 tie -> 2)
  else if (a < 3.5f) q = 5u;                // 3
  else if (a <= 5.0f) q = 6u;               // 4 (5 tie -> 4)
  else q = 7u;                              // 6
  return s | q;
}
template <typename R>
__host__ __device__ inline __nv_fp4x2_storage_t __nv_cvt_float2_to_fp4x2(float2 v, __nv_fp4_interpretation_t, R) {
  return (unsigned char)(yskn_float_to_e2m1(v.x) | (yskn_float_to_e2m1(v.y) << 4));
}
