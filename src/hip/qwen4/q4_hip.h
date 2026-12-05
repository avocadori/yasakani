// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Force-included into every Qwen4 engine source of the AMD ROCm HIP build (CMakeLists.txt, YSKN_WITH_QWEN4 with YSKN_HIP),
// after src/hip/compat/cuda_runtime.h. RDNA 4 (gfx1200 / gfx1201) only.
//
// * The engine picks its kernels from the compute capability. HIP reports gfx1201 as 12.0, which would select the
//   Blackwell paths (FP4 tensor-core MMA, programmatic dependent launch) that do not exist on AMD. The Qwen4 engine
//   therefore sees 8.x: the Ampere paths, whose mma.sync tiles run through yskn_hip (src/hip/rdna4/rdna4_helpers.cuh).
// * cudaLaunchKernelEx (only reached with programmatic dependent launch, which is off) and the event record flags map to
//   plain launches and records.
#pragma once
#include <hip/hip_runtime.h>
#include "../compat/cuda_fp16.h"
#include "../compat/cuda_bf16.h"
#include "../compat/cuda_fp8.h"
#include "../compat/cuda_fp4.h"
#include "../rdna4/rdna4_helpers.cuh"

inline cudaError_t yskn_q4_hip_device_attribute(int* v, hipDeviceAttribute_t a, int dev) {
  const cudaError_t e = hipDeviceGetAttribute(v, a, dev);
  if (e == hipSuccess && a == hipDeviceAttributeComputeCapabilityMajor) *v = 8;
  if (e == hipSuccess && a == hipDeviceAttributeComputeCapabilityMinor) *v = 6;
  return e;
}
#define cudaDeviceGetAttribute yskn_q4_hip_device_attribute

// q4_vision.hpp declares `struct CUstream_st; typedef CUstream_st* cudaStream_t;`: make that the HIP stream type.
#define CUstream_st ihipStream_t

#define cudaEventRecordExternal hipEventRecordExternal
inline cudaError_t cudaEventRecordWithFlags(cudaEvent_t e, cudaStream_t s, unsigned flags) { return hipEventRecordWithFlags(e, s, flags); }
#define cudaSharedmemCarveoutMaxShared 100

enum cudaLaunchAttributeID { cudaLaunchAttributeProgrammaticStreamSerialization = 1 };
struct cudaLaunchAttributeValue { int programmaticStreamSerializationAllowed; };
struct cudaLaunchAttribute { cudaLaunchAttributeID id; cudaLaunchAttributeValue val; };
struct cudaLaunchConfig_t {
  dim3 gridDim, blockDim; size_t dynamicSmemBytes; cudaStream_t stream; cudaLaunchAttribute* attrs; unsigned numAttrs;
};
template <typename... P, typename... A>
inline cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* c, void (*fn)(P...), A... args) {
  hipLaunchKernelGGL(fn, c->gridDim, c->blockDim, c->dynamicSmemBytes, c->stream, static_cast<P>(args)...);
  return hipGetLastError();
}

namespace yskn_hip {
// cvt.rna.tf32.f32: round to the 10-bit tf32 mantissa, ties away from zero (the low 13 bits become zero).
__device__ __forceinline__ unsigned f2tf32_rna(float x) {
  unsigned u = __float_as_uint(x);
  if ((u & 0x7f800000u) != 0x7f800000u) u += 0x1000u;
  return u & 0xffffe000u;
}
// mma.sync m16n8k8 .tf32 -> .f32. groupID g = lane >> 2, t = lane & 3.
//   A reg0: row g, k t; reg1: row g+8, k t; reg2: row g, k t+4; reg3: row g+8, k t+4.  B reg0: k t, col g; reg1: k t+4, col g.
//   The tensor core reads 19 bits of each operand (the low 13 bits are ignored).
__device__ __forceinline__ void mma_tf32(float* c, const unsigned* a, unsigned b0, unsigned b1) {
  const int lane = __lane_id(), g = lane >> 2, t = lane & 3;
  float c0 = c[0], c1 = c[1], c2 = c[2], c3 = c[3];
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int la = 4 * g + q, lb0 = 8 * t + q, lb1 = 8 * t + 4 + q;
    const float A0 = __uint_as_float(__shfl(a[0], la) & 0xffffe000u), A1 = __uint_as_float(__shfl(a[1], la) & 0xffffe000u);
    const float A2 = __uint_as_float(__shfl(a[2], la) & 0xffffe000u), A3 = __uint_as_float(__shfl(a[3], la) & 0xffffe000u);
    const float B0c0 = __uint_as_float(__shfl(b0, lb0) & 0xffffe000u), B1c0 = __uint_as_float(__shfl(b1, lb0) & 0xffffe000u);
    const float B0c1 = __uint_as_float(__shfl(b0, lb1) & 0xffffe000u), B1c1 = __uint_as_float(__shfl(b1, lb1) & 0xffffe000u);
    c0 += A0 * B0c0 + A2 * B1c0; c1 += A0 * B0c1 + A2 * B1c1;
    c2 += A1 * B0c0 + A3 * B1c0; c3 += A1 * B0c1 + A3 * B1c1;
  }
  c[0] = c0; c[1] = c1; c[2] = c2; c[3] = c3;
}
}  // namespace yskn_hip
