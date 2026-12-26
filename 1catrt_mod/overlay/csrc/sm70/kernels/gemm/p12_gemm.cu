#include <type_traits>
// SPDX-License-Identifier: Apache-2.0
// LLM-Fold12 (P12) Lossless 12-bit BF16 Linear for SM70 (Tesla V100).
// - Decode (M <= 12): warp-per-row 128-bit coalesced GEMV, 4-wide __byte_perm PRMT LUT decode,
//   exact FP32 FMA accumulation, CSR escape addition, zero local memory spill.
// - Prefill (M > 12): tiled 128-bit unpack to FP16 workspace + cuBLASLt FP16 GEMM (FP32 acc).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include "../common/sm70_common.cuh"
#include "dense_tiled_hmma.cuh"
#include "fp16_gemm_common.cuh"
#include "onecat/ops_gemm.h"
#include <cuda_fp16.h>
#include <stdint.h>

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::warp_reduce_sum;

struct P12Lut4 {
  uint32_t w0;
  uint32_t w1;
  uint32_t w2;
  uint32_t w3;
};

__device__ __forceinline__ P12Lut4 p12_load_lut4(const uint8_t* exp_lut) {
  const uint4 v = __ldg(reinterpret_cast<const uint4*>(exp_lut));
  return P12Lut4{v.x, v.y, v.z, v.w};
}

__device__ __forceinline__ uint32_t p12_lut_exp4(uint32_t c4, P12Lut4 lut) {
  const uint32_t sel = c4 & 0x7777u;
  const uint32_t e_lo = __byte_perm(lut.w0, lut.w1, sel);
  const uint32_t e_hi = __byte_perm(lut.w2, lut.w3, sel);
  const uint32_t m = __byte_perm(0u, 0xFFFFFFFFu, (c4 >> 1) & 0x4444u);
  return (e_lo & ~m) | (e_hi & m);
}

__device__ __forceinline__ void p12_decode4_f32(
    uint32_t sm4, uint32_t c4, P12Lut4 lut,
    float& w0, float& w1, float& w2, float& w3) {
  const uint32_t exp4 = p12_lut_exp4(c4, lut);
  const uint32_t sm01 = __byte_perm(sm4, 0u, 0x4140u);
  const uint32_t ex01 = __byte_perm(exp4, 0u, 0x4140u);
  const uint32_t bf01 = ((sm01 & 0x00800080u) << 8) | (ex01 << 7) | (sm01 & 0x007F007Fu);
  const uint32_t sm23 = __byte_perm(sm4, 0u, 0x4342u);
  const uint32_t ex23 = __byte_perm(exp4, 0u, 0x4342u);
  const uint32_t bf23 = ((sm23 & 0x00800080u) << 8) | (ex23 << 7) | (sm23 & 0x007F007Fu);
  w0 = __uint_as_float(bf01 << 16);
  w1 = __uint_as_float(bf01 & 0xFFFF0000u);
  w2 = __uint_as_float(bf23 << 16);
  w3 = __uint_as_float(bf23 & 0xFFFF0000u);
}

__device__ __forceinline__ void p12_decode4_h2(
    uint32_t sm4, uint32_t c4, P12Lut4 lut, __half2& h01, __half2& h23) {
  float w0, w1, w2, w3;
  p12_decode4_f32(sm4, c4, lut, w0, w1, w2, w3);
  h01 = __floats2half2_rn(w0, w1);
  h23 = __floats2half2_rn(w2, w3);
}

template <int M_BATCH>
__global__ void __launch_bounds__(128, M_BATCH <= 2 ? 8 : (M_BATCH <= 5 ? 6 : 4))
k_gemv_p12_h16_vec16(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int rows,
    int cols,
    int has_escapes) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= rows) return;

  const P12Lut4 lut = p12_load_lut4(exp_lut);
  const int n16 = cols >> 4;
  const int n8 = cols >> 3;
  const uint4* a16 = reinterpret_cast<const uint4*>(sm + (size_t)r * cols);
  const uint2* e16 = reinterpret_cast<const uint2*>(ex + (size_t)r * (cols >> 1));

  float acc[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

  if constexpr (M_BATCH == 1) {
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    float a = 0.0f;
    for (int q = lane; q < n16; q += 32) {
      const uint4 v4 = __ldcs(a16 + q);
      const uint2 c2 = __ldcs(e16 + q);
      const uint4 xv0 = __ldg(x8 + (q << 1));
      const uint4 xv1 = __ldg(x8 + (q << 1) + 1);
      const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
      const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
      float w0, w1, w2, w3;
      float2 f0, f1;

      p12_decode4_f32(v4.x, c2.x & 0xFFFFu, lut, w0, w1, w2, w3);
      f0 = __half22float2(xh0[0]); f1 = __half22float2(xh0[1]);
      a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a); a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);

      p12_decode4_f32(v4.y, c2.x >> 16, lut, w0, w1, w2, w3);
      f0 = __half22float2(xh0[2]); f1 = __half22float2(xh0[3]);
      a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a); a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);

      p12_decode4_f32(v4.z, c2.y & 0xFFFFu, lut, w0, w1, w2, w3);
      f0 = __half22float2(xh1[0]); f1 = __half22float2(xh1[1]);
      a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a); a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);

      p12_decode4_f32(v4.w, c2.y >> 16, lut, w0, w1, w2, w3);
      f0 = __half22float2(xh1[2]); f1 = __half22float2(xh1[3]);
      a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a); a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);
    }
    acc[0] = a;
  } else if constexpr (M_BATCH <= 6) {
    const uint4* x8_base = reinterpret_cast<const uint4*>(x);
    for (int q = lane; q < n16; q += 32) {
      const uint4 v4 = __ldcs(a16 + q);
      const uint2 c2 = __ldcs(e16 + q);
      float w0, w1, w2, w3, w4, w5, w6, w7;

      p12_decode4_f32(v4.x, c2.x & 0xFFFFu, lut, w0, w1, w2, w3);
      p12_decode4_f32(v4.y, c2.x >> 16, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        const uint4 xv = __ldg(x8_base + (size_t)m * n8 + (q << 1));
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        float2 f0 = __half22float2(xh[0]);
        float2 f1 = __half22float2(xh[1]);
        float2 f2 = __half22float2(xh[2]);
        float2 f3 = __half22float2(xh[3]);
        float a = acc[m];
        a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a);
        a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);
        a = fmaf(w4, f2.x, a); a = fmaf(w5, f2.y, a);
        a = fmaf(w6, f3.x, a); a = fmaf(w7, f3.y, a);
        acc[m] = a;
      }

      p12_decode4_f32(v4.z, c2.y & 0xFFFFu, lut, w0, w1, w2, w3);
      p12_decode4_f32(v4.w, c2.y >> 16, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        const uint4 xv = __ldg(x8_base + (size_t)m * n8 + (q << 1) + 1);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        float2 f0 = __half22float2(xh[0]);
        float2 f1 = __half22float2(xh[1]);
        float2 f2 = __half22float2(xh[2]);
        float2 f3 = __half22float2(xh[3]);
        float a = acc[m];
        a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a);
        a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);
        a = fmaf(w4, f2.x, a); a = fmaf(w5, f2.y, a);
        a = fmaf(w6, f3.x, a); a = fmaf(w7, f3.y, a);
        acc[m] = a;
      }
    }
  } else {
    const int n4 = cols >> 2;
    const uint2* x4_base = reinterpret_cast<const uint2*>(x);
    for (int q = lane; q < n16; q += 32) {
      const uint4 v4 = __ldcs(a16 + q);
      const uint2 c2 = __ldcs(e16 + q);
      const uint32_t va[4] = {v4.x, v4.y, v4.z, v4.w};
      const uint32_t ca[4] = {c2.x & 0xFFFFu, c2.x >> 16, c2.y & 0xFFFFu, c2.y >> 16};
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        float w0, w1, w2, w3;
        p12_decode4_f32(va[sub], ca[sub], lut, w0, w1, w2, w3);
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
          const uint2 xv = __ldg(x4_base + (size_t)m * n4 + (q << 2) + sub);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
          float a = acc[m];
          a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a);
          a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);
          acc[m] = a;
        }
      }
    }
  }

  // CSR escapes (parallel across warp lanes)
  if (has_escapes && rowptr != nullptr) {
    const int s0 = __ldg(rowptr + r);
    const int s1 = __ldg(rowptr + r + 1);
    for (int i = s0 + lane; i < s1; i += 32) {
      const int c = __ldg(ecol + i);
      const float v = __ldg(eval + i);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = fmaf(v, __half2float(__ldg(x + (size_t)m * cols + c)), acc[m]);
      }
    }
  }

  const float b = (bias != nullptr) ? __half2float(__ldg(bias + r)) : 0.0f;
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float s = warp_reduce_sum(acc[m]);
    if (lane == 0) {
      y[(size_t)m * rows + r] = __float2half_rn(s + b);
    }
  }
}

template <int M_BATCH, bool kGeGlu>
__global__ void __launch_bounds__(128, M_BATCH <= 2 ? 8 : 6)
k_gemv_p12_h16_vec16_glu(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ x,
    __half* __restrict__ out_mid,
    int inter_local,
    int cols,
    int has_escapes) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= inter_local) return;
  const int ru = inter_local + r;

  const P12Lut4 lut = p12_load_lut4(exp_lut);
  const int n16 = cols >> 4;
  const int n8 = cols >> 3;
  const uint4* ag16 = reinterpret_cast<const uint4*>(sm + (size_t)r * cols);
  const uint2* eg16 = reinterpret_cast<const uint2*>(ex + (size_t)r * (cols >> 1));
  const uint4* au16 = reinterpret_cast<const uint4*>(sm + (size_t)ru * cols);
  const uint2* eu16 = reinterpret_cast<const uint2*>(ex + (size_t)ru * (cols >> 1));
  const uint4* x8_base = reinterpret_cast<const uint4*>(x);

  float acc_g[M_BATCH];
  float acc_u[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

  for (int q = lane; q < n16; q += 32) {
    const uint4 vg = __ldcs(ag16 + q);
    const uint2 cg = __ldcs(eg16 + q);
    const uint4 vu = __ldcs(au16 + q);
    const uint2 cu = __ldcs(eu16 + q);

    float g0, g1, g2, g3, g4, g5, g6, g7;
    float u0, u1, u2, u3, u4, u5, u6, u7;
    p12_decode4_f32(vg.x, cg.x & 0xFFFFu, lut, g0, g1, g2, g3);
    p12_decode4_f32(vg.y, cg.x >> 16,     lut, g4, g5, g6, g7);
    p12_decode4_f32(vu.x, cu.x & 0xFFFFu, lut, u0, u1, u2, u3);
    p12_decode4_f32(vu.y, cu.x >> 16,     lut, u4, u5, u6, u7);
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
      const uint4 xv = __ldg(x8_base + (size_t)m * n8 + (q << 1));
      const __half2* xh = reinterpret_cast<const __half2*>(&xv);
      float2 f0 = __half22float2(xh[0]);
      float2 f1 = __half22float2(xh[1]);
      float2 f2 = __half22float2(xh[2]);
      float2 f3 = __half22float2(xh[3]);
      float ag = acc_g[m], au = acc_u[m];
      ag = fmaf(g0, f0.x, ag); ag = fmaf(g1, f0.y, ag);
      ag = fmaf(g2, f1.x, ag); ag = fmaf(g3, f1.y, ag);
      ag = fmaf(g4, f2.x, ag); ag = fmaf(g5, f2.y, ag);
      ag = fmaf(g6, f3.x, ag); ag = fmaf(g7, f3.y, ag);
      au = fmaf(u0, f0.x, au); au = fmaf(u1, f0.y, au);
      au = fmaf(u2, f1.x, au); au = fmaf(u3, f1.y, au);
      au = fmaf(u4, f2.x, au); au = fmaf(u5, f2.y, au);
      au = fmaf(u6, f3.x, au); au = fmaf(u7, f3.y, au);
      acc_g[m] = ag; acc_u[m] = au;
    }

    p12_decode4_f32(vg.z, cg.y & 0xFFFFu, lut, g0, g1, g2, g3);
    p12_decode4_f32(vg.w, cg.y >> 16,     lut, g4, g5, g6, g7);
    p12_decode4_f32(vu.z, cu.y & 0xFFFFu, lut, u0, u1, u2, u3);
    p12_decode4_f32(vu.w, cu.y >> 16,     lut, u4, u5, u6, u7);
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
      const uint4 xv = __ldg(x8_base + (size_t)m * n8 + (q << 1) + 1);
      const __half2* xh = reinterpret_cast<const __half2*>(&xv);
      float2 f0 = __half22float2(xh[0]);
      float2 f1 = __half22float2(xh[1]);
      float2 f2 = __half22float2(xh[2]);
      float2 f3 = __half22float2(xh[3]);
      float ag = acc_g[m], au = acc_u[m];
      ag = fmaf(g0, f0.x, ag); ag = fmaf(g1, f0.y, ag);
      ag = fmaf(g2, f1.x, ag); ag = fmaf(g3, f1.y, ag);
      ag = fmaf(g4, f2.x, ag); ag = fmaf(g5, f2.y, ag);
      ag = fmaf(g6, f3.x, ag); ag = fmaf(g7, f3.y, ag);
      au = fmaf(u0, f0.x, au); au = fmaf(u1, f0.y, au);
      au = fmaf(u2, f1.x, au); au = fmaf(u3, f1.y, au);
      au = fmaf(u4, f2.x, au); au = fmaf(u5, f2.y, au);
      au = fmaf(u6, f3.x, au); au = fmaf(u7, f3.y, au);
      acc_g[m] = ag; acc_u[m] = au;
    }
  }

  if (has_escapes && rowptr != nullptr) {
    const int sg0 = __ldg(rowptr + r), sg1 = __ldg(rowptr + r + 1);
    for (int i = sg0 + lane; i < sg1; i += 32) {
      const int c = __ldg(ecol + i); const float v = __ldg(eval + i);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) acc_g[m] = fmaf(v, __half2float(__ldg(x + (size_t)m * cols + c)), acc_g[m]);
    }
    const int su0 = __ldg(rowptr + ru), su1 = __ldg(rowptr + ru + 1);
    for (int i = su0 + lane; i < su1; i += 32) {
      const int c = __ldg(ecol + i); const float v = __ldg(eval + i);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) acc_u[m] = fmaf(v, __half2float(__ldg(x + (size_t)m * cols + c)), acc_u[m]);
    }
  }

  const float bg = (bias != nullptr) ? __half2float(__ldg(bias + r)) : 0.0f;
  const float bu = (bias != nullptr) ? __half2float(__ldg(bias + ru)) : 0.0f;
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float gv = warp_reduce_sum(acc_g[m]) + bg;
    float uv = warp_reduce_sum(acc_u[m]) + bu;
    if (lane == 0) {
      const float act_g = kGeGlu
          ? (0.5f * gv * (1.0f + tanhf(0.7978845608028654f * gv * (1.0f + 0.044715f * gv * gv))))
          : (gv / (1.0f + __expf(-gv)));
      out_mid[(size_t)m * inter_local + r] = __float2half_rn(act_g * uv);
    }
  }
}

template <int M_BATCH>
__global__ void __launch_bounds__(128, M_BATCH <= 2 ? 8 : 6)
k_gemv_p12_h16_vec16_split4(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ x,
    __half* __restrict__ out0,
    __half* __restrict__ out1,
    __half* __restrict__ out2,
    __half* __restrict__ out3,
    int d0, int d1, int d2, int d3,
    int cols,
    int has_escapes) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  const int rows = d0 + d1 + d2 + d3;
  if (r >= rows) return;

  const P12Lut4 lut = p12_load_lut4(exp_lut);
  const int n16 = cols >> 4;
  const int n8 = cols >> 3;
  const uint4* a16 = reinterpret_cast<const uint4*>(sm + (size_t)r * cols);
  const uint2* e16 = reinterpret_cast<const uint2*>(ex + (size_t)r * (cols >> 1));
  const uint4* x8_base = reinterpret_cast<const uint4*>(x);

  float acc[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

  for (int q = lane; q < n16; q += 32) {
    const uint4 v4 = __ldcs(a16 + q);
    const uint2 c2 = __ldcs(e16 + q);
    float w0, w1, w2, w3, w4, w5, w6, w7;
    p12_decode4_f32(v4.x, c2.x & 0xFFFFu, lut, w0, w1, w2, w3);
    p12_decode4_f32(v4.y, c2.x >> 16,     lut, w4, w5, w6, w7);
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
      const uint4 xv = __ldg(x8_base + (size_t)m * n8 + (q << 1));
      const __half2* xh = reinterpret_cast<const __half2*>(&xv);
      float2 f0 = __half22float2(xh[0]);
      float2 f1 = __half22float2(xh[1]);
      float2 f2 = __half22float2(xh[2]);
      float2 f3 = __half22float2(xh[3]);
      float a = acc[m];
      a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a);
      a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);
      a = fmaf(w4, f2.x, a); a = fmaf(w5, f2.y, a);
      a = fmaf(w6, f3.x, a); a = fmaf(w7, f3.y, a);
      acc[m] = a;
    }
    p12_decode4_f32(v4.z, c2.y & 0xFFFFu, lut, w0, w1, w2, w3);
    p12_decode4_f32(v4.w, c2.y >> 16,     lut, w4, w5, w6, w7);
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
      const uint4 xv = __ldg(x8_base + (size_t)m * n8 + (q << 1) + 1);
      const __half2* xh = reinterpret_cast<const __half2*>(&xv);
      float2 f0 = __half22float2(xh[0]);
      float2 f1 = __half22float2(xh[1]);
      float2 f2 = __half22float2(xh[2]);
      float2 f3 = __half22float2(xh[3]);
      float a = acc[m];
      a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a);
      a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);
      a = fmaf(w4, f2.x, a); a = fmaf(w5, f2.y, a);
      a = fmaf(w6, f3.x, a); a = fmaf(w7, f3.y, a);
      acc[m] = a;
    }
  }
  if (has_escapes && rowptr != nullptr) {
    const int s0 = __ldg(rowptr + r), s1 = __ldg(rowptr + r + 1);
    for (int i = s0 + lane; i < s1; i += 32) {
      const int c = __ldg(ecol + i); const float v = __ldg(eval + i);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) acc[m] = fmaf(v, __half2float(__ldg(x + (size_t)m * cols + c)), acc[m]);
    }
  }
  const float b = (bias != nullptr) ? __half2float(__ldg(bias + r)) : 0.0f;
  __half* dst = out0;
  int dst_stride = d0;
  int dst_col = r;
  if (r >= d0 + d1 + d2) { dst = out3; dst_stride = d3; dst_col = r - (d0 + d1 + d2); }
  else if (r >= d0 + d1) { dst = out2; dst_stride = d2; dst_col = r - (d0 + d1); }
  else if (r >= d0)      { dst = out1; dst_stride = d1; dst_col = r - d0; }
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float s = warp_reduce_sum(acc[m]);
    if (lane == 0) dst[(size_t)m * dst_stride + dst_col] = __float2half_rn(s + b);
  }
}

__global__ void __launch_bounds__(256, 4)
k_esc_p12_h16_range(
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    __half* __restrict__ out,
    int row_offset,
    int num_rows,
    int cols) {
  const int lr = blockIdx.x * blockDim.x + threadIdx.x;
  if (lr >= num_rows) return;
  const int r = row_offset + lr;
  const int s0 = __ldg(rowptr + r);
  const int s1 = __ldg(rowptr + r + 1);
  for (int i = s0; i < s1; ++i) {
    out[(size_t)lr * cols + __ldg(ecol + i)] = __float2half_rn(__ldg(eval + i));
  }
}

__global__ void __launch_bounds__(256, 8)
k_unpack_p12_h16_vec8(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    __half* __restrict__ out,
    size_t n8) {
  const size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= n8) return;
  const P12Lut4 lut = p12_load_lut4(exp_lut);
  const uint2 v2 = __ldg(reinterpret_cast<const uint2*>(sm) + q);
  const uint32_t c1 = __ldg(reinterpret_cast<const uint32_t*>(ex) + q);
  __half2 h[4];
  p12_decode4_h2(v2.x, c1 & 0xFFFFu, lut, h[0], h[1]);
  p12_decode4_h2(v2.y, c1 >> 16, lut, h[2], h[3]);
  reinterpret_cast<uint4*>(out)[q] = *reinterpret_cast<uint4*>(&h[0]);
}

__global__ void __launch_bounds__(256, 4)
k_esc_p12_gemm_add(
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int m,
    int n,
    int k) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n) return;
  const int s0 = __ldg(rowptr + r);
  const int s1 = __ldg(rowptr + r + 1);
  if (s0 >= s1) return;
  for (int row_m = 0; row_m < m; ++row_m) {
    float acc = __half2float(y[(size_t)row_m * n + r]);
    const __half* xm = x + (size_t)row_m * k;
    for (int i = s0; i < s1; ++i) {
      acc = fmaf(__ldg(eval + i), __half2float(__ldg(xm + __ldg(ecol + i))), acc);
    }
    y[(size_t)row_m * n + r] = __float2half_rn(acc);
  }
}

__global__ void __launch_bounds__(256, 4)
k_add_bias_tile_h16(
    __half* __restrict__ y,
    const __half* __restrict__ bias,
    int m,
    int n_total,
    int r0,
    int rn) {
  const size_t total = (size_t)m * (size_t)rn;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int row = (int)(idx / (size_t)rn);
  const int col = (int)(idx % (size_t)rn);
  const size_t out_idx = (size_t)row * (size_t)n_total + (size_t)(r0 + col);
  y[out_idx] = __float2half_rn(__half2float(y[out_idx]) + __half2float(__ldg(bias + r0 + col)));
}


__device__ __forceinline__ uint4 p12_decode8_h16(uint2 sm8, uint32_t ex4, P12Lut4 lut) {
  __half2 h0, h1, h2, h3;
  p12_decode4_h2(sm8.x, ex4 & 0xFFFFu, lut, h0, h1);
  p12_decode4_h2(sm8.y, ex4 >> 16, lut, h2, h3);
  uint4 out;
  out.x = *reinterpret_cast<const uint32_t*>(&h0);
  out.y = *reinterpret_cast<const uint32_t*>(&h1);
  out.z = *reinterpret_cast<const uint32_t*>(&h2);
  out.w = *reinterpret_cast<const uint32_t*>(&h3);
  return out;
}

__device__ __forceinline__ uint4 p12_load8_h16(
    const uint8_t* __restrict__ sm_row,
    const uint8_t* __restrict__ ex_row,
    size_t col8,
    P12Lut4 lut) {
  const uint2 sm8 = __ldcs(reinterpret_cast<const uint2*>(sm_row + col8));
  const uint32_t ex4 = __ldcs(reinterpret_cast<const uint32_t*>(ex_row + (col8 >> 1)));
  return p12_decode8_h16(sm8, ex4, lut);
}

// SM70 Volta HMMA884 TensorCore decode/verify kernel for P12 (2 <= M <= 8, N%32==0, K%64==0).
// TileN=32, BK=128 (with exact K%128==64 tail), 8 warps = 256 threads/CTA,
// 2-stage double-buffered XOR-swizzled 20 KiB SMEM -> 4 CTAs/SM, lmem == 0.
template <int kPushWorld = 0>
__global__ void __launch_bounds__(256, 4)
k_p12_hmma_bk128_n32_m8(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ c,
    uint4* s0_0, uint4* s0_1, uint4* s0_2,
    uint4* s1_0, uint4* s1_1, uint4* s1_2,
    const uint32_t* push_gen,
    int m,
    int n,
    int k,
    int has_escapes) {
  __shared__ __align__(16) uint4 smem_u4[1280];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);

  const P12Lut4 lut = p12_load_lut4(exp_lut);
  const int n_steps = k >> 7;
  const bool do_tail64 = ((k & 64) != 0);

  const int b_r0 = tid >> 4;
  const int b_u4 = tid & 15;
  const int b_c8 = b_u4 << 3;
  const int b_swz = (b_r0 & 7) ^ ((b_r0 & 8) >> 1);
  const int wr_b0 = (b_r0 << 4) | (b_u4 ^ b_swz);
  const int wr_a = (b_r0 << 4) | (b_u4 ^ b_r0);

  const int quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = (quad << 3) | r;
  const int col_swz = r ^ ((quad & 1) << 2);
  const int kw_u4 = warp << 1;
  const int rd_b0 = (col << 4) | (kw_u4 ^ col_swz);
  const int rd_a0 = (r << 4) | (kw_u4 ^ r);

  const int row0 = tile * 32 + b_r0;
  const int row1 = row0 + 16;
  const uint8_t* sm_r0 = sm + static_cast<size_t>(row0) * k;
  const uint8_t* ex_r0 = ex + static_cast<size_t>(row0) * (k >> 1);
  const uint8_t* sm_r1 = sm + static_cast<size_t>(row1) * k;
  const uint8_t* ex_r1 = ex + static_cast<size_t>(row1) * (k >> 1);
  const __half* a_ptr = (tid < 128 && b_r0 < m)
                            ? (a + static_cast<size_t>(b_r0) * k + b_c8)
                            : nullptr;

  if (tid < 128 && b_r0 >= m) {
    smem_u4[1024 + wr_a] = make_uint4(0u, 0u, 0u, 0u);
    smem_u4[1152 + wr_a] = make_uint4(0u, 0u, 0u, 0u);
  }
  size_t k_off = static_cast<size_t>(b_c8);
  if (n_steps > 0) {
    smem_u4[wr_b0] = p12_load8_h16(sm_r0, ex_r0, k_off, lut);
    smem_u4[wr_b0 + 256] = p12_load8_h16(sm_r1, ex_r1, k_off, lut);
    if (a_ptr != nullptr) {
      smem_u4[1024 + wr_a] = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
  }
  __syncthreads();

  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
  int sb_cur = 0;
  int sa_cur = 1024;

  for (int st = 1; st < n_steps; ++st) {
    k_off += 128u;
    const uint2 sm8_0 = __ldcs(reinterpret_cast<const uint2*>(sm_r0 + k_off));
    const uint32_t ex4_0 = __ldcs(reinterpret_cast<const uint32_t*>(ex_r0 + (k_off >> 1)));
    const uint2 sm8_1 = __ldcs(reinterpret_cast<const uint2*>(sm_r1 + k_off));
    const uint32_t ex4_1 = __ldcs(reinterpret_cast<const uint32_t*>(ex_r1 + (k_off >> 1)));
    uint4 na = make_uint4(0u, 0u, 0u, 0u);
    if (a_ptr != nullptr) {
      a_ptr += 128;
      na = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
    onecat::sm70::fp16_detail::hmma_k16_smem_step(
        smem_u4, sb_cur, sa_cur, rd_b0, rd_a0, c0, c1, c2, c3, c4, c5, c6, c7);
    const int sb_nxt = sb_cur ^ 512;
    const int sa_nxt = sa_cur ^ 128;
    smem_u4[sb_nxt + wr_b0] = p12_decode8_h16(sm8_0, ex4_0, lut);
    smem_u4[sb_nxt + wr_b0 + 256] = p12_decode8_h16(sm8_1, ex4_1, lut);
    if (a_ptr != nullptr) {
      smem_u4[sa_nxt + wr_a] = na;
    }
    __syncthreads();
    sb_cur = sb_nxt;
    sa_cur = sa_nxt;
  }

  if (n_steps > 0) {
    onecat::sm70::fp16_detail::hmma_k16_smem_step(
        smem_u4, sb_cur, sa_cur, rd_b0, rd_a0, c0, c1, c2, c3, c4, c5, c6, c7);
  }

  if (do_tail64) {
    const int sb_t = sb_cur ^ 512;
    const int sa_t = sa_cur ^ 128;
    const size_t tail_step = (n_steps > 0) ? 128u : 0u;
    if (b_u4 < 8) {
      smem_u4[sb_t + wr_b0] = p12_load8_h16(sm_r0, ex_r0, k_off + tail_step, lut);
      smem_u4[sb_t + wr_b0 + 256] = p12_load8_h16(sm_r1, ex_r1, k_off + tail_step, lut);
      if (a_ptr != nullptr) {
        smem_u4[sa_t + wr_a] = __ldg(reinterpret_cast<const uint4*>(a_ptr + tail_step));
      }
    }
    __syncthreads();
    if (warp < 4) {
      onecat::sm70::fp16_detail::hmma_k16_smem_step(
          smem_u4, sb_t, sa_t, rd_b0, rd_a0, c0, c1, c2, c3, c4, c5, c6, c7);
    }
  }

  __syncthreads();
  auto sred = reinterpret_cast<float (*)[8][32]>(smem_u4);
  const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int r_o = r_e | 2;
  const int col0 = (quad << 3) | (lane & 2);
  sred[warp][r_e][col0 + 0] = c0;
  sred[warp][r_e][col0 + 1] = c1;
  sred[warp][r_o][col0 + 0] = c2;
  sred[warp][r_o][col0 + 1] = c3;
  sred[warp][r_e][col0 + 4] = c4;
  sred[warp][r_e][col0 + 5] = c5;
  sred[warp][r_o][col0 + 4] = c6;
  sred[warp][r_o][col0 + 5] = c7;
  __syncthreads();

  const int elems = m * 32;
  if (tid < elems) {
    const int rr = tid >> 5;
    const int cc = tid & 31;
    const int out_col = tile * 32 + cc;
    float sum = ((sred[0][rr][cc] + sred[1][rr][cc]) +
                 (sred[2][rr][cc] + sred[3][rr][cc])) +
                ((sred[4][rr][cc] + sred[5][rr][cc]) +
                 (sred[6][rr][cc] + sred[7][rr][cc]));
    if (has_escapes) {
      const int p0 = __ldg(rowptr + out_col);
      const int p1 = __ldg(rowptr + out_col + 1);
      const __half* a_row = a + static_cast<size_t>(rr) * k;
      for (int p = p0; p < p1; ++p) {
        const int ec = __ldg(ecol + p);
        const float ev = __ldg(eval + p);
        sum = fmaf(ev, __half2float(__ldg(a_row + ec)), sum);
      }
    }
    if (bias != nullptr) {
      sum += __half2float(__ldg(bias + out_col));
    }
    c[static_cast<size_t>(rr) * n + out_col] = __float2half_rn(sum);
  }
  if constexpr (kPushWorld == 4) {
    __syncthreads();
    const int total_u4 = m * 4;
    if (tid < total_u4) {
      const uint32_t slot = (onecat::sm70::nvfp4_detail::dp_ld_cv_u32(push_gen) + 1u) & 1u;
      uint4* const tx0 = (slot == 0u) ? s0_0 : s1_0;
      uint4* const tx1 = (slot == 0u) ? s0_1 : s1_1;
      uint4* const tx2 = (slot == 0u) ? s0_2 : s1_2;
      const int rr = tid >> 2;
      const int u4_col = tid & 3;
      const size_t idx_u4 = (static_cast<size_t>(rr) * n + static_cast<size_t>(tile) * 32) >> 3;
      const uint4 v = reinterpret_cast<const uint4*>(c)[idx_u4 + u4_col];
      const uint4 esc = onecat::sm70::dense_detail::dp_escape_u4(v);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx0 + idx_u4 + u4_col, esc);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx1 + idx_u4 + u4_col, esc);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx2 + idx_u4 + u4_col, esc);
    }
  }
}

// Fused P12 HMMA884 TileN=32 (16 gate + 16 up) SwiGLU / GeGLU kernel for 6 <= M <= 8.
template <bool kHasEscapes, bool kGeGlu = false>
__global__ void __launch_bounds__(256, 4)
k_p12_hmma_bk128_n32_m8_glu(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ out_mid,
    int m,
    int inter_local,
    int k) {
  __shared__ __align__(16) uint4 smem_u4[1280];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);
  const int n_steps = k >> 7;
  const P12Lut4 lut = p12_load_lut4(exp_lut);

  const int b_r0 = tid >> 4;
  const int b_u4 = tid & 15;
  const int b_c8 = b_u4 << 3;
  const int b_swz = (b_r0 & 7) ^ ((b_r0 & 8) >> 1);
  const int wr_b0 = (b_r0 << 4) | (b_u4 ^ b_swz);
  const int wr_a = (b_r0 << 4) | (b_u4 ^ b_r0);

  const int quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = (quad << 3) | r;
  const int col_swz = r ^ ((quad & 1) << 2);
  const int kw_u4 = warp << 1;
  const int rd_b0 = (col << 4) | (kw_u4 ^ col_swz);
  const int rd_a0 = (r << 4) | (kw_u4 ^ r);

  const int row0 = tile * 16 + b_r0;
  const int row1 = inter_local + row0;
  const uint8_t* sm_r0 = sm + static_cast<size_t>(row0) * k;
  const uint8_t* ex_r0 = ex + static_cast<size_t>(row0) * (k >> 1);
  const uint8_t* sm_r1 = sm + static_cast<size_t>(row1) * k;
  const uint8_t* ex_r1 = ex + static_cast<size_t>(row1) * (k >> 1);
  const __half* a_ptr = (tid < 128 && b_r0 < m)
                            ? (a + static_cast<size_t>(b_r0) * k + b_c8)
                            : nullptr;
  if (tid < 128 && b_r0 >= m) {
    smem_u4[1024 + wr_a] = make_uint4(0u, 0u, 0u, 0u);
    smem_u4[1152 + wr_a] = make_uint4(0u, 0u, 0u, 0u);
  }
  size_t k_off = static_cast<size_t>(b_c8);
  if (n_steps > 0) {
    smem_u4[wr_b0] = p12_load8_h16(sm_r0, ex_r0, k_off, lut);
    smem_u4[wr_b0 + 256] = p12_load8_h16(sm_r1, ex_r1, k_off, lut);
    if (a_ptr != nullptr) {
      smem_u4[1024 + wr_a] = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
  }
  __syncthreads();

  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
  int sb_cur = 0;
  int sa_cur = 1024;
  for (int st = 1; st < n_steps; ++st) {
    k_off += 128u;
    const uint2 sm8_0 = __ldcs(reinterpret_cast<const uint2*>(sm_r0 + k_off));
    const uint32_t ex4_0 = __ldcs(reinterpret_cast<const uint32_t*>(ex_r0 + (k_off >> 1)));
    const uint2 sm8_1 = __ldcs(reinterpret_cast<const uint2*>(sm_r1 + k_off));
    const uint32_t ex4_1 = __ldcs(reinterpret_cast<const uint32_t*>(ex_r1 + (k_off >> 1)));
    uint4 na = make_uint4(0u, 0u, 0u, 0u);
    if (a_ptr != nullptr) {
      a_ptr += 128;
      na = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
    onecat::sm70::fp16_detail::hmma_k16_smem_step(
        smem_u4, sb_cur, sa_cur, rd_b0, rd_a0, c0, c1, c2, c3, c4, c5, c6, c7);
    const int sb_nxt = sb_cur ^ 512;
    const int sa_nxt = sa_cur ^ 128;
    smem_u4[sb_nxt + wr_b0] = p12_decode8_h16(sm8_0, ex4_0, lut);
    smem_u4[sb_nxt + wr_b0 + 256] = p12_decode8_h16(sm8_1, ex4_1, lut);
    if (a_ptr != nullptr) {
      smem_u4[sa_nxt + wr_a] = na;
    }
    __syncthreads();
    sb_cur = sb_nxt;
    sa_cur = sa_nxt;
  }
  if (n_steps > 0) {
    onecat::sm70::fp16_detail::hmma_k16_smem_step(
        smem_u4, sb_cur, sa_cur, rd_b0, rd_a0, c0, c1, c2, c3, c4, c5, c6, c7);
  }
  __syncthreads();
  auto sred = reinterpret_cast<float (*)[8][32]>(smem_u4);
  const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int r_o = r_e | 2;
  const int col0 = (quad << 3) | (lane & 2);
  sred[warp][r_e][col0 + 0] = c0;
  sred[warp][r_e][col0 + 1] = c1;
  sred[warp][r_o][col0 + 0] = c2;
  sred[warp][r_o][col0 + 1] = c3;
  sred[warp][r_e][col0 + 4] = c4;
  sred[warp][r_e][col0 + 5] = c5;
  sred[warp][r_o][col0 + 4] = c6;
  sred[warp][r_o][col0 + 5] = c7;
  __syncthreads();

  if (tid < m * 16) {
    const int rr = tid >> 4;
    const int cc = tid & 15;
    const int out_col = tile * 16 + cc;
    const int up_col = inter_local + out_col;
    float gv = ((sred[0][rr][cc] + sred[1][rr][cc]) +
                (sred[2][rr][cc] + sred[3][rr][cc])) +
               ((sred[4][rr][cc] + sred[5][rr][cc]) +
                (sred[6][rr][cc] + sred[7][rr][cc]));
    float uv = ((sred[0][rr][cc + 16] + sred[1][rr][cc + 16]) +
                (sred[2][rr][cc + 16] + sred[3][rr][cc + 16])) +
               ((sred[4][rr][cc + 16] + sred[5][rr][cc + 16]) +
                (sred[6][rr][cc + 16] + sred[7][rr][cc + 16]));
    if constexpr (kHasEscapes) {
      const __half* a_row = a + static_cast<size_t>(rr) * k;
      for (int p = __ldg(rowptr + out_col), p1 = __ldg(rowptr + out_col + 1); p < p1; ++p) {
        gv = fmaf(__ldg(eval + p), __half2float(__ldg(a_row + __ldg(ecol + p))), gv);
      }
      for (int p = __ldg(rowptr + up_col), p1 = __ldg(rowptr + up_col + 1); p < p1; ++p) {
        uv = fmaf(__ldg(eval + p), __half2float(__ldg(a_row + __ldg(ecol + p))), uv);
      }
    }
    if (bias != nullptr) {
      gv += __half2float(__ldg(bias + out_col));
      uv += __half2float(__ldg(bias + up_col));
    }
    const float act_g = kGeGlu
        ? (0.5f * gv * (1.0f + tanhf(0.7978845608028654f * gv * (1.0f + 0.044715f * gv * gv))))
        : (gv / (1.0f + __expf(-gv)));
    out_mid[static_cast<size_t>(rr) * inter_local + out_col] = __float2half_rn(act_g * uv);
  }
}


// SM70 Volta HMMA884 TensorCore decode/verify kernel for small/medium-N P12
// (2 <= M <= 8, N <= 8192, N%8==0, K%128==0): TileN=8, BK=128, 4 warps = 128 threads,
// 8 KiB XOR-swizzled SMEM -> 8-12 CTAs/SM (32-48 warps/SM), lmem == 0.
// Shared BK=128 double-buffered HMMA884 tile accumulator for N=8, M<=8 (128 threads).
__device__ __forceinline__ void p12_hmma_bk128_n8_accum(
    uint4* smem_u4,
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const __half* __restrict__ a,
    int tile,
    int m,
    int k) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n_steps = k >> 7;
  const P12Lut4 lut = p12_load_lut4(exp_lut);

  const int b_r = tid >> 4;
  const int b_u4 = tid & 15;
  const int b_c8 = b_u4 << 3;
  const int b_swz = ((b_r & 3) << 1) | (b_r >> 2);
  const int wr_idx = (b_r << 4) | (b_u4 ^ b_swz);

  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int r_swz = ((r & 3) << 1) | (r >> 2);
  const int kw_u4 = (warp << 2) | q_split;
  const int rd_idx = (r << 4) | (kw_u4 ^ r_swz);

  const int row = tile * 8 + b_r;
  const uint8_t* sm_r = sm + static_cast<size_t>(row) * k;
  const uint8_t* ex_r = ex + static_cast<size_t>(row) * (k >> 1);
  const __half* a_ptr =
      (b_r < m) ? (a + static_cast<size_t>(b_r) * k + b_c8) : nullptr;

  if (a_ptr == nullptr) {
    smem_u4[256 + wr_idx] = make_uint4(0u, 0u, 0u, 0u);
    smem_u4[384 + wr_idx] = make_uint4(0u, 0u, 0u, 0u);
  }
  size_t k_off = static_cast<size_t>(b_c8);
  if (n_steps > 0) {
    smem_u4[wr_idx] = p12_load8_h16(sm_r, ex_r, k_off, lut);
    if (a_ptr != nullptr) {
      smem_u4[256 + wr_idx] = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
  }
  __syncthreads();

  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
  int sb_cur = 0, sa_cur = 256;

  for (int st = 1; st < n_steps; ++st) {
    k_off += 128u;
    const uint2 sm8 = __ldcs(reinterpret_cast<const uint2*>(sm_r + k_off));
    const uint32_t ex4 = __ldcs(reinterpret_cast<const uint32_t*>(ex_r + (k_off >> 1)));
    uint4 na = make_uint4(0u, 0u, 0u, 0u);
    if (a_ptr != nullptr) {
      a_ptr += 128;
      na = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
    onecat::sm70::fp16_detail::hmma_k8_smem_step(
        smem_u4, sb_cur, sa_cur, rd_idx, rd_idx, c0, c1, c2, c3, c4, c5, c6, c7);
    const int sb_nxt = sb_cur ^ 128;
    const int sa_nxt = sa_cur ^ 128;
    smem_u4[sb_nxt + wr_idx] = p12_decode8_h16(sm8, ex4, lut);
    if (a_ptr != nullptr) smem_u4[sa_nxt + wr_idx] = na;
    __syncthreads();
    sb_cur = sb_nxt;
    sa_cur = sa_nxt;
  }
  if (n_steps > 0) {
    onecat::sm70::fp16_detail::hmma_k8_smem_step(
        smem_u4, sb_cur, sa_cur, rd_idx, rd_idx, c0, c1, c2, c3, c4, c5, c6, c7);
  }

  auto red4 = [](float v) -> float {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v;
  };
  c0 = red4(c0); c1 = red4(c1); c2 = red4(c2); c3 = red4(c3);
  c4 = red4(c4); c5 = red4(c5); c6 = red4(c6); c7 = red4(c7);

  __syncthreads();
  auto sred = reinterpret_cast<float (*)[8][8]>(smem_u4);
  if (q_split == 0) {
    const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int r_o = r_e | 2;
    const int col0 = lane & 2;
    sred[warp][r_e][col0 + 0] = c0; sred[warp][r_e][col0 + 1] = c1;
    sred[warp][r_o][col0 + 0] = c2; sred[warp][r_o][col0 + 1] = c3;
    sred[warp][r_e][col0 + 4] = c4; sred[warp][r_e][col0 + 5] = c5;
    sred[warp][r_o][col0 + 4] = c6; sred[warp][r_o][col0 + 5] = c7;
  }
  __syncthreads();
}

template <bool kHasEscapes>
__device__ __forceinline__ float p12_apply_esc_bias(
    float sum, int out_col, int rr, int k,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a) {
  if constexpr (kHasEscapes) {
    const int p0 = __ldg(rowptr + out_col);
    const int p1 = __ldg(rowptr + out_col + 1);
    const __half* a_row = a + static_cast<size_t>(rr) * k;
    for (int p = p0; p < p1; ++p) {
      sum = fmaf(__ldg(eval + p), __half2float(__ldg(a_row + __ldg(ecol + p))), sum);
    }
  }
  if (bias != nullptr) {
    sum += __half2float(__ldg(bias + out_col));
  }
  return sum;
}


// 12 KiB XOR-swizzled SMEM -> 6-8 CTAs/SM, single HBM2 weight pass for N=8, 9<=M<=16 (128 threads).
__device__ __forceinline__ void p12_hmma_bk128_n8_m16_accum(
    uint4* smem_u4,
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const __half* __restrict__ a,
    int tile,
    int m,
    int k) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n_steps = k >> 7;
  const P12Lut4 lut = p12_load_lut4(exp_lut);

  const int b_r = tid >> 4;
  const int b_u4 = tid & 15;
  const int b_c8 = b_u4 << 3;
  const int b_swz = ((b_r & 3) << 1) | (b_r >> 2);
  const int wr_idx = (b_r << 4) | (b_u4 ^ b_swz);

  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int r_swz = ((r & 3) << 1) | (r >> 2);
  const int kw_u4 = (warp << 2) | q_split;
  const int rd_idx = (r << 4) | (kw_u4 ^ r_swz);

  const int row = tile * 8 + b_r;
  const uint8_t* sm_r = sm + static_cast<size_t>(row) * k;
  const uint8_t* ex_r = ex + static_cast<size_t>(row) * (k >> 1);
  const __half* a0_ptr =
      (b_r < m) ? (a + static_cast<size_t>(b_r) * k + b_c8) : nullptr;
  const __half* a1_ptr =
      (b_r + 8 < m) ? (a + static_cast<size_t>(b_r + 8) * k + b_c8) : nullptr;

  if (a0_ptr == nullptr) {
    smem_u4[256 + wr_idx] = make_uint4(0u, 0u, 0u, 0u);
    smem_u4[384 + wr_idx] = make_uint4(0u, 0u, 0u, 0u);
  }
  if (a1_ptr == nullptr) {
    smem_u4[512 + wr_idx] = make_uint4(0u, 0u, 0u, 0u);
    smem_u4[640 + wr_idx] = make_uint4(0u, 0u, 0u, 0u);
  }
  size_t k_off = static_cast<size_t>(b_c8);
  if (n_steps > 0) {
    smem_u4[wr_idx] = p12_load8_h16(sm_r, ex_r, k_off, lut);
    if (a0_ptr != nullptr) {
      smem_u4[256 + wr_idx] = __ldg(reinterpret_cast<const uint4*>(a0_ptr));
    }
    if (a1_ptr != nullptr) {
      smem_u4[512 + wr_idx] = __ldg(reinterpret_cast<const uint4*>(a1_ptr));
    }
  }
  __syncthreads();

  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
  int sb_cur = 0, sa0_cur = 256, sa1_cur = 512;

  for (int st = 1; st < n_steps; ++st) {
    k_off += 128u;
    const uint4 nb = p12_load8_h16(sm_r, ex_r, k_off, lut);
    uint4 na0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 na1 = make_uint4(0u, 0u, 0u, 0u);
    if (a0_ptr != nullptr) {
      a0_ptr += 128;
      na0 = __ldg(reinterpret_cast<const uint4*>(a0_ptr));
    }
    if (a1_ptr != nullptr) {
      a1_ptr += 128;
      na1 = __ldg(reinterpret_cast<const uint4*>(a1_ptr));
    }
    onecat::sm70::fp16_detail::hmma_k8_smem_step(
        smem_u4, sb_cur, sa0_cur, rd_idx, rd_idx, c0, c1, c2, c3, c4, c5, c6, c7);
    onecat::sm70::fp16_detail::hmma_k8_smem_step(
        smem_u4, sb_cur, sa1_cur, rd_idx, rd_idx, d0, d1, d2, d3, d4, d5, d6, d7);
    const int sb_nxt = sb_cur ^ 128;
    const int sa0_nxt = sa0_cur ^ 128;
    const int sa1_nxt = sa1_cur ^ 128;
    smem_u4[sb_nxt + wr_idx] = nb;
    if (a0_ptr != nullptr) smem_u4[sa0_nxt + wr_idx] = na0;
    if (a1_ptr != nullptr) smem_u4[sa1_nxt + wr_idx] = na1;
    __syncthreads();
    sb_cur = sb_nxt;
    sa0_cur = sa0_nxt;
    sa1_cur = sa1_nxt;
  }
  if (n_steps > 0) {
    onecat::sm70::fp16_detail::hmma_k8_smem_step(
        smem_u4, sb_cur, sa0_cur, rd_idx, rd_idx, c0, c1, c2, c3, c4, c5, c6, c7);
    onecat::sm70::fp16_detail::hmma_k8_smem_step(
        smem_u4, sb_cur, sa1_cur, rd_idx, rd_idx, d0, d1, d2, d3, d4, d5, d6, d7);
  }

  auto red4 = [](float v) -> float {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v;
  };
  c0 = red4(c0); c1 = red4(c1); c2 = red4(c2); c3 = red4(c3);
  c4 = red4(c4); c5 = red4(c5); c6 = red4(c6); c7 = red4(c7);
  d0 = red4(d0); d1 = red4(d1); d2 = red4(d2); d3 = red4(d3);
  d4 = red4(d4); d5 = red4(d5); d6 = red4(d6); d7 = red4(d7);

  __syncthreads();
  auto sred = reinterpret_cast<float (*)[16][8]>(smem_u4);
  if (q_split == 0) {
    const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int r_o = r_e | 2;
    const int col0 = lane & 2;
    sred[warp][r_e][col0 + 0] = c0; sred[warp][r_e][col0 + 1] = c1;
    sred[warp][r_o][col0 + 0] = c2; sred[warp][r_o][col0 + 1] = c3;
    sred[warp][r_e][col0 + 4] = c4; sred[warp][r_e][col0 + 5] = c5;
    sred[warp][r_o][col0 + 4] = c6; sred[warp][r_o][col0 + 5] = c7;
    sred[warp][8 + r_e][col0 + 0] = d0; sred[warp][8 + r_e][col0 + 1] = d1;
    sred[warp][8 + r_o][col0 + 0] = d2; sred[warp][8 + r_o][col0 + 1] = d3;
    sred[warp][8 + r_e][col0 + 4] = d4; sred[warp][8 + r_e][col0 + 5] = d5;
    sred[warp][8 + r_o][col0 + 4] = d6; sred[warp][8 + r_o][col0 + 5] = d7;
  }
  __syncthreads();
}

template <bool kHasEscapes, int kPushWorld>
__global__ void __launch_bounds__(128, 6)
k_p12_hmma_bk128_n8_m16(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ c,
    uint4* s0_0, uint4* s0_1, uint4* s0_2,
    uint4* s1_0, uint4* s1_1, uint4* s1_2,
    const uint32_t* push_gen,
    int m,
    int n,
    int k) {
  __shared__ __align__(16) uint4 smem_u4[768];
  const int tid = static_cast<int>(threadIdx.x);
  const int tile = static_cast<int>(blockIdx.x);
  p12_hmma_bk128_n8_m16_accum(smem_u4, sm, ex, exp_lut, a, tile, m, k);
  auto sred = reinterpret_cast<float (*)[16][8]>(smem_u4);

  if constexpr (kPushWorld == 4) {
    auto smem_h = reinterpret_cast<__half*>(smem_u4 + 256);
    if (tid < m * 8) {
      const int rr = tid >> 3;
      const int cc = tid & 7;
      const int out_col = tile * 8 + cc;
      float sum = (sred[0][rr][cc] + sred[1][rr][cc]) +
                  (sred[2][rr][cc] + sred[3][rr][cc]);
      sum = p12_apply_esc_bias<kHasEscapes>(sum, out_col, rr, k, rowptr, ecol, eval, bias, a);
      smem_h[tid] = __float2half_rn(sum);
    }
    __syncthreads();
    if (tid < m) {
      const uint4 v = smem_u4[256 + tid];
      const size_t u4_idx = static_cast<size_t>(tid) * static_cast<size_t>(n >> 3) + static_cast<size_t>(tile);
      reinterpret_cast<uint4*>(c)[u4_idx] = v;
      const uint32_t slot = (onecat::sm70::nvfp4_detail::dp_ld_cv_u32(push_gen) + 1u) & 1u;
      const uint4 esc = onecat::sm70::dense_detail::dp_escape_u4(v);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(((slot == 0u) ? s0_0 : s1_0) + u4_idx, esc);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(((slot == 0u) ? s0_1 : s1_1) + u4_idx, esc);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(((slot == 0u) ? s0_2 : s1_2) + u4_idx, esc);
    }
  } else {
    if (tid < m * 8) {
      const int rr = tid >> 3;
      const int cc = tid & 7;
      const int out_col = tile * 8 + cc;
      float sum = (sred[0][rr][cc] + sred[1][rr][cc]) +
                  (sred[2][rr][cc] + sred[3][rr][cc]);
      sum = p12_apply_esc_bias<kHasEscapes>(sum, out_col, rr, k, rowptr, ecol, eval, bias, a);
      c[static_cast<size_t>(rr) * n + out_col] = __float2half_rn(sum);
    }
  }
}

template <bool kHasEscapes>
__global__ void __launch_bounds__(128, 6)
k_p12_hmma_bk128_n8_m16_split4(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ out0,
    __half* __restrict__ out1,
    __half* __restrict__ out2,
    __half* __restrict__ out3,
    int d0, int d1, int d2, int d3,
    int m, int k) {
  __shared__ __align__(16) uint4 smem_u4[768];
  const int tid = static_cast<int>(threadIdx.x);
  const int tile = static_cast<int>(blockIdx.x);
  p12_hmma_bk128_n8_m16_accum(smem_u4, sm, ex, exp_lut, a, tile, m, k);
  auto sred = reinterpret_cast<float (*)[16][8]>(smem_u4);

  const int tile_col = tile * 8;
  __half* dst = nullptr;
  int dst_ld = 0;
  int dst_col0 = 0;
  if (tile_col < d0) {
    dst = out0; dst_ld = d0; dst_col0 = tile_col;
  } else if (tile_col < d0 + d1) {
    dst = out1; dst_ld = d1; dst_col0 = tile_col - d0;
  } else if (tile_col < d0 + d1 + d2) {
    dst = out2; dst_ld = d2; dst_col0 = tile_col - d0 - d1;
  } else {
    dst = out3; dst_ld = d3; dst_col0 = tile_col - d0 - d1 - d2;
  }

  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    const int out_col = tile_col + cc;
    float sum = (sred[0][rr][cc] + sred[1][rr][cc]) +
                (sred[2][rr][cc] + sred[3][rr][cc]);
    sum = p12_apply_esc_bias<kHasEscapes>(sum, out_col, rr, k, rowptr, ecol, eval, bias, a);
    if (dst != out3 || (dst_col0 + cc) < d3) {
      dst[static_cast<size_t>(rr) * dst_ld + dst_col0 + cc] = __float2half_rn(sum);
    }
  }
}

// Templated on kHasEscapes and kPushWorld (0 = standard, 4 = fused 1-hop NVLink TP4 DirectPush).
template <bool kHasEscapes, int kPushWorld>
__global__ void __launch_bounds__(128, 8)
k_p12_hmma_bk128_n8_m8(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ c,
    uint4* s0_0, uint4* s0_1, uint4* s0_2,
    uint4* s1_0, uint4* s1_1, uint4* s1_2,
    const uint32_t* push_gen,
    int m,
    int n,
    int k) {
  __shared__ __align__(16) uint4 smem_u4[512];

  const int tid = static_cast<int>(threadIdx.x);
  const int tile = static_cast<int>(blockIdx.x);
  p12_hmma_bk128_n8_accum(smem_u4, sm, ex, exp_lut, a, tile, m, k);
  auto sred = reinterpret_cast<float (*)[8][8]>(smem_u4);

  if constexpr (kPushWorld == 4) {
    // Pack 8 halfs per row into smem_h[8][8] at smem_u4[256..263] and push 128-bit NVLink directly.
    auto smem_h = reinterpret_cast<__half*>(smem_u4 + 256);
    if (tid < m * 8) {
      const int rr = tid >> 3;
      const int cc = tid & 7;
      const int out_col = tile * 8 + cc;
      float sum = (sred[0][rr][cc] + sred[1][rr][cc]) +
                  (sred[2][rr][cc] + sred[3][rr][cc]);
      if constexpr (kHasEscapes) {
        const int p0 = __ldg(rowptr + out_col);
        const int p1 = __ldg(rowptr + out_col + 1);
        const __half* a_row = a + static_cast<size_t>(rr) * k;
        for (int p = p0; p < p1; ++p) {
          const int ec = __ldg(ecol + p);
          const float ev = __ldg(eval + p);
          sum = fmaf(ev, __half2float(__ldg(a_row + ec)), sum);
        }
      }
      if (bias != nullptr) {
        sum += __half2float(__ldg(bias + out_col));
      }
      smem_h[tid] = __float2half_rn(sum);
    }
    __syncthreads();
    if (tid < m) {
      const uint4 v = smem_u4[256 + tid];
      const size_t u4_idx = static_cast<size_t>(tid) * static_cast<size_t>(n >> 3) + static_cast<size_t>(tile);
      reinterpret_cast<uint4*>(c)[u4_idx] = v;
      const uint32_t slot = (onecat::sm70::nvfp4_detail::dp_ld_cv_u32(push_gen) + 1u) & 1u;
      const uint4 esc = onecat::sm70::dense_detail::dp_escape_u4(v);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(((slot == 0u) ? s0_0 : s1_0) + u4_idx, esc);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(((slot == 0u) ? s0_1 : s1_1) + u4_idx, esc);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(((slot == 0u) ? s0_2 : s1_2) + u4_idx, esc);
    }
  } else {
    if (tid < m * 8) {
      const int rr = tid >> 3;
      const int cc = tid & 7;
      const int out_col = tile * 8 + cc;
      float sum = (sred[0][rr][cc] + sred[1][rr][cc]) +
                  (sred[2][rr][cc] + sred[3][rr][cc]);
      if constexpr (kHasEscapes) {
        const int p0 = __ldg(rowptr + out_col);
        const int p1 = __ldg(rowptr + out_col + 1);
        const __half* a_row = a + static_cast<size_t>(rr) * k;
        for (int p = p0; p < p1; ++p) {
          const int ec = __ldg(ecol + p);
          const float ev = __ldg(eval + p);
          sum = fmaf(ev, __half2float(__ldg(a_row + ec)), sum);
        }
      }
      if (bias != nullptr) {
        sum += __half2float(__ldg(bias + out_col));
      }
      c[static_cast<size_t>(rr) * n + out_col] = __float2half_rn(sum);
    }
  }
}

bool launch_gemv_batch(
    const OnecatGemmP12Desc* d,
    const __half* x,
    __half* y,
    int m_batch,
    bool allow_fused_dp,
    cudaStream_t cu_stream) {
  const int has_esc_hmma = (d->num_escapes > 0 && d->rowptr != nullptr) ? 1 : 0;
  const bool prefer_vec16 = (m_batch <= 5) && (d->n >= 2048) && (d->k >= 4096);
  const bool prefer_n32 = (m_batch >= 6 && m_batch <= 8 && d->n >= 4096 && (d->n & 31) == 0 && (d->k & 63) == 0);
  if (!prefer_vec16 && !prefer_n32 && m_batch >= 2 && m_batch <= 8 && d->n <= 8192 && (d->n & 7) == 0 && (d->k & 127) == 0) {
    const bool fuse_dp4 = allow_fused_dp && d->dp_push_gen != nullptr && d->dp_world_size == 4;
    auto* s0_0 = static_cast<uint4*>(d->dp_slot0[0]);
    auto* s0_1 = static_cast<uint4*>(d->dp_slot0[1]);
    auto* s0_2 = static_cast<uint4*>(d->dp_slot0[2]);
    auto* s1_0 = static_cast<uint4*>(d->dp_slot1[0]);
    auto* s1_1 = static_cast<uint4*>(d->dp_slot1[1]);
    auto* s1_2 = static_cast<uint4*>(d->dp_slot1[2]);
    const auto* pg = static_cast<const uint32_t*>(d->dp_push_gen);
    auto run_n8 = [&](auto esc_tag, auto pw_tag) {
      constexpr bool kEsc = decltype(esc_tag)::value;
      constexpr int kPw = decltype(pw_tag)::value;
      k_p12_hmma_bk128_n8_m8<kEsc, kPw><<<d->n / 8, 128, 0, cu_stream>>>(
          static_cast<const uint8_t*>(d->sm), static_cast<const uint8_t*>(d->ex),
          static_cast<const uint8_t*>(d->exp_lut),
          kEsc ? static_cast<const int32_t*>(d->rowptr) : nullptr,
          kEsc ? static_cast<const int32_t*>(d->ecol) : nullptr,
          kEsc ? static_cast<const float*>(d->eval) : nullptr,
          static_cast<const __half*>(d->bias), x, y,
          kPw ? s0_0 : nullptr, kPw ? s0_1 : nullptr, kPw ? s0_2 : nullptr,
          kPw ? s1_0 : nullptr, kPw ? s1_1 : nullptr, kPw ? s1_2 : nullptr,
          kPw ? pg : nullptr, m_batch, d->n, d->k);
    };
    if (fuse_dp4) {
      if (has_esc_hmma) run_n8(std::true_type{}, std::integral_constant<int, 4>{});
      else run_n8(std::false_type{}, std::integral_constant<int, 4>{});
      return true;
    }
    if (has_esc_hmma) run_n8(std::true_type{}, std::integral_constant<int, 0>{});
    else run_n8(std::false_type{}, std::integral_constant<int, 0>{});
    return false;
  }
  if (!prefer_vec16 && m_batch >= 2 && m_batch <= 8 && (d->n & 31) == 0 && (d->k & 63) == 0) {
    const bool fuse_dp4 = allow_fused_dp && d->dp_push_gen != nullptr && d->dp_world_size == 4;
    if (fuse_dp4) {
      k_p12_hmma_bk128_n32_m8<4><<<d->n / 32, 256, 0, cu_stream>>>(
          static_cast<const uint8_t*>(d->sm), static_cast<const uint8_t*>(d->ex),
          static_cast<const uint8_t*>(d->exp_lut),
          static_cast<const int32_t*>(d->rowptr), static_cast<const int32_t*>(d->ecol),
          static_cast<const float*>(d->eval), static_cast<const __half*>(d->bias),
          x, y,
          static_cast<uint4*>(d->dp_slot0[0]), static_cast<uint4*>(d->dp_slot0[1]), static_cast<uint4*>(d->dp_slot0[2]),
          static_cast<uint4*>(d->dp_slot1[0]), static_cast<uint4*>(d->dp_slot1[1]), static_cast<uint4*>(d->dp_slot1[2]),
          static_cast<const uint32_t*>(d->dp_push_gen),
          m_batch, d->n, d->k, has_esc_hmma);
      return true;
    }
    k_p12_hmma_bk128_n32_m8<0><<<d->n / 32, 256, 0, cu_stream>>>(
        static_cast<const uint8_t*>(d->sm), static_cast<const uint8_t*>(d->ex),
        static_cast<const uint8_t*>(d->exp_lut),
        static_cast<const int32_t*>(d->rowptr), static_cast<const int32_t*>(d->ecol),
        static_cast<const float*>(d->eval), static_cast<const __half*>(d->bias),
        x, y,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        m_batch, d->n, d->k, has_esc_hmma);
    return false;
  }
  const dim3 grid(ceil_div(d->n, 4));
  const dim3 block(128);
  const auto* sm = static_cast<const uint8_t*>(d->sm);
  const auto* ex = static_cast<const uint8_t*>(d->ex);
  const auto* lut = static_cast<const uint8_t*>(d->exp_lut);
  const auto* rowptr = static_cast<const int32_t*>(d->rowptr);
  const auto* ecol = static_cast<const int32_t*>(d->ecol);
  const auto* eval = static_cast<const float*>(d->eval);
  const auto* bias = static_cast<const __half*>(d->bias);
  const int has_esc = (d->num_escapes > 0 && rowptr != nullptr) ? 1 : 0;
  switch (m_batch) {
    case 1: k_gemv_p12_h16_vec16<1><<<grid, block, 0, cu_stream>>>(sm, ex, lut, rowptr, ecol, eval, bias, x, y, d->n, d->k, has_esc); break;
    case 2: k_gemv_p12_h16_vec16<2><<<grid, block, 0, cu_stream>>>(sm, ex, lut, rowptr, ecol, eval, bias, x, y, d->n, d->k, has_esc); break;
    case 3: k_gemv_p12_h16_vec16<3><<<grid, block, 0, cu_stream>>>(sm, ex, lut, rowptr, ecol, eval, bias, x, y, d->n, d->k, has_esc); break;
    case 4: k_gemv_p12_h16_vec16<4><<<grid, block, 0, cu_stream>>>(sm, ex, lut, rowptr, ecol, eval, bias, x, y, d->n, d->k, has_esc); break;
    case 5: k_gemv_p12_h16_vec16<5><<<grid, block, 0, cu_stream>>>(sm, ex, lut, rowptr, ecol, eval, bias, x, y, d->n, d->k, has_esc); break;
    case 6: k_gemv_p12_h16_vec16<6><<<grid, block, 0, cu_stream>>>(sm, ex, lut, rowptr, ecol, eval, bias, x, y, d->n, d->k, has_esc); break;
    case 7: k_gemv_p12_h16_vec16<7><<<grid, block, 0, cu_stream>>>(sm, ex, lut, rowptr, ecol, eval, bias, x, y, d->n, d->k, has_esc); break;
    default: k_gemv_p12_h16_vec16<8><<<grid, block, 0, cu_stream>>>(sm, ex, lut, rowptr, ecol, eval, bias, x, y, d->n, d->k, has_esc); break;
  }
  return false;
}


template <int PushWorld>
__global__ __launch_bounds__(256, 4) void p12_direct_push_post_fp16_kernel(
    const uint4* __restrict__ src_u4,
    uint4* s0_0, uint4* s0_1, uint4* s0_2,
    uint4* s1_0, uint4* s1_1, uint4* s1_2,
    const uint32_t* push_gen,
    size_t total_u4) {
  const uint32_t slot = (onecat::sm70::nvfp4_detail::dp_ld_cv_u32(push_gen) + 1u) & 1u;
  uint4* const tx0 = (slot == 0u) ? s0_0 : s1_0;
  uint4* const tx1 = (PushWorld == 4) ? ((slot == 0u) ? s0_1 : s1_1) : nullptr;
  uint4* const tx2 = (PushWorld == 4) ? ((slot == 0u) ? s0_2 : s1_2) : nullptr;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total_u4; idx += stride) {
    const uint4 esc = onecat::sm70::dense_detail::dp_escape_u4(__ldg(src_u4 + idx));
    onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx0 + idx, esc);
    if constexpr (PushWorld == 4) {
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx1 + idx, esc);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx2 + idx, esc);
    }
  }
}

static inline OnecatStatus maybe_launch_p12_direct_push(
    const OnecatGemmP12Desc* desc, cudaStream_t cu_stream) {
  if (desc->dp_push_gen == nullptr || (desc->dp_world_size != 2 && desc->dp_world_size != 4)) {
    return ONECAT_OK;
  }
  if ((desc->n & 7) != 0) return ONECAT_ERR_INVALID_ARG;
  const size_t total_u4 = (size_t)desc->m * (size_t)(desc->n >> 3);
  if (total_u4 == 0) return ONECAT_OK;
  const unsigned int blocks = (unsigned int)min((size_t)160, ceil_div(total_u4, (size_t)256));
  const auto* src_u4 = static_cast<const uint4*>(desc->output);
  auto* s0_0 = static_cast<uint4*>(desc->dp_slot0[0]);
  auto* s0_1 = static_cast<uint4*>(desc->dp_slot0[1]);
  auto* s0_2 = static_cast<uint4*>(desc->dp_slot0[2]);
  auto* s1_0 = static_cast<uint4*>(desc->dp_slot1[0]);
  auto* s1_1 = static_cast<uint4*>(desc->dp_slot1[1]);
  auto* s1_2 = static_cast<uint4*>(desc->dp_slot1[2]);
  const auto* pg = static_cast<const uint32_t*>(desc->dp_push_gen);
  if (desc->dp_world_size == 4) {
    p12_direct_push_post_fp16_kernel<4><<<blocks, 256, 0, cu_stream>>>(
        src_u4, s0_0, s0_1, s0_2, s1_0, s1_1, s1_2, pg, total_u4);
  } else {
    p12_direct_push_post_fp16_kernel<2><<<blocks, 256, 0, cu_stream>>>(
        src_u4, s0_0, s0_1, s0_2, s1_0, s1_1, s1_2, pg, total_u4);
  }
  return check_kernel_launch("onecat_gemm_p12:direct_push");
}


// Fused P12 HMMA884 QKVG 4-way split epilogue (2 <= M <= 8, d0..d3 % 8 == 0, K % 128 == 0).
template <bool kHasEscapes>
__global__ void __launch_bounds__(128, 8)
k_p12_hmma_bk128_n8_m8_split4(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ out0,
    __half* __restrict__ out1,
    __half* __restrict__ out2,
    __half* __restrict__ out3,
    int d0, int d1, int d2, int d3,
    int m, int k) {
  __shared__ __align__(16) uint4 smem_u4[512];

  const int tid = static_cast<int>(threadIdx.x);
  const int tile = static_cast<int>(blockIdx.x);
  p12_hmma_bk128_n8_accum(smem_u4, sm, ex, exp_lut, a, tile, m, k);
  auto sred = reinterpret_cast<float (*)[8][8]>(smem_u4);

  // Uniform per-CTA destination selection (all d0..d3 are multiples of 8).
  const int tile_col = tile * 8;
  __half* dst = nullptr;
  int dst_ld = 0;
  int dst_col0 = 0;
  if (tile_col < d0) {
    dst = out0; dst_ld = d0; dst_col0 = tile_col;
  } else if (tile_col < d0 + d1) {
    dst = out1; dst_ld = d1; dst_col0 = tile_col - d0;
  } else if (tile_col < d0 + d1 + d2) {
    dst = out2; dst_ld = d2; dst_col0 = tile_col - d0 - d1;
  } else {
    dst = out3; dst_ld = d3; dst_col0 = tile_col - d0 - d1 - d2;
  }

  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    const int out_col = tile_col + cc;
    float sum = (sred[0][rr][cc] + sred[1][rr][cc]) +
                (sred[2][rr][cc] + sred[3][rr][cc]);
    if constexpr (kHasEscapes) {
      const int p0 = __ldg(rowptr + out_col);
      const int p1 = __ldg(rowptr + out_col + 1);
      const __half* a_row = a + static_cast<size_t>(rr) * k;
      for (int p = p0; p < p1; ++p) {
        sum = fmaf(__ldg(eval + p), __half2float(__ldg(a_row + __ldg(ecol + p))), sum);
      }
    }
    if (bias != nullptr) sum += __half2float(__ldg(bias + out_col));
    if (dst != out3 || (dst_col0 + cc) < d3) {
      dst[static_cast<size_t>(rr) * dst_ld + dst_col0 + cc] = __float2half_rn(sum);
    }
  }
}

// Fused P12 HMMA884 Gate+Up SwiGLU kernel (2 <= M <= 8, inter_local % 8 == 0, K % 128 == 0).
// Shares activation A load across gate [0..inter) and up [inter..2*inter), computes silu(gate)*up
// in-register, and writes directly to out_mid [M, inter_local]. 12 KiB SMEM, 6-8 CTAs/SM, lmem=0.
template <bool kHasEscapes, bool kGeGlu = false>
__global__ void __launch_bounds__(128, 6)
k_p12_hmma_bk128_n8_m8_swiglu(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ out_mid,
    int m, int inter_local, int k) {
  // 12,288 B (768 uint4): [0..127] sg0, [128..255] sg1, [256..383] su0, [384..511] su1,
  //                       [512..639] sa0, [640..767] sa1.
  __shared__ __align__(16) uint4 smem_u4[768];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);
  const int n_steps = k >> 7;
  const P12Lut4 lut = p12_load_lut4(exp_lut);

  const int b_r = tid >> 4;
  const int b_u4 = tid & 15;
  const int b_c8 = b_u4 << 3;
  const int b_swz = ((b_r & 3) << 1) | (b_r >> 2);
  const int wr_idx = (b_r << 4) | (b_u4 ^ b_swz);

  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int r_swz = ((r & 3) << 1) | (r >> 2);
  const int kw_u4 = (warp << 2) | q_split;
  const int rd_idx = (r << 4) | (kw_u4 ^ r_swz);

  const int row_g = tile * 8 + b_r;
  const int row_u = inter_local + row_g;
  const uint8_t* sm_g = sm + static_cast<size_t>(row_g) * k;
  const uint8_t* ex_g = ex + static_cast<size_t>(row_g) * (k >> 1);
  const uint8_t* sm_u = sm + static_cast<size_t>(row_u) * k;
  const uint8_t* ex_u = ex + static_cast<size_t>(row_u) * (k >> 1);
  const __half* a_ptr =
      (b_r < m) ? (a + static_cast<size_t>(b_r) * k + b_c8) : nullptr;

  if (a_ptr == nullptr) {
    smem_u4[512 + wr_idx] = make_uint4(0u, 0u, 0u, 0u);
    smem_u4[640 + wr_idx] = make_uint4(0u, 0u, 0u, 0u);
  }
  size_t k_off = static_cast<size_t>(b_c8);
  if (n_steps > 0) {
    smem_u4[0 + wr_idx] = p12_load8_h16(sm_g, ex_g, k_off, lut);
    smem_u4[256 + wr_idx] = p12_load8_h16(sm_u, ex_u, k_off, lut);
    if (a_ptr != nullptr) {
      smem_u4[512 + wr_idx] = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
  }
  __syncthreads();

  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
  int sg_cur = 0, su_cur = 256, sa_cur = 512;

  for (int st = 1; st < n_steps; ++st) {
    k_off += 128u;
    const uint4 ng = p12_load8_h16(sm_g, ex_g, k_off, lut);
    const uint4 nu = p12_load8_h16(sm_u, ex_u, k_off, lut);
    uint4 na = make_uint4(0u, 0u, 0u, 0u);
    if (a_ptr != nullptr) {
      a_ptr += 128;
      na = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
    onecat::sm70::fp16_detail::hmma_k8_smem_step(
        smem_u4, sg_cur, sa_cur, rd_idx, rd_idx, g0, g1, g2, g3, g4, g5, g6, g7);
    onecat::sm70::fp16_detail::hmma_k8_smem_step(
        smem_u4, su_cur, sa_cur, rd_idx, rd_idx, u0, u1, u2, u3, u4, u5, u6, u7);
    const int sg_nxt = sg_cur ^ 128;
    const int su_nxt = su_cur ^ 128;
    const int sa_nxt = sa_cur ^ 128;
    smem_u4[sg_nxt + wr_idx] = ng;
    smem_u4[su_nxt + wr_idx] = nu;
    if (a_ptr != nullptr) smem_u4[sa_nxt + wr_idx] = na;
    __syncthreads();
    sg_cur = sg_nxt;
    su_cur = su_nxt;
    sa_cur = sa_nxt;
  }
  if (n_steps > 0) {
    onecat::sm70::fp16_detail::hmma_k8_smem_step(
        smem_u4, sg_cur, sa_cur, rd_idx, rd_idx, g0, g1, g2, g3, g4, g5, g6, g7);
    onecat::sm70::fp16_detail::hmma_k8_smem_step(
        smem_u4, su_cur, sa_cur, rd_idx, rd_idx, u0, u1, u2, u3, u4, u5, u6, u7);
  }

  auto red4 = [](float v) -> float {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v;
  };
  g0 = red4(g0); g1 = red4(g1); g2 = red4(g2); g3 = red4(g3);
  g4 = red4(g4); g5 = red4(g5); g6 = red4(g6); g7 = red4(g7);
  u0 = red4(u0); u1 = red4(u1); u2 = red4(u2); u3 = red4(u3);
  u4 = red4(u4); u5 = red4(u5); u6 = red4(u6); u7 = red4(u7);

  __syncthreads();
  auto sred_g = reinterpret_cast<float (*)[8][8]>(smem_u4);
  auto sred_u = reinterpret_cast<float (*)[8][8]>(smem_u4 + 64);
  if (q_split == 0) {
    const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int r_o = r_e | 2;
    const int col0 = lane & 2;
    sred_g[warp][r_e][col0 + 0] = g0; sred_g[warp][r_e][col0 + 1] = g1;
    sred_g[warp][r_o][col0 + 0] = g2; sred_g[warp][r_o][col0 + 1] = g3;
    sred_g[warp][r_e][col0 + 4] = g4; sred_g[warp][r_e][col0 + 5] = g5;
    sred_g[warp][r_o][col0 + 4] = g6; sred_g[warp][r_o][col0 + 5] = g7;

    sred_u[warp][r_e][col0 + 0] = u0; sred_u[warp][r_e][col0 + 1] = u1;
    sred_u[warp][r_o][col0 + 0] = u2; sred_u[warp][r_o][col0 + 1] = u3;
    sred_u[warp][r_e][col0 + 4] = u4; sred_u[warp][r_e][col0 + 5] = u5;
    sred_u[warp][r_o][col0 + 4] = u6; sred_u[warp][r_o][col0 + 5] = u7;
  }
  __syncthreads();

  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    const int out_col = tile * 8 + cc;
    const int up_col = inter_local + out_col;
    float gv = (sred_g[0][rr][cc] + sred_g[1][rr][cc]) +
               (sred_g[2][rr][cc] + sred_g[3][rr][cc]);
    float uv = (sred_u[0][rr][cc] + sred_u[1][rr][cc]) +
               (sred_u[2][rr][cc] + sred_u[3][rr][cc]);
    if constexpr (kHasEscapes) {
      const __half* a_row = a + static_cast<size_t>(rr) * k;
      for (int p = __ldg(rowptr + out_col), p1 = __ldg(rowptr + out_col + 1); p < p1; ++p) {
        gv = fmaf(__ldg(eval + p), __half2float(__ldg(a_row + __ldg(ecol + p))), gv);
      }
      for (int p = __ldg(rowptr + up_col), p1 = __ldg(rowptr + up_col + 1); p < p1; ++p) {
        uv = fmaf(__ldg(eval + p), __half2float(__ldg(a_row + __ldg(ecol + p))), uv);
      }
    }
    if (bias != nullptr) {
      gv += __half2float(__ldg(bias + out_col));
      uv += __half2float(__ldg(bias + up_col));
    }
    const float act_g = kGeGlu
        ? (0.5f * gv * (1.0f + tanhf(0.7978845608028654f * gv * (1.0f + 0.044715f * gv * gv))))
        : (gv / (1.0f + __expf(-gv)));
    out_mid[static_cast<size_t>(rr) * inter_local + out_col] = __float2half_rn(act_g * uv);
  }
}

}  // namespace


extern "C" OnecatStatus onecat_gemm_p12(OnecatSession sess,
                                        const OnecatGemmP12Desc* desc,
                                        OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->input == nullptr ||
      desc->sm == nullptr || desc->ex == nullptr || desc->exp_lut == nullptr ||
      desc->output == nullptr || desc->m < 0 || desc->n <= 0 || desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  if ((desc->k & 15) != 0) return ONECAT_ERR_UNSUPPORTED;
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_p12");
  }

  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* x_base = static_cast<const __half*>(desc->input);
  auto* y_base = static_cast<__half*>(desc->output);

  // Single-pass FuseSpec/speculative fast path (9 <= M <= 16): one HBM2 weight read, zero workspace.
  if (desc->m >= 9 && desc->m <= 16 && (desc->n & 7) == 0 && (desc->k & 127) == 0) {
    const bool has_esc = (desc->num_escapes > 0 && desc->rowptr != nullptr);
    const bool fuse_dp4 = (desc->dp_push_gen != nullptr && desc->dp_world_size == 4);
    auto* s0_0 = static_cast<uint4*>(desc->dp_slot0[0]);
    auto* s0_1 = static_cast<uint4*>(desc->dp_slot0[1]);
    auto* s0_2 = static_cast<uint4*>(desc->dp_slot0[2]);
    auto* s1_0 = static_cast<uint4*>(desc->dp_slot1[0]);
    auto* s1_1 = static_cast<uint4*>(desc->dp_slot1[1]);
    auto* s1_2 = static_cast<uint4*>(desc->dp_slot1[2]);
    const auto* pg = static_cast<const uint32_t*>(desc->dp_push_gen);
    auto run_m16 = [&](auto esc_tag, auto pw_tag) {
      constexpr bool kEsc = decltype(esc_tag)::value;
      constexpr int kPw = decltype(pw_tag)::value;
      k_p12_hmma_bk128_n8_m16<kEsc, kPw><<<desc->n / 8, 128, 0, cu_stream>>>(
          static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
          static_cast<const uint8_t*>(desc->exp_lut),
          kEsc ? static_cast<const int32_t*>(desc->rowptr) : nullptr,
          kEsc ? static_cast<const int32_t*>(desc->ecol) : nullptr,
          kEsc ? static_cast<const float*>(desc->eval) : nullptr,
          static_cast<const __half*>(desc->bias), x_base, y_base,
          kPw ? s0_0 : nullptr, kPw ? s0_1 : nullptr, kPw ? s0_2 : nullptr,
          kPw ? s1_0 : nullptr, kPw ? s1_1 : nullptr, kPw ? s1_2 : nullptr,
          kPw ? pg : nullptr, desc->m, desc->n, desc->k);
    };
    if (fuse_dp4) {
      if (has_esc) run_m16(std::true_type{}, std::integral_constant<int, 4>{});
      else run_m16(std::false_type{}, std::integral_constant<int, 4>{});
      return check_kernel_launch("onecat_gemm_p12:m16_dp4");
    }
    if (has_esc) run_m16(std::true_type{}, std::integral_constant<int, 0>{});
    else run_m16(std::false_type{}, std::integral_constant<int, 0>{});
    OnecatStatus st = check_kernel_launch("onecat_gemm_p12:m16");
    if (st != ONECAT_OK) return st;
    return maybe_launch_p12_direct_push(desc, cu_stream);
  }

  // Decode fast path (M <= 12): direct in-register P12 GEMV, zero workspace.
  if (desc->m <= 12) {
    bool did_fused_dp = false;
    const bool single_shot = (desc->m <= 8);
    int rem = desc->m;
    int m_off = 0;
    while (rem > 0) {
      int step = (rem >= 8) ? 8 : rem;
      did_fused_dp = launch_gemv_batch(
          desc,
          x_base + (size_t)m_off * desc->k,
          y_base + (size_t)m_off * desc->n,
          step,
          single_shot,
          cu_stream);
      m_off += step;
      rem -= step;
    }
    OnecatStatus st = check_kernel_launch("onecat_gemm_p12:gemv");
    if (st != ONECAT_OK) return st;
    if (did_fused_dp) return ONECAT_OK;
    return maybe_launch_p12_direct_push(desc, cu_stream);
  }

  // Medium-batch fast path (13 <= M <= 256): in-kernel P12 SMEM-staged HMMA884
  // (zero FP16 weight workspace round-trip, FP32 acc, optional CSR escape epilogue).
  if (desc->m <= 256 && (desc->n & 31) == 0 && (desc->k & 63) == 0 &&
      desc->bias == nullptr) {
    using onecat::sm70::dense_detail::MultiOutPod;
    using onecat::sm70::dense_detail::MultiWeightPod;
    using onecat::sm70::dense_detail::P12Tag;
    using onecat::sm70::dense_detail::launch_dense_tiled_hmma_typed;
    using onecat::sm70::nvfp4_detail::DirectPushMailbox;

    MultiWeightPod mw{};
    mw.codes[0] = desc->sm;
    mw.scales[0] = desc->ex;
    mw.zeros[0] = desc->exp_lut;
    mw.global_scales[0] = 1.0f;
    mw.w_n[0] = desc->n;
    mw.w_end[0] = desc->n;
    mw.num_weights = 1;
    mw.total_n = desc->n;

    MultiOutPod mo{};
    mo.outs[0] = y_base;
    mo.out_n[0] = desc->n;
    mo.out_end[0] = desc->n;
    mo.num_outs = 1;

    const bool has_esc = (desc->num_escapes > 0 && desc->rowptr != nullptr);
    DirectPushMailbox mb{};
    int32_t push_world = 0;
    if (!has_esc && desc->dp_push_gen != nullptr &&
        (desc->dp_world_size == 2 || desc->dp_world_size == 4)) {
      mb.slot0[0] = static_cast<uint4*>(desc->dp_slot0[0]);
      mb.slot0[1] = static_cast<uint4*>(desc->dp_slot0[1]);
      mb.slot0[2] = static_cast<uint4*>(desc->dp_slot0[2]);
      mb.slot1[0] = static_cast<uint4*>(desc->dp_slot1[0]);
      mb.slot1[1] = static_cast<uint4*>(desc->dp_slot1[1]);
      mb.slot1[2] = static_cast<uint4*>(desc->dp_slot1[2]);
      mb.push_gen = static_cast<const uint32_t*>(desc->dp_push_gen);
      push_world = desc->dp_world_size;
    }

    OnecatStatus tst = launch_dense_tiled_hmma_typed<P12Tag>(
        x_base, mw, mo, nullptr, desc->workspace, desc->workspace_bytes,
        mb, push_world, false, desc->m, desc->n, desc->k, cu_stream);
    if (tst != ONECAT_OK) return tst;
    if (has_esc) {
      k_esc_p12_gemm_add<<<ceil_div(desc->n, 256), 256, 0, cu_stream>>>(
          static_cast<const int32_t*>(desc->rowptr),
          static_cast<const int32_t*>(desc->ecol),
          static_cast<const float*>(desc->eval),
          x_base, y_base, desc->m, desc->n, desc->k);
      OnecatStatus est = check_kernel_launch("onecat_gemm_p12:tiled_esc");
      if (est != ONECAT_OK) return est;
    }
    if (push_world > 0) return ONECAT_OK;
    return maybe_launch_p12_direct_push(desc, cu_stream);
  }

  // Prefill path (M > 12): unpack rows into workspace FP16 + cuBLASLt FP16 GEMM (FP32 acc).
  const size_t row_bytes = (size_t)desc->k * sizeof(__half);
  if (desc->workspace == nullptr || desc->workspace_bytes < row_bytes) {
    // Fallback to chunked GEMV if no workspace was provided.
    int rem = desc->m;
    int m_off = 0;
    while (rem > 0) {
      int step = (rem >= 8) ? 8 : rem;
      launch_gemv_batch(
          desc,
          x_base + (size_t)m_off * desc->k,
          y_base + (size_t)m_off * desc->n,
          step,
          false,
          cu_stream);
      m_off += step;
      rem -= step;
    }
    return check_kernel_launch("onecat_gemm_p12:gemv_fallback");
  }

  int max_rows = (int)min((size_t)desc->n, desc->workspace_bytes / row_bytes);
  if (max_rows >= 8) {
    max_rows &= ~7;  // keep tile N multiple of 8 for SM70 Tensor Cores
  }
  auto* ws_fp16 = static_cast<__half*>(desc->workspace);
  const auto* sm_base = static_cast<const uint8_t*>(desc->sm);
  const auto* ex_base = static_cast<const uint8_t*>(desc->ex);
  const auto* lut = static_cast<const uint8_t*>(desc->exp_lut);
  const auto* rowptr = static_cast<const int32_t*>(desc->rowptr);
  const auto* ecol = static_cast<const int32_t*>(desc->ecol);
  const auto* eval = static_cast<const float*>(desc->eval);
  const auto* bias_h = static_cast<const __half*>(desc->bias);
  const bool tiled = (max_rows < desc->n);
  cublasHandle_t cublas = nullptr;
  if (tiled) {
    cublas = onecat::detail::unwrap_cublas(sess);
    OnecatStatus st = onecat::sm70::check_cublas(
        cublasSetStream(cublas, cu_stream), "onecat_gemm_p12 cublasSetStream");
    if (st != ONECAT_OK) return st;
  }

  for (int r0 = 0; r0 < desc->n; r0 += max_rows) {
    const int rn = min(max_rows, desc->n - r0);
    const size_t n8 = ((size_t)rn * (size_t)desc->k) >> 3;
    k_unpack_p12_h16_vec8<<<(unsigned int)ceil_div(n8, (size_t)256), 256, 0, cu_stream>>>(
        sm_base + (size_t)r0 * desc->k,
        ex_base + (size_t)r0 * (desc->k >> 1),
        lut,
        ws_fp16,
        n8);
    if (desc->num_escapes > 0 && rowptr != nullptr) {
      k_esc_p12_h16_range<<<ceil_div(rn, 256), 256, 0, cu_stream>>>(
          rowptr, ecol, eval, ws_fp16, r0, rn, desc->k);
    }
    OnecatStatus st = check_kernel_launch("onecat_gemm_p12:unpack");
    if (st != ONECAT_OK) return st;

    // Full-N path: single cuBLASLt HMMA884 GEMM via onecat_gemm_fp16.
    if (!tiled) {
      OnecatGemmFp16Desc gdesc{};
      gdesc.a = desc->input;
      gdesc.b = ws_fp16;
      gdesc.bias = desc->bias;
      gdesc.c = desc->output;
      gdesc.m = desc->m;
      gdesc.n = desc->n;
      gdesc.k = desc->k;
      gdesc.alpha = 1.0f;
      gdesc.beta = 0.0f;
      gdesc.out_fp32 = false;
      gdesc.accumulate_fp32 = true;
      OnecatStatus gst = onecat_gemm_fp16(sess, &gdesc, stream);
      if (gst != ONECAT_OK) return gst;
      return maybe_launch_p12_direct_push(desc, cu_stream);
    }

    // Row-tiled TensorCore GEMM: writes directly to C[:, r0:r0+rn] with ldc = desc->n.
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t cb_st = cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        rn, desc->m, desc->k,
        &alpha,
        ws_fp16, CUDA_R_16F, desc->k,
        desc->input, CUDA_R_16F, desc->k,
        &beta,
        y_base + r0, CUDA_R_16F, desc->n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cb_st == CUBLAS_STATUS_NOT_SUPPORTED) {
      cb_st = cublasGemmEx(
          cublas, CUBLAS_OP_T, CUBLAS_OP_N,
          rn, desc->m, desc->k,
          &alpha,
          ws_fp16, CUDA_R_16F, desc->k,
          desc->input, CUDA_R_16F, desc->k,
          &beta,
          y_base + r0, CUDA_R_16F, desc->n,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
    st = onecat::sm70::check_cublas(cb_st, "onecat_gemm_p12:tiled_gemm");
    if (st != ONECAT_OK) return st;

    if (bias_h != nullptr) {
      const size_t total = (size_t)desc->m * (size_t)rn;
      k_add_bias_tile_h16<<<(unsigned int)ceil_div(total, (size_t)256), 256, 0, cu_stream>>>(
          y_base, bias_h, desc->m, desc->n, r0, rn);
      st = check_kernel_launch("onecat_gemm_p12:tiled_bias");
      if (st != ONECAT_OK) return st;
    }
  }
  return maybe_launch_p12_direct_push(desc, cu_stream);
}


extern "C" OnecatStatus onecat_gemm_p12_split4(
    OnecatSession sess,
    const OnecatGemmP12Desc* desc,
    void* out0, void* out1, void* out2, void* out3,
    int32_t d0, int32_t d1, int32_t d2, int32_t d3,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->input == nullptr ||
      desc->sm == nullptr || desc->ex == nullptr || desc->exp_lut == nullptr ||
      out0 == nullptr || out1 == nullptr || out2 == nullptr || out3 == nullptr) {
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t d3_pad = (d3 + 7) & ~7;
  const bool k_ok = (desc->m == 1) ? ((desc->k & 15) == 0) : ((desc->k & 127) == 0);
  if (desc->m < 1 || desc->m > 16 || !k_ok ||
      d0 <= 0 || d1 <= 0 || d2 <= 0 || d3 <= 0 ||
      (d0 & 7) != 0 || (d1 & 7) != 0 || (d2 & 7) != 0 ||
      (d0 + d1 + d2 + d3_pad) != desc->n) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_p12_split4");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool has_esc = (desc->num_escapes > 0 && desc->rowptr != nullptr);
  if (desc->m == 1) {
    const dim3 grid(ceil_div(d0 + d1 + d2 + d3, 4));
    k_gemv_p12_h16_vec16_split4<1><<<grid, 128, 0, cu_stream>>>(
        static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
        static_cast<const uint8_t*>(desc->exp_lut), static_cast<const int32_t*>(desc->rowptr),
        static_cast<const int32_t*>(desc->ecol), static_cast<const float*>(desc->eval),
        static_cast<const __half*>(desc->bias), static_cast<const __half*>(desc->input),
        static_cast<__half*>(out0), static_cast<__half*>(out1),
        static_cast<__half*>(out2), static_cast<__half*>(out3),
        d0, d1, d2, d3, desc->k, has_esc ? 1 : 0);
    return check_kernel_launch("onecat_gemm_p12_split4:m1");
  }
  if (desc->m > 8) {
    if (has_esc) {
      k_p12_hmma_bk128_n8_m16_split4<true><<<desc->n / 8, 128, 0, cu_stream>>>(
          static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
          static_cast<const uint8_t*>(desc->exp_lut), static_cast<const int32_t*>(desc->rowptr),
          static_cast<const int32_t*>(desc->ecol), static_cast<const float*>(desc->eval),
          static_cast<const __half*>(desc->bias), static_cast<const __half*>(desc->input),
          static_cast<__half*>(out0), static_cast<__half*>(out1),
          static_cast<__half*>(out2), static_cast<__half*>(out3),
          d0, d1, d2, d3, desc->m, desc->k);
    } else {
      k_p12_hmma_bk128_n8_m16_split4<false><<<desc->n / 8, 128, 0, cu_stream>>>(
          static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
          static_cast<const uint8_t*>(desc->exp_lut), nullptr, nullptr, nullptr,
          static_cast<const __half*>(desc->bias), static_cast<const __half*>(desc->input),
          static_cast<__half*>(out0), static_cast<__half*>(out1),
          static_cast<__half*>(out2), static_cast<__half*>(out3),
          d0, d1, d2, d3, desc->m, desc->k);
    }
    return check_kernel_launch("onecat_gemm_p12_split4:m16");
  }
  if (desc->m >= 2 && desc->m <= 5 && desc->n >= 2048 && desc->k >= 4096 && (desc->k & 15) == 0) {
    const dim3 grid(ceil_div(d0 + d1 + d2 + d3, 4));
    const auto* sm = static_cast<const uint8_t*>(desc->sm);
    const auto* ex = static_cast<const uint8_t*>(desc->ex);
    const auto* lut = static_cast<const uint8_t*>(desc->exp_lut);
    const auto* rp = static_cast<const int32_t*>(desc->rowptr);
    const auto* ec = static_cast<const int32_t*>(desc->ecol);
    const auto* ev = static_cast<const float*>(desc->eval);
    const auto* bi = static_cast<const __half*>(desc->bias);
    const auto* x = static_cast<const __half*>(desc->input);
    const int he = has_esc ? 1 : 0;
    switch (desc->m) {
      case 2: k_gemv_p12_h16_vec16_split4<2><<<grid, 128, 0, cu_stream>>>(sm, ex, lut, rp, ec, ev, bi, x, static_cast<__half*>(out0), static_cast<__half*>(out1), static_cast<__half*>(out2), static_cast<__half*>(out3), d0, d1, d2, d3, desc->k, he); break;
      case 3: k_gemv_p12_h16_vec16_split4<3><<<grid, 128, 0, cu_stream>>>(sm, ex, lut, rp, ec, ev, bi, x, static_cast<__half*>(out0), static_cast<__half*>(out1), static_cast<__half*>(out2), static_cast<__half*>(out3), d0, d1, d2, d3, desc->k, he); break;
      case 4: k_gemv_p12_h16_vec16_split4<4><<<grid, 128, 0, cu_stream>>>(sm, ex, lut, rp, ec, ev, bi, x, static_cast<__half*>(out0), static_cast<__half*>(out1), static_cast<__half*>(out2), static_cast<__half*>(out3), d0, d1, d2, d3, desc->k, he); break;
      default: k_gemv_p12_h16_vec16_split4<5><<<grid, 128, 0, cu_stream>>>(sm, ex, lut, rp, ec, ev, bi, x, static_cast<__half*>(out0), static_cast<__half*>(out1), static_cast<__half*>(out2), static_cast<__half*>(out3), d0, d1, d2, d3, desc->k, he); break;
    }
    return check_kernel_launch("onecat_gemm_p12_split4:vec16");
  }
  if (has_esc) {
    k_p12_hmma_bk128_n8_m8_split4<true><<<desc->n / 8, 128, 0, cu_stream>>>(
        static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
        static_cast<const uint8_t*>(desc->exp_lut), static_cast<const int32_t*>(desc->rowptr),
        static_cast<const int32_t*>(desc->ecol), static_cast<const float*>(desc->eval),
        static_cast<const __half*>(desc->bias), static_cast<const __half*>(desc->input),
        static_cast<__half*>(out0), static_cast<__half*>(out1),
        static_cast<__half*>(out2), static_cast<__half*>(out3),
        d0, d1, d2, d3, desc->m, desc->k);
  } else {
    k_p12_hmma_bk128_n8_m8_split4<false><<<desc->n / 8, 128, 0, cu_stream>>>(
        static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
        static_cast<const uint8_t*>(desc->exp_lut), nullptr, nullptr, nullptr,
        static_cast<const __half*>(desc->bias), static_cast<const __half*>(desc->input),
        static_cast<__half*>(out0), static_cast<__half*>(out1),
        static_cast<__half*>(out2), static_cast<__half*>(out3),
        d0, d1, d2, d3, desc->m, desc->k);
  }
  return check_kernel_launch("onecat_gemm_p12_split4");
}

template <bool kGeGlu>
static OnecatStatus launch_gemm_p12_glu(
    OnecatSession sess,
    const OnecatGemmP12Desc* desc,
    void* out_mid,
    int32_t inter_local,
    OnecatStream stream,
    const char* tag) {
  if (sess == nullptr || desc == nullptr || desc->input == nullptr ||
      desc->sm == nullptr || desc->ex == nullptr || desc->exp_lut == nullptr ||
      out_mid == nullptr) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m < 2 || desc->m > 8 || (desc->k & 127) != 0 ||
      inter_local <= 0 || (inter_local & 7) != 0 || desc->n != 2 * inter_local) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, tag);
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool has_esc = (desc->num_escapes > 0 && desc->rowptr != nullptr);
  if (desc->m >= 2 && desc->m <= 5 && inter_local >= 2048 && desc->k >= 4096 && (desc->k & 15) == 0) {
    const dim3 grid(ceil_div(inter_local, 4));
    const auto* sm = static_cast<const uint8_t*>(desc->sm);
    const auto* ex = static_cast<const uint8_t*>(desc->ex);
    const auto* lut = static_cast<const uint8_t*>(desc->exp_lut);
    const auto* rp = static_cast<const int32_t*>(desc->rowptr);
    const auto* ec = static_cast<const int32_t*>(desc->ecol);
    const auto* ev = static_cast<const float*>(desc->eval);
    const auto* bi = static_cast<const __half*>(desc->bias);
    const auto* x = static_cast<const __half*>(desc->input);
    const int he = has_esc ? 1 : 0;
    switch (desc->m) {
      case 2: k_gemv_p12_h16_vec16_glu<2, kGeGlu><<<grid, 128, 0, cu_stream>>>(sm, ex, lut, rp, ec, ev, bi, x, static_cast<__half*>(out_mid), inter_local, desc->k, he); break;
      case 3: k_gemv_p12_h16_vec16_glu<3, kGeGlu><<<grid, 128, 0, cu_stream>>>(sm, ex, lut, rp, ec, ev, bi, x, static_cast<__half*>(out_mid), inter_local, desc->k, he); break;
      case 4: k_gemv_p12_h16_vec16_glu<4, kGeGlu><<<grid, 128, 0, cu_stream>>>(sm, ex, lut, rp, ec, ev, bi, x, static_cast<__half*>(out_mid), inter_local, desc->k, he); break;
      default: k_gemv_p12_h16_vec16_glu<5, kGeGlu><<<grid, 128, 0, cu_stream>>>(sm, ex, lut, rp, ec, ev, bi, x, static_cast<__half*>(out_mid), inter_local, desc->k, he); break;
    }
    return check_kernel_launch(tag);
  }
  if (desc->m >= 6 && desc->m <= 8 && (inter_local & 15) == 0 && (desc->k & 127) == 0) {
    auto launch_n32 = [&](auto esc_tag) {
      constexpr bool kEsc = decltype(esc_tag)::value;
      k_p12_hmma_bk128_n32_m8_glu<kEsc, kGeGlu><<<inter_local / 16, 256, 0, cu_stream>>>(
          static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
          static_cast<const uint8_t*>(desc->exp_lut),
          kEsc ? static_cast<const int32_t*>(desc->rowptr) : nullptr,
          kEsc ? static_cast<const int32_t*>(desc->ecol) : nullptr,
          kEsc ? static_cast<const float*>(desc->eval) : nullptr,
          static_cast<const __half*>(desc->bias), static_cast<const __half*>(desc->input),
          static_cast<__half*>(out_mid), desc->m, inter_local, desc->k);
    };
    if (has_esc) launch_n32(std::true_type{});
    else launch_n32(std::false_type{});
    return check_kernel_launch(tag);
  }
  auto launch = [&](auto esc_tag) {
    constexpr bool kEsc = decltype(esc_tag)::value;
    k_p12_hmma_bk128_n8_m8_swiglu<kEsc, kGeGlu><<<inter_local / 8, 128, 0, cu_stream>>>(
        static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
        static_cast<const uint8_t*>(desc->exp_lut),
        kEsc ? static_cast<const int32_t*>(desc->rowptr) : nullptr,
        kEsc ? static_cast<const int32_t*>(desc->ecol) : nullptr,
        kEsc ? static_cast<const float*>(desc->eval) : nullptr,
        static_cast<const __half*>(desc->bias), static_cast<const __half*>(desc->input),
        static_cast<__half*>(out_mid), desc->m, inter_local, desc->k);
  };
  if (has_esc) launch(std::true_type{});
  else launch(std::false_type{});
  return check_kernel_launch(tag);
}

extern "C" OnecatStatus onecat_gemm_p12_swiglu(
    OnecatSession sess, const OnecatGemmP12Desc* desc,
    void* out_mid, int32_t inter_local, OnecatStream stream) {
  return launch_gemm_p12_glu<false>(sess, desc, out_mid, inter_local, stream, "onecat_gemm_p12_swiglu");
}

extern "C" OnecatStatus onecat_gemm_p12_geglu(
    OnecatSession sess, const OnecatGemmP12Desc* desc,
    void* out_mid, int32_t inter_local, OnecatStream stream) {
  return launch_gemm_p12_glu<true>(sess, desc, out_mid, inter_local, stream, "onecat_gemm_p12_geglu");
}

__global__ void k_p12_scale_expert_weights(
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale,
    float* __restrict__ out_weights,
    int32_t count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    int e = expert_ids[i];
    out_weights[i] = expert_weights[i] * per_expert_scale[e];
  }
}

extern "C" void onecat_p12_scale_expert_weights(
    const int32_t* expert_ids,
    const float* expert_weights,
    const float* per_expert_scale,
    float* out_weights,
    int32_t count,
    cudaStream_t stream) {
  if (count <= 0) return;
  int blocks = (count + 255) / 256;
  k_p12_scale_expert_weights<<<blocks, 256, 0, stream>>>(
      expert_ids, expert_weights, per_expert_scale, out_weights, count);
}

// ============================================================================
// Generic Fused P12 Epilogues: Clamped-ReLU^2, 2-Way FP16+FP32 Split, and
// Strided-Input Beta Accumulate (SM70 Volta HMMA884 + Warp-GEMV, lmem == 0)
// ============================================================================
namespace {

// 0-ULP parity with `clamped_relu2_scalar` in `wide_res.cu`: rounds `sum` to FP16 first.
__device__ __forceinline__ __half p12_clamped_relu2_h16(float sum, float clamp_scale) {
  const __half xh = __float2half_rn(sum);
  const float xf = __half2float(xh);
  if (isnan(xf)) return xh;
  if (xf <= 0.0f) return __ushort_as_half(0u);
  const float clamped =
      (clamp_scale > 0.0f) ? (clamp_scale * tanhf(xf / clamp_scale)) : xf;
  if (isnan(clamped)) return __float2half_rn(clamped);
  const float r = fmaxf(0.0f, __half2float(__float2half_rn(clamped)));
  return __float2half_rn(r * r);
}

template <int M_BATCH, bool kRelu2, bool kStridedBeta>
__global__ void __launch_bounds__(128, M_BATCH <= 2 ? 8 : 6)
k_gemv_p12_h16_vec16_epilogue(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int rows,
    int cols,
    int a_stride,
    float epilogue_param,
    int has_escapes) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= rows) return;

  const P12Lut4 lut = p12_load_lut4(exp_lut);
  const int n16 = cols >> 4;
  const uint4* a16 = reinterpret_cast<const uint4*>(sm + (size_t)r * cols);
  const uint2* e16 = reinterpret_cast<const uint2*>(ex + (size_t)r * (cols >> 1));

  float acc[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

  const bool x_aligned16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) && ((a_stride & 7) == 0);
  if (x_aligned16) {
    const int n8_stride = a_stride >> 3;
    const uint4* x8_base = reinterpret_cast<const uint4*>(x);
    for (int q = lane; q < n16; q += 32) {
      const uint4 v4 = __ldcs(a16 + q);
      const uint2 c2 = __ldcs(e16 + q);
      float w0, w1, w2, w3, w4, w5, w6, w7;
      p12_decode4_f32(v4.x, c2.x & 0xFFFFu, lut, w0, w1, w2, w3);
      p12_decode4_f32(v4.y, c2.x >> 16,     lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        const uint4 xv = __ldg(x8_base + (size_t)m * n8_stride + (q << 1));
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        float2 f0 = __half22float2(xh[0]);
        float2 f1 = __half22float2(xh[1]);
        float2 f2 = __half22float2(xh[2]);
        float2 f3 = __half22float2(xh[3]);
        float a = acc[m];
        a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a);
        a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);
        a = fmaf(w4, f2.x, a); a = fmaf(w5, f2.y, a);
        a = fmaf(w6, f3.x, a); a = fmaf(w7, f3.y, a);
        acc[m] = a;
      }
      p12_decode4_f32(v4.z, c2.y & 0xFFFFu, lut, w0, w1, w2, w3);
      p12_decode4_f32(v4.w, c2.y >> 16,     lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        const uint4 xv = __ldg(x8_base + (size_t)m * n8_stride + (q << 1) + 1);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        float2 f0 = __half22float2(xh[0]);
        float2 f1 = __half22float2(xh[1]);
        float2 f2 = __half22float2(xh[2]);
        float2 f3 = __half22float2(xh[3]);
        float a = acc[m];
        a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a);
        a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);
        a = fmaf(w4, f2.x, a); a = fmaf(w5, f2.y, a);
        a = fmaf(w6, f3.x, a); a = fmaf(w7, f3.y, a);
        acc[m] = a;
      }
    }
  } else {
    for (int q = lane; q < n16; q += 32) {
      const uint4 v4 = __ldcs(a16 + q);
      const uint2 c2 = __ldcs(e16 + q);
      const uint32_t va[4] = {v4.x, v4.y, v4.z, v4.w};
      const uint32_t ca[4] = {c2.x & 0xFFFFu, c2.x >> 16, c2.y & 0xFFFFu, c2.y >> 16};
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        float w0, w1, w2, w3;
        p12_decode4_f32(va[sub], ca[sub], lut, w0, w1, w2, w3);
        const int col0 = (q << 4) + (sub << 2);
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
          const __half* xr = x + (size_t)m * a_stride + col0;
          float a = acc[m];
          a = fmaf(w0, __half2float(__ldg(xr + 0)), a);
          a = fmaf(w1, __half2float(__ldg(xr + 1)), a);
          a = fmaf(w2, __half2float(__ldg(xr + 2)), a);
          a = fmaf(w3, __half2float(__ldg(xr + 3)), a);
          acc[m] = a;
        }
      }
    }
  }

  if (has_escapes && rowptr != nullptr) {
    const int s0 = __ldg(rowptr + r), s1 = __ldg(rowptr + r + 1);
    for (int i = s0 + lane; i < s1; i += 32) {
      const int c = __ldg(ecol + i); const float v = __ldg(eval + i);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = fmaf(v, __half2float(__ldg(x + (size_t)m * a_stride + c)), acc[m]);
      }
    }
  }

  const float b = (bias != nullptr) ? __half2float(__ldg(bias + r)) : 0.0f;
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float s = warp_reduce_sum(acc[m]) + b;
    if (lane == 0) {
      const size_t oidx = (size_t)m * rows + r;
      if constexpr (kRelu2) {
        y[oidx] = p12_clamped_relu2_h16(s, epilogue_param);
      } else if constexpr (kStridedBeta) {
        if (epilogue_param != 0.0f) {
          s = fmaf(epilogue_param, __half2float(y[oidx]), s);
        }
        y[oidx] = __float2half_rn(s);
      } else {
        y[oidx] = __float2half_rn(s);
      }
    }
  }
}

template <bool kHasEscapes>
__global__ void __launch_bounds__(128, 8)
k_p12_hmma_bk128_n8_m8_relu2(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ c,
    float clamp_scale,
    int m, int n, int k) {
  __shared__ __align__(16) uint4 smem_u4[512];
  const int tid = static_cast<int>(threadIdx.x);
  const int tile = static_cast<int>(blockIdx.x);
  p12_hmma_bk128_n8_accum(smem_u4, sm, ex, exp_lut, a, tile, m, k);
  auto sred = reinterpret_cast<float (*)[8][8]>(smem_u4);
  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    const int out_col = tile * 8 + cc;
    float sum = (sred[0][rr][cc] + sred[1][rr][cc]) +
                (sred[2][rr][cc] + sred[3][rr][cc]);
    sum = p12_apply_esc_bias<kHasEscapes>(sum, out_col, rr, k, rowptr, ecol, eval, bias, a);
    c[static_cast<size_t>(rr) * n + out_col] = p12_clamped_relu2_h16(sum, clamp_scale);
  }
}

template <bool kHasEscapes>
__global__ void __launch_bounds__(128, 6)
k_p12_hmma_bk128_n8_m16_relu2(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ c,
    float clamp_scale,
    int m, int n, int k) {
  __shared__ __align__(16) uint4 smem_u4[768];
  const int tid = static_cast<int>(threadIdx.x);
  const int tile = static_cast<int>(blockIdx.x);
  p12_hmma_bk128_n8_m16_accum(smem_u4, sm, ex, exp_lut, a, tile, m, k);
  auto sred = reinterpret_cast<float (*)[16][8]>(smem_u4);
  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    const int out_col = tile * 8 + cc;
    float sum = (sred[0][rr][cc] + sred[1][rr][cc]) +
                (sred[2][rr][cc] + sred[3][rr][cc]);
    sum = p12_apply_esc_bias<kHasEscapes>(sum, out_col, rr, k, rowptr, ecol, eval, bias, a);
    c[static_cast<size_t>(rr) * n + out_col] = p12_clamped_relu2_h16(sum, clamp_scale);
  }
}

template <bool kRelu2, bool kStridedBeta>
__global__ void __launch_bounds__(256, 4)
k_p12_hmma_bk128_n32_m8_epilogue(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ c,
    int m,
    int n,
    int k,
    int a_stride,
    float epilogue_param,
    int has_escapes) {
  __shared__ __align__(16) uint4 smem_u4[1280];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);

  const P12Lut4 lut = p12_load_lut4(exp_lut);
  const int n_steps = k >> 7;
  const bool do_tail64 = ((k & 64) != 0);

  const int b_r0 = tid >> 4;
  const int b_u4 = tid & 15;
  const int b_c8 = b_u4 << 3;
  const int b_swz = (b_r0 & 7) ^ ((b_r0 & 8) >> 1);
  const int wr_b0 = (b_r0 << 4) | (b_u4 ^ b_swz);
  const int wr_a = (b_r0 << 4) | (b_u4 ^ b_r0);

  const int quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = (quad << 3) | r;
  const int col_swz = r ^ ((quad & 1) << 2);
  const int kw_u4 = warp << 1;
  const int rd_b0 = (col << 4) | (kw_u4 ^ col_swz);
  const int rd_a0 = (r << 4) | (kw_u4 ^ r);

  const int row0 = tile * 32 + b_r0;
  const int row1 = row0 + 16;
  const uint8_t* sm_r0 = sm + static_cast<size_t>(row0) * k;
  const uint8_t* ex_r0 = ex + static_cast<size_t>(row0) * (k >> 1);
  const uint8_t* sm_r1 = sm + static_cast<size_t>(row1) * k;
  const uint8_t* ex_r1 = ex + static_cast<size_t>(row1) * (k >> 1);
  const __half* a_ptr = (tid < 128 && b_r0 < m)
                            ? (a + static_cast<size_t>(b_r0) * a_stride + b_c8)
                            : nullptr;

  if (tid < 128 && b_r0 >= m) {
    smem_u4[1024 + wr_a] = make_uint4(0u, 0u, 0u, 0u);
    smem_u4[1152 + wr_a] = make_uint4(0u, 0u, 0u, 0u);
  }
  size_t k_off = static_cast<size_t>(b_c8);
  if (n_steps > 0) {
    smem_u4[wr_b0] = p12_load8_h16(sm_r0, ex_r0, k_off, lut);
    smem_u4[wr_b0 + 256] = p12_load8_h16(sm_r1, ex_r1, k_off, lut);
    if (a_ptr != nullptr) {
      smem_u4[1024 + wr_a] = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
  }
  __syncthreads();

  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
  int sb_cur = 0;
  int sa_cur = 1024;

  for (int st = 1; st < n_steps; ++st) {
    k_off += 128u;
    const uint2 sm8_0 = __ldcs(reinterpret_cast<const uint2*>(sm_r0 + k_off));
    const uint32_t ex4_0 = __ldcs(reinterpret_cast<const uint32_t*>(ex_r0 + (k_off >> 1)));
    const uint2 sm8_1 = __ldcs(reinterpret_cast<const uint2*>(sm_r1 + k_off));
    const uint32_t ex4_1 = __ldcs(reinterpret_cast<const uint32_t*>(ex_r1 + (k_off >> 1)));
    uint4 na = make_uint4(0u, 0u, 0u, 0u);
    if (a_ptr != nullptr) {
      a_ptr += 128;
      na = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
    onecat::sm70::fp16_detail::hmma_k16_smem_step(
        smem_u4, sb_cur, sa_cur, rd_b0, rd_a0, c0, c1, c2, c3, c4, c5, c6, c7);
    const int sb_nxt = sb_cur ^ 512;
    const int sa_nxt = sa_cur ^ 128;
    smem_u4[sb_nxt + wr_b0] = p12_decode8_h16(sm8_0, ex4_0, lut);
    smem_u4[sb_nxt + wr_b0 + 256] = p12_decode8_h16(sm8_1, ex4_1, lut);
    if (a_ptr != nullptr) {
      smem_u4[sa_nxt + wr_a] = na;
    }
    __syncthreads();
    sb_cur = sb_nxt;
    sa_cur = sa_nxt;
  }

  if (n_steps > 0) {
    onecat::sm70::fp16_detail::hmma_k16_smem_step(
        smem_u4, sb_cur, sa_cur, rd_b0, rd_a0, c0, c1, c2, c3, c4, c5, c6, c7);
  }

  if (do_tail64) {
    const int sb_t = sb_cur ^ 512;
    const int sa_t = sa_cur ^ 128;
    const size_t tail_step = (n_steps > 0) ? 128u : 0u;
    if (b_u4 < 8) {
      smem_u4[sb_t + wr_b0] = p12_load8_h16(sm_r0, ex_r0, k_off + tail_step, lut);
      smem_u4[sb_t + wr_b0 + 256] = p12_load8_h16(sm_r1, ex_r1, k_off + tail_step, lut);
      if (a_ptr != nullptr) {
        smem_u4[sa_t + wr_a] = __ldg(reinterpret_cast<const uint4*>(a_ptr + tail_step));
      }
    }
    __syncthreads();
    if (warp < 4) {
      onecat::sm70::fp16_detail::hmma_k16_smem_step(
          smem_u4, sb_t, sa_t, rd_b0, rd_a0, c0, c1, c2, c3, c4, c5, c6, c7);
    }
  }

  __syncthreads();
  auto sred = reinterpret_cast<float (*)[8][32]>(smem_u4);
  const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int r_o = r_e | 2;
  const int col0 = (quad << 3) | (lane & 2);
  sred[warp][r_e][col0 + 0] = c0;
  sred[warp][r_e][col0 + 1] = c1;
  sred[warp][r_o][col0 + 0] = c2;
  sred[warp][r_o][col0 + 1] = c3;
  sred[warp][r_e][col0 + 4] = c4;
  sred[warp][r_e][col0 + 5] = c5;
  sred[warp][r_o][col0 + 4] = c6;
  sred[warp][r_o][col0 + 5] = c7;
  __syncthreads();

  if (tid < m * 32) {
    const int rr = tid >> 5;
    const int cc = tid & 31;
    const int out_col = tile * 32 + cc;
    float sum = ((sred[0][rr][cc] + sred[1][rr][cc]) +
                 (sred[2][rr][cc] + sred[3][rr][cc])) +
                ((sred[4][rr][cc] + sred[5][rr][cc]) +
                 (sred[6][rr][cc] + sred[7][rr][cc]));
    if (has_escapes) {
      const int p0 = __ldg(rowptr + out_col);
      const int p1 = __ldg(rowptr + out_col + 1);
      const __half* a_row = a + static_cast<size_t>(rr) * a_stride;
      for (int p = p0; p < p1; ++p) {
        sum = fmaf(__ldg(eval + p), __half2float(__ldg(a_row + __ldg(ecol + p))), sum);
      }
    }
    if (bias != nullptr) {
      sum += __half2float(__ldg(bias + out_col));
    }
    const size_t oidx = static_cast<size_t>(rr) * n + out_col;
    if constexpr (kRelu2) {
      c[oidx] = p12_clamped_relu2_h16(sum, epilogue_param);
    } else if constexpr (kStridedBeta) {
      if (epilogue_param != 0.0f) {
        sum = fmaf(epilogue_param, __half2float(c[oidx]), sum);
      }
      c[oidx] = __float2half_rn(sum);
    } else {
      c[oidx] = __float2half_rn(sum);
    }
  }
}

__global__ void __launch_bounds__(128, 8)
k_gemv_p12_h16_vec16_split2_fp32_m1(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ x,
    __half* __restrict__ out0_fp16,
    float* __restrict__ out1_fp32,
    int d0, int d1,
    int cols,
    int has_escapes) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  const int rows = d0 + d1;
  if (r >= rows) return;

  const P12Lut4 lut = p12_load_lut4(exp_lut);
  const int n16 = cols >> 4;
  const uint4* a16 = reinterpret_cast<const uint4*>(sm + (size_t)r * cols);
  const uint2* e16 = reinterpret_cast<const uint2*>(ex + (size_t)r * (cols >> 1));
  const uint4* x8_base = reinterpret_cast<const uint4*>(x);

  float acc = 0.0f;
  for (int q = lane; q < n16; q += 32) {
    const uint4 v4 = __ldcs(a16 + q);
    const uint2 c2 = __ldcs(e16 + q);
    float w0, w1, w2, w3, w4, w5, w6, w7;
    p12_decode4_f32(v4.x, c2.x & 0xFFFFu, lut, w0, w1, w2, w3);
    p12_decode4_f32(v4.y, c2.x >> 16,     lut, w4, w5, w6, w7);
    {
      const uint4 xv = __ldg(x8_base + (q << 1));
      const __half2* xh = reinterpret_cast<const __half2*>(&xv);
      float2 f0 = __half22float2(xh[0]);
      float2 f1 = __half22float2(xh[1]);
      float2 f2 = __half22float2(xh[2]);
      float2 f3 = __half22float2(xh[3]);
      acc = fmaf(w0, f0.x, acc); acc = fmaf(w1, f0.y, acc);
      acc = fmaf(w2, f1.x, acc); acc = fmaf(w3, f1.y, acc);
      acc = fmaf(w4, f2.x, acc); acc = fmaf(w5, f2.y, acc);
      acc = fmaf(w6, f3.x, acc); acc = fmaf(w7, f3.y, acc);
    }
    p12_decode4_f32(v4.z, c2.y & 0xFFFFu, lut, w0, w1, w2, w3);
    p12_decode4_f32(v4.w, c2.y >> 16,     lut, w4, w5, w6, w7);
    {
      const uint4 xv = __ldg(x8_base + (q << 1) + 1);
      const __half2* xh = reinterpret_cast<const __half2*>(&xv);
      float2 f0 = __half22float2(xh[0]);
      float2 f1 = __half22float2(xh[1]);
      float2 f2 = __half22float2(xh[2]);
      float2 f3 = __half22float2(xh[3]);
      acc = fmaf(w0, f0.x, acc); acc = fmaf(w1, f0.y, acc);
      acc = fmaf(w2, f1.x, acc); acc = fmaf(w3, f1.y, acc);
      acc = fmaf(w4, f2.x, acc); acc = fmaf(w5, f2.y, acc);
      acc = fmaf(w6, f3.x, acc); acc = fmaf(w7, f3.y, acc);
    }
  }
  if (has_escapes && rowptr != nullptr) {
    const int s0 = __ldg(rowptr + r), s1 = __ldg(rowptr + r + 1);
    for (int i = s0 + lane; i < s1; i += 32) {
      acc = fmaf(__ldg(eval + i), __half2float(__ldg(x + __ldg(ecol + i))), acc);
    }
  }
  const float b = (bias != nullptr) ? __half2float(__ldg(bias + r)) : 0.0f;
  float s = warp_reduce_sum(acc) + b;
  if (lane == 0) {
    if (r < d0) {
      out0_fp16[r] = __float2half_rn(s);
    } else {
      out1_fp32[r - d0] = s;
    }
  }
}

template <bool kHasEscapes>
__global__ void __launch_bounds__(128, 8)
k_p12_hmma_bk128_n8_m8_split2_fp32(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ out0_fp16,
    float* __restrict__ out1_fp32,
    int d0, int d1,
    int m, int k) {
  __shared__ __align__(16) uint4 smem_u4[512];
  const int tid = static_cast<int>(threadIdx.x);
  const int tile = static_cast<int>(blockIdx.x);
  p12_hmma_bk128_n8_accum(smem_u4, sm, ex, exp_lut, a, tile, m, k);
  auto sred = reinterpret_cast<float (*)[8][8]>(smem_u4);

  const int tile_col = tile * 8;
  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    const int out_col = tile_col + cc;
    float sum = (sred[0][rr][cc] + sred[1][rr][cc]) +
                (sred[2][rr][cc] + sred[3][rr][cc]);
    sum = p12_apply_esc_bias<kHasEscapes>(sum, out_col, rr, k, rowptr, ecol, eval, bias, a);
    if (tile_col < d0) {
      out0_fp16[static_cast<size_t>(rr) * d0 + out_col] = __float2half_rn(sum);
    } else {
      out1_fp32[static_cast<size_t>(rr) * d1 + (out_col - d0)] = sum;
    }
  }
}

template <bool kHasEscapes>
__global__ void __launch_bounds__(128, 6)
k_p12_hmma_bk128_n8_m16_split2_fp32(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ out0_fp16,
    float* __restrict__ out1_fp32,
    int d0, int d1,
    int m, int k) {
  __shared__ __align__(16) uint4 smem_u4[768];
  const int tid = static_cast<int>(threadIdx.x);
  const int tile = static_cast<int>(blockIdx.x);
  p12_hmma_bk128_n8_m16_accum(smem_u4, sm, ex, exp_lut, a, tile, m, k);
  auto sred = reinterpret_cast<float (*)[16][8]>(smem_u4);

  const int tile_col = tile * 8;
  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    const int out_col = tile_col + cc;
    float sum = (sred[0][rr][cc] + sred[1][rr][cc]) +
                (sred[2][rr][cc] + sred[3][rr][cc]);
    sum = p12_apply_esc_bias<kHasEscapes>(sum, out_col, rr, k, rowptr, ecol, eval, bias, a);
    if (tile_col < d0) {
      out0_fp16[static_cast<size_t>(rr) * d0 + out_col] = __float2half_rn(sum);
    } else {
      out1_fp32[static_cast<size_t>(rr) * d1 + (out_col - d0)] = sum;
    }
  }
}

template <bool kRelu2, bool kStridedBeta>
static void launch_p12_vec16_epilogue_batch(
    const OnecatGemmP12Desc* d,
    const __half* x,
    __half* y,
    int m_batch,
    int a_stride,
    float param,
    cudaStream_t cu_stream) {
  const dim3 grid(ceil_div(d->n, 4));
  const auto* sm = static_cast<const uint8_t*>(d->sm);
  const auto* ex = static_cast<const uint8_t*>(d->ex);
  const auto* lut = static_cast<const uint8_t*>(d->exp_lut);
  const auto* rp = static_cast<const int32_t*>(d->rowptr);
  const auto* ec = static_cast<const int32_t*>(d->ecol);
  const auto* ev = static_cast<const float*>(d->eval);
  const auto* bi = static_cast<const __half*>(d->bias);
  const int he = (d->num_escapes > 0 && rp != nullptr) ? 1 : 0;
  switch (m_batch) {
    case 1: k_gemv_p12_h16_vec16_epilogue<1, kRelu2, kStridedBeta><<<grid, 128, 0, cu_stream>>>(sm, ex, lut, rp, ec, ev, bi, x, y, d->n, d->k, a_stride, param, he); break;
    case 2: k_gemv_p12_h16_vec16_epilogue<2, kRelu2, kStridedBeta><<<grid, 128, 0, cu_stream>>>(sm, ex, lut, rp, ec, ev, bi, x, y, d->n, d->k, a_stride, param, he); break;
    case 3: k_gemv_p12_h16_vec16_epilogue<3, kRelu2, kStridedBeta><<<grid, 128, 0, cu_stream>>>(sm, ex, lut, rp, ec, ev, bi, x, y, d->n, d->k, a_stride, param, he); break;
    case 4: k_gemv_p12_h16_vec16_epilogue<4, kRelu2, kStridedBeta><<<grid, 128, 0, cu_stream>>>(sm, ex, lut, rp, ec, ev, bi, x, y, d->n, d->k, a_stride, param, he); break;
    case 5: k_gemv_p12_h16_vec16_epilogue<5, kRelu2, kStridedBeta><<<grid, 128, 0, cu_stream>>>(sm, ex, lut, rp, ec, ev, bi, x, y, d->n, d->k, a_stride, param, he); break;
    case 6: k_gemv_p12_h16_vec16_epilogue<6, kRelu2, kStridedBeta><<<grid, 128, 0, cu_stream>>>(sm, ex, lut, rp, ec, ev, bi, x, y, d->n, d->k, a_stride, param, he); break;
    case 7: k_gemv_p12_h16_vec16_epilogue<7, kRelu2, kStridedBeta><<<grid, 128, 0, cu_stream>>>(sm, ex, lut, rp, ec, ev, bi, x, y, d->n, d->k, a_stride, param, he); break;
    default: k_gemv_p12_h16_vec16_epilogue<8, kRelu2, kStridedBeta><<<grid, 128, 0, cu_stream>>>(sm, ex, lut, rp, ec, ev, bi, x, y, d->n, d->k, a_stride, param, he); break;
  }
}

}  // namespace

extern "C" OnecatStatus onecat_gemm_p12_relu2(
    OnecatSession sess,
    const OnecatGemmP12Desc* desc,
    float clamp_scale,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->input == nullptr ||
      desc->sm == nullptr || desc->ex == nullptr || desc->exp_lut == nullptr ||
      desc->output == nullptr || desc->m < 0 || desc->n <= 0 || desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  if (desc->m > 16 || (desc->k & 15) != 0) return ONECAT_ERR_UNSUPPORTED;
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_p12_relu2");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* x = static_cast<const __half*>(desc->input);
  auto* y = static_cast<__half*>(desc->output);
  const bool has_esc = (desc->num_escapes > 0 && desc->rowptr != nullptr);

  if (desc->m >= 9 && desc->m <= 16 && (desc->n & 7) == 0 && (desc->k & 127) == 0) {
    if (has_esc) {
      k_p12_hmma_bk128_n8_m16_relu2<true><<<desc->n / 8, 128, 0, cu_stream>>>(
          static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
          static_cast<const uint8_t*>(desc->exp_lut), static_cast<const int32_t*>(desc->rowptr),
          static_cast<const int32_t*>(desc->ecol), static_cast<const float*>(desc->eval),
          static_cast<const __half*>(desc->bias), x, y, clamp_scale, desc->m, desc->n, desc->k);
    } else {
      k_p12_hmma_bk128_n8_m16_relu2<false><<<desc->n / 8, 128, 0, cu_stream>>>(
          static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
          static_cast<const uint8_t*>(desc->exp_lut), nullptr, nullptr, nullptr,
          static_cast<const __half*>(desc->bias), x, y, clamp_scale, desc->m, desc->n, desc->k);
    }
    return check_kernel_launch("onecat_gemm_p12_relu2:m16");
  }

  int rem = desc->m;
  int m_off = 0;
  while (rem > 0) {
    const int step = (rem >= 8) ? 8 : rem;
    const __half* xs = x + (size_t)m_off * desc->k;
    __half* ys = y + (size_t)m_off * desc->n;
    const bool prefer_vec16 = (step <= 5) && (desc->n >= 2048) && (desc->k >= 4096);
    const bool prefer_n32 = (step >= 6 && step <= 8 && desc->n >= 4096 && (desc->n & 31) == 0 && (desc->k & 63) == 0);
    if (!prefer_vec16 && !prefer_n32 && step >= 2 && step <= 8 && desc->n <= 8192 && (desc->n & 7) == 0 && (desc->k & 127) == 0) {
      if (has_esc) {
        k_p12_hmma_bk128_n8_m8_relu2<true><<<desc->n / 8, 128, 0, cu_stream>>>(
            static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
            static_cast<const uint8_t*>(desc->exp_lut), static_cast<const int32_t*>(desc->rowptr),
            static_cast<const int32_t*>(desc->ecol), static_cast<const float*>(desc->eval),
            static_cast<const __half*>(desc->bias), xs, ys, clamp_scale, step, desc->n, desc->k);
      } else {
        k_p12_hmma_bk128_n8_m8_relu2<false><<<desc->n / 8, 128, 0, cu_stream>>>(
            static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
            static_cast<const uint8_t*>(desc->exp_lut), nullptr, nullptr, nullptr,
            static_cast<const __half*>(desc->bias), xs, ys, clamp_scale, step, desc->n, desc->k);
      }
    } else if (!prefer_vec16 && step >= 2 && step <= 8 && (desc->n & 31) == 0 && (desc->k & 63) == 0) {
      k_p12_hmma_bk128_n32_m8_epilogue<true, false><<<desc->n / 32, 256, 0, cu_stream>>>(
          static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
          static_cast<const uint8_t*>(desc->exp_lut), static_cast<const int32_t*>(desc->rowptr),
          static_cast<const int32_t*>(desc->ecol), static_cast<const float*>(desc->eval),
          static_cast<const __half*>(desc->bias), xs, ys,
          step, desc->n, desc->k, desc->k, clamp_scale, has_esc ? 1 : 0);
    } else {
      launch_p12_vec16_epilogue_batch<true, false>(desc, xs, ys, step, desc->k, clamp_scale, cu_stream);
    }
    m_off += step;
    rem -= step;
  }
  return check_kernel_launch("onecat_gemm_p12_relu2");
}

extern "C" OnecatStatus onecat_gemm_p12_split2_fp32(
    OnecatSession sess,
    const OnecatGemmP12Desc* desc,
    void* out0_fp16,
    void* out1_fp32,
    int32_t d0,
    int32_t d1,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->input == nullptr ||
      desc->sm == nullptr || desc->ex == nullptr || desc->exp_lut == nullptr ||
      out0_fp16 == nullptr || out1_fp32 == nullptr || desc->m < 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  if ((desc->k & 15) != 0 || d0 <= 0 || d1 <= 0 ||
      (d0 & 7) != 0 || (d1 & 7) != 0 || (d0 + d1) != desc->n) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_p12_split2_fp32");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool has_esc = (desc->num_escapes > 0 && desc->rowptr != nullptr);
  const auto* x_base = static_cast<const __half*>(desc->input);
  auto* y0_base = static_cast<__half*>(out0_fp16);
  auto* y1_base = static_cast<float*>(out1_fp32);

  if (desc->m == 1) {
    k_gemv_p12_h16_vec16_split2_fp32_m1<<<ceil_div(desc->n, 4), 128, 0, cu_stream>>>(
        static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
        static_cast<const uint8_t*>(desc->exp_lut), static_cast<const int32_t*>(desc->rowptr),
        static_cast<const int32_t*>(desc->ecol), static_cast<const float*>(desc->eval),
        static_cast<const __half*>(desc->bias), x_base, y0_base, y1_base,
        d0, d1, desc->k, has_esc ? 1 : 0);
    return check_kernel_launch("onecat_gemm_p12_split2_fp32:m1");
  }

  if (desc->m <= 8 && (desc->k & 127) == 0) {
    if (has_esc) {
      k_p12_hmma_bk128_n8_m8_split2_fp32<true><<<desc->n / 8, 128, 0, cu_stream>>>(
          static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
          static_cast<const uint8_t*>(desc->exp_lut), static_cast<const int32_t*>(desc->rowptr),
          static_cast<const int32_t*>(desc->ecol), static_cast<const float*>(desc->eval),
          static_cast<const __half*>(desc->bias), x_base, y0_base, y1_base,
          d0, d1, desc->m, desc->k);
    } else {
      k_p12_hmma_bk128_n8_m8_split2_fp32<false><<<desc->n / 8, 128, 0, cu_stream>>>(
          static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
          static_cast<const uint8_t*>(desc->exp_lut), nullptr, nullptr, nullptr,
          static_cast<const __half*>(desc->bias), x_base, y0_base, y1_base,
          d0, d1, desc->m, desc->k);
    }
    return check_kernel_launch("onecat_gemm_p12_split2_fp32:m8");
  }

  if (desc->m <= 16 && (desc->k & 127) == 0) {
    if (has_esc) {
      k_p12_hmma_bk128_n8_m16_split2_fp32<true><<<desc->n / 8, 128, 0, cu_stream>>>(
          static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
          static_cast<const uint8_t*>(desc->exp_lut), static_cast<const int32_t*>(desc->rowptr),
          static_cast<const int32_t*>(desc->ecol), static_cast<const float*>(desc->eval),
          static_cast<const __half*>(desc->bias), x_base, y0_base, y1_base,
          d0, d1, desc->m, desc->k);
    } else {
      k_p12_hmma_bk128_n8_m16_split2_fp32<false><<<desc->n / 8, 128, 0, cu_stream>>>(
          static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
          static_cast<const uint8_t*>(desc->exp_lut), nullptr, nullptr, nullptr,
          static_cast<const __half*>(desc->bias), x_base, y0_base, y1_base,
          d0, d1, desc->m, desc->k);
    }
    return check_kernel_launch("onecat_gemm_p12_split2_fp32:m16");
  }

  // Large-M prefill path (M > 16):
  // 1) Prefix rows [0..d0) -> out0_fp16 via standard `onecat_gemm_p12` (SMEM HMMA or workspace cuBLASLt).
  OnecatGemmP12Desc sub0 = *desc;
  sub0.output = out0_fp16;
  sub0.n = d0;
  sub0.dp_push_gen = nullptr;
  sub0.dp_world_size = 0;
  OnecatStatus st0 = onecat_gemm_p12(sess, &sub0, stream);
  if (st0 != ONECAT_OK) return st0;

  // 2) Suffix rows [d0..d0+d1) -> out1_fp32 via workspace FP16 unpack + FP32-output TensorCore GEMM.
  const size_t row_bytes = (size_t)desc->k * sizeof(__half);
  if (desc->workspace != nullptr && desc->workspace_bytes >= row_bytes && desc->bias == nullptr) {
    int max_rows = (int)min((size_t)d1, desc->workspace_bytes / row_bytes);
    if (max_rows >= 8) max_rows &= ~7;
    auto* ws_fp16 = static_cast<__half*>(desc->workspace);
    const auto* sm_base = static_cast<const uint8_t*>(desc->sm);
    const auto* ex_base = static_cast<const uint8_t*>(desc->ex);
    const auto* lut = static_cast<const uint8_t*>(desc->exp_lut);
    const auto* rowptr = static_cast<const int32_t*>(desc->rowptr);
    const auto* ecol = static_cast<const int32_t*>(desc->ecol);
    const auto* eval = static_cast<const float*>(desc->eval);
    const bool tiled = (max_rows < d1);
    cublasHandle_t cublas = nullptr;
    if (tiled) {
      cublas = onecat::detail::unwrap_cublas(sess);
      OnecatStatus cst = onecat::sm70::check_cublas(
          cublasSetStream(cublas, cu_stream), "onecat_gemm_p12_split2_fp32 cublasSetStream");
      if (cst != ONECAT_OK) return cst;
    }
    for (int off = 0; off < d1; off += max_rows) {
      const int r0 = d0 + off;
      const int rn = min(max_rows, d1 - off);
      const size_t n8 = ((size_t)rn * (size_t)desc->k) >> 3;
      k_unpack_p12_h16_vec8<<<(unsigned int)ceil_div(n8, (size_t)256), 256, 0, cu_stream>>>(
          sm_base + (size_t)r0 * desc->k,
          ex_base + (size_t)r0 * (desc->k >> 1),
          lut, ws_fp16, n8);
      if (has_esc) {
        k_esc_p12_h16_range<<<ceil_div(rn, 256), 256, 0, cu_stream>>>(
            rowptr, ecol, eval, ws_fp16, r0, rn, desc->k);
      }
      OnecatStatus ust = check_kernel_launch("onecat_gemm_p12_split2_fp32:unpack");
      if (ust != ONECAT_OK) return ust;
      if (!tiled) {
        OnecatGemmFp16Desc gdesc{};
        gdesc.a = desc->input;
        gdesc.b = ws_fp16;
        gdesc.c = out1_fp32;
        gdesc.m = desc->m;
        gdesc.n = d1;
        gdesc.k = desc->k;
        gdesc.alpha = 1.0f;
        gdesc.beta = 0.0f;
        gdesc.out_fp32 = true;
        gdesc.accumulate_fp32 = true;
        return onecat_gemm_fp16(sess, &gdesc, stream);
      }
      const float alpha = 1.0f;
      const float beta = 0.0f;
      cublasStatus_t cb_st = cublasGemmEx(
          cublas, CUBLAS_OP_T, CUBLAS_OP_N,
          rn, desc->m, desc->k,
          &alpha, ws_fp16, CUDA_R_16F, desc->k,
          desc->input, CUDA_R_16F, desc->k,
          &beta, y1_base + off, CUDA_R_32F, d1,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (cb_st == CUBLAS_STATUS_NOT_SUPPORTED) {
        cb_st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            rn, desc->m, desc->k,
            &alpha, ws_fp16, CUDA_R_16F, desc->k,
            desc->input, CUDA_R_16F, desc->k,
            &beta, y1_base + off, CUDA_R_32F, d1,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
      }
      ust = onecat::sm70::check_cublas(cb_st, "onecat_gemm_p12_split2_fp32:tiled");
      if (ust != ONECAT_OK) return ust;
    }
    return ONECAT_OK;
  }

  // Workspace-free fallback for M > 16 when (K & 127) == 0.
  if ((desc->k & 127) != 0) return ONECAT_ERR_UNSUPPORTED;
  int rem = desc->m;
  int m_off = 0;
  while (rem > 0) {
    const int step = (rem >= 16) ? 16 : rem;
    const __half* xs = x_base + (size_t)m_off * desc->k;
    __half* y0s = y0_base + (size_t)m_off * d0;
    float* y1s = y1_base + (size_t)m_off * d1;
    if (step == 1) {
      k_gemv_p12_h16_vec16_split2_fp32_m1<<<ceil_div(desc->n, 4), 128, 0, cu_stream>>>(
          static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
          static_cast<const uint8_t*>(desc->exp_lut), static_cast<const int32_t*>(desc->rowptr),
          static_cast<const int32_t*>(desc->ecol), static_cast<const float*>(desc->eval),
          static_cast<const __half*>(desc->bias), xs, y0s, y1s, d0, d1, desc->k, has_esc ? 1 : 0);
    } else if (step <= 8) {
      if (has_esc) {
        k_p12_hmma_bk128_n8_m8_split2_fp32<true><<<desc->n / 8, 128, 0, cu_stream>>>(
            static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
            static_cast<const uint8_t*>(desc->exp_lut), static_cast<const int32_t*>(desc->rowptr),
            static_cast<const int32_t*>(desc->ecol), static_cast<const float*>(desc->eval),
            static_cast<const __half*>(desc->bias), xs, y0s, y1s, d0, d1, step, desc->k);
      } else {
        k_p12_hmma_bk128_n8_m8_split2_fp32<false><<<desc->n / 8, 128, 0, cu_stream>>>(
            static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
            static_cast<const uint8_t*>(desc->exp_lut), nullptr, nullptr, nullptr,
            static_cast<const __half*>(desc->bias), xs, y0s, y1s, d0, d1, step, desc->k);
      }
    } else {
      if (has_esc) {
        k_p12_hmma_bk128_n8_m16_split2_fp32<true><<<desc->n / 8, 128, 0, cu_stream>>>(
            static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
            static_cast<const uint8_t*>(desc->exp_lut), static_cast<const int32_t*>(desc->rowptr),
            static_cast<const int32_t*>(desc->ecol), static_cast<const float*>(desc->eval),
            static_cast<const __half*>(desc->bias), xs, y0s, y1s, d0, d1, step, desc->k);
      } else {
        k_p12_hmma_bk128_n8_m16_split2_fp32<false><<<desc->n / 8, 128, 0, cu_stream>>>(
            static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
            static_cast<const uint8_t*>(desc->exp_lut), nullptr, nullptr, nullptr,
            static_cast<const __half*>(desc->bias), xs, y0s, y1s, d0, d1, step, desc->k);
      }
    }
    m_off += step;
    rem -= step;
  }
  return check_kernel_launch("onecat_gemm_p12_split2_fp32:fallback");
}

extern "C" OnecatStatus onecat_gemm_p12_beta_strided(
    OnecatSession sess,
    const OnecatGemmP12Desc* desc,
    int32_t a_row_stride,
    float beta,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->input == nullptr ||
      desc->sm == nullptr || desc->ex == nullptr || desc->exp_lut == nullptr ||
      desc->output == nullptr || desc->m < 0 || desc->n <= 0 || desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  const int32_t a_stride = (a_row_stride > 0) ? a_row_stride : desc->k;
  if ((desc->k & 15) != 0 || a_stride < desc->k) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_p12_beta_strided");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* x_base = static_cast<const __half*>(desc->input);
  auto* y_base = static_cast<__half*>(desc->output);
  const bool has_esc = (desc->num_escapes > 0 && desc->rowptr != nullptr);
  const size_t row_bytes = (size_t)desc->k * sizeof(__half);

  // Decode / verify fast path (M <= 12): zero workspace, direct in-register strided A + beta.
  if (desc->m <= 12 || desc->workspace == nullptr || desc->workspace_bytes < row_bytes) {
    const bool a_u4_ok = ((reinterpret_cast<uintptr_t>(x_base) & 15u) == 0u) && ((a_stride & 7) == 0);
    int rem = desc->m;
    int m_off = 0;
    while (rem > 0) {
      const int step = (rem >= 8) ? 8 : rem;
      const __half* xs = x_base + (size_t)m_off * a_stride;
      __half* ys = y_base + (size_t)m_off * desc->n;
      const bool prefer_vec16 = (step <= 5) && (desc->n >= 2048) && (desc->k >= 4096);
      if (!prefer_vec16 && a_u4_ok && step >= 2 && step <= 8 &&
          (desc->n & 31) == 0 && (desc->k & 63) == 0) {
        k_p12_hmma_bk128_n32_m8_epilogue<false, true><<<desc->n / 32, 256, 0, cu_stream>>>(
            static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
            static_cast<const uint8_t*>(desc->exp_lut), static_cast<const int32_t*>(desc->rowptr),
            static_cast<const int32_t*>(desc->ecol), static_cast<const float*>(desc->eval),
            static_cast<const __half*>(desc->bias), xs, ys,
            step, desc->n, desc->k, a_stride, beta, has_esc ? 1 : 0);
      } else {
        launch_p12_vec16_epilogue_batch<false, true>(desc, xs, ys, step, a_stride, beta, cu_stream);
      }
      m_off += step;
      rem -= step;
    }
    return check_kernel_launch("onecat_gemm_p12_beta_strided:gemv");
  }

  // Prefill path (M > 12): unpack P12 rows into workspace FP16 + strided cuBLAS TensorCore GEMM.
  int max_rows = (int)min((size_t)desc->n, desc->workspace_bytes / row_bytes);
  if (max_rows >= 8) max_rows &= ~7;
  auto* ws_fp16 = static_cast<__half*>(desc->workspace);
  const auto* sm_base = static_cast<const uint8_t*>(desc->sm);
  const auto* ex_base = static_cast<const uint8_t*>(desc->ex);
  const auto* lut = static_cast<const uint8_t*>(desc->exp_lut);
  const auto* rowptr = static_cast<const int32_t*>(desc->rowptr);
  const auto* ecol = static_cast<const int32_t*>(desc->ecol);
  const auto* eval = static_cast<const float*>(desc->eval);
  const auto* bias_h = static_cast<const __half*>(desc->bias);
  cublasHandle_t cublas = onecat::detail::unwrap_cublas(sess);
  OnecatStatus st = onecat::sm70::check_cublas(
      cublasSetStream(cublas, cu_stream), "onecat_gemm_p12_beta_strided cublasSetStream");
  if (st != ONECAT_OK) return st;

  for (int r0 = 0; r0 < desc->n; r0 += max_rows) {
    const int rn = min(max_rows, desc->n - r0);
    const size_t n8 = ((size_t)rn * (size_t)desc->k) >> 3;
    k_unpack_p12_h16_vec8<<<(unsigned int)ceil_div(n8, (size_t)256), 256, 0, cu_stream>>>(
        sm_base + (size_t)r0 * desc->k,
        ex_base + (size_t)r0 * (desc->k >> 1),
        lut, ws_fp16, n8);
    if (has_esc) {
      k_esc_p12_h16_range<<<ceil_div(rn, 256), 256, 0, cu_stream>>>(
          rowptr, ecol, eval, ws_fp16, r0, rn, desc->k);
    }
    st = check_kernel_launch("onecat_gemm_p12_beta_strided:unpack");
    if (st != ONECAT_OK) return st;

    const float alpha = 1.0f;
    cublasStatus_t cb_st = cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        rn, desc->m, desc->k,
        &alpha, ws_fp16, CUDA_R_16F, desc->k,
        desc->input, CUDA_R_16F, a_stride,
        &beta, y_base + r0, CUDA_R_16F, desc->n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cb_st == CUBLAS_STATUS_NOT_SUPPORTED) {
      cb_st = cublasGemmEx(
          cublas, CUBLAS_OP_T, CUBLAS_OP_N,
          rn, desc->m, desc->k,
          &alpha, ws_fp16, CUDA_R_16F, desc->k,
          desc->input, CUDA_R_16F, a_stride,
          &beta, y_base + r0, CUDA_R_16F, desc->n,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
    st = onecat::sm70::check_cublas(cb_st, "onecat_gemm_p12_beta_strided:cublas");
    if (st != ONECAT_OK) return st;

    if (bias_h != nullptr) {
      const size_t total = (size_t)desc->m * (size_t)rn;
      k_add_bias_tile_h16<<<(unsigned int)ceil_div(total, (size_t)256), 256, 0, cu_stream>>>(
          y_base, bias_h, desc->m, desc->n, r0, rn);
      st = check_kernel_launch("onecat_gemm_p12_beta_strided:bias");
      if (st != ONECAT_OK) return st;
    }
  }
  return ONECAT_OK;
}
