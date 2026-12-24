// SPDX-License-Identifier: Apache-2.0
// 1CatRT — BF16 Block-Exponent P12 KV Cache Codec:
//   12-bit/elem = S1 + E4(relative to per-token-head max_exp) + M7 (exact BF16 mantissa).
//   Per-token-head scale stored in k_scales/v_scales as exact power-of-two float 2^(max_exp - 127).
//   Unpacks to normal FP16 in [2^-14, 2.0) with exact 7-bit BF16 mantissa; multiplying by scale
//   restores the exact BF16 value across the full BF16 dynamic range with zero clipping.
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace onecat {
namespace p12kv {

// Round FP32 -> BF16 (top 16 bits, round-to-nearest-even).
__device__ __forceinline__ uint32_t f32_to_bf16_bits(float x) {
  uint32_t u = __float_as_uint(x);
  const uint32_t exp = u & 0x7F800000u;
  if (exp == 0x7F800000u) {
    // Inf / NaN -> clamp to finite max BF16 (0x7F7F) with sign
    return ((u >> 16) & 0x8000u) | 0x7F7Fu;
  }
  u += 0x00007FFFu + ((u >> 16) & 1u);
  uint32_t b = u >> 16;
  if ((b & 0x7F80u) == 0x7F80u) {
    b = (b & 0x8000u) | 0x7F7Fu;
  }
  return b;
}

__device__ __forceinline__ uint32_t bf16_exp(uint32_t bf16) {
  return (bf16 >> 7) & 0xFFu;
}

__device__ __forceinline__ float exp_to_scale(uint32_t max_exp) {
  if (max_exp == 0u) return 1.0f;
  return __uint_as_float(max_exp << 23);
}

// Encode BF16 bits relative to block max_exp -> 12-bit code (S1 | E4 | M7).
// e4 in 0..14 -> rel = max_exp - exp; e4 = 15 -> zero.
__device__ __forceinline__ uint32_t bf16_to_p12(uint32_t bf16, uint32_t max_exp) {
  const uint32_t exp = (bf16 >> 7) & 0xFFu;
  if (exp == 0u || max_exp == 0u) return (15u << 7);
  const int32_t rel = static_cast<int32_t>(max_exp) - static_cast<int32_t>(exp);
  if (rel >= 15) return (15u << 7);
  const uint32_t e4 = (rel < 0) ? 0u : static_cast<uint32_t>(rel);
  const uint32_t sign = (bf16 >> 15) & 1u;
  const uint32_t mant7 = bf16 & 0x7Fu;
  return (sign << 11) | (e4 << 7) | mant7;
}

__device__ __forceinline__ uint32_t f32_to_p12(float x, uint32_t max_exp) {
  return bf16_to_p12(f32_to_bf16_bits(x), max_exp);
}

// Decode 12-bit code -> normalized FP16 bits in [2^-14, 2.0) (multiply by block scale = 2^(max_exp-127)).
__device__ __forceinline__ uint32_t p12_to_half_bits(uint32_t c12) {
  const uint32_t e4 = (c12 >> 7) & 0x0Fu;
  const uint32_t nz_mask = -static_cast<uint32_t>(e4 != 15u);
  const uint32_t sign = (c12 & 0x800u) << 4;     // bit 15
  const uint32_t f16_exp = (15u - e4) << 10;     // bits 14..10 (1..15, all normal)
  const uint32_t f16_mant = (c12 & 0x7Fu) << 3;  // bits 9..3 (exact 7-bit BF16 mantissa)
  return (sign | f16_exp | f16_mant) & nz_mask;
}

__device__ __forceinline__ half2 p12_pair_to_half2(uint32_t a12, uint32_t b12) {
  const uint32_t packed = p12_to_half_bits(a12) | (p12_to_half_bits(b12) << 16);
  return *reinterpret_cast<const half2*>(&packed);
}

// Store 2 elements -> 3 bytes (byte-aligned).
__device__ __forceinline__ void store_pair(uint8_t* dst3, uint32_t a12, uint32_t b12) {
  dst3[0] = static_cast<uint8_t>(a12 & 0xFFu);
  dst3[1] = static_cast<uint8_t>(((a12 >> 8) & 0x0Fu) | ((b12 & 0x0Fu) << 4));
  dst3[2] = static_cast<uint8_t>((b12 >> 4) & 0xFFu);
}

// Load 2 elements from 3 bytes -> half2 (unscaled; caller multiplies by kv_scale).
__device__ __forceinline__ half2 load_pair(const uint8_t* src3) {
  const uint32_t b0 = __ldg(src3 + 0);
  const uint32_t b1 = __ldg(src3 + 1);
  const uint32_t b2 = __ldg(src3 + 2);
  const uint32_t a12 = b0 | ((b1 & 0x0Fu) << 8);
  const uint32_t b12 = (b1 >> 4) | (b2 << 4);
  return p12_pair_to_half2(a12, b12);
}

// Load 1 element at arbitrary elem_off -> float (unscaled; caller multiplies by kv_scale).
__device__ __forceinline__ float load_1(const uint8_t* base, int64_t elem_off) {
  const int64_t pair_off = (elem_off >> 1) * 3;
  const half2 h2 = load_pair(base + pair_off);
  return (elem_off & 1) ? __high2float(h2) : __low2float(h2);
}

// Store 4 elements -> 6 bytes (2-byte aligned, elem_off multiple of 4).
__device__ __forceinline__ void store_4(uint8_t* dst6, float v0, float v1, float v2, float v3, uint32_t max_exp) {
  const uint32_t p0 = f32_to_p12(v0, max_exp);
  const uint32_t p1 = f32_to_p12(v1, max_exp);
  const uint32_t p2 = f32_to_p12(v2, max_exp);
  const uint32_t p3 = f32_to_p12(v3, max_exp);
  uint16_t* d = reinterpret_cast<uint16_t*>(dst6);
  d[0] = static_cast<uint16_t>(p0 | ((p1 & 0x0Fu) << 12));
  d[1] = static_cast<uint16_t>((p1 >> 4) | ((p2 & 0xFFu) << 8));
  d[2] = static_cast<uint16_t>((p2 >> 8) | (p3 << 4));
}

// Load 4 elements from 6 bytes (2-byte aligned) -> uint2 (2 x half2, unscaled).
__device__ __forceinline__ uint2 load_4(const uint8_t* src6) {
  const uint16_t* s = reinterpret_cast<const uint16_t*>(src6);
  const uint32_t u0 = __ldg(s + 0);
  const uint32_t u1 = __ldg(s + 1);
  const uint32_t u2 = __ldg(s + 2);
  const uint32_t p0 = u0 & 0x0FFFu;
  const uint32_t p1 = (u0 >> 12) | ((u1 & 0xFFu) << 4);
  const uint32_t p2 = (u1 >> 8) | ((u2 & 0x0Fu) << 8);
  const uint32_t p3 = u2 >> 4;
  const half2 h01 = p12_pair_to_half2(p0, p1);
  const half2 h23 = p12_pair_to_half2(p2, p3);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23));
}

// Store 8 elements -> 12 bytes (4-byte aligned, elem_off multiple of 8).
__device__ __forceinline__ void store_8(uint8_t* dst12, const float vals[8], uint32_t max_exp) {
  const uint32_t p0 = f32_to_p12(vals[0], max_exp);
  const uint32_t p1 = f32_to_p12(vals[1], max_exp);
  const uint32_t p2 = f32_to_p12(vals[2], max_exp);
  const uint32_t p3 = f32_to_p12(vals[3], max_exp);
  const uint32_t p4 = f32_to_p12(vals[4], max_exp);
  const uint32_t p5 = f32_to_p12(vals[5], max_exp);
  const uint32_t p6 = f32_to_p12(vals[6], max_exp);
  const uint32_t p7 = f32_to_p12(vals[7], max_exp);
  uint32_t* d = reinterpret_cast<uint32_t*>(dst12);
  d[0] = p0 | (p1 << 12) | ((p2 & 0xFFu) << 24);
  d[1] = (p2 >> 8) | (p3 << 4) | (p4 << 16) | ((p5 & 0x0Fu) << 28);
  d[2] = (p5 >> 4) | (p6 << 8) | (p7 << 20);
}

// Unpack 3 packed uint32 words (96 bits = 8 x P12) -> uint4 (4 x half2, unscaled).
__device__ __forceinline__ uint4 unpack_8(uint32_t w0, uint32_t w1, uint32_t w2) {
  const uint32_t p0 = w0 & 0x0FFFu;
  const uint32_t p1 = (w0 >> 12) & 0x0FFFu;
  const uint32_t p2 = (w0 >> 24) | ((w1 & 0x0Fu) << 8);
  const uint32_t p3 = (w1 >> 4) & 0x0FFFu;
  const uint32_t p4 = (w1 >> 16) & 0x0FFFu;
  const uint32_t p5 = (w1 >> 28) | ((w2 & 0xFFu) << 4);
  const uint32_t p6 = (w2 >> 8) & 0x0FFFu;
  const uint32_t p7 = w2 >> 20;
  const half2 h01 = p12_pair_to_half2(p0, p1);
  const half2 h23 = p12_pair_to_half2(p2, p3);
  const half2 h45 = p12_pair_to_half2(p4, p5);
  const half2 h67 = p12_pair_to_half2(p6, p7);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23),
                    *reinterpret_cast<const uint32_t*>(&h45),
                    *reinterpret_cast<const uint32_t*>(&h67));
}

// Load 8 elements from 12 bytes (4-byte aligned) -> uint4 (4 x half2, unscaled).
__device__ __forceinline__ uint4 load_8(const uint8_t* src12) {
  const uint32_t* s = reinterpret_cast<const uint32_t*>(src12);
  const uint32_t w0 = __ldg(s + 0);
  const uint32_t w1 = __ldg(s + 1);
  const uint32_t w2 = __ldg(s + 2);
  return unpack_8(w0, w1, w2);
}

// Coalesced 16-byte (uint4) half-warp loader for 2 rows of 128 P12 elements (192 B each).
// Requires 16 consecutive lanes (c8 = tid & 15) sharing the same row_base0 / row_base1,
// with both row bases 16-byte aligned (guaranteed for kHeadDim=256, d_base in {0, 128}).
__device__ __forceinline__ void load_8_pair_coalesced_row128(
    const uint8_t* row_base0, bool valid0,
    const uint8_t* row_base1, bool valid1,
    int32_t c8, uint4& out0, uint4& out1) {
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const uint4 v0 = (valid0 && c8 < 12)
      ? __ldcs(reinterpret_cast<const uint4*>(row_base0) + c8)
      : z4;
  const uint4 v1 = (valid1 && c8 < 12)
      ? __ldcs(reinterpret_cast<const uint4*>(row_base1) + c8)
      : z4;
  const int32_t src_a = (3 * c8) >> 2;
  const int32_t src_b = (3 * c8 + 2) >> 2;
  const int32_t r = c8 & 3;
  {
    const uint32_t ax = __shfl_sync(0xFFFFFFFFu, v0.x, src_a, 16);
    const uint32_t ay = __shfl_sync(0xFFFFFFFFu, v0.y, src_a, 16);
    const uint32_t az = __shfl_sync(0xFFFFFFFFu, v0.z, src_a, 16);
    const uint32_t aw = __shfl_sync(0xFFFFFFFFu, v0.w, src_a, 16);
    const uint32_t bx = __shfl_sync(0xFFFFFFFFu, v0.x, src_b, 16);
    const uint32_t by = __shfl_sync(0xFFFFFFFFu, v0.y, src_b, 16);
    uint32_t w0, w1, w2;
    if (r == 0)      { w0 = ax; w1 = ay; w2 = az; }
    else if (r == 1) { w0 = aw; w1 = bx; w2 = by; }
    else if (r == 2) { w0 = az; w1 = aw; w2 = bx; }
    else             { w0 = ay; w1 = az; w2 = aw; }
    out0 = valid0 ? unpack_8(w0, w1, w2) : z4;
  }
  {
    const uint32_t ax = __shfl_sync(0xFFFFFFFFu, v1.x, src_a, 16);
    const uint32_t ay = __shfl_sync(0xFFFFFFFFu, v1.y, src_a, 16);
    const uint32_t az = __shfl_sync(0xFFFFFFFFu, v1.z, src_a, 16);
    const uint32_t aw = __shfl_sync(0xFFFFFFFFu, v1.w, src_a, 16);
    const uint32_t bx = __shfl_sync(0xFFFFFFFFu, v1.x, src_b, 16);
    const uint32_t by = __shfl_sync(0xFFFFFFFFu, v1.y, src_b, 16);
    uint32_t w0, w1, w2;
    if (r == 0)      { w0 = ax; w1 = ay; w2 = az; }
    else if (r == 1) { w0 = aw; w1 = bx; w2 = by; }
    else if (r == 2) { w0 = az; w1 = aw; w2 = bx; }
    else             { w0 = ay; w1 = az; w2 = aw; }
    out1 = valid1 ? unpack_8(w0, w1, w2) : z4;
  }
}

}  // namespace p12kv
}  // namespace onecat
