// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
//
// ConvRot activation rotation + per-row int8 quant in one pass: x [M, K] bf16 -> codes [M, K] int8 + scale [M].
// The rotation is ConvRot's group-256 Hadamard (kron power of the regular H4, diffusion_convrot.build_convrot_hadamard)
// as a fast Walsh-Hadamard butterfly in fp32 registers, in place of the dense bf16 rotation GEMM. Its output is
// rounded to bf16 (the stock rotation writes bf16), then quantized exactly as rotq_h16 / rotq_i8 do:
//   s = bf16(max(bf16(amax / DIV), EPS)); inv = 1 / s (bf16 unless the scale is fp32); q = clamp(rint(z * inv)).
// Optional SwiGLU prologue: x = bf16(bf16(silu(gate)) * value), Inductor's rounding (rotq_h16's _swiglu_bf16).
//
// Layout: a warp holds a 1024-element tile of one row (four 256-groups, eight lanes per group, 32 fp32 per lane). In a
// group, element bits {0, 1, 2, 4, 6} index the lane's registers and bits {3, 5, 7} its lane, so every lane loads four
// runs of 8 contiguous elements (16 B) and stores 8 codes per run. Radix-4 digit 0 sits in registers; digits 1-3 have
// one bit in registers and one in the lane (two shuffles per register pair). Every member of a quartet forms the same
// sum bit for bit ((own pair) + (partner pair), and fp32 addition commutes), so the result does not depend on which
// lane holds which element. A row is K / 1024 warps of a block; the row's abs-max meets in shared memory, and the
// rotated row stays in registers (K <= 32768; longer rows are refused and keep the stock rotation + quant).

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ui8r {

constexpr int kTile = 1024;
constexpr int kPerLane = 32;
constexpr int kMaxWarpsPerRow = 32;
constexpr int kTargetWarps = 4;  // warps per block (rows x tiles): measured best of 4 / 8 / 16 on B200
constexpr unsigned kFull = 0xffffffffu;

__device__ __forceinline__ float rbf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// offset of register run j (registers 8j .. 8j + 7) inside the 256-group for lane-in-group q
__device__ __forceinline__ int run_offset(int q, int j) {
  return ((q & 1) << 3) | ((j & 1) << 4) | (((q >> 1) & 1) << 5) | ((j >> 1) << 6) | (((q >> 2) & 1) << 7);
}

// y_d = S - 2 x_{d ^ 3}, S = (x_0 + x_1) + (x_2 + x_3) in digit order
__device__ __forceinline__ void quartet(float a0, float a1, float a2, float a3, float* y) {
  const float s = (a0 + a1) + (a2 + a3);
  y[0] = s - 2.f * a3;
  y[1] = s - 2.f * a2;
  y[2] = s - 2.f * a1;
  y[3] = s - 2.f * a0;
}

// digit with both bits in the register index (B0 low, B1 high)
template <int B0, int B1>
__device__ __forceinline__ void stage_regreg(float (&v)[kPerLane]) {
#pragma unroll
  for (int r = 0; r < kPerLane; r++) {
    if ((r & (B0 | B1)) == 0) {
      float y[4];
      quartet(v[r], v[r | B0], v[r | B1], v[r | B0 | B1], y);
      v[r] = y[0];
      v[r | B0] = y[1];
      v[r | B1] = y[2];
      v[r | B0 | B1] = y[3];
    }
  }
}

// digit with its low bit in the register index (RB) and its high bit in the lane (xor X). The lane with lane bit 0
// holds (x0, x1), its partner (x2, x3): both form S = (own pair) + (partner pair), the same value (fp32 addition
// commutes), and each element needs the partner's opposite register: y(reg 0) = S - 2 bp, y(reg 1) = S - 2 ap.
template <int RB, int X>
__device__ __forceinline__ void stage_split(float (&v)[kPerLane]) {
#pragma unroll
  for (int r = 0; r < kPerLane; r++) {
    if ((r & RB) == 0) {
      const float a = v[r], b = v[r | RB];
      const float ap = __shfl_xor_sync(kFull, a, X);
      const float bp = __shfl_xor_sync(kFull, b, X);
      const float s = (a + b) + (ap + bp);
      v[r] = s - 2.f * bp;
      v[r | RB] = s - 2.f * ap;
    }
  }
}

__device__ __forceinline__ float silu_bf16(float g) {
  // Inductor's silu: x * sigmoid(x), sigmoid = 1 / (1 + exp(-x)), rounded to bf16
  return rbf16(g * (1.f / (1.f + expf(-g))));
}

template <bool Swiglu>
__device__ __forceinline__ void load_tile(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ v,
                                          int q, bool active, float (&out)[kPerLane]) {
#pragma unroll
  for (int j = 0; j < 4; j++) {
    uint4 px = make_uint4(0u, 0u, 0u, 0u);
    uint4 pv = make_uint4(0u, 0u, 0u, 0u);
    const int off = run_offset(q, j);
    if (active) {
      px = *reinterpret_cast<const uint4*>(x + off);
      if (Swiglu) pv = *reinterpret_cast<const uint4*>(v + off);
    }
    const uint32_t wx[4] = {px.x, px.y, px.z, px.w};
    const uint32_t wv[4] = {pv.x, pv.y, pv.z, pv.w};
#pragma unroll
    for (int e = 0; e < 4; e++) {
      float lo = __uint_as_float(wx[e] << 16);
      float hi = __uint_as_float(wx[e] & 0xffff0000u);
      if (Swiglu) {
        lo = rbf16(silu_bf16(lo) * __uint_as_float(wv[e] << 16));
        hi = rbf16(silu_bf16(hi) * __uint_as_float(wv[e] & 0xffff0000u));
      }
      out[8 * j + 2 * e] = lo;
      out[8 * j + 2 * e + 1] = hi;
    }
  }
}

__device__ __forceinline__ int32_t to_s8_rn(float p) {
  int32_t out;
  asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(out) : "f"(p));
  return out;
}

__device__ __forceinline__ float warp_max(float a) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(kFull, a, off));
  return a;
}

struct QParams {
  float qmin, qmax, div, eps;
};

// block = (32 * warps_per_row, rows_per_block); threadIdx.x >> 5 = tile in the row, threadIdx.y = row in the block
template <bool Swiglu, bool Fp32Scale, int MaxThreads>
__global__ void __launch_bounds__(MaxThreads) rotq_kernel(const __nv_bfloat16* __restrict__ x,
                                                    const __nv_bfloat16* __restrict__ v, int64_t ldx, int64_t ldv,
                                                    int8_t* __restrict__ codes, void* __restrict__ scale, int M, int K,
                                                    QParams qp) {
  __shared__ float warp_amax[kMaxWarpsPerRow * kTargetWarps];
  const int lane = threadIdx.x & 31;
  const int tile = threadIdx.x >> 5;
  const int wpr = blockDim.x >> 5;
  const int row_in_block = threadIdx.y;
  const int row = blockIdx.x * blockDim.y + row_in_block;
  const bool row_ok = row < M;
  const int c = lane >> 3;  // group within the tile
  const int q = lane & 7;   // lane within the group
  const int g = tile * 4 + c;
  const bool active = row_ok && g < (K >> 8);
  const int64_t r64 = row_ok ? row : 0;

  float val[kPerLane];
  load_tile<Swiglu>(x + r64 * ldx + int64_t(g) * 256, Swiglu ? v + r64 * ldv + int64_t(g) * 256 : nullptr, q, active,
                    val);
  stage_regreg<1, 2>(val);                 // digit 0: elem bits 0, 1 (registers)
  stage_split<4, 1>(val);                  // digit 1: elem bit 2 (register) / 3 (lane)
  stage_split<8, 2>(val);                  // digit 2: elem bit 4 (register) / 5 (lane)
  stage_split<16, 4>(val);                 // digit 3: elem bit 6 (register) / 7 (lane)
  float amax = 0.f;
#pragma unroll
  for (int r = 0; r < kPerLane; r++) {
    val[r] = rbf16(val[r] * 0.0625f);  // H / 16: exact power-of-two scale, then the stock rotation's bf16 output
    amax = fmaxf(amax, fabsf(val[r]));
  }
  amax = warp_max(active ? amax : 0.f);
  if (lane == 0) warp_amax[row_in_block * wpr + tile] = amax;
  __syncthreads();
  amax = warp_max(lane < wpr ? warp_amax[row_in_block * wpr + lane] : 0.f);

  const float s = rbf16(fmaxf(rbf16(__fdiv_rn(amax, qp.div)), qp.eps));
  float inv = __fdiv_rn(1.f, s);
  if (!Fp32Scale) inv = rbf16(inv);
  if (row_ok && tile == 0 && lane == 0) {
    if (Fp32Scale) {
      static_cast<float*>(scale)[row] = s;
    } else {
      static_cast<__nv_bfloat16*>(scale)[row] = __float2bfloat16_rn(s);
    }
  }
  if (!active) return;
  int8_t* out = codes + r64 * int64_t(K) + int64_t(g) * 256;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    uint32_t w[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      int32_t b[4];
#pragma unroll
      for (int e = 0; e < 4; e++) {
        float p = __fmul_rn(val[8 * j + 4 * h + e], inv);
        if (!Fp32Scale) p = rbf16(p);
        // rint, then clamp: the int8 convert saturates to [-128, 127]; qmin -127 (v1) clamps first (exact either way)
        b[e] = to_s8_rn(fmaxf(p, qp.qmin));
      }
      const uint32_t lo = __byte_perm(static_cast<uint32_t>(b[0]), static_cast<uint32_t>(b[1]), 0x0040);
      const uint32_t hi = __byte_perm(static_cast<uint32_t>(b[2]), static_cast<uint32_t>(b[3]), 0x0040);
      w[h] = __byte_perm(lo, hi, 0x5410);
    }
    *reinterpret_cast<uint2*>(out + run_offset(q, j)) = make_uint2(w[0], w[1]);
  }
}

template <int MaxThreads>
inline void dispatch(bool swiglu, bool fp32, dim3 grid, dim3 block, cudaStream_t stream, const __nv_bfloat16* x,
                     const __nv_bfloat16* v, int64_t ldx, int64_t ldv, int8_t* codes, void* scale, int m, int k,
                     QParams qp) {
  if (swiglu) {
    if (fp32) {
      rotq_kernel<true, true, MaxThreads><<<grid, block, 0, stream>>>(x, v, ldx, ldv, codes, scale, m, k, qp);
    } else {
      rotq_kernel<true, false, MaxThreads><<<grid, block, 0, stream>>>(x, v, ldx, ldv, codes, scale, m, k, qp);
    }
  } else if (fp32) {
    rotq_kernel<false, true, MaxThreads><<<grid, block, 0, stream>>>(x, v, ldx, ldv, codes, scale, m, k, qp);
  } else {
    rotq_kernel<false, false, MaxThreads><<<grid, block, 0, stream>>>(x, v, ldx, ldv, codes, scale, m, k, qp);
  }
}

// kind: 0 torchao v1 (bf16 scale, [-127, 127], amax / 127, eps 1e-5); 1 torchao >= 0.18 Int8Tensor (fp32 scale,
// [-128, 127], amax / 127.5, eps fp32 eps); 2 older Int8Tensor (v2 params, bf16 scale). Status codes as ui8::Status.
inline int launch_rotq(int kind, const void* x, const void* v, int64_t ldx, int64_t ldv, void* codes, void* scale,
                       int64_t M, int64_t K, cudaStream_t stream) {
  if (M <= 0 || K <= 0 || M > 0x7fffffff || K % 256 || K > int64_t(kTile) * kMaxWarpsPerRow) return 1;
  if (x == nullptr || codes == nullptr || scale == nullptr || ldx < K || (v != nullptr && ldv < K)) return 1;
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(codes)) & 15) return 1;
  if (v != nullptr && (reinterpret_cast<uintptr_t>(v) & 15)) return 1;
  if (ldx % 8 || (v != nullptr && ldv % 8)) return 1;
  QParams qp;
  bool fp32 = false;
  if (kind == 0) {
    qp = {-127.f, 127.f, 127.f, 1e-5f};
  } else if (kind == 1 || kind == 2) {
    qp = {-128.f, 127.f, 127.5f, 1.1920928955078125e-07f};
    fp32 = kind == 1;
  } else {
    return 1;
  }
  const int wpr = static_cast<int>((K + kTile - 1) / kTile);
  int rows = kTargetWarps / wpr;
  if (rows < 1) rows = 1;
  if (rows > M) rows = static_cast<int>(M);
  const dim3 block(32 * wpr, rows);
  const dim3 grid(static_cast<unsigned>((M + rows - 1) / rows));
  const int m = static_cast<int>(M), k = static_cast<int>(K);
  const __nv_bfloat16* xb = static_cast<const __nv_bfloat16*>(x);
  const __nv_bfloat16* vb = static_cast<const __nv_bfloat16*>(v);
  int8_t* cb = static_cast<int8_t*>(codes);
  const int threads = 32 * wpr * rows;
  if (threads <= 256) {
    dispatch<256>(v != nullptr, fp32, grid, block, stream, xb, vb, ldx, ldv, cb, scale, m, k, qp);
  } else if (threads <= 512) {
    dispatch<512>(v != nullptr, fp32, grid, block, stream, xb, vb, ldx, ldv, cb, scale, m, k, qp);
  } else {
    dispatch<1024>(v != nullptr, fp32, grid, block, stream, xb, vb, ldx, ldv, cb, scale, m, k, qp);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : 5;
}

}  // namespace ui8r
