// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
//
// Two s8 GEMMs whose epilogue does the pass that otherwise reads the bf16 product back (sm_80 family, W as stored):
//   qkv:    W stacks Q, K, V rows; Q / K get RMSNorm over a 128 wide head and RoPE, V the dequantised bf16;
//   swiglu: W stacks gate and value rows; out = bf16(silu(gate)) * value.
// A lane ends a CUTLASS main loop with columns 2 apart; both need 16 consecutive ones, so W's rows are loaded in a
// permuted order (through each thread's iterator, no weight copy).

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

// clang-format off
#include "cutlass/cutlass.h"
#include "cutlass/gemm/kernel/default_gemm_universal.h"
#include "cutlass/epilogue/thread/linear_combination.h"
// clang-format on

namespace ui8e {

enum Status : int { kOk = 0, kBadArgs = 1, kNoKernel = 2, kLaunchFailed = 5 };

// 128 x 256 x 64 tile, 2 x 4 warps of 64 x 64, 3 stages
constexpr int kMF = 4, kNF = 8, kNWM = 2, kNWN = 4, kKS = 64, kStages = 3;
constexpr int kTM = kNWM * kMF * 16, kTN = kNWN * kNF * 8, kThreads = 32 * kNWM * kNWN;
constexpr int kHead = 128;

using GemmKernel = cutlass::gemm::kernel::DefaultGemmUniversal<
    int8_t, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 16, int8_t, cutlass::layout::ColumnMajor,
    cutlass::ComplexTransform::kNone, 16, int32_t, cutlass::layout::RowMajor, int32_t, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80, cutlass::gemm::GemmShape<kTM, kTN, kKS>, cutlass::gemm::GemmShape<kMF * 16, kNF * 8, kKS>,
    cutlass::gemm::GemmShape<16, 8, 32>, cutlass::epilogue::thread::LinearCombination<int32_t, 4, int32_t, int32_t>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>, kStages,
    cutlass::arch::OpMultiplyAddSaturate>::GemmKernel;
using Mma = GemmKernel::Mma;
constexpr int kShared = int(sizeof(typename Mma::SharedStorage));
static_assert(kShared >= 2 * kTM * int(sizeof(float)), "the norm's exchange fits the tile");

CUTLASS_DEVICE float rb(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
CUTLASS_DEVICE uint32_t pack(float a, float b) {  // both already bf16 values
  return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xffff0000u);
}
CUTLASS_DEVICE float exp2_approx(float x) {
  float y = 0.f;
#if defined(__CUDA_ARCH__)
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
#endif
  return y;
}

// The stored W row at row s of tile tn: consecutive columns per lane (2 * kNF for qkv; kNF per half for swiglu).
template <bool Swiglu>
CUTLASS_DEVICE int stored_row(int s, int tn, int half) {
  const int w = s / (kNF * 8), f = (s >> 3) % kNF, t = (s >> 1) & 3, r = s & 1;
  if (!Swiglu) return tn * kTN + w * kNF * 8 + t * kNF * 2 + f * 2 + r;
  const int up = f >= kNF / 2;
  return up * half + tn * (kTN / 2) + w * (kNF / 2) * 8 + t * kNF + (f % (kNF / 2)) * 2 + r;
}

// acc[m16 fragment][n8 fragment]: {row g: 2 columns, row g + 8: 2 columns} of tile (m0, tn)
template <bool Swiglu>
CUTLASS_DEVICE void mainloop(int (&acc)[kMF][kNF][4], const int8_t* A, const int8_t* W, int M, int N, int K, int m0,
                             int tn, char* shared) {
  const int tid = threadIdx.x;
  using Map = typename Mma::IteratorB::ThreadMap;
  static_assert(kNF == 8 && Map::Delta::kStrided == 8 && Map::Iterations::kStrided == 4, "thread map");
  typename Mma::IteratorA::Params pa(int64_t{K});
  // A thread loads rows s0, s0 + 8, s0 + 16, s0 + 24 of the permuted tile, stored 2 rows apart: its iterator walks with a
  // quarter of the stride, from a start of its own.
  const int s0 = Map::initial_offset(tid).strided();
  const int64_t step = K / 4;
  typename Mma::IteratorB::Params pb(step);
  int8_t* w0 = const_cast<int8_t*>(W) + int64_t(stored_row<Swiglu>(s0, tn, N / 2)) * K - int64_t(s0) * step;
  typename Mma::IteratorA ia(pa, const_cast<int8_t*>(A), {M, K}, tid, {m0, 0});
  typename Mma::IteratorB ib(pb, w0, {K, kTN}, tid, {0, 0});
  Mma mma(*reinterpret_cast<typename Mma::SharedStorage*>(shared), tid, tid >> 5, tid & 31);
  typename Mma::FragmentC c;
  c.clear();
  mma(K / kKS, c, ia, ib, c);
  const int* p = reinterpret_cast<const int*>(&c);
  CUTLASS_PRAGMA_UNROLL
  for (int j = 0; j < kNF; ++j)
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kMF; ++i)
      CUTLASS_PRAGMA_UNROLL
      for (int r = 0; r < 4; ++r) acc[i][j][r] = p[(i + j * kMF) * 4 + r];
}

// torchao's dequant: every product rounded to bf16
CUTLASS_DEVICE float dequant(int acc, float xs, float ws) {
  return rb(__fmul_rn(rb(__fmul_rn(float(acc), xs)), ws));
}

struct Args {
  const int8_t *a, *w;
  const float *xs, *ws;
  uint16_t* out;
  const float *norm, *cos, *sin;  // qkv: [2, 128] norm weights (Q, K); [M, 128] rope
  int M, N, K;
  float eps;
};

__global__ void swiglu_kernel(Args p) {
  extern __shared__ __align__(16) char shared[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int wm = warp % kNWM, wn = warp / kNWM, m0 = blockIdx.x * kTM, tn = blockIdx.y, half = p.N / 2;
  constexpr int kOut = kNF / 2;
  int acc[kMF][kNF][4];
  mainloop<true>(acc, p.a, p.w, p.M, p.N, p.K, m0, tn, shared);
  float ws[kNF][2];
  CUTLASS_PRAGMA_UNROLL
  for (int j = 0; j < kNF; ++j)
    CUTLASS_PRAGMA_UNROLL
    for (int r = 0; r < 2; ++r) ws[j][r] = p.ws[stored_row<true>(wn * kNF * 8 + j * 8 + 2 * t + r, tn, half)];
  const int c0 = tn * (kTN / 2) + wn * kNF * 4 + t * kNF;
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < kMF; ++i)
    CUTLASS_PRAGMA_UNROLL
    for (int h = 0; h < 2; ++h) {
      const int row = m0 + (wm * kMF + i) * 16 + h * 8 + g;
      if (row >= p.M) continue;
      const float x = p.xs[row];
      uint32_t o[kOut];
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < kOut; ++j) {
        float y[2];
        CUTLASS_PRAGMA_UNROLL
        for (int r = 0; r < 2; ++r) {
          const float a = dequant(acc[i][j][2 * h + r], x, ws[j][r]);
          const float v = dequant(acc[i][j + kOut][2 * h + r], x, ws[j + kOut][r]);
          const float s = rb(__fmul_rn(a, __fdiv_rn(1.f, 1.f + exp2_approx(-a * 1.44269504f))));
          y[r] = rb(__fmul_rn(s, v));
        }
        o[j] = pack(y[0], y[1]);
      }
      *reinterpret_cast<uint4*>(p.out + int64_t(row) * half + c0) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

__global__ void qkv_kernel(Args p) {
  extern __shared__ __align__(16) char shared[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int wm = warp % kNWM, wn = warp / kNWM, m0 = blockIdx.x * kTM, tn = blockIdx.y;
  int acc[kMF][kNF][4];
  mainloop<false>(acc, p.a, p.w, p.M, p.N, p.K, m0, tn, shared);
  const int c0 = tn * kTN + wn * kNF * 8 + t * kNF * 2, part = p.N / 3;  // first of this lane's 16 columns
  const bool is_v = c0 >= 2 * part, is_k = !is_v && c0 >= part;
  const int d0 = c0 & (kHead - 1);
  float ws[kNF][2];
  CUTLASS_PRAGMA_UNROLL
  for (int j = 0; j < kNF; ++j)
    CUTLASS_PRAGMA_UNROLL
    for (int r = 0; r < 2; ++r) ws[j][r] = c0 < p.N ? p.ws[c0 + 2 * j + r] : 0.f;
  float ss[kMF][2], y[kMF][2][kNF][2];
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < kMF; ++i)
    CUTLASS_PRAGMA_UNROLL
    for (int h = 0; h < 2; ++h) {
      const int row = m0 + (wm * kMF + i) * 16 + h * 8 + g;
      const float x = row < p.M ? p.xs[row] : 0.f;
      float s = 0.f;
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < kNF; ++j)
        CUTLASS_PRAGMA_UNROLL
        for (int r = 0; r < 2; ++r) {
          const float v = dequant(acc[i][j][2 * h + r], x, ws[j][r]);
          y[i][h][j][r] = v;
          s = __fmaf_rn(v, v, s);
        }
      s += __shfl_xor_sync(0xffffffffu, s, 1);
      s += __shfl_xor_sync(0xffffffffu, s, 2);
      ss[i][h] = s;
    }
  // half a head per warp: the other half's sum comes from the neighbour along N
  float* sums = reinterpret_cast<float*>(shared);
  __syncthreads();
  if (t == 0) {
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kMF; ++i)
      CUTLASS_PRAGMA_UNROLL
      for (int h = 0; h < 2; ++h) sums[wn * kTM + (wm * kMF + i) * 16 + h * 8 + g] = ss[i][h];
  }
  __syncthreads();
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < kMF; ++i)
    CUTLASS_PRAGMA_UNROLL
    for (int h = 0; h < 2; ++h) {
      const int rl = (wm * kMF + i) * 16 + h * 8 + g, row = m0 + rl;
      if (row >= p.M || c0 >= p.N) continue;
      float nrm = 1.f;
      if (!is_v) nrm = rsqrtf(__fdiv_rn(sums[wn * kTM + rl] + sums[(wn ^ 1) * kTM + rl], float(kHead)) + p.eps);
      const float4* cs = reinterpret_cast<const float4*>(p.cos + int64_t(row) * kHead + d0);
      const float4* sn = reinterpret_cast<const float4*>(p.sin + int64_t(row) * kHead + d0);
      const float4* nw = reinterpret_cast<const float4*>(p.norm + (is_k ? kHead : 0) + d0);
      uint32_t o[kNF];
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < kNF; j += 2) {
        float a0 = y[i][h][j][0], a1 = y[i][h][j][1], a2 = y[i][h][j + 1][0], a3 = y[i][h][j + 1][1];
        if (!is_v) {
          const float4 n = nw[j / 2], c = cs[j / 2], s = sn[j / 2];
          a0 = a0 * nrm * n.x, a1 = a1 * nrm * n.y, a2 = a2 * nrm * n.z, a3 = a3 * nrm * n.w;
          const float b0 = rb(__fadd_rn(__fmul_rn(a0, c.x), __fmul_rn(-a1, s.x)));
          const float b1 = rb(__fadd_rn(__fmul_rn(a1, c.y), __fmul_rn(a0, s.y)));
          const float b2 = rb(__fadd_rn(__fmul_rn(a2, c.z), __fmul_rn(-a3, s.z)));
          const float b3 = rb(__fadd_rn(__fmul_rn(a3, c.w), __fmul_rn(a2, s.w)));
          a0 = b0, a1 = b1, a2 = b2, a3 = b3;
        }
        o[j] = pack(a0, a1);
        o[j + 1] = pack(a2, a3);
      }
      uint4* q = reinterpret_cast<uint4*>(p.out + int64_t(row) * p.N + c0);
      q[0] = make_uint4(o[0], o[1], o[2], o[3]);
      q[1] = make_uint4(o[4], o[5], o[6], o[7]);
    }
}

inline int launch(bool qkv, const Args& p, cudaStream_t stream) {
  const bool shape = p.M > 0 && p.N > 0 && p.K > 0 && p.K % kKS == 0;
  if (!shape || (qkv ? p.N % (3 * kHead) != 0 : p.N % kTN != 0)) return kBadArgs;
  auto* kernel = qkv ? &qkv_kernel : &swiglu_kernel;
  if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared) != cudaSuccess) {
    cudaGetLastError();
    return kLaunchFailed;
  }
  const dim3 grid((p.M + kTM - 1) / kTM, (p.N + kTN - 1) / kTN);
  kernel<<<grid, kThreads, kShared, stream>>>(p);
  return cudaGetLastError() == cudaSuccess ? kOk : kLaunchFailed;
}

}  // namespace ui8e
