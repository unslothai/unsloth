# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CUDA sources of ``diffusion_flux3_step_kernels``, compiled by NVRTC through ``diffusion_int8_attention_cuda``."""

SOURCE = {}

SOURCE["pre"] = r"""
typedef unsigned int u32; typedef int i32; typedef signed char s8; typedef long long i64; typedef unsigned short u16;
#define MAGIC_I 0x4b400000
#define MAGIC_F 12582912.0f
#define FI __device__ __forceinline__

FI u32 smem_addr(const void* p) { u32 a; asm("{ .reg .u64 s; cvta.to.shared.u64 s, %1; cvt.u32.u64 %0, s; }" : "=r"(a) : "l"(p)); return a; }
FI void ldm4(u32* r, u32 a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
FI void cpa(u32 d, const s8* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(s) : "memory"); }
FI void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> FI void waitg() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
FI void mma(i32* d, const u32* a, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(d[0]), "r"(d[1]), "r"(d[2]), "r"(d[3]));
}
FI float rb(float x) {  // bf16 round to nearest even
  u16 y; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x)); return __uint_as_float((u32)y << 16);
}
FI u32 pk(float a, float b) { return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xffff0000u); }  // both already bf16
FI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
FI float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
FI void quartet(float& a, float& b, float& c, float& d) {  // H4 = J - 2P
  const float s = (a + b) + (c + d); const float w = s - 2.f * d, x = s - 2.f * c, y = s - 2.f * b, z = s - 2.f * a;
  a = w; b = x; c = y; d = z;
}
FI void split(float& a, float& b, int X) {  // digit = (register bit, lane bit X)
  const float ap = __shfl_xor_sync(0xffffffffu, a, X), bp = __shfl_xor_sync(0xffffffffu, b, X);
  const float s = (a + b) + (ap + bp); a = s - 2.f * bp; b = s - 2.f * ap;
}
// LayerNorm (no affine) + (1 + scale) * n + shift + H256 per 256 channels + s8 row quant, text rows then image rows.
// One lane holds 32 channels of a 256 group (8 lanes per group, 1024 channels per warp), D = 1024 * WPR.
#ifndef WPR
#define WPR 3
#endif
#ifndef RPB
#define RPB 2   // rows per block
#endif
FI int run_off(int q, int j) { return ((q & 1) << 3) | ((j & 1) << 4) | (((q >> 1) & 1) << 5) | ((j >> 1) << 6) | (((q >> 2) & 1) << 7); }
template <int B0, int B1> FI void rr(float* v) {
#pragma unroll
  for (int r = 0; r < 32; ++r) if (!(r & (B0 | B1))) quartet(v[r], v[r | B0], v[r | B1], v[r | B0 | B1]);
}
template <int RB, int X> FI void rl(float* v) {
#pragma unroll
  for (int r = 0; r < 32; ++r) if (!(r & RB)) split(v[r], v[r | RB], X);
}
FI void lde(const u16* p, int q, float* v) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint4 w = *(const uint4*)(p + run_off(q, j)); const u32 u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) { v[8 * j + 2 * e] = __uint_as_float(u[e] << 16); v[8 * j + 2 * e + 1] = __uint_as_float(u[e] & 0xffff0000u); }
  }
}
FI float wsum(float a) {
#pragma unroll
  for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
  return a;
}
extern "C" __global__ void i8x_pre(const u16* x0, const u16* x1, const u16* sc0, const u16* sh0, const u16* sc1, const u16* sh1,
                                    s8* codes, float* xs, i32 M, i32 D, i32 split_row, float eps) {
  __shared__ float r1[RPB][WPR], r2[RPB][WPR], r3[RPB][WPR];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, w = warp % WPR, rb_ = warp / WPR;
  const int row = blockIdx.x * RPB + rb_, q = lane & 7, col = w * 1024 + (lane >> 3) * 256;
  const bool ok = row < M, ctx = row < split_row;
  float v[32];
  if (ok) lde((ctx ? x0 : x1) + (i64)(ctx ? row : row - split_row) * D + col, q, v);
  else {
#pragma unroll
    for (int i = 0; i < 32; ++i) v[i] = 0.f;
  }
  float s = 0.f, ss = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) { s += v[i]; ss = __fmaf_rn(v[i], v[i], ss); }
  s = wsum(s); ss = wsum(ss);
  if (lane == 0) { r1[rb_][w] = s; r2[rb_][w] = ss; }
  __syncthreads();
  s = ss = 0.f;
#pragma unroll
  for (int i = 0; i < WPR; ++i) { s += r1[rb_][i]; ss += r2[rb_][i]; }
  const float mean = s / D, rstd = rsqrtf(fmaxf(ss / D - mean * mean, 0.f) + eps);
  {
    float a[32], b[32];
    lde((ctx ? sc0 : sc1) + col, q, a); lde((ctx ? sh0 : sh1) + col, q, b);
#pragma unroll
    for (int i = 0; i < 32; ++i) v[i] = __fmaf_rn(1.f + a[i], (v[i] - mean) * rstd, b[i]);
  }
  rr<1, 2>(v); rl<4, 1>(v); rl<8, 2>(v); rl<16, 4>(v);
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) { v[i] *= 0.0625f; am = fmaxf(am, fabsf(v[i])); }
#pragma unroll
  for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  if (lane == 0) r3[rb_][w] = am;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < WPR; ++i) am = fmaxf(am, r3[rb_][i]);
  if (!ok) return;
  const float sc = rb(fmaxf(rb(__fdiv_rn(am, 127.5f)), 1.1920928955078125e-07f)), inv = __fdiv_rn(1.f, sc);
  if (w == 0 && lane == 0) xs[row] = sc;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    u32 o[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      u32 b[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) { i32 c; asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(c) : "f"(fmaxf(__fmul_rn(v[8 * j + 4 * h + e], inv), -128.f))); b[e] = (u32)c; }
      o[h] = __byte_perm(__byte_perm(b[0], b[1], 0x0040), __byte_perm(b[2], b[3], 0x0040), 0x5410);
    }
    *(uint2*)(codes + (i64)row * D + col + run_off(q, j)) = make_uint2(o[0], o[1]);
  }
}
"""
