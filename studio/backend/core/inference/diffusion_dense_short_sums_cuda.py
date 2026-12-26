# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CUDA source of the 16-bit product with short fp16 sums, and of the pass that scales its input rows.

GeForce RTX 40 tensor cores multiply fp16 into fp16 sums at twice the rate of bf16 into fp32 sums. ``unsloth_ss_gemm``
keeps every fp16 sum at 64 products and adds it into fp32: each 16-input step empties a quarter of the sums, so the
tensor cores never wait for one long adding pass. Rows of both operands are scaled by powers of two first (input rows
to a maximum in [4, 8), weight rows to [8, 16)), so 64 products stay below 8192; the scales are undone in fp32 and the
result is rounded once to bf16. Compiled by torch's own NVRTC (``diffusion_int8_attention_cuda``)."""

from __future__ import annotations

GEMM = "unsloth_ss_gemm"
SCALE = "unsloth_ss_scale"

# Tile 128 x 128, 64 inputs per tile, 3 of them in flight, 4 x 2 warps: the fastest of 14 on an RTX 4080 Super.
BLOCK_M = BLOCK_N = 128
BLOCK_K = 64
STAGES = 3
THREADS = 256
SHARED_BYTES = STAGES * (BLOCK_M + BLOCK_N) * BLOCK_K * 2

SOURCE = r"""
typedef unsigned int u32; typedef unsigned long long u64; typedef unsigned short u16;
struct u4 { u32 x, y, z, w; };
#define BM 128
#define BN 128
#define WM 4
#define WN 2
#define KS 64
#define ST 3
#define GK 64
#define THREADS (WM * WN * 32)
#define TM (BM / WM)
#define TN (BN / WN)
#define NI (TM / 16)
#define NJ (TN / 16)
#define RB (KS * 2)
#define NC (KS / 8)
#define SX (BM * RB)
#define STAGE (2 * SX)
#define SPT (KS / 16)
#define RS (THREADS / NC)
#define PX (BM / RS)
#define PW (BN / RS)
#define DI __device__ __forceinline__
#define U _Pragma("unroll")

DI void cp16(u32 dst, u64 src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src)); }
DI void commit() { asm volatile("cp.async.commit_group;"); }
template <int N> DI void waitg() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
DI void ldm(u32 (&d)[4], u32 a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a)); }
DI void mma(u32 (&c)[2], const u32 (&a)[4], u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
    : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)); }
// starts a new sum
DI void mma0(u32 (&c)[2], const u32 (&a)[4], u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %8};"
    : "=r"(c[0]), "=r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0)); }
DI void widen(u32 h, float& l, float& u) {
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }" : "=f"(l), "=f"(u) : "r"(h)); }
DI u32 bf2(float hi, float lo) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DI u32 saddr(const void* p) {
  u32 r; asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p)); return r; }
DI float bitsf(u32 v) { float f; asm("mov.b32 %0, %1;" : "=f"(f) : "r"(v)); return f; }
DI u32 f16(float v) { u32 r; asm("{ .reg .b16 h; cvt.rn.f16.f32 h, %1; cvt.u32.u16 %0, h; }" : "=r"(r) : "f"(v)); return r; }
// the 8 rows of one 8x8 piece lie in 8 banks
DI u32 swz(int row, int c) { return row * RB + ((c ^ (row & 7)) << 4); }
// never taken (N > 0): ends the basic block, so ptxas cannot gather the additions of several steps into one long run
DI void fence_(int n) { if (n < 0) { for (;;) asm volatile("nanosleep.u32 1;"); } }
DI void promote(float* f, u32 (&h)[2]) {
  U for (int e = 0; e < 2; ++e) { float l, u; widen(h[e], l, u); f[2 * e] += l; f[2 * e + 1] += u; } }

extern "C" __global__ __launch_bounds__(THREADS) void unsloth_ss_gemm(const char* __restrict__ X, const char* __restrict__ W,
    const float* __restrict__ xs, const float* __restrict__ ws, const u16* __restrict__ bias, char* __restrict__ C,
    int M, int N, int K) {
  extern __shared__ __align__(16) char sm[];
  const u32 base = saddr(sm);
  const int nm = (M + BM - 1) / BM, nn = N / BN, pid = blockIdx.x, G = 1024 / BM;
  const int fm = pid / (G * nn) * G, gr = nm - fm < G ? nm - fm : G, r_ = pid % (G * nn);
  const int m0 = (fm + r_ % gr) * BM, n0 = r_ / gr * BN;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = (warp % WM) * TM, wn = (warp / WM) * TN;
  const int tiles = K / KS;
  // copies: thread tid owns column c of the rows r0, r0 + RS, ...
  const int c = tid % NC, r0 = tid / NC;
  const u32 dst = swz(r0, c);
  const long long dK = (long long)K * 2 * RS;
  u64 px = (u64)X + (long long)(m0 + r0) * K * 2 + c * 16, pw = (u64)W + (long long)(n0 + r0) * K * 2 + c * 16;
  const int rows = M - m0 - r0;                       // piece i of X exists if i * RS < rows
  int tf = 0; u32 sf = base;                          // next tile to fetch, its place in the ring
  auto piece = [&](int i) {
    if (i < PX) { if (i * RS < rows) cp16(sf + dst + i * RS * RB, px + i * dK); }
    else cp16(sf + SX + dst + (i - PX) * RS * RB, pw + (i - PX) * dK);
  };
  auto fetched = [&]() { commit(); ++tf; px += RB; pw += RB; sf = sf + STAGE == base + ST * STAGE ? base : sf + STAGE; };
  u32 h[NI][2 * NJ][2], a[NI][4], b[NJ][4]; float f[NI][2 * NJ][4];
  U for (int i = 0; i < NI; ++i) U for (int j = 0; j < 2 * NJ; ++j) { h[i][j][0] = h[i][j][1] = 0; U for (int e = 0; e < 4; ++e) f[i][j][e] = 0.f; }
  const int r8 = lane & 7, g0 = (lane >> 3) & 1, g1 = lane >> 4;   // the four 8x8 pieces of one ldmatrix
  const u32 ra = wm + g0 * 8 + r8, rb = wn + g1 * 8 + r8;
  u32 s = base;                                       // ring place of the tile being read
  auto la = [&](int i, int v) { ldm(a[i], s + swz(ra, v * 2 + g1) + i * 16 * RB); };
  auto lb = [&](int j, int v) { ldm(b[j], s + SX + swz(rb, v * 2 + g0) + j * 16 * RB); };
  U for (int t = 0; t < ST; ++t) { if (t < tiles) { U for (int i = 0; i < PX + PW; ++i) piece(i); } fetched(); }
  waitg<ST - 1>();
  __syncthreads();
  U for (int i = 0; i < NI; ++i) la(i, 0);
  U for (int j = 0; j < NJ; ++j) lb(j, 0);
  int left = tiles;                                   // tiles not yet read completely
#pragma unroll 1
  for (int g = 0; g < K / GK; ++g) {
    U for (int u = 0; u < GK / 16; ++u) {
      const int v = u % SPT;                          // step inside the tile whose operands are in a, b now
      if (v == SPT - 1) {                             // all of this tile is in registers: on to the next one
        if (left > 1) { waitg<ST - 2>(); __syncthreads(); }
        --left;
        s = s + STAGE == base + ST * STAGE ? base : s + STAGE;
      }
      const int w = (v + 1) % SPT;                    // the step to load, and the fetch slot (0 = after the barrier)
      U for (int j = 0; j < NJ; ++j) {
        U for (int i = 0; i < NI; ++i) {
          U for (int e = 0; e < 2; ++e) {
            const int q = 2 * (j * NI + i) + e;
            if (q % (GK / 16) == u) { promote(f[i][2 * j + e], h[i][2 * j + e]); mma0(h[i][2 * j + e], a[i], b[j][2 * e], b[j][2 * e + 1]); }
            else mma(h[i][2 * j + e], a[i], b[j][2 * e], b[j][2 * e + 1]);
          }
          if (j == NJ - 1) la(i, w);
        }
        lb(j, w);
        {
          const int lo = (w * NJ + j) * (PX + PW) / (SPT * NJ), hi = (w * NJ + j + 1) * (PX + PW) / (SPT * NJ);
          const bool free_ = w == 0 || left < tiles;  // before the first barrier no place in the ring is free yet
          if (tf < tiles && free_) { U for (int i = lo; i < hi; ++i) piece(i); }
          if (w == SPT - 1 && j == NJ - 1 && free_) fetched();
        }
        fence_(N);
      }
    }
  }
  U for (int i = 0; i < NI; ++i) U for (int j = 0; j < 2 * NJ; ++j) promote(f[i][j], h[i][j]);
  waitg<0>();
  __syncthreads();
  // scale back, round once to bf16, through shared memory so the card sees whole 16-byte writes
  const int r4 = lane >> 2, c2 = (lane & 3) * 2;
  U for (int i = 0; i < NI; ++i) U for (int e = 0; e < 2; ++e) {
    const int row = wm + i * 16 + e * 8 + r4; const float x = m0 + row < M ? xs[m0 + row] : 0.f;
    U for (int j = 0; j < 2 * NJ; ++j) {
      const int col = wn + j * 8 + c2;
      float lo = f[i][j][2 * e] * (x * ws[n0 + col]), hi = f[i][j][2 * e + 1] * (x * ws[n0 + col + 1]);
      if (bias) { lo += bitsf((u32)bias[n0 + col] << 16); hi += bitsf((u32)bias[n0 + col + 1] << 16); }
      *(u32*)(sm + row * BN * 2 + col * 2) = bf2(hi, lo);
    }
  }
  __syncthreads();
  U for (int i = 0; i < BM * BN / 8 / THREADS; ++i) {
    const int q = tid + i * THREADS, row = q / (BN / 8), cc = q % (BN / 8);
    if (m0 + row < M) *(u4*)(C + ((long long)(m0 + row) * N + n0) * 2 + cc * 16) = *(u4*)(sm + row * BN * 2 + cc * 16);
  }
}

// One row per block: its largest magnitude (bf16 orders like its bits), then the row over a power of two, in fp16.
extern "C" __global__ __launch_bounds__(256) void unsloth_ss_scale(const char* __restrict__ X, char* __restrict__ Y,
    float* __restrict__ xs, int K) {
  __shared__ u32 top[256];
  const int tid = threadIdx.x, n = K / 8;
  const u4* x = (const u4*)(X + (long long)blockIdx.x * K * 2);
  u4* y = (u4*)(Y + (long long)blockIdx.x * K * 2);
  u32 m = 0;
  auto see = [&](u32 v) { const u32 l = v & 0x7fff, h = (v >> 16) & 0x7fff; m = m > l ? m : l; m = m > h ? m : h; };
  for (int i = tid; i < n; i += 256) { const u4 v = x[i]; see(v.x); see(v.y); see(v.z); see(v.w); }
  top[tid] = m;
  U for (int d = 128; d > 0; d >>= 1) {
    __syncthreads();
    if (tid < d) { const u32 o = top[tid + d]; if (o > top[tid]) top[tid] = o; }
  }
  __syncthreads();
  const u32 e = top[0] >> 7;
  const bool plain = e < 3 || e == 255;               // nothing to scale, or inf / NaN: they pass through
  const float up = bitsf(plain ? 127u << 23 : (e - 2) << 23), down = bitsf(plain ? 127u << 23 : (256 - e) << 23);
  if (tid == 0) xs[blockIdx.x] = up;
  auto put = [&](u32 v) { return f16(bitsf(v << 16) * down) | f16(bitsf(v & 0xffff0000u) * down) << 16; };
  for (int i = tid; i < n; i += 256) { const u4 v = x[i]; u4 o; o.x = put(v.x); o.y = put(v.y); o.z = put(v.z); o.w = put(v.w); y[i] = o; }
}
"""
