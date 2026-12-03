// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
//
// sm_100 (B200) s8 GEMM on tcgen05 (CUTLASS 3.x collective builders) with torchao's int8 dequant epilogue fused into
// the TMA epilogue, bit for bit: the int32 product never reaches HBM. Same C ABI run function as the sm75 / sm80
// families (i8gemm_impl.cuh). A [M, K] and W [N, K] row-major (W is K x N column-major), out [M, N] row-major.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

// clang-format off
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_tma_warpspecialized.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
// clang-format on

namespace ui8s {

using namespace cute;

enum Status : int {
  kOk = 0,
  kBadArgs = 1,
  kNoKernel = 2,
  kCannotImplement = 3,
  kInitFailed = 4,
  kLaunchFailed = 5,
};

constexpr int kMaxDevices = 64;

// SM count per device, read once (the launch is on the host path of every call)
inline int sm_count(int dev) {
  static int counts[kMaxDevices] = {0};
  int n = counts[dev];
  if (n <= 0) {
    n = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(dev);
    counts[dev] = n;
  }
  return n;
}

// packed K-major / row-major stride (rows, cols, batch): what cutlass/util/packed_stride.hpp makes, without the tools tree
template <class S>
inline S packed(int rows, int cols) {
  static_assert(cute::is_static<cute::remove_cvref_t<decltype(cute::get<1>(S{}))>>::value, "unit inner stride");
  S s{};
  cute::get<0>(s) = int64_t(cols);
  cute::get<2>(s) = int64_t(rows) * cols;
  return s;
}

template <class T>
CUTLASS_DEVICE float round_to(float x);
template <>
CUTLASS_DEVICE float round_to<cutlass::bfloat16_t>(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
template <>
CUTLASS_DEVICE float round_to<cutlass::half_t>(float x) {
  return __half2float(__float2half_rn(x));
}
template <>
CUTLASS_DEVICE float round_to<float>(float x) {
  return x;
}

// torchao's epilogue, op for op (stock_gemm in diffusion_int8_gemm.py):
//   y = (acc * xs) in xs's dtype (bf16 xs: acc is cast to bf16 first, as torch promotes int32 * bf16), then bf16;
//   y = y * ws (bf16 ws: rounded to bf16; fp32 ws: kept in fp32); y = y + bias; bf16.
// __fmul_rn / __fadd_rn keep nvcc from contracting into an FMA (torch rounds each op).
template <class Out, class XsT, class WsT>
struct Dequant {
  static constexpr bool kBf16Inter = std::is_same<XsT, cutlass::bfloat16_t>::value;
  static constexpr bool kRoundWs = std::is_same<WsT, Out>::value;

  CUTLASS_DEVICE static float scaled(float c, float xs, float ws) {
    float t = kBf16Inter ? round_to<Out>(__fmul_rn(round_to<Out>(c), xs)) : round_to<Out>(__fmul_rn(c, xs));
    float y = __fmul_rn(t, ws);
    return kRoundWs ? round_to<Out>(y) : y;
  }

  // Sm90Compute instantiates ComputeFn<ElementCompute> (to look for Arguments) and calls
  // ComputeFn<Array<ElementCompute, N>>; one complete template serves both.
  template <class Unused>
  struct Fn {
    template <int N>
    CUTLASS_DEVICE cutlass::Array<float, N> operator()(cutlass::Array<float, N> const& c,
                                                       cutlass::Array<float, N> const& xs,
                                                       cutlass::Array<float, N> const& ws) const {
      cutlass::Array<float, N> y;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < N; ++i) {
        y[i] = round_to<Out>(scaled(c[i], xs[i], ws[i]));
      }
      return y;
    }

    template <int N>
    CUTLASS_DEVICE cutlass::Array<float, N> operator()(cutlass::Array<float, N> const& c,
                                                       cutlass::Array<float, N> const& xs,
                                                       cutlass::Array<float, N> const& ws,
                                                       cutlass::Array<float, N> const& b) const {
      cutlass::Array<float, N> y;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < N; ++i) {
        y[i] = round_to<Out>(__fadd_rn(scaled(c[i], xs[i], ws[i]), b[i]));
      }
      return y;
    }
  };
};

// (tile M, tile N, tile K, cluster M, cluster N, sms per MMA 1 / 2)
template <int TM_, int TN_, int TK_, int CM_, int CN_, int Sms_>
struct Tile {
  static constexpr int TM = TM_, TN = TN_, TK = TK_, CM = CM_, CN = CN_, Sms = Sms_;
};

template <class T, class Out, class XsT, class WsT, bool Bias>
struct FusedGemm {
  using ElementA = int8_t;
  using ElementB = int8_t;
  using ElementAcc = int32_t;
  using ElementCompute = float;
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutD = cutlass::layout::RowMajor;
  static constexpr int kAlignAB = 16;
  static constexpr int kAlignD = 128 / cutlass::sizeof_bits<Out>::value;

  using MmaTile = Shape<Int<T::TM>, Int<T::TN>, Int<T::TK>>;
  using Cluster = Shape<Int<T::CM>, Int<T::CN>, _1>;
  using MainSchedule = std::conditional_t<T::Sms == 2, cutlass::gemm::KernelTmaWarpSpecialized2SmSm100,
                                          cutlass::gemm::KernelTmaWarpSpecialized1SmSm100>;
  using EpiSchedule = std::conditional_t<T::Sms == 2, cutlass::epilogue::TmaWarpSpecialized2Sm,
                                         cutlass::epilogue::TmaWarpSpecialized1Sm>;
  // the CTA tile (an MMA tile spans two CTAs on the 2SM kernels): what a broadcast node sees
  using CtaTile = Shape<Int<T::TM / T::Sms>, Int<T::TN>, Int<T::TK>>;

  using XScale = cutlass::epilogue::fusion::Sm90ColBroadcast<0, CtaTile, XsT, ElementCompute, Stride<_1, _0, int64_t>,
                                                             128 / cutlass::sizeof_bits<XsT>::value, false>;
  using WScale = cutlass::epilogue::fusion::Sm90RowBroadcast<0, CtaTile, WsT, ElementCompute, Stride<_0, _1, int64_t>,
                                                             128 / cutlass::sizeof_bits<WsT>::value, false>;
  using BiasRow = cutlass::epilogue::fusion::Sm90RowBroadcast<0, CtaTile, Out, ElementCompute, Stride<_0, _1, int64_t>,
                                                              128 / cutlass::sizeof_bits<Out>::value, false>;
  using Acc = cutlass::epilogue::fusion::Sm90AccFetch;
  using Compute = cutlass::epilogue::fusion::Sm90Compute<Dequant<Out, XsT, WsT>::template Fn, Out, ElementCompute,
                                                         cutlass::FloatRoundStyle::round_to_nearest>;
  using EVT = std::conditional_t<Bias, cutlass::epilogue::fusion::Sm90EVT<Compute, Acc, XScale, WScale, BiasRow>,
                                 cutlass::epilogue::fusion::Sm90EVT<Compute, Acc, XScale, WScale>>;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, MmaTile, Cluster,
      cutlass::epilogue::collective::EpilogueTileAuto, ElementAcc, ElementCompute, void, LayoutD, kAlignD, Out,
      LayoutD, kAlignD, EpiSchedule, EVT>::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, ElementA, LayoutA, kAlignAB, ElementB, LayoutB, kAlignAB,
      ElementAcc, MmaTile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename CollectiveEpilogue::SharedStorage))>,
      MainSchedule>::CollectiveOp;

  using GemmKernel =
      cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  static int run(const void* a, const void* w, const void* xs, const void* ws, const void* bias, void* out, int M,
                 int N, int K, int64_t lda, int64_t ldw, int64_t ldc, cudaStream_t stream) {
    using StrideA = typename Gemm::GemmKernel::StrideA;
    using StrideB = typename Gemm::GemmKernel::StrideB;
    using StrideC = typename Gemm::GemmKernel::StrideC;
    using StrideD = typename Gemm::GemmKernel::StrideD;
    // TMA needs packed rows here: the loader passes contiguous operands only
    if (lda != K || ldw != K || ldc != N) return kCannotImplement;
    StrideA sa = packed<StrideA>(M, K);
    StrideB sb = packed<StrideB>(N, K);
    StrideC sc{};
    StrideD sd = packed<StrideD>(M, N);

    typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm,
                                  {M, N, K, 1},
                                  {static_cast<ElementA const*>(a), sa, static_cast<ElementB const*>(w), sb},
                                  {{}, nullptr, sc, static_cast<Out*>(out), sd}};
    typename XScale::Arguments xa{static_cast<XsT const*>(xs), XsT(0), {_1{}, _0{}, int64_t(M)}};
    typename WScale::Arguments wa{static_cast<WsT const*>(ws), WsT(0), {_0{}, _1{}, int64_t(N)}};
    if constexpr (Bias) {
      typename BiasRow::Arguments ba{static_cast<Out const*>(bias), Out(0), {_0{}, _1{}, int64_t(N)}};
      args.epilogue.thread = {{}, xa, wa, ba, {}};
    } else {
      args.epilogue.thread = {{}, xa, wa, {}};
    }
    // one CTA per tile in a persistent grid sized to the card; no workspace (none of these tiles splits K)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) return kBadArgs;
    args.hw_info.device_id = dev;
    args.hw_info.sm_count = sm_count(dev);

    Gemm gemm;
    if (gemm.can_implement(args) != cutlass::Status::kSuccess) return kCannotImplement;
    if (Gemm::get_workspace_size(args) != 0) return kCannotImplement;
    if (gemm.initialize(args, nullptr, stream) != cutlass::Status::kSuccess) return kInitFailed;
    if (gemm.run(stream) != cutlass::Status::kSuccess) return kLaunchFailed;
    return cudaGetLastError() == cudaSuccess ? kOk : kLaunchFailed;
  }
};

using RunFn = int (*)(const void*, const void*, const void*, const void*, const void*, void*, int, int, int, int64_t,
                      int64_t, int64_t, cudaStream_t);

}  // namespace ui8s
