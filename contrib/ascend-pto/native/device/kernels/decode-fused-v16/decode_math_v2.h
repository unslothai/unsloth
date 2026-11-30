// Derived from selected v9 math; independent dynamic-training v1 layout.
#pragma once

#ifdef __DAV_CUBE__

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See the repository LICENSE for details.
 * Based on the official A2/A3 TMATMUL and FlashAttention DN-load examples.
 */
#include <pto/pto-inst.hpp>
using namespace pto;

// Isolated mathematical helper; does not activate the PyPTO attention opcode.
AICORE inline void Qwen3QkBlocks(__gm__ float *output,
    __gm__ bfloat16_t *query, __gm__ bfloat16_t *key, uint32_t columns, uint32_t keyStride)
{
    constexpr int M = 16, D = 128, N = 64;
    const uint64_t block = 0;
    using QGlobal = GlobalTensor<bfloat16_t, Shape<1,1,1,M,D>, Stride<M*D,M*D,M*D,D,1>>;
    using KGlobal = GlobalTensor<bfloat16_t, Shape<1,1,1,D,N>, Stride<-1,-1,-1,1,-1>, Layout::DN>;
    using OGlobal = GlobalTensor<float, Shape<1,1,1,M,N>, Stride<-1,-1,-1,-1,1>>;
    QGlobal q(query + block*M*D);
    KGlobal k(key + block*N*D, {}, {D*N,D*N,D*N,1,keyStride});
    OGlobal o(output + block*M*N, {}, {M*columns,M*columns,M*columns,columns,1});
    using QMat = Tile<TileType::Mat,bfloat16_t,M,D,BLayout::ColMajor,M,D,SLayout::RowMajor,512>;
    using KMat = Tile<TileType::Mat,bfloat16_t,D,N,BLayout::RowMajor,D,N,SLayout::ColMajor,512>;
    QMat qm;
    KMat km;
    TileLeft<bfloat16_t,M,D,M,D> left;
    TileRight<bfloat16_t,D,N,D,N> right;
    TileAcc<float,M,N,M,N> accum;
    // L1: disjoint 16 KiB regions. L0A/B/C are separate address spaces.
    TASSIGN(qm,0);
    TASSIGN(km,16384);
    TASSIGN(left,0);
    TASSIGN(right,0);
    TASSIGN(accum,0);
    TLOAD(qm,q);
    TLOAD(km,k);
    set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID0);
    wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID0);
    TEXTRACT(left,qm,0,0);
    TEXTRACT(right,km,0,0);
    set_flag(PIPE_MTE1,PIPE_M,EVENT_ID0);
    wait_flag(PIPE_MTE1,PIPE_M,EVENT_ID0);
    TMATMUL(accum,left,right);
    set_flag(PIPE_M,PIPE_FIX,EVENT_ID0);
    wait_flag(PIPE_M,PIPE_FIX,EVENT_ID0);
    TSTORE(o,accum);
    pipe_barrier(PIPE_ALL);
}

AICORE inline void Qwen3Qk128(__gm__ float *output,
    __gm__ bfloat16_t *query, __gm__ bfloat16_t *key, uint32_t columns, uint32_t keyStride)
{
    constexpr int M = 16, D = 128, N = 128;
    const uint64_t block = 0;
    using QGlobal = GlobalTensor<bfloat16_t, Shape<1,1,1,M,D>, Stride<M*D,M*D,M*D,D,1>>;
    using KGlobal = GlobalTensor<bfloat16_t, Shape<1,1,1,D,N>, Stride<-1,-1,-1,1,-1>, Layout::DN>;
    using OGlobal = GlobalTensor<float, Shape<1,1,1,M,N>, Stride<-1,-1,-1,-1,1>>;
    QGlobal q(query + block*M*D);
    KGlobal k(key + block*N*D, {}, {D*N,D*N,D*N,1,keyStride});
    OGlobal o(output + block*M*N, {}, {M*columns,M*columns,M*columns,columns,1});
    using QMat = Tile<TileType::Mat,bfloat16_t,M,D,BLayout::ColMajor,M,D,SLayout::RowMajor,512>;
    using KMat = Tile<TileType::Mat,bfloat16_t,D,N,BLayout::RowMajor,D,N,SLayout::ColMajor,512>;
    QMat qm;
    KMat km;
    TileLeft<bfloat16_t,M,D,M,D> left;
    TileRight<bfloat16_t,D,N,D,N> right;
    TileAcc<float,M,N,M,N> accum;
    // L1: disjoint 16 KiB regions. L0A/B/C are separate address spaces.
    TASSIGN(qm,0);
    TASSIGN(km,16384);
    TASSIGN(left,0);
    TASSIGN(right,0);
    TASSIGN(accum,0);
    TLOAD(qm,q);
    TLOAD(km,k);
    set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID0);
    wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID0);
    TEXTRACT(left,qm,0,0);
    TEXTRACT(right,km,0,0);
    set_flag(PIPE_MTE1,PIPE_M,EVENT_ID0);
    wait_flag(PIPE_MTE1,PIPE_M,EVENT_ID0);
    TMATMUL(accum,left,right);
    set_flag(PIPE_M,PIPE_FIX,EVENT_ID0);
    wait_flag(PIPE_M,PIPE_FIX,EVENT_ID0);
    TSTORE(o,accum);
    pipe_barrier(PIPE_ALL);
}


/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 *
 * P5-v3 numerical repair: keep one L0C accumulator across all active 64-key
 * chunks, matching one logical [64,K] x [K,128] BF16 matmul.
 */
AICORE inline void Qwen3PvFullV9(__gm__ float *output,
    __gm__ bfloat16_t *probability, __gm__ bfloat16_t *value,
    uint64_t keyBlocks, uint32_t columns, __gm__ bfloat16_t *directValue, uint32_t sourceStride, uint32_t physical)
{
    constexpr int M = 16, D = 64, N = 128;
    constexpr int MAX_K = 2048;
    using QGlobal = GlobalTensor<bfloat16_t, Shape<1,1,1,M,D>,
        Stride<-1,-1,-1,-1,1>>;
    using KGlobal = GlobalTensor<bfloat16_t, Shape<1,1,1,D,N>,
        Stride<-1,-1,-1,-1,1>>;
    using OGlobal = GlobalTensor<float, Shape<1,1,1,M,N>,
        Stride<M*N,M*N,M*N,N,1>>;
    using QMat = Tile<TileType::Mat,bfloat16_t,M,D,
        BLayout::ColMajor,M,D,SLayout::RowMajor,512>;
    using KMat = Tile<TileType::Mat,bfloat16_t,D,N,
        BLayout::ColMajor,D,N,SLayout::RowMajor,512>;

    QMat qm[2];
    KMat km[2];
    TileLeft<bfloat16_t,M,D,M,D> left[2];
    TileRight<bfloat16_t,D,N,D,N> right[2];
    TileAcc<float,M,N,M,N> accum;

    // L1: P ping/pong at 0/8 KiB, V ping/pong at 16/32 KiB.
    // L0A and L0B have independent 32 KiB ping/pong address spaces.
    TASSIGN(qm[0],0);
    TASSIGN(qm[1],8192);
    TASSIGN(km[0],16384);
    TASSIGN(km[1],32768);
    TASSIGN(left[0],0);
    TASSIGN(left[1],8192);
    TASSIGN(right[0],0);
    TASSIGN(right[1],16384);
    TASSIGN(accum,0);

    set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID0);
    set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID1);
    set_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);
    set_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
    for (uint64_t keyBlock = 0; keyBlock < keyBlocks; ++keyBlock) {
        const event_t slot = static_cast<event_t>(keyBlock & 1);
        QGlobal q(probability + keyBlock * D, {}, {M*columns,M*columns,M*columns,columns,1});
        bool direct=sourceStride && (keyBlock+1)*D<=physical;
        auto* source=direct?directValue+keyBlock*D*sourceStride:value+keyBlock*D*N;
        uint32_t rowStride=direct?sourceStride:N;
        KGlobal k(source, {}, {D*N,D*N,D*N,rowStride,1});

        wait_flag(PIPE_MTE1,PIPE_MTE2,slot);
        TLOAD(qm[slot],q);
        set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID0);
        TLOAD(km[slot],k);
        set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID1);

        wait_flag(PIPE_M,PIPE_MTE1,slot);
        wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID0);
        TEXTRACT(left[slot],qm[slot],0,0);
        wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID1);
        TEXTRACT(right[slot],km[slot],0,0);
        set_flag(PIPE_MTE1,PIPE_MTE2,slot);

        set_flag(PIPE_MTE1,PIPE_M,slot);
        wait_flag(PIPE_MTE1,PIPE_M,slot);
        if (keyBlock == 0) {
            TMATMUL(accum,left[slot],right[slot]);
        } else {
            TMATMUL_ACC(accum,accum,left[slot],right[slot]);
        }
        set_flag(PIPE_M,PIPE_MTE1,slot);
    }
    wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID0);
    wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID1);
    wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);
    wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
    set_flag(PIPE_M,PIPE_FIX,EVENT_ID0);
    wait_flag(PIPE_M,PIPE_FIX,EVENT_ID0);
    OGlobal o(output);
    TSTORE(o,accum);
    pipe_barrier(PIPE_ALL);
}


#endif


#ifndef __DAV_CUBE__

/** Native-eager-compatible BF16 score rounding plus explicit capacity mask. */
#include <pto/pto-inst.hpp>
using namespace pto;

AICORE inline void QuantizeAndMaskScoresV9(__gm__ float *scores,
    __gm__ float *mask, float scale, uint32_t columns) {
 using M=Tile<TileType::Vec,float,16,64,BLayout::RowMajor,16,64>;
 using F=Tile<TileType::Vec,float,1,1024,BLayout::RowMajor,1,1024>;
 using B=Tile<TileType::Vec,bfloat16_t,1,1024,BLayout::RowMajor,1,1024>;
 using G=GlobalTensor<float,Shape<1,1,1,16,64>,Stride<-1,-1,-1,-1,1>>;
 M raw,rounded,scaled,roundedScale,maskTile;F rf,qf,sf,of;B bf;
 TASSIGN(raw,0);TASSIGN(rounded,16384);TASSIGN(scaled,32768);
 TASSIGN(roundedScale,49152);TASSIGN(maskTile,65536);TASSIGN(bf,81920);
 G source(scores, {}, {16*columns,16*columns,16*columns,columns,1}),maskSource(mask, {}, {16*columns,16*columns,16*columns,columns,1});TLOAD(raw,source);TLOAD(maskTile,maskSource);
 set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
 TRESHAPE(rf,raw);TCVT(bf,rf,RoundMode::CAST_RINT);pipe_barrier(PIPE_V);
 TRESHAPE(qf,rounded);TCVT(qf,bf,RoundMode::CAST_RINT);pipe_barrier(PIPE_V);
 TMULS(scaled,rounded,scale);pipe_barrier(PIPE_V);
 TRESHAPE(sf,scaled);TCVT(bf,sf,RoundMode::CAST_RINT);pipe_barrier(PIPE_V);
 TRESHAPE(of,roundedScale);TCVT(of,bf,RoundMode::CAST_RINT);pipe_barrier(PIPE_V);
 TADD(roundedScale,roundedScale,maskTile);pipe_barrier(PIPE_V);
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
 TSTORE(source,roundedScale);pipe_barrier(PIPE_ALL);
}

/** Merge local max/sum into one global FP32 softmax normalization. */
AICORE inline void MergeSoftmaxStatsV9(
    __gm__ float *globalMax, __gm__ float *globalSum,
    __gm__ float *localMax, __gm__ float *localSum, bool initialize)
{
    using R = Tile<TileType::Vec,float,1,64,BLayout::RowMajor,1,64>;
    R oldMax, oldSum, localMaxTile, localSumTile;
    R newMax, newSum, alpha, beta, work;
    TASSIGN(oldMax,0);
    TASSIGN(oldSum,256);
    TASSIGN(localMaxTile,512);
    TASSIGN(localSumTile,768);
    TASSIGN(newMax,1024);
    TASSIGN(newSum,1280);
    TASSIGN(alpha,1536);
    TASSIGN(beta,1792);
    TASSIGN(work,2048);
    using GR = GlobalTensor<float,Shape<1,1,1,1,64>,Stride<64,64,64,64,1>>;
    GR globalMaxTensor(globalMax), globalSumTensor(globalSum);
    GR localMaxTensor(localMax), localSumTensor(localSum);
    if (!initialize) {
        TLOAD(oldMax,globalMaxTensor);
        TLOAD(oldSum,globalSumTensor);
    }
    TLOAD(localMaxTile,localMaxTensor);
    TLOAD(localSumTile,localSumTensor);
    set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    if (initialize) {
        TEXPANDS(oldMax,-__builtin_inff());
        TEXPANDS(oldSum,0.0f);
        pipe_barrier(PIPE_V);
    }
    TMAX(newMax,oldMax,localMaxTile);
    pipe_barrier(PIPE_V);
    TSUB(alpha,oldMax,newMax);
    TSUB(beta,localMaxTile,newMax);
    pipe_barrier(PIPE_V);
    TEXP(alpha,alpha);
    TEXP(beta,beta);
    pipe_barrier(PIPE_V);
    TMUL(newSum,oldSum,alpha);
    TMUL(work,localSumTile,beta);
    pipe_barrier(PIPE_V);
    TADD(newSum,newSum,work);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
    wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
    TSTORE(globalMaxTensor,newMax);
    TSTORE(globalSumTensor,newSum);
    pipe_barrier(PIPE_ALL);
}

/**
 * Reproduce the CANN v220 softmax FP32 sum order for [128,512) columns:
 * (chunk0 + chunk1), then each remaining 64-column chunk, then the tail,
 * followed by one 64-lane row reduction. PTO TROWSUM deliberately uses a
 * different pairwise tree for four or more chunks.
 */
template <int ROWS, int K, typename ColumnTile, typename MatrixTile>
__tf__ PTO_INTERNAL void NativeOrderRowSumV9(
    ColumnTile &destination, MatrixTile &source, MatrixTile &temporary,
    uint32_t validColumns)
{
    auto *dst = reinterpret_cast<__ubuf__ float *>(
        __cce_get_tile_ptr(destination.data()));
    auto *src = reinterpret_cast<__ubuf__ float *>(
        __cce_get_tile_ptr(source.data()));
    auto *tmp = reinterpret_cast<__ubuf__ float *>(
        __cce_get_tile_ptr(temporary.data()));
    constexpr uint32_t ELEMENTS_PER_REPEAT = 64;
    constexpr uint16_t ROW_REPEAT_STRIDE = K / 8;
    const uint32_t fullChunks = validColumns / ELEMENTS_PER_REPEAT;
    const uint32_t tail = validColumns % ELEMENTS_PER_REPEAT;

    TRowSumOp<float>::BinInstrImpl(
        tmp, src, src + ELEMENTS_PER_REPEAT, ROWS,
        ROW_REPEAT_STRIDE, ROW_REPEAT_STRIDE, ROW_REPEAT_STRIDE);
    pipe_barrier(PIPE_V);
    for (uint32_t chunk = 2; chunk < fullChunks; ++chunk) {
        TRowSumOp<float>::BinInstrImpl(
            tmp, tmp, src + chunk * ELEMENTS_PER_REPEAT, ROWS,
            ROW_REPEAT_STRIDE, ROW_REPEAT_STRIDE, ROW_REPEAT_STRIDE);
        pipe_barrier(PIPE_V);
    }
    if (tail != 0) {
        SetContinuousMask(tail);
        TRowSumOp<float>::BinInstrImpl(
            tmp, tmp, src + fullChunks * ELEMENTS_PER_REPEAT, ROWS,
            ROW_REPEAT_STRIDE, ROW_REPEAT_STRIDE, ROW_REPEAT_STRIDE);
        set_vector_mask(-1, -1);
        pipe_barrier(PIPE_V);
    }
    TRowSumOp<float>::ReduceInstrImpl(
        dst, tmp, ROWS, 1, 1, ROW_REPEAT_STRIDE);
    pipe_barrier(PIPE_V);
}

/**
 * Normalize one masked [64,K] score matrix across the complete K dimension.
 * Eight-row stripes bound UB use while preserving the native row sum order.
 */
template <int K>
AICORE inline void FullSoftmaxV9(
    __gm__ float *scores, __gm__ bfloat16_t *probability,
    uint32_t physicalCapacity, __gm__ float *savedProbability, __gm__ float *quantizationMask)
{
    constexpr int ROWS = K > 1024 ? 4 : 8;
    constexpr int STRIPES = 16 / ROWS;
    constexpr int MAX_K = K;
    constexpr int FLOAT_TILE_BYTES = ROWS * K * sizeof(float);
    constexpr int BF16_TILE_BYTES = ROWS * K * sizeof(bfloat16_t);

    using Matrix = Tile<TileType::Vec,float,ROWS,K,
        BLayout::RowMajor,ROWS,K>;
    using DynamicMatrix = Tile<TileType::Vec,float,ROWS,K,
        BLayout::RowMajor,-1,-1>;
    using Flat = Tile<TileType::Vec,float,1,ROWS*K,
        BLayout::RowMajor,1,ROWS*K>;
    using BFlat = Tile<TileType::Vec,bfloat16_t,1,ROWS*K,
        BLayout::RowMajor,1,ROWS*K>;
    using BMatrix = Tile<TileType::Vec,bfloat16_t,ROWS,K,
        BLayout::RowMajor,ROWS,K>;
    using Column = Tile<TileType::Vec,float,8,1,
        BLayout::ColMajor,ROWS,1>;
    using GScore = GlobalTensor<float,Shape<1,1,1,ROWS,K>,
        Stride<16*MAX_K,16*MAX_K,16*MAX_K,MAX_K,1>>;
    using GProbability = GlobalTensor<bfloat16_t,Shape<1,1,1,ROWS,K>,
        Stride<16*MAX_K,16*MAX_K,16*MAX_K,MAX_K,1>>;

    Matrix input, temporary, expValues, normalized;
    DynamicMatrix inputValid(ROWS, physicalCapacity);
    DynamicMatrix temporaryValid(ROWS, physicalCapacity);
    DynamicMatrix expValuesValid(ROWS, physicalCapacity);
    Flat normalizedFlat, inputFlat;
    BFlat bf16Flat;
    BMatrix bf16Matrix;
    Column maxValue, sumValue;
    TASSIGN(input,0);
    TASSIGN(inputValid,0);
    TASSIGN(temporary,FLOAT_TILE_BYTES);
    TASSIGN(temporaryValid,FLOAT_TILE_BYTES);
    TASSIGN(expValues,2*FLOAT_TILE_BYTES);
    TASSIGN(expValuesValid,2*FLOAT_TILE_BYTES);
    TASSIGN(normalized,3*FLOAT_TILE_BYTES);
    TASSIGN(bf16Flat,4*FLOAT_TILE_BYTES);
    TASSIGN(maxValue,4*FLOAT_TILE_BYTES+BF16_TILE_BYTES);
    TASSIGN(sumValue,4*FLOAT_TILE_BYTES+BF16_TILE_BYTES+32);

    for (int stripe = 0; stripe < STRIPES; ++stripe) {
        GScore scoreTensor(scores + stripe * ROWS * MAX_K);
        GProbability probabilityTensor(
            probability + stripe * ROWS * MAX_K);
        TLOAD(input,scoreTensor);
        GScore maskTensor(quantizationMask + stripe * ROWS * MAX_K);
        TLOAD(temporary,maskTensor);
        set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
        wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
        // Preserve eager-compatible BF16 rounding before and after scaling.
        // Reuse the existing BF16 conversion scratch before probability output.
        TRESHAPE(inputFlat,input);
        TCVT(bf16Flat,inputFlat,RoundMode::CAST_RINT);pipe_barrier(PIPE_V);
        TCVT(inputFlat,bf16Flat,RoundMode::CAST_RINT);pipe_barrier(PIPE_V);
        TMULS(input,input,0.08838834764831845f);pipe_barrier(PIPE_V);
        TCVT(bf16Flat,inputFlat,RoundMode::CAST_RINT);pipe_barrier(PIPE_V);
        TCVT(inputFlat,bf16Flat,RoundMode::CAST_RINT);pipe_barrier(PIPE_V);
        TADD(input,input,temporary);pipe_barrier(PIPE_V);
        TROWMAX(maxValue,inputValid,temporaryValid);
        pipe_barrier(PIPE_V);
        TROWEXPANDSUB(expValues,input,maxValue);
        pipe_barrier(PIPE_V);
        TEXP(expValues,expValues);
        pipe_barrier(PIPE_V);
        if (physicalCapacity >= 128 && physicalCapacity < 512) {
            NativeOrderRowSumV9<ROWS,K>(
                sumValue,expValues,temporary,physicalCapacity);
        } else {
            TROWSUM(sumValue,expValuesValid,temporaryValid);
        }
        pipe_barrier(PIPE_V);
        TROWEXPANDDIV(normalized,expValues,sumValue);
        pipe_barrier(PIPE_V);
        TRESHAPE(normalizedFlat,normalized);
        TCVT(bf16Flat,normalizedFlat,RoundMode::CAST_RINT);
        TRESHAPE(bf16Matrix,bf16Flat);
        set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
        wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
        TSTORE(probabilityTensor,bf16Matrix);
        // Inference FP32 probability mirror intentionally absent.
        pipe_barrier(PIPE_ALL);
    }
}

/** Apply one global normalization, then cast normalized probability to BF16. */
AICORE inline void GlobalProbabilityV9(
    __gm__ float *scores, __gm__ bfloat16_t *probability,
    __gm__ float *globalMax, __gm__ float *globalSum, int diagonal)
{
    using Matrix = Tile<TileType::Vec,float,64,64,BLayout::RowMajor,64,64>;
    using Flat = Tile<TileType::Vec,float,1,4096,BLayout::RowMajor,1,4096>;
    using BFlat = Tile<TileType::Vec,bfloat16_t,1,4096,BLayout::RowMajor,1,4096>;
    using BMatrix = Tile<TileType::Vec,bfloat16_t,64,64,BLayout::RowMajor,64,64>;
    using Bits = Tile<TileType::Vec,uint8_t,1,512,BLayout::RowMajor,1,512>;
    using Scratch = Tile<TileType::Vec,uint8_t,1,32,BLayout::RowMajor,1,32>;
    using R = Tile<TileType::Vec,float,1,64,BLayout::RowMajor,1,64>;
    using C = Tile<TileType::Vec,float,64,1,BLayout::ColMajor,64,1>;

    Matrix scoreTile, masked, triangle, negative, expValues, normalized;
    Flat scoreFlat, maskedFlat, triangleFlat, negativeFlat, normalizedFlat;
    BFlat bf16Flat;
    BMatrix bf16Matrix;
    Bits bits;
    Scratch scratch;
    R maxRow, sumRow;
    C maxColumn, sumColumn;

    TASSIGN(scoreTile,0);
    TASSIGN(masked,16384);
    TASSIGN(triangle,32768);
    TASSIGN(negative,49152);
    TASSIGN(expValues,65536);
    TASSIGN(normalized,81920);
    TASSIGN(bf16Flat,98304);
    TASSIGN(bits,106496);
    TASSIGN(scratch,107008);
    TASSIGN(maxRow,107040);
    TASSIGN(sumRow,107296);

    using G = GlobalTensor<float,Shape<1,1,1,64,64>,Stride<4096,4096,4096,64,1>>;
    using GP = GlobalTensor<bfloat16_t,Shape<1,1,1,64,64>,Stride<131072,131072,131072,2048,1>>;
    using GR = GlobalTensor<float,Shape<1,1,1,1,64>,Stride<64,64,64,64,1>>;
    G scoreTensor(scores);
    GP probabilityTensor(probability);
    GR maxTensor(globalMax), sumTensor(globalSum);
    TLOAD(scoreTile,scoreTensor);
    TLOAD(maxRow,maxTensor);
    TLOAD(sumRow,sumTensor);
    set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);

    TTRI<Matrix,1>(triangle,diagonal);
    TEXPANDS(negative,-__builtin_inff());
    pipe_barrier(PIPE_V);
    TRESHAPE(scoreFlat,scoreTile);
    TRESHAPE(maskedFlat,masked);
    TRESHAPE(triangleFlat,triangle);
    TRESHAPE(negativeFlat,negative);
    TCMPS(bits,triangleFlat,1.0f,CmpMode::EQ);
    pipe_barrier(PIPE_V);
    TSEL(maskedFlat,bits,negativeFlat,scoreFlat,scratch);
    pipe_barrier(PIPE_V);
    TRESHAPE(maxColumn,maxRow);
    TRESHAPE(sumColumn,sumRow);
    TROWEXPANDSUB(expValues,masked,maxColumn);
    pipe_barrier(PIPE_V);
    TEXP(expValues,expValues);
    pipe_barrier(PIPE_V);
    TROWEXPANDDIV(normalized,expValues,sumColumn);
    pipe_barrier(PIPE_V);
    TRESHAPE(normalizedFlat,normalized);
    TCVT(bf16Flat,normalizedFlat,RoundMode::CAST_RINT);
    TRESHAPE(bf16Matrix,bf16Flat);
    set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
    wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
    TSTORE(probabilityTensor,bf16Matrix);
    pipe_barrier(PIPE_ALL);
}

/** Cast the one full-width PV result to BF16 exactly once. */
AICORE inline void CastPvV9(
    __gm__ float *fullOutput, __gm__ bfloat16_t *output)
{
    using M = Tile<TileType::Vec,float,16,128,BLayout::RowMajor,16,128>;
    using F = Tile<TileType::Vec,float,1,2048,BLayout::RowMajor,1,2048>;
    using B = Tile<TileType::Vec,bfloat16_t,1,2048,BLayout::RowMajor,1,2048>;
    using BM = Tile<TileType::Vec,bfloat16_t,16,128,BLayout::RowMajor,16,128>;
    M value;
    F valueFlat;
    B bf16Flat;
    BM bf16Matrix;
    TASSIGN(value,0);
    TASSIGN(bf16Flat,32768);
    using GM = GlobalTensor<float,Shape<1,1,1,16,128>,Stride<2048,2048,2048,128,1>>;
    using GB = GlobalTensor<bfloat16_t,Shape<1,1,1,16,128>,Stride<2048,2048,2048,128,1>>;
    GM fullTensor(fullOutput);
    GB outputTensor(output);
    TLOAD(value,fullTensor);
    set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    TRESHAPE(valueFlat,value);
    TCVT(bf16Flat,valueFlat,RoundMode::CAST_RINT);
    TRESHAPE(bf16Matrix,bf16Flat);
    set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
    wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
    TSTORE(outputTensor,bf16Matrix);
    pipe_barrier(PIPE_ALL);
}

template<int GROUP=4>
AICORE inline void CastPvGqaV13(
    __gm__ float *fullOutput, __gm__ bfloat16_t *output)
{
    using M = Tile<TileType::Vec,float,GROUP,128,BLayout::RowMajor,GROUP,128>;
    using F = Tile<TileType::Vec,float,1,GROUP*128,BLayout::RowMajor,1,GROUP*128>;
    using B = Tile<TileType::Vec,bfloat16_t,1,GROUP*128,BLayout::RowMajor,1,GROUP*128>;
    using BM = Tile<TileType::Vec,bfloat16_t,GROUP,128,BLayout::RowMajor,GROUP,128>;
    M value;
    F valueFlat;
    B bf16Flat;
    BM bf16Matrix;
    TASSIGN(value,0);
    TASSIGN(bf16Flat,32768);
    using GM = GlobalTensor<float,Shape<1,1,1,GROUP,128>,Stride<GROUP*128,GROUP*128,GROUP*128,128,1>>;
    using GB = GlobalTensor<bfloat16_t,Shape<1,1,1,GROUP,128>,Stride<GROUP*128,GROUP*128,GROUP*128,128,1>>;
    GM fullTensor(fullOutput);
    GB outputTensor(output);
    TLOAD(value,fullTensor);
    set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    TRESHAPE(valueFlat,value);
    TCVT(bf16Flat,valueFlat,RoundMode::CAST_RINT);
    TRESHAPE(bf16Matrix,bf16Flat);
    set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
    wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
    TSTORE(outputTensor,bf16Matrix);
    pipe_barrier(PIPE_ALL);
}

#endif
