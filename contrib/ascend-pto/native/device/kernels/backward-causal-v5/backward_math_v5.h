#pragma once
#ifndef __DAV_CUBE__
template <int K,int QUERY_ROWS=64>
AICORE inline void P5v3FullSoftmaxGradientV1(
    __gm__ float* probability_fp32,
    __gm__ float* grad_probability_and_score_fp32,
    __gm__ bfloat16_t* grad_score_bf16,
    uint32_t physical_capacity,
    float scale, __gm__ bfloat16_t* probability_bf16)
{
    constexpr int ROWS = K > 1024 ? 4 : 8;
    constexpr int STRIPES = QUERY_ROWS / ROWS;
    constexpr int FLOAT_TILE_BYTES = ROWS * K * sizeof(float);
    constexpr int BF16_TILE_BYTES = ROWS * K * sizeof(bfloat16_t);

    using Matrix = Tile<TileType::Vec, float, ROWS, K,
        BLayout::RowMajor, ROWS, K>;
    using DynamicMatrix = Tile<TileType::Vec, float, ROWS, K,
        BLayout::RowMajor, -1, -1>;
    using Flat = Tile<TileType::Vec, float, 1, ROWS * K,
        BLayout::RowMajor, 1, ROWS * K>;
    using BFlat = Tile<TileType::Vec, bfloat16_t, 1, ROWS * K,
        BLayout::RowMajor, 1, ROWS * K>;
    using BMatrix = Tile<TileType::Vec, bfloat16_t, ROWS, K,
        BLayout::RowMajor, ROWS, K>;
    using Column = Tile<TileType::Vec, float, 8, 1,
        BLayout::ColMajor, ROWS, 1>;
    using GFloat = GlobalTensor<float, Shape<1, 1, 1, ROWS, K>,
        Stride<64 * K,
               64 * K,
               64 * K,
               K, 1>>;
    using GBf16 = GlobalTensor<bfloat16_t, Shape<1, 1, 1, ROWS, K>,
        Stride<64 * K,
               64 * K,
               64 * K,
               K, 1>>;

    Matrix probability, grad_probability, product, temporary;
    DynamicMatrix product_valid(ROWS, physical_capacity);
    DynamicMatrix temporary_valid(ROWS, physical_capacity);
    Flat grad_flat;
    BFlat bf16_flat;
    BMatrix bf16_matrix;
    Column delta;
    TASSIGN(probability, 0);
    TASSIGN(grad_probability, FLOAT_TILE_BYTES);
    TASSIGN(product, 2 * FLOAT_TILE_BYTES);
    TASSIGN(product_valid, 2 * FLOAT_TILE_BYTES);
    TASSIGN(temporary, 3 * FLOAT_TILE_BYTES);
    TASSIGN(temporary_valid, 3 * FLOAT_TILE_BYTES);
    TASSIGN(bf16_flat, 4 * FLOAT_TILE_BYTES);
    TASSIGN(delta, 4 * FLOAT_TILE_BYTES + BF16_TILE_BYTES);

    for (int stripe = 0; stripe < STRIPES; ++stripe) {
        GFloat p_global(probability_fp32 + stripe * ROWS * K);
        GFloat dp_ds_global(
            grad_probability_and_score_fp32 + stripe * ROWS * K);
        GBf16 ds_bf16_global(
            grad_score_bf16 + stripe * ROWS * K);
        TLOAD(probability, p_global);
        TLOAD(grad_probability, dp_ds_global);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        // Preserve the BF16 dP rounding produced by native matmul backward.
        TRESHAPE(grad_flat,grad_probability);TCVT(bf16_flat,grad_flat,RoundMode::CAST_RINT);
        pipe_barrier(PIPE_V);TCVT(grad_flat,bf16_flat,RoundMode::CAST_RINT);pipe_barrier(PIPE_V);
        TMUL(product, probability, grad_probability);
        pipe_barrier(PIPE_V);
        if (physical_capacity >= 128 && physical_capacity < 512) {
            NativeOrderRowSumV9<ROWS, K>(
                delta, product, temporary, physical_capacity);
        } else {
            TROWSUM(delta, product_valid, temporary_valid);
        }
        pipe_barrier(PIPE_V);
        TROWEXPANDSUB(grad_probability, grad_probability, delta);
        pipe_barrier(PIPE_V);
        TMUL(grad_probability, probability, grad_probability);
        pipe_barrier(PIPE_V);
        // Native casts softmax input gradient to BF16 before scale backward.
        TRESHAPE(grad_flat,grad_probability);TCVT(bf16_flat,grad_flat,RoundMode::CAST_RINT);
        pipe_barrier(PIPE_V);TCVT(grad_flat,bf16_flat,RoundMode::CAST_RINT);pipe_barrier(PIPE_V);
        TMULS(grad_probability, grad_probability, scale);
        pipe_barrier(PIPE_V);
        TRESHAPE(grad_flat, grad_probability);
        TCVT(bf16_flat, grad_flat, RoundMode::CAST_RINT);
        TRESHAPE(bf16_matrix, bf16_flat);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        TSTORE(ds_bf16_global, bf16_matrix);
        pipe_barrier(PIPE_ALL);
        // dV uses the exact forward BF16 probability.
        TRESHAPE(grad_flat,probability);TCVT(bf16_flat,grad_flat,RoundMode::CAST_RINT);
        TRESHAPE(bf16_matrix,bf16_flat);set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
        GBf16 p16(probability_bf16+stripe*ROWS*K);TSTORE(p16,bf16_matrix);pipe_barrier(PIPE_ALL);

    }
}

#endif
#ifdef __DAV_CUBE__
AICORE inline void P5v3TransposeLeftAccumulateV1(
    __gm__ float* output,
    __gm__ uint8_t* workspace,
    __gm__ bfloat16_t* right,
    uint64_t source_offset,
    uint32_t batch,
    uint32_t kv_head,
    uint32_t key_block,
    uint32_t query_blocks,
    uint32_t sequence_stride, uint32_t group_index,uint32_t causal)
{
    constexpr int M = 64;
    constexpr int D = 64;
    constexpr int N = 128;
    using AGlobal = GlobalTensor<bfloat16_t, Shape<1, 1, 1, M, D>,
        Stride<-1,-1,-1,1,-1>, Layout::DN>;
    using BGlobal = GlobalTensor<bfloat16_t, Shape<1, 1, 1, D, N>,
        Stride<D * N, D * N, D * N, N, 1>>;
    using CGlobal = GlobalTensor<float, Shape<1, 1, 1, M, N>,
        Stride<M * N, M * N, M * N, N, 1>>;
    using AMat = Tile<TileType::Mat, bfloat16_t, M, D,
        BLayout::RowMajor, M, D, SLayout::ColMajor, 512>;
    using BMat = Tile<TileType::Mat, bfloat16_t, D, N,
        BLayout::ColMajor, D, N, SLayout::RowMajor, 512>;
    AMat a_matrix;
    BMat b_matrix;
    TileLeft<bfloat16_t, M, D, M, D> left;
    TileRight<bfloat16_t, D, N, D, N> right_tile;
    TileAcc<float, M, N, M, N> accumulator;
    TASSIGN(a_matrix, 0);
    TASSIGN(b_matrix, 8192);
    TASSIGN(left, 0);
    TASSIGN(right_tile, 0);
    TASSIGN(accumulator, 0);

    bool initialize = true;
    {
        const uint32_t group=group_index;
        const uint32_t query_head = kv_head * 4 + group;
        for (uint32_t query_block = causal?key_block:0; query_block < query_blocks; ++query_block) {
            const uint64_t main_block =
                (static_cast<uint64_t>(batch) * 32 + query_head) * query_blocks + query_block;
            auto* a_pointer = reinterpret_cast<__gm__ bfloat16_t*>(
                workspace + main_block * (uint64_t(64)*sequence_stride*4) + source_offset)
                + key_block * 64;
            auto* b_pointer = right +
                ((static_cast<uint64_t>(batch) * 32 + query_head) * sequence_stride
                 + query_block * 64) * 128;
            AGlobal a_global(a_pointer, {}, {M*sequence_stride,M*sequence_stride,M*sequence_stride,1,sequence_stride});
            BGlobal b_global(b_pointer);
            TLOAD(a_matrix, a_global);
            TLOAD(b_matrix, b_global);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            TEXTRACT(left, a_matrix, 0, 0);
            TEXTRACT(right_tile, b_matrix, 0, 0);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            if (initialize) {
                TMATMUL(accumulator, left, right_tile);
                initialize = false;
            } else {
                TMATMUL_ACC(accumulator, accumulator, left, right_tile);
            }
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        }
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    CGlobal output_global(output);
    TSTORE(output_global, accumulator);
    pipe_barrier(PIPE_ALL);
}

#endif

#ifndef __DAV_CUBE__
AICORE inline void ReduceGroupRoundedV1(__gm__ float* src,__gm__ bfloat16_t* dst){
 using M=Tile<TileType::Vec,float,64,128,BLayout::RowMajor,64,128>;
 using F=Tile<TileType::Vec,float,1,8192,BLayout::RowMajor,1,8192>;
 using B=Tile<TileType::Vec,bfloat16_t,1,8192,BLayout::RowMajor,1,8192>;
 using BM=Tile<TileType::Vec,bfloat16_t,64,128,BLayout::RowMajor,64,128>;
 using G=GlobalTensor<float,Shape<1,1,1,64,128>,Stride<8192,8192,8192,128,1>>;
 using GB=GlobalTensor<bfloat16_t,Shape<1,1,1,64,128>,Stride<8192,8192,8192,128,1>>;
 M raw,rounded,acc;F rawFlat,roundedFlat,accFlat;B bf;BM bm;
 TASSIGN(raw,0);TASSIGN(rounded,32768);TASSIGN(acc,65536);TASSIGN(bf,98304);
 for(int group=0;group<4;++group){G source(src+group*8192);TLOAD(raw,source);set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
 TRESHAPE(rawFlat,raw);TCVT(bf,rawFlat,RoundMode::CAST_RINT);pipe_barrier(PIPE_V);
 TRESHAPE(roundedFlat,rounded);TCVT(roundedFlat,bf,RoundMode::CAST_RINT);pipe_barrier(PIPE_V);
 if(group==0)TMOV(acc,rounded);else TADD(acc,acc,rounded);pipe_barrier(PIPE_ALL);}
 TRESHAPE(accFlat,acc);TCVT(bf,accFlat,RoundMode::CAST_RINT);TRESHAPE(bm,bf);
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);GB output(dst);TSTORE(output,bm);pipe_barrier(PIPE_ALL);
}
#endif
