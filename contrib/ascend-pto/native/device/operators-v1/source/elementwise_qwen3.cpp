// Independent Stage B PTO-ISA kernels. BF16 operation boundaries match Qwen3 eager math.
#include <pto/pto-inst.hpp>
#include "runtime/rt.h"
#include "runtime/config.h"
#include <cstdint>
#include <algorithm>
using namespace pto;

struct Args {
    uint64_t x, weight_or_up, grad, out, grad_second;
    uint32_t rows, width, operation, version;
    float epsilon;
    uint32_t reserved;
};
static_assert(sizeof(Args)==64,"stage B explicit ABI v1");
AICORE inline void Complete(__gm__ uint64_t* ffts) {
    set_ffts_base_addr(reinterpret_cast<uint64_t>(ffts));
#ifdef __DAV_CUBE__
    wait_flag_dev(0); ffts_cross_core_sync(PIPE_FIX,0x21|(1<<8));
#else
    ffts_cross_core_sync(PIPE_MTE3,0x21|(0<<8)); wait_flag_dev(1);
#endif
}
#ifndef __DAV_CUBE__
#define VB() pipe_barrier(PIPE_V)
template<class FT,class BT> AICORE inline void RoundBF(FT& f,BT& b) {
    TCVT(b,f,RoundMode::CAST_RINT); VB(); TCVT(f,b,RoundMode::CAST_NONE); VB();
}
template<bool Back,int N=4096> AICORE inline void SiluTile(__gm__ bfloat16_t* x,__gm__ bfloat16_t* up,
    __gm__ bfloat16_t* grad,__gm__ bfloat16_t* out,__gm__ bfloat16_t* dup) {
    constexpr int BF=2*N,FF=4*N;
    using FT=Tile<TileType::Vec,float,1,N,BLayout::RowMajor,1,N>;
    using BT=Tile<TileType::Vec,bfloat16_t,1,N,BLayout::RowMajor,1,N>;
    using GT=GlobalTensor<bfloat16_t,Shape<1,1,1,1,N>,Stride<N,N,N,N,1>>;
    BT bx,bu,bg,bo; FT fx,fu,fg,sig,act,tmp,one;
    TASSIGN(bx,0);TASSIGN(bu,BF);TASSIGN(bg,2*BF);TASSIGN(bo,3*BF);
    TASSIGN(fx,4*BF);TASSIGN(fu,4*BF+FF);TASSIGN(fg,4*BF+2*FF);TASSIGN(sig,4*BF+3*FF);
    TASSIGN(act,4*BF+4*FF);TASSIGN(tmp,4*BF+5*FF);TASSIGN(one,4*BF+6*FF);
    GT gx(x),gu(up),gg(grad),go(out),gdup(dup);
    TLOAD(bx,gx);TLOAD(bu,gu);if constexpr(Back) TLOAD(bg,gg);
    set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    TCVT(fx,bx,RoundMode::CAST_NONE);TCVT(fu,bu,RoundMode::CAST_NONE);
    if constexpr(Back) TCVT(fg,bg,RoundMode::CAST_NONE);VB();
    TMULS(sig,fx,-1.0f);VB();TEXP(sig,sig);VB();TADDS(sig,sig,1.0f);VB();
    TDIV(act,fx,sig);VB(); // native Swish divides x by the denominator before BF16 rounding
    if constexpr(Back) {TEXPANDS(one,1.0f);VB();TDIV(sig,one,sig);VB();}
    RoundBF(act,bo); // eager SiLU output has BF16 storage
    if constexpr(!Back) {
        TMUL(tmp,act,fu);VB();TCVT(bo,tmp,RoundMode::CAST_RINT);VB();
        set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);TSTORE(go,bo);
    } else {
        TMUL(tmp,fg,act);VB();TCVT(bo,tmp,RoundMode::CAST_RINT);VB();
        set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);TSTORE(gdup,bo);pipe_barrier(PIPE_ALL);
        TMUL(fg,fg,fu);VB();RoundBF(fg,bg); // multiply's input gradient rounds before SiLUBackward
        TSUB(tmp,one,sig);VB();TMUL(tmp,tmp,fx);VB();TADDS(tmp,tmp,1.0f);VB();
        TMUL(tmp,tmp,sig);VB();TMUL(tmp,tmp,fg);VB();TCVT(bo,tmp,RoundMode::CAST_RINT);VB();
        set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);TSTORE(go,bo);
    }
    pipe_barrier(PIPE_ALL);
}
// Half-fold corresponding lanes until one 64-lane vector remains.
// This order matches actual native FP32 mean on both saved real-input sets.
template<int Width> AICORE inline void HalfFold(uint64_t address) {
    using H=Tile<TileType::Vec,float,1,Width/2,BLayout::RowMajor,1,Width/2>;
    H low,high;TASSIGN(low,address);TASSIGN(high,address+Width/2*sizeof(float));
    TADD(low,low,high);VB();
    if constexpr(Width>128) HalfFold<Width/2>(address);
}
template<class ScalarTile> AICORE inline void StoreDiagnostic(ScalarTile& value,__gm__ bfloat16_t* out,int offset) {
    using SG=GlobalTensor<float,Shape<1,1,1,1,8>,Stride<8,8,8,8,1>>;
    SG target(reinterpret_cast<__gm__ float*>(out)+offset);
    set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);TSTORE(target,value);pipe_barrier(PIPE_ALL);
}
template<int N,int Rows,bool Back> AICORE inline void NormRow(__gm__ bfloat16_t* x,__gm__ bfloat16_t* w,
    __gm__ bfloat16_t* grad,__gm__ bfloat16_t* out,float eps) {
    constexpr int CS=(Rows<8?8:Rows),SB=CS*4;
    using C=Tile<TileType::Vec,float,CS,1,BLayout::ColMajor,Rows,1>;
    using FT=Tile<TileType::Vec,float,Rows,N,BLayout::RowMajor,Rows,N>;
    using BT=Tile<TileType::Vec,bfloat16_t,Rows,N,BLayout::RowMajor,Rows,N>;
    using GT=GlobalTensor<bfloat16_t,Shape<1,1,1,Rows,N>,Stride<Rows*N,Rows*N,Rows*N,N,1>>;
    using Scalar=Tile<TileType::Vec,float,1,CS,BLayout::RowMajor,1,Rows>;
    BT bx,bw,bg,bo;FT fx,fw,fg,tmp,scratch,result;Scalar sum,inv,one,dot;
    C sum_column,inv_column,dot_column;
    constexpr int BF=2*N*Rows,FF=4*N*Rows,CB=4*BF+6*FF;
    TASSIGN(bx,0);TASSIGN(bw,BF);TASSIGN(bg,2*BF);TASSIGN(bo,3*BF);
    TASSIGN(fx,4*BF);TASSIGN(fw,4*BF+FF);TASSIGN(fg,4*BF+2*FF);
    TASSIGN(tmp,4*BF+3*FF);TASSIGN(scratch,4*BF+4*FF);TASSIGN(result,4*BF+5*FF);
    TASSIGN(sum,CB);TASSIGN(inv,CB+SB);TASSIGN(one,CB+2*SB);TASSIGN(dot,CB+3*SB);
    TASSIGN(sum_column,CB);TASSIGN(inv_column,CB+SB);TASSIGN(dot_column,CB+3*SB);
    GT gx(x),gg(grad),go(out);
    using WeightRow=Tile<TileType::Vec,bfloat16_t,1,N,BLayout::RowMajor,1,N>;
    using WeightGlobal=GlobalTensor<bfloat16_t,Shape<1,1,1,1,N>,Stride<N,N,N,N,1>>;
    WeightGlobal gw(w);TLOAD(bx,gx);
    // A norm weight is shared by rows, not a Rows*N allocation.
    WeightRow wr;TASSIGN(wr,BF);TLOAD(wr,gw);
    using WeightFloatRow=Tile<TileType::Vec,float,1,N,BLayout::RowMajor,1,N>;
    WeightFloatRow wfr;TASSIGN(wfr,4*BF+FF);
    if constexpr(Back) TLOAD(bg,gg);
    set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    TCVT(fx,bx,RoundMode::CAST_NONE);TCVT(wfr,wr,RoundMode::CAST_NONE);
    if constexpr(Back) TCVT(fg,bg,RoundMode::CAST_NONE);VB();
    TMUL(tmp,fx,fx);VB();
    if constexpr(N==4096) {
        HalfFold<4096>(4*BF+3*FF);
        using Lanes=Tile<TileType::Vec,float,1,64,BLayout::RowMajor,1,64>;
        Lanes lanes,lane_scratch;TASSIGN(lanes,4*BF+3*FF);TASSIGN(lane_scratch,4*BF+4*FF);
        TROWSUM(sum_column,lanes,lane_scratch);VB();
    } else {TROWSUM(sum_column,tmp,scratch);VB();}
    TMULS(sum,sum,1.0f/N);VB();
#ifdef PTO_NORM_BACK_STATS
    if constexpr(Back) StoreDiagnostic(sum,out,0);
#endif
    #ifdef PTO_NORM_STATS
    if constexpr(!Back) {
        using SG=GlobalTensor<float,Shape<1,1,1,1,8>,Stride<8,8,8,8,1>>;
        SG mean_out(reinterpret_cast<__gm__ float*>(out));
        set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);TSTORE(mean_out,sum);pipe_barrier(PIPE_ALL);
    }
#endif
    TADDS(sum,sum,eps);VB();TSQRT(sum,sum);VB();TEXPANDS(one,1.0f);VB();TDIV(inv,one,sum);VB();
#ifdef PTO_NORM_BACK_STATS
    if constexpr(Back) StoreDiagnostic(inv,out,8);
#endif
#ifdef PTO_NORM_STATS
    if constexpr(!Back) {
        using SG=GlobalTensor<float,Shape<1,1,1,1,8>,Stride<8,8,8,8,1>>;
        SG inv_out(reinterpret_cast<__gm__ float*>(out)+8);
        set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);TSTORE(inv_out,inv);pipe_barrier(PIPE_ALL);return;
    }
#endif
    if constexpr(!Back) {
        TROWEXPANDMUL(result,fx,inv_column);VB();RoundBF(result,bo);
        if constexpr(N>=1536){
            // One contiguous TMUL per row replaces N/64 column-broadcast instructions.
            // This also avoids the column broadcast uint8 repeat-stride overflow.
            for(int r=0;r<Rows;++r){WeightFloatRow row;TASSIGN(row,4*BF+5*FF+r*N*sizeof(float));TMUL(row,row,wfr);VB();}
        }else{TCOLEXPANDMUL(result,result,wfr);VB();}
    } else {
        if constexpr(N>=1536){
            // One contiguous TMUL per row replaces N/64 column-broadcast instructions.
            // This also avoids the column broadcast uint8 repeat-stride overflow.
            for(int r=0;r<Rows;++r){WeightFloatRow row;TASSIGN(row,4*BF+2*FF+r*N*sizeof(float));TMUL(row,row,wfr);VB();}
        }else{TCOLEXPANDMUL(fg,fg,wfr);VB();}RoundBF(fg,bg);
        TMUL(tmp,fg,fx);VB();
        if constexpr(N==4096) {
            HalfFold<4096>(4*BF+3*FF);
            using Lanes=Tile<TileType::Vec,float,1,64,BLayout::RowMajor,1,64>;
            Lanes lanes,lane_scratch;TASSIGN(lanes,4*BF+3*FF);TASSIGN(lane_scratch,4*BF+4*FF);
            TROWSUM(dot_column,lanes,lane_scratch);VB();
        } else {TROWSUM(dot_column,tmp,scratch);VB();}
#ifdef PTO_NORM_BACK_STATS
        StoreDiagnostic(dot,out,16);
#endif
        // Preserve native autograd operation boundaries: rsqrt, mean, then square.
        TMUL(one,inv,inv);VB();TMUL(one,one,inv);VB();
#ifdef PTO_NORM_BACK_STATS
        StoreDiagnostic(one,out,24);
#endif
        TMULS(dot,dot,-0.5f);VB();TMUL(dot,dot,one);VB();TMULS(dot,dot,1.0f/N);VB();
#ifdef PTO_NORM_BACK_STATS
        StoreDiagnostic(dot,out,32);return;
#endif
        TROWEXPANDMUL(result,fg,inv_column);VB();
        // Native PowBackward computes pow(x,1), whose log/exp rounding is observable.
        // Preserve that boundary rather than algebraically replacing pow(x,1) with x.
        using SignMask=Tile<TileType::Vec,uint8_t,Rows,((N+255)/256*32),BLayout::RowMajor,Rows,N/8>;
        SignMask negative;TASSIGN(negative,CB+4*SB);
        TABS(fw,fx);VB();TLOG(tmp,fw);VB();TEXP(tmp,tmp);VB();
        TCMPS(negative,fx,0.0f,CmpMode::LT);VB();TMULS(fg,tmp,-1.0f);VB();
        TSEL(tmp,negative,fg,tmp,scratch);VB();TMULS(tmp,tmp,2.0f);VB();
        TROWEXPANDMUL(tmp,tmp,dot_column);VB();TADD(result,result,tmp);VB();
    }
    TCVT(bo,result,RoundMode::CAST_RINT);VB();
    set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);TSTORE(go,bo);pipe_barrier(PIPE_ALL);
}

// Two-row5120 specialization: BF16 staging plus four FP32 tiles,185728B total.
// Reuse only after the last reader; every original rounding boundary is retained.
template<int N,int Rows,bool Back> AICORE inline void NormCompact(__gm__ bfloat16_t* x,__gm__ bfloat16_t* w,
 __gm__ bfloat16_t* grad,__gm__ bfloat16_t* out,float eps){
 constexpr int CS=(Rows<8?8:Rows),SB=CS*4,BF=Rows*N*2,FF=Rows*N*4,CB=BF+4*FF;
 static_assert(CB+4*SB+Rows*((N+255)/256*32)<=188416,"PTO implicit scratch must stay free");
 using FT=Tile<TileType::Vec,float,Rows,N,BLayout::RowMajor,Rows,N>;
 using BT=Tile<TileType::Vec,bfloat16_t,Rows,N,BLayout::RowMajor,Rows,N>;
 using GT=GlobalTensor<bfloat16_t,Shape<1,1,1,Rows,N>,Stride<Rows*N,Rows*N,Rows*N,N,1>>;
 using C=Tile<TileType::Vec,float,CS,1,BLayout::ColMajor,Rows,1>;
 using Scalar=Tile<TileType::Vec,float,1,CS,BLayout::RowMajor,1,Rows>;
 using WR=Tile<TileType::Vec,bfloat16_t,1,N,BLayout::RowMajor,1,N>;
 using WF=Tile<TileType::Vec,float,1,N,BLayout::RowMajor,1,N>;
 using WG=GlobalTensor<bfloat16_t,Shape<1,1,1,1,N>,Stride<N,N,N,N,1>>;
 BT bf;FT fx,fg,tmp,result;Scalar sum,inv,one,dot;C sumc,invc,dotc;WR wr;WF wf;
 TASSIGN(bf,0);TASSIGN(fx,BF);TASSIGN(fg,BF+FF);TASSIGN(tmp,BF+2*FF);TASSIGN(result,BF+3*FF);
 TASSIGN(wr,BF+FF);TASSIGN(wf,BF+3*FF);
 TASSIGN(sum,CB);TASSIGN(inv,CB+SB);TASSIGN(one,CB+2*SB);TASSIGN(dot,CB+3*SB);
 TASSIGN(sumc,CB);TASSIGN(invc,CB+SB);TASSIGN(dotc,CB+3*SB);
 GT gx(x),gg(grad),go(out);WG gw(w);TLOAD(bf,gx);TLOAD(wr,gw);
 set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
 TCVT(fx,bf,RoundMode::CAST_NONE);VB();TMUL(tmp,fx,fx);VB();TROWSUM(sumc,tmp,result);VB();
 TMULS(sum,sum,1.0f/N);VB();TADDS(sum,sum,eps);VB();TSQRT(sum,sum);VB();TEXPANDS(one,1.0f);VB();TDIV(inv,one,sum);VB();
 // Row-sum scratch is dead; gradient staging has not yet replaced wr.
 TCVT(wf,wr,RoundMode::CAST_NONE);VB();
 if constexpr(!Back){
  TROWEXPANDMUL(fg,fx,invc);VB();RoundBF(fg,bf);// PTO column broadcast uses uint8 repeat stride: 5120/8 exceeds255.
  // A one-row view retains the original operation without overflowing that stride.
  for(int row=0;row<Rows;++row){WF gr;TASSIGN(gr,BF+FF+row*N*sizeof(float));TMUL(gr,gr,wf);VB();}TCVT(bf,fg,RoundMode::CAST_RINT);VB();
 }else{
  // The original input now lives in fx; wait for all vector reads before BF reuse.
  set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);TLOAD(bf,gg);
  set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);TCVT(fg,bf,RoundMode::CAST_NONE);VB();
  // PTO column broadcast uses uint8 repeat stride: 5120/8 exceeds255.
  // A one-row view retains the original operation without overflowing that stride.
  for(int row=0;row<Rows;++row){WF gr;TASSIGN(gr,BF+FF+row*N*sizeof(float));TMUL(gr,gr,wf);VB();}RoundBF(fg,bf);TMUL(tmp,fg,fx);VB();TROWSUM(dotc,tmp,result);VB();
  TMUL(one,inv,inv);VB();TMUL(one,one,inv);VB();TMULS(dot,dot,-0.5f);VB();TMUL(dot,dot,one);VB();TMULS(dot,dot,1.0f/N);VB();
  TROWEXPANDMUL(result,fg,invc);VB();
  using Mask=Tile<TileType::Vec,uint8_t,Rows,((N+255)/256*32),BLayout::RowMajor,Rows,N/8>;Mask negative;TASSIGN(negative,CB+4*SB);
  TABS(tmp,fx);VB();TLOG(tmp,tmp);VB();TEXP(tmp,tmp);VB();TCMPS(negative,fx,0.0f,CmpMode::LT);VB();TMULS(fg,tmp,-1.0f);VB();
  // fx has had its last reader; it becomes select scratch, leaving result intact.
  TSEL(tmp,negative,fg,tmp,fx);VB();TMULS(tmp,tmp,2.0f);VB();TROWEXPANDMUL(tmp,tmp,dotc);VB();TADD(result,result,tmp);VB();TCVT(bf,result,RoundMode::CAST_RINT);VB();
 }
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);TSTORE(go,bf);pipe_barrier(PIPE_ALL);
}


// Five FP32 tiles plus one BF16 tile:180224B. Input BF16 staging reuses
// the future sigmoid/activation slots only until conversion has completed.
template<bool Back> AICORE inline void SiluCompact8192(__gm__ bfloat16_t* x,__gm__ bfloat16_t* up,
 __gm__ bfloat16_t* grad,__gm__ bfloat16_t* out,__gm__ bfloat16_t* dup){
 constexpr int N=8192,BF=2*N,FF=4*N;
 static_assert(BF+5*FF<=188416,"implicit scratch must stay free");
 using FT=Tile<TileType::Vec,float,1,N,BLayout::RowMajor,1,N>;
 using BT=Tile<TileType::Vec,bfloat16_t,1,N,BLayout::RowMajor,1,N>;
 using GT=GlobalTensor<bfloat16_t,Shape<1,1,1,1,N>,Stride<N,N,N,N,1>>;
 BT bx,bu,bg,bo;FT fx,fu,fg,sig,act;
 TASSIGN(bo,0);TASSIGN(bg,0);TASSIGN(fx,BF);TASSIGN(fu,BF+FF);TASSIGN(fg,BF+2*FF);
 TASSIGN(sig,BF+3*FF);TASSIGN(act,BF+4*FF);TASSIGN(bx,BF+3*FF);TASSIGN(bu,BF+4*FF);
 GT gx(x),gu(up),gg(grad),go(out),gdup(dup);TLOAD(bx,gx);TLOAD(bu,gu);if constexpr(Back)TLOAD(bg,gg);
 set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
 TCVT(fx,bx,RoundMode::CAST_NONE);TCVT(fu,bu,RoundMode::CAST_NONE);if constexpr(Back)TCVT(fg,bg,RoundMode::CAST_NONE);VB();
 TMULS(sig,fx,-1.f);VB();TEXP(sig,sig);VB();TADDS(sig,sig,1.f);VB();TDIV(act,fx,sig);VB();RoundBF(act,bo);
 if constexpr(!Back){
  TMUL(fg,act,fu);VB();TCVT(bo,fg,RoundMode::CAST_RINT);VB();
  set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);TSTORE(go,bo);
 }else{
  // Save rounded grad*up before reusing the original grad slot for dup.
  TMUL(fu,fg,fu);VB();RoundBF(fu,bo);TMUL(fg,fg,act);VB();TCVT(bo,fg,RoundMode::CAST_RINT);VB();
  set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);TSTORE(gdup,bo);pipe_barrier(PIPE_ALL);
  TEXPANDS(act,1.f);VB();TDIV(sig,act,sig);VB();TSUB(fg,act,sig);VB();TMUL(fg,fg,fx);VB();TADDS(fg,fg,1.f);VB();
  TMUL(fg,fg,sig);VB();TMUL(fg,fg,fu);VB();TCVT(bo,fg,RoundMode::CAST_RINT);VB();
  set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);TSTORE(go,bo);
 }
 pipe_barrier(PIPE_ALL);
}

#endif

template<bool Back,int N=4096> __global__ AICORE void SiluKernel(__gm__ uint64_t* ffts,
    __gm__ bfloat16_t* x,__gm__ bfloat16_t* up,__gm__ bfloat16_t* grad,
    __gm__ bfloat16_t* out,__gm__ bfloat16_t* dup,uint32_t tiles,uint32_t blocks) {
#ifndef __DAV_CUBE__
    if(get_subblockid()<2) {
        set_atomic_none();set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
        for(uint32_t tile=get_block_idx()*2+get_subblockid();tile<tiles;tile+=blocks*2) {
            uint64_t offset=uint64_t(tile)*N;
            if constexpr(N==8192)SiluCompact8192<Back>(x+offset,up+offset,Back?grad+offset:grad,out+offset,Back?dup+offset:dup);
            else SiluTile<Back,N>(x+offset,up+offset,Back?grad+offset:grad,out+offset,Back?dup+offset:dup);
        }
    }
#endif
    Complete(ffts);
}
template<int N,int Rows,bool Back> __global__ AICORE void NormKernel(__gm__ uint64_t* ffts,
    __gm__ bfloat16_t* x,__gm__ bfloat16_t* weight,__gm__ bfloat16_t* grad,
    __gm__ bfloat16_t* out,uint32_t rows,uint32_t blocks,float eps) {
#ifndef __DAV_CUBE__
    if(get_subblockid()<2) {
        set_atomic_none();set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
        for(uint32_t row=get_block_idx()*2+get_subblockid();row<rows/Rows;row+=blocks*2) {
            uint64_t offset=uint64_t(row)*Rows*N;
            if constexpr((N==5120&&Rows==2)||(N==896&&Rows==8)||(N==1536&&Rows==4)||(N==2560&&Rows==4))NormCompact<N,Rows,Back>(x+offset,weight,Back?grad+offset:grad,out+offset,eps);
            else NormRow<N,Rows,Back>(x+offset,weight,Back?grad+offset:grad,out+offset,eps);
        }
    }
#endif
    Complete(ffts);
}
// Ordered separate kernel: both guard regions complete before math starts.
// No cross-block race between guard initialization and math writes.
__global__ AICORE void GuardInitKernel(__gm__ uint64_t* ffts,__gm__ bfloat16_t* out,
    __gm__ bfloat16_t* second,uint64_t elements,uint32_t count) {
#ifndef __DAV_CUBE__
    if(get_subblockid()==0&&get_block_idx()<count) {
        set_atomic_none();set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
        auto* ptr=get_block_idx()==0?out:second;
        using FT=Tile<TileType::Vec,float,1,32,BLayout::RowMajor,1,32>;
        using BT=Tile<TileType::Vec,bfloat16_t,1,32,BLayout::RowMajor,1,32>;
        using GT=GlobalTensor<bfloat16_t,Shape<1,1,1,1,32>,Stride<32,32,32,32,1>>;
        FT fh,ft;BT h,t;TASSIGN(fh,0);TASSIGN(ft,128);TASSIGN(h,256);TASSIGN(t,320);
        TEXPANDS(fh,19.0f);TEXPANDS(ft,-23.0f);pipe_barrier(PIPE_V);
        TCVT(h,fh,RoundMode::CAST_RINT);TCVT(t,ft,RoundMode::CAST_RINT);pipe_barrier(PIPE_V);
        set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
        GT head(ptr-32),tail(ptr+elements);TSTORE(head,h);TSTORE(tail,t);pipe_barrier(PIPE_ALL);
    }
#endif
    Complete(ffts);
}
extern "C" __attribute__((visibility("default"))) uint32_t pto_ordered_guard_init_v1(){return 1;}
extern "C" __attribute__((visibility("default"))) int pto_elementwise_v1(const Args* a,uint32_t bytes,void* stream) {
    if(!a||bytes!=sizeof(Args)||a->version!=1||a->reserved||!stream||!a->rows||a->rows>((a->operation<2&&a->width==128)?2097152u:98304u)||a->operation>3) return -76001;
    bool back=a->operation%2;bool norm=a->operation<2;
    if(norm?(a->width!=576&&a->width!=896&&a->width!=960&&a->width!=1536&&a->width!=128&&a->width!=1024&&a->width!=2048&&a->width!=2560&&a->width!=4096&&a->width!=5120):(a->width!=1536&&a->width!=2560&&a->width!=4864&&a->width!=8960&&a->width!=3072&&a->width!=6144&&a->width!=9728&&a->width!=12288&&a->width!=17408&&a->width!=25600)) return -76002;
    if(norm&&(!(a->epsilon>0)||a->epsilon>0.001f)) return -76003;
    for(auto ptr:{a->x,a->weight_or_up,a->out}) if(!ptr||ptr%32) return -76004;
    if(back&&(!a->grad||a->grad%32||(!norm&&(!a->grad_second||a->grad_second%32)))) return -76005;
    int status=rtPeekAtLastError(RT_THREAD_LEVEL);if(status)return status;
    uint64_t address=0;uint32_t length=0;status=rtGetC2cCtrlAddr(&address,&length);if(status)return status;if(!address||!length)return -76006;
    auto* ffts=reinterpret_cast<uint64_t*>(address);
    auto* x=reinterpret_cast<bfloat16_t*>(a->x);auto* w=reinterpret_cast<bfloat16_t*>(a->weight_or_up);
    auto* g=reinterpret_cast<bfloat16_t*>(a->grad);auto* out=reinterpret_cast<bfloat16_t*>(a->out);auto* second=reinterpret_cast<bfloat16_t*>(a->grad_second);
    GuardInitKernel<<<a->operation==3?2:1,nullptr,stream>>>(ffts,out,second,uint64_t(a->rows)*a->width,a->operation==3?2:1);
    status=rtPeekAtLastError(RT_THREAD_LEVEL);if(status)return status;
    uint32_t row_tile=(norm&&a->width==128)?(a->rows%32==0?32:(a->rows%8==0?8:1)):1;
    if(norm&&a->width==1024&&a->rows%2==0)row_tile=2;
    if(norm&&a->width==896&&a->rows%2==0)row_tile=2;
    if(norm&&a->width==896&&a->rows>=256&&a->rows%4==0)row_tile=4;
    if(norm&&a->width==576&&a->rows%2==0)row_tile=2;
    if(norm&&a->width==576&&a->rows%4==0)row_tile=4;
    if(norm&&a->width==960&&a->rows%2==0)row_tile=2;
    if(norm&&a->width==960&&a->rows%4==0)row_tile=4;
    if(norm&&a->width==1536&&a->rows%2==0)row_tile=2;
    if(norm&&a->width==5120&&a->rows>=256&&a->rows%2==0)row_tile=2;
    if(norm&&a->width==2560&&a->rows>=256&&a->rows%2==0)row_tile=2;
    if(norm&&a->width==896&&a->rows>=256&&a->rows%8==0)row_tile=8;
    if(norm&&a->width==1536&&a->rows>=256&&a->rows%4==0)row_tile=4;
    if(norm&&a->width==2560&&a->rows>=256&&a->rows%4==0)row_tile=4;
    // SiLU is elementwise over contiguous storage; tiles may span row boundaries.
    // Select only exact divisors: no masked tail or changed arithmetic is introduced.
    uint64_t silu_elements=uint64_t(a->rows)*a->width;
    uint32_t silu_tile=silu_elements%4096==0?4096:(silu_elements%2048==0?2048:(silu_elements%1024==0?1024:(silu_elements%512==0?512:256)));
    if(!norm&&a->rows>=256&&silu_elements%8192==0&&(a->width==4864||a->width==8960||a->width==9728||a->width==12288||a->width==17408))silu_tile=8192;
    uint32_t units=norm?a->rows/row_tile:uint32_t(silu_elements/silu_tile);uint32_t blocks=std::min((units+1)/2,uint32_t(20));
    if(a->operation==2&&silu_tile==8192) SiluKernel<false,8192><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,second,units,blocks);
    else if(a->operation==3&&silu_tile==8192) SiluKernel<true,8192><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,second,units,blocks);
    else if(a->operation==2&&silu_tile==256) SiluKernel<false,256><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,second,units,blocks);
    else if(a->operation==3&&silu_tile==256) SiluKernel<true,256><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,second,units,blocks);
    else if(a->operation==2&&silu_tile==512) SiluKernel<false,512><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,second,units,blocks);
    else if(a->operation==3&&silu_tile==512) SiluKernel<true,512><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,second,units,blocks);
    else if(a->operation==2&&silu_tile==1024) SiluKernel<false,1024><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,second,units,blocks);
    else if(a->operation==3&&silu_tile==1024) SiluKernel<true,1024><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,second,units,blocks);
    else if(a->operation==2&&silu_tile==2048) SiluKernel<false,2048><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,second,units,blocks);
    else if(a->operation==3&&silu_tile==2048) SiluKernel<true,2048><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,second,units,blocks);
    else if(a->operation==2&&silu_tile==4096) SiluKernel<false,4096><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,second,units,blocks);
    else if(a->operation==3&&silu_tile==4096) SiluKernel<true,4096><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,second,units,blocks);
    else if(a->width==128&&row_tile==32&&back) NormKernel<128,32,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==128&&row_tile==32) NormKernel<128,32,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==128&&row_tile==8&&back) NormKernel<128,8,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==128&&row_tile==8) NormKernel<128,8,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==128&&back) NormKernel<128,1,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==128) NormKernel<128,1,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==576&&row_tile==4&&back) NormKernel<576,4,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==576&&row_tile==4) NormKernel<576,4,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==576&&row_tile==2&&back) NormKernel<576,2,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==576&&row_tile==2) NormKernel<576,2,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==576&&back) NormKernel<576,1,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==576) NormKernel<576,1,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==896&&row_tile==8&&back) NormKernel<896,8,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==896&&row_tile==8) NormKernel<896,8,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==896&&row_tile==4&&back) NormKernel<896,4,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==896&&row_tile==4) NormKernel<896,4,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==896&&row_tile==2&&back) NormKernel<896,2,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==896&&row_tile==2) NormKernel<896,2,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==896&&back) NormKernel<896,1,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==896) NormKernel<896,1,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==960&&row_tile==4&&back) NormKernel<960,4,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==960&&row_tile==4) NormKernel<960,4,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==960&&row_tile==2&&back) NormKernel<960,2,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==960&&row_tile==2) NormKernel<960,2,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==960&&back) NormKernel<960,1,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==960) NormKernel<960,1,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==1536&&row_tile==4&&back) NormKernel<1536,4,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==1536&&row_tile==4) NormKernel<1536,4,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==1536&&row_tile==2&&back) NormKernel<1536,2,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==1536&&row_tile==2) NormKernel<1536,2,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==1536&&back) NormKernel<1536,1,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==1536) NormKernel<1536,1,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==1024&&row_tile==2&&back) NormKernel<1024,2,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==1024&&row_tile==2) NormKernel<1024,2,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==1024&&back) NormKernel<1024,1,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==1024) NormKernel<1024,1,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==2048&&back) NormKernel<2048,1,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==2048) NormKernel<2048,1,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==2560&&row_tile==4&&back) NormKernel<2560,4,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==2560&&row_tile==4) NormKernel<2560,4,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==2560&&row_tile==2&&back) NormKernel<2560,2,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==2560&&row_tile==2) NormKernel<2560,2,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==2560&&back) NormKernel<2560,1,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==2560) NormKernel<2560,1,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==5120&&row_tile==2&&back) NormKernel<5120,2,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==5120&&row_tile==2) NormKernel<5120,2,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==5120&&back) NormKernel<5120,1,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(a->width==5120) NormKernel<5120,1,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else if(back) NormKernel<4096,1,true><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    else NormKernel<4096,1,false><<<blocks,nullptr,stream>>>(ffts,x,w,g,out,a->rows,blocks,a->epsilon);
    return rtPeekAtLastError(RT_THREAD_LEVEL);
}

// Pack real per-allocation guards into one device buffer for a single D2H check.
__global__ AICORE void GuardCopyKernel(__gm__ uint64_t* ffts,__gm__ uint64_t* pointers,__gm__ bfloat16_t* output) {
#ifndef __DAV_CUBE__
    if(get_subblockid()==0) {
        set_atomic_none();set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
        uint32_t index=get_block_idx();
        auto* head=reinterpret_cast<__gm__ bfloat16_t*>(pointers[index*2]);
        auto* tail=reinterpret_cast<__gm__ bfloat16_t*>(pointers[index*2+1]);
        using T=Tile<TileType::Vec,bfloat16_t,1,32,BLayout::RowMajor,1,32>;
        using G=GlobalTensor<bfloat16_t,Shape<1,1,1,1,32>,Stride<32,32,32,32,1>>;
        T h,t;TASSIGN(h,0);TASSIGN(t,64);
        G hg(head),tg(tail),ho(output+index*64),to(output+index*64+32);
        TLOAD(h,hg);TLOAD(t,tg);
        set_flag(PIPE_MTE2,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_MTE3,EVENT_ID0);
        TSTORE(ho,h);TSTORE(to,t);pipe_barrier(PIPE_ALL);
    }
#endif
    Complete(ffts);
}
extern "C" __attribute__((visibility("default"))) int pto_guard_copy_v1(uint64_t pointers,uint64_t output,uint32_t count,void* stream) {
    if(!pointers||!output||pointers%32||output%32||!count||count>256||!stream)return -76101;
    int status=rtPeekAtLastError(RT_THREAD_LEVEL);if(status)return status;
    uint64_t address=0;uint32_t length=0;status=rtGetC2cCtrlAddr(&address,&length);if(status)return status;if(!address||!length)return -76102;
    GuardCopyKernel<<<count,nullptr,stream>>>(reinterpret_cast<uint64_t*>(address),reinterpret_cast<uint64_t*>(pointers),reinterpret_cast<bfloat16_t*>(output));
    return rtPeekAtLastError(RT_THREAD_LEVEL);
}

extern "C" __attribute__((visibility("default"))) uint32_t pto_guard_capacity_v1() { return 256; }
