#include "../../operator-long-v1/elementwise_qwen3.cpp"
#ifndef __DAV_CUBE__
template<bool Keys> AICORE inline void NormRope32(__gm__ bfloat16_t* x,__gm__ bfloat16_t* w,
    __gm__ bfloat16_t* grad,__gm__ bfloat16_t* out,float eps,__gm__ bfloat16_t* cos,__gm__ bfloat16_t* sin,bool shared) {
    constexpr int N=128,Rows=32;constexpr bool Back=false;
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
        TCOLEXPANDMUL(result,result,wfr);VB();
    } else {
        TCOLEXPANDMUL(fg,fg,wfr);VB();RoundBF(fg,bg);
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
        using SignMask=Tile<TileType::Vec,uint8_t,Rows,(N/8<32?32:N/8),BLayout::RowMajor,Rows,N/8>;
        SignMask negative;TASSIGN(negative,CB+4*SB);
        TABS(fw,fx);VB();TLOG(tmp,fw);VB();TEXP(tmp,tmp);VB();
        TCMPS(negative,fx,0.0f,CmpMode::LT);VB();TMULS(fg,tmp,-1.0f);VB();
        TSEL(tmp,negative,fg,tmp,scratch);VB();TMULS(tmp,tmp,2.0f);VB();
        TROWEXPANDMUL(tmp,tmp,dot_column);VB();TADD(result,result,tmp);VB();
    }
    TCVT(bo,result,RoundMode::CAST_RINT);VB();

    // Norm output bo stays at [24576,32768); other norm temporaries are now dead.
    using B8=Tile<TileType::Vec,bfloat16_t,8,128,BLayout::RowMajor,8,128>;
    using F8=Tile<TileType::Vec,float,8,128,BLayout::RowMajor,8,128>;
    using H8=Tile<TileType::Vec,float,8,64,BLayout::RowMajor,8,64>;
    using BR=Tile<TileType::Vec,bfloat16_t,1,128,BLayout::RowMajor,1,128>;
    using FR=Tile<TileType::Vec,float,1,128,BLayout::RowMajor,1,128>;
    using RG=GlobalTensor<bfloat16_t,Shape<1,1,1,1,128>,Stride<128,128,128,128,1>>;
    using OG=GlobalTensor<bfloat16_t,Shape<1,1,1,8,128>,Stride<1024,1024,1024,128,1>>;
    B8 norm8,prod1b,prod2b,out8;F8 input8,product1,rotated,product2;H8 left,right;BR cb,sb;FR cf,sf;
    TASSIGN(norm8,0);TASSIGN(out8,0);TASSIGN(prod1b,4096);TASSIGN(prod2b,6144);
    TASSIGN(cb,8192);TASSIGN(sb,8448);TASSIGN(input8,32768);TASSIGN(left,36864);TASSIGN(right,38912);
    TASSIGN(cf,40960);TASSIGN(sf,41472);TASSIGN(product1,45056);TASSIGN(rotated,49152);TASSIGN(product2,53248);
    for(uint32_t group=0;group<4;++group){
        RG cg(cos+(Keys&&!shared?group*128:0)),sg(sin+(Keys&&!shared?group*128:0));TLOAD(cb,cg);TLOAD(sb,sg);
        set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
        TEXTRACT(norm8,bo,group*8,0);VB();TCVT(input8,norm8,RoundMode::CAST_NONE);TCVT(cf,cb,RoundMode::CAST_NONE);TCVT(sf,sb,RoundMode::CAST_NONE);VB();
        TEXTRACT(left,input8,0,0);TEXTRACT(right,input8,0,64);VB();TMULS(right,right,-1.f);VB();
        TINSERT(rotated,right,0,0);TINSERT(rotated,left,0,64);VB();
        TCOLEXPANDMUL(product1,input8,cf);TCOLEXPANDMUL(product2,rotated,sf);VB();
        RoundBF(product1,prod1b);RoundBF(product2,prod2b);
        TADD(product1,product1,product2);VB();TCVT(out8,product1,RoundMode::CAST_RINT);VB();
        OG dst(out+group*1024);set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);TSTORE(dst,out8);pipe_barrier(PIPE_ALL);
    }

}
#endif

__global__ AICORE void QKNormRopeKernel(__gm__ uint64_t* ffts,__gm__ bfloat16_t* q,__gm__ bfloat16_t* k,
 __gm__ bfloat16_t* qw,__gm__ bfloat16_t* kw,__gm__ bfloat16_t* cos,__gm__ bfloat16_t* sin,__gm__ bfloat16_t* qo,__gm__ bfloat16_t* ko,float eps,uint32_t shared){
#ifndef __DAV_CUBE__
 set_atomic_none();set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
 for(uint32_t unit=get_block_idx()*2+get_subblockid();unit<5;unit+=get_block_num()*2){
  if(unit<4)NormRope32<false>(q+unit*4096,qw,nullptr,qo+unit*4096,eps,cos+(shared?0:unit*128),sin+(shared?0:unit*128),shared);
  else NormRope32<true>(k,kw,nullptr,ko,eps,cos,sin,shared);
 }
#endif
 Complete(ffts);
}
extern "C" int pto_qknorm_rope_b4(void* stream,void* q,void* k,void* qw,void* kw,void* cos,void* sin,void* qo,void* ko,float eps){
 if(!stream||!(eps>0)||eps>0.001f)return -79101;
 for(void* p:{q,k,qw,kw,cos,sin,qo,ko})if(!p||reinterpret_cast<uintptr_t>(p)%32)return -79102;
 uint64_t addr=0;uint32_t len=0;int rc=rtGetC2cCtrlAddr(&addr,&len);if(rc)return rc;if(!addr||!len)return -79103;
 QKNormRopeKernel<<<3,nullptr,stream>>>((uint64_t*)addr,(bfloat16_t*)q,(bfloat16_t*)k,(bfloat16_t*)qw,(bfloat16_t*)kw,(bfloat16_t*)cos,(bfloat16_t*)sin,(bfloat16_t*)qo,(bfloat16_t*)ko,eps,0);
 return int(rtPeekAtLastError(RT_THREAD_LEVEL));
}

extern "C" int pto_qknorm_rope_shared_b4(void* stream,void* q,void* k,void* qw,void* kw,void* cos,void* sin,void* qo,void* ko,float eps){
 if(!stream||!(eps>0)||eps>0.001f)return -79101;
 for(void* p:{q,k,qw,kw,cos,sin,qo,ko})if(!p||reinterpret_cast<uintptr_t>(p)%32)return -79102;
 uint64_t addr=0;uint32_t len=0;int rc=rtGetC2cCtrlAddr(&addr,&len);if(rc)return rc;if(!addr||!len)return -79103;
 QKNormRopeKernel<<<3,nullptr,stream>>>((uint64_t*)addr,(bfloat16_t*)q,(bfloat16_t*)k,(bfloat16_t*)qw,(bfloat16_t*)kw,(bfloat16_t*)cos,(bfloat16_t*)sin,(bfloat16_t*)qo,(bfloat16_t*)ko,eps,1);
 return int(rtPeekAtLastError(RT_THREAD_LEVEL));
}

#ifndef __DAV_CUBE__
template<int Heads> AICORE inline void NormRopeHead32(__gm__ bfloat16_t* x,__gm__ bfloat16_t* w,
    __gm__ bfloat16_t* grad,__gm__ bfloat16_t* out,float eps,__gm__ bfloat16_t* cos,__gm__ bfloat16_t* sin,bool shared,uint32_t row_start) {
    constexpr int N=128,Rows=32;constexpr bool Back=false;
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
        TCOLEXPANDMUL(result,result,wfr);VB();
    } else {
        TCOLEXPANDMUL(fg,fg,wfr);VB();RoundBF(fg,bg);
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
        using SignMask=Tile<TileType::Vec,uint8_t,Rows,(N/8<32?32:N/8),BLayout::RowMajor,Rows,N/8>;
        SignMask negative;TASSIGN(negative,CB+4*SB);
        TABS(fw,fx);VB();TLOG(tmp,fw);VB();TEXP(tmp,tmp);VB();
        TCMPS(negative,fx,0.0f,CmpMode::LT);VB();TMULS(fg,tmp,-1.0f);VB();
        TSEL(tmp,negative,fg,tmp,scratch);VB();TMULS(tmp,tmp,2.0f);VB();
        TROWEXPANDMUL(tmp,tmp,dot_column);VB();TADD(result,result,tmp);VB();
    }
    TCVT(bo,result,RoundMode::CAST_RINT);VB();

    // Norm output bo stays at [24576,32768); other norm temporaries are now dead.
    using B8=Tile<TileType::Vec,bfloat16_t,8,128,BLayout::RowMajor,8,128>;
    using F8=Tile<TileType::Vec,float,8,128,BLayout::RowMajor,8,128>;
    using H8=Tile<TileType::Vec,float,8,64,BLayout::RowMajor,8,64>;
    using BR=Tile<TileType::Vec,bfloat16_t,1,128,BLayout::RowMajor,1,128>;
    using FR=Tile<TileType::Vec,float,1,128,BLayout::RowMajor,1,128>;
    using RG=GlobalTensor<bfloat16_t,Shape<1,1,1,1,128>,Stride<128,128,128,128,1>>;
    using OG=GlobalTensor<bfloat16_t,Shape<1,1,1,8,128>,Stride<1024,1024,1024,128,1>>;
    B8 norm8,prod1b,prod2b,out8;F8 input8,product1,rotated,product2;H8 left,right;BR cb,sb;FR cf,sf;
    TASSIGN(norm8,0);TASSIGN(out8,0);TASSIGN(prod1b,4096);TASSIGN(prod2b,6144);
    TASSIGN(cb,8192);TASSIGN(sb,8448);TASSIGN(input8,32768);TASSIGN(left,36864);TASSIGN(right,38912);
    TASSIGN(cf,40960);TASSIGN(sf,41472);TASSIGN(product1,45056);TASSIGN(rotated,49152);TASSIGN(product2,53248);
    for(uint32_t group=0;group<4;++group){
        const uint32_t batch=shared?0:(row_start+group*8)/Heads;
        RG cg(cos+batch*128),sg(sin+batch*128);TLOAD(cb,cg);TLOAD(sb,sg);
        set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
        TEXTRACT(norm8,bo,group*8,0);VB();TCVT(input8,norm8,RoundMode::CAST_NONE);TCVT(cf,cb,RoundMode::CAST_NONE);TCVT(sf,sb,RoundMode::CAST_NONE);VB();
        TEXTRACT(left,input8,0,0);TEXTRACT(right,input8,0,64);VB();TMULS(right,right,-1.f);VB();
        TINSERT(rotated,right,0,0);TINSERT(rotated,left,0,64);VB();
        TCOLEXPANDMUL(product1,input8,cf);TCOLEXPANDMUL(product2,rotated,sf);VB();
        RoundBF(product1,prod1b);RoundBF(product2,prod2b);
        TADD(product1,product1,product2);VB();TCVT(out8,product1,RoundMode::CAST_RINT);VB();
        OG dst(out+group*1024);set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);TSTORE(dst,out8);pipe_barrier(PIPE_ALL);
    }

}
#endif

template<int Heads> __global__ AICORE void QKNormRopeHeadKernel(__gm__ uint64_t* ffts,__gm__ bfloat16_t* q,__gm__ bfloat16_t* k,
 __gm__ bfloat16_t* qw,__gm__ bfloat16_t* kw,__gm__ bfloat16_t* cos,__gm__ bfloat16_t* sin,__gm__ bfloat16_t* qo,__gm__ bfloat16_t* ko,float eps,uint32_t shared){
#ifndef __DAV_CUBE__
 static_assert(Heads==16||Heads==40,"verified head geometries only");
 set_atomic_none();set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
 constexpr uint32_t QT=4*Heads/32;
 for(uint32_t unit=get_block_idx()*2+get_subblockid();unit<QT+1;unit+=get_block_num()*2){
  if(unit<QT)NormRopeHead32<Heads>(q+unit*4096,qw,nullptr,qo+unit*4096,eps,cos,sin,shared,unit*32);
  else NormRopeHead32<8>(k,kw,nullptr,ko,eps,cos,sin,shared,0);
 }
#endif
 Complete(ffts);
}
template<int Heads> inline int LaunchQKNormHead(void* stream,void* q,void* k,void* qw,void* kw,void* cos,void* sin,void* qo,void* ko,float eps,uint32_t shared){
 if(!stream||!(eps>0)||eps>0.001f)return -79101;
 for(void* p:{q,k,qw,kw,cos,sin,qo,ko})if(!p||reinterpret_cast<uintptr_t>(p)%32)return -79102;
 uint64_t addr=0;uint32_t len=0;int rc=rtGetC2cCtrlAddr(&addr,&len);if(rc)return rc;if(!addr||!len)return -79103;
 constexpr uint32_t blocks=(4*Heads/32+2)/2;
 QKNormRopeHeadKernel<Heads><<<blocks,nullptr,stream>>>((uint64_t*)addr,(bfloat16_t*)q,(bfloat16_t*)k,(bfloat16_t*)qw,(bfloat16_t*)kw,(bfloat16_t*)cos,(bfloat16_t*)sin,(bfloat16_t*)qo,(bfloat16_t*)ko,eps,shared);
 return int(rtPeekAtLastError(RT_THREAD_LEVEL));
}
extern "C" int pto_qknorm_rope_h16_b4(void* stream,void* q,void* k,void* qw,void* kw,void* cos,void* sin,void* qo,void* ko,float eps){return LaunchQKNormHead<16>(stream,q,k,qw,kw,cos,sin,qo,ko,eps,0);}
extern "C" int pto_qknorm_rope_h16_shared_b4(void* stream,void* q,void* k,void* qw,void* kw,void* cos,void* sin,void* qo,void* ko,float eps){return LaunchQKNormHead<16>(stream,q,k,qw,kw,cos,sin,qo,ko,eps,1);}
extern "C" int pto_qknorm_rope_h40_b4(void* stream,void* q,void* k,void* qw,void* kw,void* cos,void* sin,void* qo,void* ko,float eps){return LaunchQKNormHead<40>(stream,q,k,qw,kw,cos,sin,qo,ko,eps,0);}
extern "C" int pto_qknorm_rope_h40_shared_b4(void* stream,void* q,void* k,void* qw,void* kw,void* cos,void* sin,void* qo,void* ko,float eps){return LaunchQKNormHead<40>(stream,q,k,qw,kw,cos,sin,qo,ko,eps,1);}
