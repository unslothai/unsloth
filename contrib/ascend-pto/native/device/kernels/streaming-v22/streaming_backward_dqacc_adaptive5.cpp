// UNQUALIFIED adaptive policy:5rotated partitions only B1/H16/paddedN>=4096; otherwise original3-partition mapping.
// UNBUILT research: up to5key partitions with per-head rotation2; compare against dqacc alone.
// Preserves fixed partition/GQA reduction order; larger workspace and new FP32 grouping require original gates.
// RESEARCH: persistent dQ L0C accumulator; floating-point grouping changes, gates unchanged.
// EXPERIMENTAL UNBUILT: overlap next QK/dP with current Vector gradient accumulation.
// Independent candidate; no numerical, runtime or performance qualification.
// Experimental deterministic linear-workspace backward. Compute QK/dP once per
// causal block, sharing P/dS across dQ/dK/dV. Not integrated or qualified yet.
#include "streaming_backward128.cpp"
#ifdef __DAV_CUBE__
template<int QROWS>
AICORE inline void PersistentDq(__gm__ float *output,
    __gm__ bfloat16_t *probability, __gm__ bfloat16_t *value,
    uint64_t keyBlocks, uint32_t columns, bool first, bool last)
{
    constexpr int M = QROWS, D = 64, N = 128;
    constexpr int MAX_K = 2048;
    using QGlobal = GlobalTensor<bfloat16_t, Shape<1,1,1,M,D>,
        Stride<-1,-1,-1,-1,1>>;
    using KGlobal = GlobalTensor<bfloat16_t, Shape<1,1,1,D,N>,
        Stride<D*N,D*N,D*N,N,1>>;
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
    TASSIGN(qm[1],QROWS*64*2);
    TASSIGN(km[0],2*QROWS*64*2);
    TASSIGN(km[1],2*QROWS*64*2+16384);
    TASSIGN(left[0],0);
    TASSIGN(left[1],QROWS*64*2);
    TASSIGN(right[0],0);
    TASSIGN(right[1],16384);
    TASSIGN(accum,65536);

    set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID0);
    set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID1);
    set_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);
    set_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
    for (uint64_t keyBlock = 0; keyBlock < keyBlocks; ++keyBlock) {
        const event_t slot = static_cast<event_t>(keyBlock & 1);
        QGlobal q(probability + keyBlock * D, {}, {M*columns,M*columns,M*columns,columns,1});
        KGlobal k(value + keyBlock * D * N);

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
        if (first && keyBlock == 0) {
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
    if(last)TSTORE(o,accum);
    pipe_barrier(PIPE_ALL);
}
#endif
constexpr uint64_t PART_SLOT=532480;
#ifndef __DAV_CUBE__
AICORE inline void SavePartial(__gm__ float* part,__gm__ float* prior,__gm__ float* dst,bool first){
 using F=Tile<TileType::Vec,float,1,8192,BLayout::RowMajor,1,8192>;
 using G=GlobalTensor<float,Shape<1,1,1,1,8192>,Stride<8192,8192,8192,8192,1>>;
 F x,y;TASSIGN(x,0);TASSIGN(y,32768);G gp(part),ga(prior),gd(dst);
 TLOAD(x,gp);if(!first)TLOAD(y,ga);
 set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
 if(!first){TADD(x,x,y);pipe_barrier(PIPE_V);}
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
 TSTORE(gd,x);pipe_barrier(PIPE_ALL);
}
AICORE inline void ZeroPartial(__gm__ float* dst){
 using F=Tile<TileType::Vec,float,1,8192,BLayout::RowMajor,1,8192>;
 using G=GlobalTensor<float,Shape<1,1,1,1,8192>,Stride<8192,8192,8192,8192,1>>;
 F z;TASSIGN(z,0);G gd(dst);TEXPANDS(z,0.f);
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
 TSTORE(gd,z);pipe_barrier(PIPE_ALL);
}
AICORE inline void ReducePartials(__gm__ float* first,uint64_t stride,uint32_t count,__gm__ bfloat16_t* dst){
 using F=Tile<TileType::Vec,float,1,8192,BLayout::RowMajor,1,8192>;
 using BF=Tile<TileType::Vec,bfloat16_t,1,8192,BLayout::RowMajor,1,8192>;
 using G=GlobalTensor<float,Shape<1,1,1,1,8192>,Stride<8192,8192,8192,8192,1>>;
 using GB=GlobalTensor<bfloat16_t,Shape<1,1,1,1,8192>,Stride<8192,8192,8192,8192,1>>;
 F acc,x;BF bf;TASSIGN(acc,0);TASSIGN(x,32768);TASSIGN(bf,65536);
 for(uint32_t i=0;i<count;++i){
  G gs(first+uint64_t(i)*stride);TLOAD(x,gs);
  set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
  if(i==0)TMOV(acc,x);else TADD(acc,acc,x);pipe_barrier(PIPE_V);
  set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
 }
 TCVT(bf,acc,RoundMode::CAST_RINT);GB gd(dst);
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
 TSTORE(gd,bf);pipe_barrier(PIPE_ALL);
}
#endif
__global__ AICORE void DqaccAdaptive5Backward(__gm__ uint64_t* ffts,__gm__ bfloat16_t* q,__gm__ bfloat16_t* k,
 __gm__ bfloat16_t* v,__gm__ bfloat16_t* out,__gm__ bfloat16_t* dy,__gm__ float* m,__gm__ float* l,
 __gm__ float* triangle,__gm__ uint8_t* scratch,__gm__ float* pq,__gm__ float* pk,__gm__ float* pv,
 uint32_t b,uint32_t h,uint32_t kvh,uint32_t n,uint32_t parts,uint32_t logical){
 set_atomic_none();set_mask_norm();set_ffts_base_addr(reinterpret_cast<uint64_t>(ffts));
#ifdef __DAV_CUBE__
 set_l1_3d_size(0);set_padding(0);
#else
 set_vector_mask(uint64_t(-1),uint64_t(-1));
#endif
 uint32_t nb=n/128,group=h/kvh;uint64_t qcount=uint64_t(b)*h*n*128;
 for(uint64_t work=get_block_idx();work<logical;work+=get_block_num()){
  uint32_t head=(work/parts)%h,split=(work%parts+(parts==5?2*head:0))%parts,batch=work/(parts*h),kv=head/group;
  auto* base=scratch+get_block_idx()*PART_SLOT;
  auto* score=reinterpret_cast<__gm__ float*>(base);auto* dp=score+16384;
  auto* p=reinterpret_cast<__gm__ bfloat16_t*>(base+131072);auto* ds=p+16384;
  auto* partq=reinterpret_cast<__gm__ float*>(base+196608);auto* partk=partq+16384;auto* partv=partk+16384;
  auto* accq=partv+16384;auto* delta=accq+16384;
  for(uint32_t qb=0;qb<nb;++qb){
   uint64_t qr=(uint64_t(batch)*h+head)*n+qb*128;
   auto* dqpart=pq+uint64_t(split)*qcount+qr*128;
   if(qb<split){
#ifndef __DAV_CUBE__
    ZeroPartial(dqpart+get_subblockid()*8192);
#endif
    continue;
   }
#ifndef __DAV_CUBE__
   uint32_t off=get_subblockid()*64;
   // Delta depends only on this query tile and is reused for its key partition.
   Delta(out+(qr+off)*128,dy+(qr+off)*128,delta+off);
#endif
   for(uint32_t kb=split;kb<=qb;kb+=parts){
    // Recompute consumes score/dP before it publishes P/dS with flag1.
    // Cube waits flag1 before gradient GEMMs, so the later lookahead may
    // reuse these GM buffers while Vector only touches gradient partials.
    auto* current_score=score;
    auto* current_dp=dp;
    uint64_t kr=(uint64_t(batch)*kvh+kv)*n+kb*128;
    uint64_t partial_krow=(uint64_t(batch)*h+head)*n+kb*128;
#ifdef __DAV_CUBE__
    if(kb==split){
     Qwen3Qk128<128>(current_score,q+qr*128,k+kr*128,128);
     Qwen3Qk128<128>(current_dp,dy+qr*128,v+kr*128,128);
    }
    ffts_cross_core_sync(PIPE_FIX,0x21|(0<<8));wait_flag_dev(1);
    PersistentDq<128>(dqpart,ds,k+kr*128,2,128,kb==split,kb+parts>qb);
    TransposeProduct(partk,ds,q+qr*128);TransposeProduct(partv,p,dy+qr*128);
    ffts_cross_core_sync(PIPE_FIX,0x21|(2<<8));
    if(kb+parts<=qb){
     uint64_t next_kr=(uint64_t(batch)*kvh+kv)*n+(kb+parts)*128;
     auto* next_score=score;
     auto* next_dp=dp;
     Qwen3Qk128<128>(next_score,q+qr*128,k+next_kr*128,128);
     Qwen3Qk128<128>(next_dp,dy+qr*128,v+next_kr*128,128);
    }
    wait_flag_dev(3);
#else
    wait_flag_dev(0);
    Recompute(current_score+off*128,current_dp+off*128,m+qr+off,l+qr+off,delta+off,triangle+off*128,p+off*128,ds+off*128,qb==kb);
    ffts_cross_core_sync(PIPE_MTE3,0x21|(1<<8));wait_flag_dev(2);
    // dQ accumulates in disjoint L0C[64,128)KiB and stores on the final key block.
    SavePartial(partk+off*128,pk+(partial_krow+off)*128,pk+(partial_krow+off)*128,qb==kb);
    SavePartial(partv+off*128,pv+(partial_krow+off)*128,pv+(partial_krow+off)*128,qb==kb);
    ffts_cross_core_sync(PIPE_MTE3,0x21|(3<<8));
#endif
   }
  }
  pipe_barrier(PIPE_ALL);
 }
}
__global__ AICORE void DqaccAdaptive5GradientReduce(__gm__ uint64_t* ffts,__gm__ float* pq,__gm__ float* pk,__gm__ float* pv,
 __gm__ bfloat16_t* dq,__gm__ bfloat16_t* dk,__gm__ bfloat16_t* dv,uint32_t b,uint32_t h,uint32_t kv,
 uint32_t n,uint32_t parts,uint32_t total_tiles){
 set_atomic_none();set_mask_norm();set_ffts_base_addr(reinterpret_cast<uint64_t>(ffts));
#ifndef __DAV_CUBE__
 set_vector_mask(uint64_t(-1),uint64_t(-1));
 uint32_t perhead=n/64,qtiles=b*h*perhead,ktiles=b*kv*perhead;uint64_t qcount=uint64_t(b)*h*n*128;
 for(uint32_t tile=get_block_idx()*2+get_subblockid();tile<total_tiles;tile+=get_block_num()*2){
  if(tile<qtiles){uint64_t offset=uint64_t(tile)*8192;ReducePartials(pq+offset,qcount,parts,dq+offset);}
  else{
   bool value=tile>=qtiles+ktiles;uint32_t local=tile-qtiles-(value?ktiles:0);
   uint32_t rowblock=local%perhead,head=(local/perhead)%kv,batch=local/(perhead*kv);
   uint64_t first=((uint64_t(batch)*h+head*(h/kv))*n+rowblock*64)*128;
   ReducePartials((value?pv:pk)+first,uint64_t(n)*128,h/kv,(value?dv:dk)+uint64_t(local)*8192);
  }
 }
#endif
 pipe_barrier(PIPE_ALL);
#ifdef __DAV_CUBE__
 wait_flag_dev(0);ffts_cross_core_sync(PIPE_FIX,0x21|(1<<8));
#else
 ffts_cross_core_sync(PIPE_MTE3,0x21|(0<<8));wait_flag_dev(1);
#endif
}
extern "C" uint64_t streaming_dqacc_adaptive5_workspace(uint32_t b,uint32_t h,uint32_t n){
 uint32_t parts=((b==1&&h==16&&n>=4096)?5:(n/128<3?n/128:3)),logical=b*h*parts,blocks=logical<20?logical:20;
 return blocks*PART_SLOT+uint64_t(b)*h*n*128*4*(parts+2);
}
extern "C" int streaming_backward_dqacc_adaptive5(void* stream,void* q,void* k,void* v,void* out,void* dy,void* m,void* l,void* triangle,
 void* dq,void* dk,void* dv,void* workspace,uint64_t bytes,uint32_t b,uint32_t h,uint32_t kv,uint32_t n){
 if(!stream||!q||!k||!v||!out||!dy||!m||!l||!triangle||!dq||!dk||!dv||!workspace)return -78301;
 if(!b||b>4||!kv||kv>8||!h||h>64||h%kv||!n||n%128||n>8192)return -78302;
 uint32_t group=h/kv;if(group!=2&&group!=4&&group!=5&&group!=8)return -78303;
 if(bytes<streaming_dqacc_adaptive5_workspace(b,h,n))return -78304;
 uint32_t parts=((b==1&&h==16&&n>=4096)?5:(n/128<3?n/128:3)),logical=b*h*parts,blocks=logical<20?logical:20;
 uint64_t addr=0;uint32_t len=0;auto st=rtGetC2cCtrlAddr(&addr,&len);if(st)return st;if(!addr||!len)return -78305;
 auto* scratch=reinterpret_cast<uint8_t*>(workspace);uint64_t qcount=uint64_t(b)*h*n*128;
 auto* pq=reinterpret_cast<float*>(scratch+blocks*PART_SLOT);auto* pk=pq+qcount*parts;auto* pv=pk+qcount;
 DqaccAdaptive5Backward<<<blocks,nullptr,stream>>>((uint64_t*)addr,(bfloat16_t*)q,(bfloat16_t*)k,(bfloat16_t*)v,(bfloat16_t*)out,(bfloat16_t*)dy,(float*)m,(float*)l,(float*)triangle,scratch,pq,pk,pv,b,h,kv,n,parts,logical);
 st=rtPeekAtLastError(RT_THREAD_LEVEL);if(st)return st;
 uint32_t tiles=b*(h+2*kv)*(n/64),rblocks=(tiles+1)/2;if(rblocks>20)rblocks=20;
 DqaccAdaptive5GradientReduce<<<rblocks,nullptr,stream>>>((uint64_t*)addr,pq,pk,pv,(bfloat16_t*)dq,(bfloat16_t*)dk,(bfloat16_t*)dv,b,h,kv,n,parts,tiles);
 return int(rtPeekAtLastError(RT_THREAD_LEVEL));
}
