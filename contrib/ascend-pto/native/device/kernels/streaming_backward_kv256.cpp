// UNQUALIFIED Q128/K256 backward; dQ partial accumulation returns to GM.
// Triangle contract: contiguous128x128 then two128x256 masks (diagonals1,129).
// Non256-aligned lengths use original adaptive5 implementation and mask prefix.
#include "streaming_backward_dqacc_adaptive5.cpp"
#include "streaming_forward_wide256_body.h"
constexpr uint64_t KV256_SLOT=722944;
#ifdef __DAV_CUBE__
AICORE inline void TransposeProduct256(__gm__ float* out,__gm__ bfloat16_t* a,__gm__ bfloat16_t* b){
 using AG=GlobalTensor<bfloat16_t,Shape<1,1,1,256,128>,Stride<32768,32768,32768,1,256>,Layout::DN>;
 using BG=GlobalTensor<bfloat16_t,Shape<1,1,1,128,128>,Stride<16384,16384,16384,128,1>>;
 using OG=GlobalTensor<float,Shape<1,1,1,256,128>,Stride<32768,32768,32768,128,1>>;
 using AM=Tile<TileType::Mat,bfloat16_t,256,128,BLayout::RowMajor,256,128,SLayout::ColMajor,512>;
 using BM=Tile<TileType::Mat,bfloat16_t,128,128,BLayout::ColMajor,128,128,SLayout::RowMajor,512>;
 AM am;BM bm;TileLeft<bfloat16_t,256,128,256,128> left;TileRight<bfloat16_t,128,128,128,128> right;TileAcc<float,256,128,256,128> acc;
 TASSIGN(am,0);TASSIGN(bm,65536);TASSIGN(left,0);TASSIGN(right,0);TASSIGN(acc,0);
 AG ag(a);BG bg(b);OG og(out);TLOAD(am,ag);TLOAD(bm,bg);
 set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID0);
 TEXTRACT(left,am,0,0);TEXTRACT(right,bm,0,0);
 set_flag(PIPE_MTE1,PIPE_M,EVENT_ID0);wait_flag(PIPE_MTE1,PIPE_M,EVENT_ID0);
 TMATMUL(acc,left,right);set_flag(PIPE_M,PIPE_FIX,EVENT_ID0);wait_flag(PIPE_M,PIPE_FIX,EVENT_ID0);
 TSTORE(og,acc);pipe_barrier(PIPE_ALL);
}
#else
AICORE inline void Recompute256(__gm__ float* scores,__gm__ float* dp,__gm__ float* m,__gm__ float* l,
 __gm__ float* delta,__gm__ float* triangle,__gm__ bfloat16_t* p,__gm__ bfloat16_t* ds,bool diagonal){
 using M=Tile<TileType::Vec,float,64,256,BLayout::RowMajor,64,256>;
 using F=Tile<TileType::Vec,float,1,16384,BLayout::RowMajor,1,16384>;
 using BF=Tile<TileType::Vec,bfloat16_t,1,16384,BLayout::RowMajor,1,16384>;
 using BM=Tile<TileType::Vec,bfloat16_t,64,256,BLayout::RowMajor,64,256>;
 using R=Tile<TileType::Vec,float,1,64,BLayout::RowMajor,1,64>;
 using C=Tile<TileType::Vec,float,64,1,BLayout::ColMajor,64,1>;
 using G=GlobalTensor<float,Shape<1,1,1,64,256>,Stride<16384,16384,16384,256,1>>;
 using GR=GlobalTensor<float,Shape<1,1,1,1,64>,Stride<64,64,64,64,1>>;
 using GB=GlobalTensor<bfloat16_t,Shape<1,1,1,64,256>,Stride<16384,16384,16384,256,1>>;
 M s,d,t;R mr,lr,dr;C mc,lc,dc;F sf,df;BF pb,db;BM pm,dm;
 TASSIGN(s,0);TASSIGN(d,65536);TASSIGN(t,131072);TASSIGN(mr,131072);TASSIGN(lr,131328);TASSIGN(dr,131584);TASSIGN(pb,131072);TASSIGN(db,163840);
 G gs(scores),gd(dp),gt(triangle);GR gm(m),gl(l),gdelta(delta);GB gp(p),gds(ds);
 TLOAD(s,gs);TLOAD(d,gd);if(diagonal)TLOAD(t,gt);
 set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
 TMULS(s,s,0.08838834764831845f);pipe_barrier(PIPE_V);if(diagonal){TADD(s,s,t);pipe_barrier(PIPE_V);}
 // Mask is dead before statistics reuse its UB range. BF16 outputs reuse it only after all row operations.
 set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
 TLOAD(mr,gm);TLOAD(lr,gl);TLOAD(dr,gdelta);
 set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
 TRESHAPE(mc,mr);TRESHAPE(lc,lr);TRESHAPE(dc,dr);
 TROWEXPANDSUB(s,s,mc);pipe_barrier(PIPE_V);TEXP(s,s);pipe_barrier(PIPE_V);TROWEXPANDDIV(s,s,lc);pipe_barrier(PIPE_V);
 TROWEXPANDSUB(d,d,dc);pipe_barrier(PIPE_V);TMUL(d,d,s);pipe_barrier(PIPE_V);TMULS(d,d,0.08838834764831845f);pipe_barrier(PIPE_V);
 TRESHAPE(sf,s);TRESHAPE(df,d);TCVT(pb,sf,RoundMode::CAST_RINT);TCVT(db,df,RoundMode::CAST_RINT);TRESHAPE(pm,pb);TRESHAPE(dm,db);
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);TSTORE(gp,pm);TSTORE(gds,dm);pipe_barrier(PIPE_ALL);
}
#endif
__global__ AICORE void Kv256Backward(__gm__ uint64_t* ffts,__gm__ bfloat16_t* q,__gm__ bfloat16_t* k,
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
  auto* base=scratch+get_block_idx()*KV256_SLOT;
  auto* score=reinterpret_cast<__gm__ float*>(base);auto* dp=reinterpret_cast<__gm__ float*>(base+131072);
  auto* p=reinterpret_cast<__gm__ bfloat16_t*>(base+262144);auto* ds=reinterpret_cast<__gm__ bfloat16_t*>(base+327680);
  auto* partq=reinterpret_cast<__gm__ float*>(base+393216);auto* partk=reinterpret_cast<__gm__ float*>(base+458752);
  auto* partv=reinterpret_cast<__gm__ float*>(base+589824);auto* delta=reinterpret_cast<__gm__ float*>(base+720896);
  for(uint32_t qb=0;qb<nb;++qb){
   uint64_t qr=(uint64_t(batch)*h+head)*n+qb*128;
   auto* dqpart=pq+uint64_t(split)*qcount+qr*128;
   if(qb<2*split){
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
   for(uint32_t kb=split;kb<=qb/2;kb+=parts){
    // Recompute consumes score/dP before it publishes P/dS with flag1.
    // Cube waits flag1 before gradient GEMMs, so the later lookahead may
    // reuse these GM buffers while Vector only touches gradient partials.
    auto* current_score=score;
    auto* current_dp=dp;
    uint64_t kr=(uint64_t(batch)*kvh+kv)*n+kb*256;
    uint64_t partial_krow=(uint64_t(batch)*h+head)*n+kb*256;
#ifdef __DAV_CUBE__
    if(kb==split){
     Qwen3QkWide256(current_score,q+qr*128,k+kr*128,256);
     Qwen3QkWide256(current_dp,dy+qr*128,v+kr*128,256);
    }
    ffts_cross_core_sync(PIPE_FIX,0x21|(0<<8));wait_flag_dev(1);
    Qwen3PvFullV9<128>(partq,ds,k+kr*128,4,256);
    TransposeProduct256(partk,ds,q+qr*128);TransposeProduct256(partv,p,dy+qr*128);
    ffts_cross_core_sync(PIPE_FIX,0x21|(2<<8));
    if(kb+parts<=qb/2){
     uint64_t next_kr=(uint64_t(batch)*kvh+kv)*n+(kb+parts)*256;
     auto* next_score=score;
     auto* next_dp=dp;
     Qwen3QkWide256(next_score,q+qr*128,k+next_kr*128,256);
     Qwen3QkWide256(next_dp,dy+qr*128,v+next_kr*128,256);
    }
    wait_flag_dev(3);
#else
    wait_flag_dev(0);
    Recompute256(current_score+off*256,current_dp+off*256,m+qr+off,l+qr+off,delta+off,triangle+16384+(qb%2)*32768+off*256,p+off*256,ds+off*256,qb/2==kb);
    ffts_cross_core_sync(PIPE_MTE3,0x21|(1<<8));wait_flag_dev(2);
    SavePartial(partq+off*128,dqpart+off*128,dqpart+off*128,kb==split);
    for(uint32_t i=0;i<2;++i){
     uint32_t offset=(get_subblockid()*128+i*64)*128;
     SavePartial(partk+offset,pk+partial_krow*128+offset,pk+partial_krow*128+offset,qb==2*kb);
     SavePartial(partv+offset,pv+partial_krow*128+offset,pv+partial_krow*128+offset,qb==2*kb);
    }
    ffts_cross_core_sync(PIPE_MTE3,0x21|(3<<8));
#endif
   }
  }
  pipe_barrier(PIPE_ALL);
 }
}
extern "C" uint64_t streaming_kv256_workspace(uint32_t b,uint32_t h,uint32_t n){
 if(n%256)return streaming_dqacc_adaptive5_workspace(b,h,n);
 uint32_t parts=((b==1&&h==16&&n>=4096)?5:(n/256<3?n/256:3)),logical=b*h*parts,blocks=logical<20?logical:20;
 return blocks*KV256_SLOT+uint64_t(b)*h*n*128*4*(parts+2);
}
extern "C" int streaming_backward_kv256(void* stream,void* q,void* k,void* v,void* out,void* dy,void* m,void* l,void* triangle,
 void* dq,void* dk,void* dv,void* workspace,uint64_t bytes,uint32_t b,uint32_t h,uint32_t kv,uint32_t n){
 if(!stream||!q||!k||!v||!out||!dy||!m||!l||!triangle||!dq||!dk||!dv||!workspace)return -78301;
 if(!b||b>4||!kv||kv>8||!h||h>64||h%kv||!n||n%128||n>8192)return -78302;
 uint32_t group=h/kv;if(group!=2&&group!=4&&group!=5&&group!=8)return -78303;
 if(n%256)return streaming_backward_dqacc_adaptive5(stream,q,k,v,out,dy,m,l,triangle,dq,dk,dv,workspace,bytes,b,h,kv,n);
 if(bytes<streaming_kv256_workspace(b,h,n))return -78304;
 uint32_t parts=((b==1&&h==16&&n>=4096)?5:(n/256<3?n/256:3)),logical=b*h*parts,blocks=logical<20?logical:20;
 uint64_t addr=0;uint32_t len=0;auto st=rtGetC2cCtrlAddr(&addr,&len);if(st)return st;if(!addr||!len)return -78305;
 auto* scratch=reinterpret_cast<uint8_t*>(workspace);uint64_t qcount=uint64_t(b)*h*n*128;
 auto* pq=reinterpret_cast<float*>(scratch+blocks*KV256_SLOT);auto* pk=pq+qcount*parts;auto* pv=pk+qcount;
 Kv256Backward<<<blocks,nullptr,stream>>>((uint64_t*)addr,(bfloat16_t*)q,(bfloat16_t*)k,(bfloat16_t*)v,(bfloat16_t*)out,(bfloat16_t*)dy,(float*)m,(float*)l,(float*)triangle,scratch,pq,pk,pv,b,h,kv,n,parts,logical);
 st=rtPeekAtLastError(RT_THREAD_LEVEL);if(st)return st;
 uint32_t tiles=b*(h+2*kv)*(n/64),rblocks=(tiles+1)/2;if(rblocks>20)rblocks=20;
 DqaccAdaptive5GradientReduce<<<rblocks,nullptr,stream>>>((uint64_t*)addr,pq,pk,pv,(bfloat16_t*)dq,(bfloat16_t*)dk,(bfloat16_t*)dv,b,h,kv,n,parts,tiles);
 return int(rtPeekAtLastError(RT_THREAD_LEVEL));
}
