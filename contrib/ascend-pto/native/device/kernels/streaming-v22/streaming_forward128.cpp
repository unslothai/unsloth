// Experimental bounded-workspace online attention. 128x128 experiment. Initial admission: aligned,
// unpadded BF16 BHSD, D128. Not wired into the training entry until qualified.
#include <pto/pto-inst.hpp>
#include "runtime/rt.h"
#include "runtime/config.h"
#include "../attention-key128-v5/attention_math_v3.h"
using namespace pto;
constexpr uint64_t SLOT_BYTES=231424;
#ifndef __DAV_CUBE__
AICORE inline void Online(__gm__ float* scores,__gm__ bfloat16_t* probs,
 __gm__ float* m,__gm__ float* l,__gm__ float* alpha,
 __gm__ float* triangle,bool first,bool diagonal){
 using M=Tile<TileType::Vec,float,64,128,BLayout::RowMajor,64,128>;
 using F=Tile<TileType::Vec,float,1,8192,BLayout::RowMajor,1,8192>;
 using BF=Tile<TileType::Vec,bfloat16_t,1,8192,BLayout::RowMajor,1,8192>;
 using BM=Tile<TileType::Vec,bfloat16_t,64,128,BLayout::RowMajor,64,128>;
 using R=Tile<TileType::Vec,float,1,64,BLayout::RowMajor,1,64>;
 using C=Tile<TileType::Vec,float,64,1,BLayout::ColMajor,64,1>;
 using G=GlobalTensor<float,Shape<1,1,1,64,128>,Stride<8192,8192,8192,128,1>>;
 using GR=GlobalTensor<float,Shape<1,1,1,1,64>,Stride<64,64,64,64,1>>;
 using GB=GlobalTensor<bfloat16_t,Shape<1,1,1,64,128>,Stride<8192,8192,8192,128,1>>;
 M x,mask,p,tmp;R mr,lr,nr,ar,sr,work;C nc,sc;F pf;BF bf;BM bm;
 TASSIGN(x,0);TASSIGN(mask,32768);TASSIGN(p,65536);TASSIGN(tmp,98304);
 TASSIGN(mr,131072);TASSIGN(lr,131328);TASSIGN(nr,131584);TASSIGN(ar,131840);TASSIGN(sr,132096);TASSIGN(work,132352);TASSIGN(bf,132608);
 G gx(scores);GR gm(m),gl(l),ga(alpha);GB gp(probs);
 TLOAD(x,gx);if(diagonal){G gt(triangle);TLOAD(mask,gt);}
 if(!first){TLOAD(mr,gm);TLOAD(lr,gl);}
 set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
 if(first){TEXPANDS(mr,-1.e30f);TEXPANDS(lr,0.f);}
 TMULS(x,x,0.08838834764831845f);pipe_barrier(PIPE_V);
 if(diagonal){TADD(x,x,mask);pipe_barrier(PIPE_V);}
 TRESHAPE(nc,nr);TROWMAX(nc,x,tmp);pipe_barrier(PIPE_V);
 TMAX(nr,nr,mr);pipe_barrier(PIPE_V);
 TSUB(ar,mr,nr);pipe_barrier(PIPE_V);TEXP(ar,ar);pipe_barrier(PIPE_V);
 TROWEXPANDSUB(p,x,nc);pipe_barrier(PIPE_V);TEXP(p,p);pipe_barrier(PIPE_V);
 TRESHAPE(sc,sr);TROWSUM(sc,p,tmp);pipe_barrier(PIPE_V);
 TMUL(work,lr,ar);pipe_barrier(PIPE_V);TADD(lr,work,sr);pipe_barrier(PIPE_V);
 TRESHAPE(pf,p);TCVT(bf,pf,RoundMode::CAST_RINT);TRESHAPE(bm,bf);
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
 TSTORE(gp,bm);TSTORE(gm,nr);TSTORE(gl,lr);TSTORE(ga,ar);pipe_barrier(PIPE_ALL);
}
AICORE inline void Update(__gm__ float* pv,__gm__ float* acc,__gm__ float* alpha,
 __gm__ float* l,__gm__ float* m,__gm__ bfloat16_t* out,
 __gm__ float* saved_m,__gm__ float* saved_l,bool first,bool last){
 using M=Tile<TileType::Vec,float,64,128,BLayout::RowMajor,64,128>;
 using R=Tile<TileType::Vec,float,1,64,BLayout::RowMajor,1,64>;
 using C=Tile<TileType::Vec,float,64,1,BLayout::ColMajor,64,1>;
 using F=Tile<TileType::Vec,float,1,8192,BLayout::RowMajor,1,8192>;
 using BF=Tile<TileType::Vec,bfloat16_t,1,8192,BLayout::RowMajor,1,8192>;
 using BM=Tile<TileType::Vec,bfloat16_t,64,128,BLayout::RowMajor,64,128>;
 using G=GlobalTensor<float,Shape<1,1,1,64,128>,Stride<8192,8192,8192,128,1>>;
 using GR=GlobalTensor<float,Shape<1,1,1,1,64>,Stride<64,64,64,64,1>>;
 using GB=GlobalTensor<bfloat16_t,Shape<1,1,1,64,128>,Stride<8192,8192,8192,128,1>>;
 M x,y;R ar,lr,mr;C ac,lc;F yf;BF bf;BM bm;
 TASSIGN(x,0);TASSIGN(y,32768);TASSIGN(ar,65536);TASSIGN(lr,65792);TASSIGN(mr,66048);TASSIGN(bf,66304);
 G gx(pv),gy(acc);GR ga(alpha),gl(l),gm(m),gsm(saved_m),gsl(saved_l);GB go(out);
 TLOAD(x,gx);TLOAD(ar,ga);if(!first)TLOAD(y,gy);if(last){TLOAD(lr,gl);TLOAD(mr,gm);}
 set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
 if(first){TEXPANDS(y,0.f);pipe_barrier(PIPE_V);}
 TRESHAPE(ac,ar);TROWEXPANDMUL(y,y,ac);pipe_barrier(PIPE_V);TADD(y,y,x);pipe_barrier(PIPE_V);
 if(last){TRESHAPE(lc,lr);TROWEXPANDDIV(y,y,lc);pipe_barrier(PIPE_V);TRESHAPE(yf,y);TCVT(bf,yf,RoundMode::CAST_RINT);TRESHAPE(bm,bf);}
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
 if(last){TSTORE(go,bm);TSTORE(gsm,mr);TSTORE(gsl,lr);}else TSTORE(gy,y);
 pipe_barrier(PIPE_ALL);
}
#endif
__global__ AICORE void StreamingForward(__gm__ uint64_t* ffts,__gm__ bfloat16_t* q,
 __gm__ bfloat16_t* k,__gm__ bfloat16_t* v,__gm__ bfloat16_t* out,
 __gm__ float* saved_m,__gm__ float* saved_l,__gm__ float* triangle,
 __gm__ uint8_t* workspace,uint32_t n,uint32_t h,uint32_t kvh,uint32_t logical){
 set_atomic_none();set_mask_norm();
#ifdef __DAV_CUBE__
 set_l1_3d_size(0);set_padding(0);
#else
 set_vector_mask(uint64_t(-1),uint64_t(-1));
#endif
 set_ffts_base_addr(reinterpret_cast<uint64_t>(ffts));
 for(uint64_t work=get_block_idx();work<logical;work+=get_block_num()){
  uint64_t qb=work%(n/128),head=(work/(n/128))%h,batch=work/(n/128*h),kv=head/(h/kvh);
  auto* base=workspace+get_block_idx()*SLOT_BYTES;
  auto* score=reinterpret_cast<__gm__ float*>(base);
  auto* p=reinterpret_cast<__gm__ bfloat16_t*>(base+65536);
  auto* pv=reinterpret_cast<__gm__ float*>(base+98304);
  auto* acc=reinterpret_cast<__gm__ float*>(base+163840);
  auto* m=reinterpret_cast<__gm__ float*>(base+229376);auto* l=m+128;auto* alpha=l+128;
  uint64_t row=(batch*h+head)*n+qb*128,kvrow=(batch*kvh+kv)*n;
  for(uint32_t kb=0;kb<=qb;++kb){
#ifdef __DAV_CUBE__
   Qwen3Qk128<128>(score,q+row*128,k+(kvrow+kb*128)*128,128);
   ffts_cross_core_sync(PIPE_FIX,0x21|(0<<8));wait_flag_dev(1);
   Qwen3PvFullV9<128>(pv,p,v+(kvrow+kb*128)*128,2,128);
   ffts_cross_core_sync(PIPE_FIX,0x21|(2<<8));wait_flag_dev(3);
#else
   uint32_t off=get_subblockid()*64;
   wait_flag_dev(0);Online(score+off*128,p+off*128,m+off,l+off,alpha+off,triangle+off*128,kb==0,kb==qb);
   ffts_cross_core_sync(PIPE_MTE3,0x21|(1<<8));wait_flag_dev(2);
   Update(pv+off*128,acc+off*128,alpha+off,l+off,m+off,out+(row+off)*128,saved_m+row+off,saved_l+row+off,kb==0,kb==qb);
   ffts_cross_core_sync(PIPE_MTE3,0x21|(3<<8));
#endif
  }
  pipe_barrier(PIPE_ALL);
 }
}
extern "C" int streaming_forward(void* stream,void* q,void* k,void* v,void* out,void* m,void* l,void* triangle,void* workspace,uint64_t bytes,uint32_t b,uint32_t h,uint32_t kv,uint32_t n){
 if(!stream||!q||!k||!v||!out||!m||!l||!triangle||!workspace)return -78001;
 if(!b||b>4||!kv||h%kv||!n||n%128||n>8192)return -78002;
 uint32_t group=h/kv;if(group!=2&&group!=4&&group!=5&&group!=8)return -78003;
 uint32_t logical=b*h*(n/128),blocks=logical<20?logical:20;if(bytes<blocks*SLOT_BYTES)return -78004;
 uint64_t addr=0;uint32_t len=0;auto st=rtGetC2cCtrlAddr(&addr,&len);if(st)return st;if(!addr||!len)return -78005;
 StreamingForward<<<blocks,nullptr,stream>>>((uint64_t*)addr,(bfloat16_t*)q,(bfloat16_t*)k,(bfloat16_t*)v,(bfloat16_t*)out,(float*)m,(float*)l,(float*)triangle,(uint8_t*)workspace,n,h,kv,logical);
 return int(rtPeekAtLastError(RT_THREAD_LEVEL));
}
