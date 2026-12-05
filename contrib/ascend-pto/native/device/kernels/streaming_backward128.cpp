// Deterministic recompute baseline. Separate query- and key-owned passes avoid
// floating-point atomics and all sequence-square persistent intermediates.
#include "streaming_forward128.cpp"
constexpr uint64_t BACK_SLOT=532480;
#ifdef __DAV_CUBE__
AICORE inline void TransposeProduct(__gm__ float* out,__gm__ bfloat16_t* a,__gm__ bfloat16_t* b){
 using AG=GlobalTensor<bfloat16_t,Shape<1,1,1,128,128>,Stride<16384,16384,16384,1,128>,Layout::DN>;
 using BG=GlobalTensor<bfloat16_t,Shape<1,1,1,128,128>,Stride<16384,16384,16384,128,1>>;
 using OG=GlobalTensor<float,Shape<1,1,1,128,128>,Stride<16384,16384,16384,128,1>>;
 using AM=Tile<TileType::Mat,bfloat16_t,128,128,BLayout::RowMajor,128,128,SLayout::ColMajor,512>;
 using BM=Tile<TileType::Mat,bfloat16_t,128,128,BLayout::ColMajor,128,128,SLayout::RowMajor,512>;
 AM am;BM bm;TileLeft<bfloat16_t,128,128,128,128> left;TileRight<bfloat16_t,128,128,128,128> right;TileAcc<float,128,128,128,128> acc;
 TASSIGN(am,0);TASSIGN(bm,32768);TASSIGN(left,0);TASSIGN(right,0);TASSIGN(acc,0);
 AG ag(a);BG bg(b);OG og(out);TLOAD(am,ag);TLOAD(bm,bg);
 set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID0);
 TEXTRACT(left,am,0,0);TEXTRACT(right,bm,0,0);
 set_flag(PIPE_MTE1,PIPE_M,EVENT_ID0);wait_flag(PIPE_MTE1,PIPE_M,EVENT_ID0);
 TMATMUL(acc,left,right);set_flag(PIPE_M,PIPE_FIX,EVENT_ID0);wait_flag(PIPE_M,PIPE_FIX,EVENT_ID0);
 TSTORE(og,acc);pipe_barrier(PIPE_ALL);
}
#else
AICORE inline void Delta(__gm__ bfloat16_t* out,__gm__ bfloat16_t* dy,__gm__ float* dst){
 using BF=Tile<TileType::Vec,bfloat16_t,1,8192,BLayout::RowMajor,1,8192>;
 using F=Tile<TileType::Vec,float,1,8192,BLayout::RowMajor,1,8192>;
 using M=Tile<TileType::Vec,float,64,128,BLayout::RowMajor,64,128>;
 using C=Tile<TileType::Vec,float,64,1,BLayout::ColMajor,64,1>;
 using R=Tile<TileType::Vec,float,1,64,BLayout::RowMajor,1,64>;
 using GB=GlobalTensor<bfloat16_t,Shape<1,1,1,1,8192>,Stride<8192,8192,8192,8192,1>>;
 using GR=GlobalTensor<float,Shape<1,1,1,1,64>,Stride<64,64,64,64,1>>;
 BF ob,db;F of,df;M om,dm,tmp;C dc;R dr;
 TASSIGN(ob,0);TASSIGN(db,16384);TASSIGN(of,32768);TASSIGN(df,65536);TASSIGN(tmp,98304);TASSIGN(dr,131072);
 GB go(out),gd(dy);GR gr(dst);TLOAD(ob,go);TLOAD(db,gd);
 set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
 TCVT(of,ob,RoundMode::CAST_RINT);TCVT(df,db,RoundMode::CAST_RINT);pipe_barrier(PIPE_V);
 TRESHAPE(om,of);TRESHAPE(dm,df);TMUL(om,om,dm);pipe_barrier(PIPE_V);
 TRESHAPE(dc,dr);TROWSUM(dc,om,tmp);pipe_barrier(PIPE_V);
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);TSTORE(gr,dr);pipe_barrier(PIPE_ALL);
}
AICORE inline void Recompute(__gm__ float* scores,__gm__ float* dp,__gm__ float* m,__gm__ float* l,
 __gm__ float* delta,__gm__ float* triangle,__gm__ bfloat16_t* p,__gm__ bfloat16_t* ds,bool diagonal){
 using M=Tile<TileType::Vec,float,64,128,BLayout::RowMajor,64,128>;
 using F=Tile<TileType::Vec,float,1,8192,BLayout::RowMajor,1,8192>;
 using BF=Tile<TileType::Vec,bfloat16_t,1,8192,BLayout::RowMajor,1,8192>;
 using BM=Tile<TileType::Vec,bfloat16_t,64,128,BLayout::RowMajor,64,128>;
 using R=Tile<TileType::Vec,float,1,64,BLayout::RowMajor,1,64>;
 using C=Tile<TileType::Vec,float,64,1,BLayout::ColMajor,64,1>;
 using G=GlobalTensor<float,Shape<1,1,1,64,128>,Stride<8192,8192,8192,128,1>>;
 using GR=GlobalTensor<float,Shape<1,1,1,1,64>,Stride<64,64,64,64,1>>;
 using GB=GlobalTensor<bfloat16_t,Shape<1,1,1,64,128>,Stride<8192,8192,8192,128,1>>;
 M s,d,t;R mr,lr,dr;C mc,lc,dc;F sf,df;BF pb,db;BM pm,dm;
 TASSIGN(s,0);TASSIGN(d,32768);TASSIGN(t,65536);TASSIGN(mr,98304);TASSIGN(lr,98560);TASSIGN(dr,98816);TASSIGN(pb,99072);TASSIGN(db,115456);
 G gs(scores),gd(dp),gt(triangle);GR gm(m),gl(l),gdelta(delta);GB gp(p),gds(ds);
 TLOAD(s,gs);TLOAD(d,gd);TLOAD(mr,gm);TLOAD(lr,gl);TLOAD(dr,gdelta);if(diagonal)TLOAD(t,gt);
 set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
 TMULS(s,s,0.08838834764831845f);pipe_barrier(PIPE_V);if(diagonal){TADD(s,s,t);pipe_barrier(PIPE_V);}
 TRESHAPE(mc,mr);TRESHAPE(lc,lr);TRESHAPE(dc,dr);
 TROWEXPANDSUB(s,s,mc);pipe_barrier(PIPE_V);TEXP(s,s);pipe_barrier(PIPE_V);TROWEXPANDDIV(s,s,lc);pipe_barrier(PIPE_V);
 TROWEXPANDSUB(d,d,dc);pipe_barrier(PIPE_V);TMUL(d,d,s);pipe_barrier(PIPE_V);TMULS(d,d,0.08838834764831845f);pipe_barrier(PIPE_V);
 TRESHAPE(sf,s);TRESHAPE(df,d);TCVT(pb,sf,RoundMode::CAST_RINT);TCVT(db,df,RoundMode::CAST_RINT);TRESHAPE(pm,pb);TRESHAPE(dm,db);
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);TSTORE(gp,pm);TSTORE(gds,dm);pipe_barrier(PIPE_ALL);
}
AICORE inline void AddGradient(__gm__ float* part,__gm__ float* acc,__gm__ bfloat16_t* out,bool first,bool last){
 using F=Tile<TileType::Vec,float,1,8192,BLayout::RowMajor,1,8192>;
 using BF=Tile<TileType::Vec,bfloat16_t,1,8192,BLayout::RowMajor,1,8192>;
 using G=GlobalTensor<float,Shape<1,1,1,1,8192>,Stride<8192,8192,8192,8192,1>>;
 using GB=GlobalTensor<bfloat16_t,Shape<1,1,1,1,8192>,Stride<8192,8192,8192,8192,1>>;
 F x,y;BF bf;TASSIGN(x,0);TASSIGN(y,32768);TASSIGN(bf,65536);G gx(part),gy(acc);GB go(out);
 TLOAD(x,gx);if(!first)TLOAD(y,gy);
 set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
 if(!first){TADD(x,x,y);pipe_barrier(PIPE_V);}if(last){TCVT(bf,x,RoundMode::CAST_RINT);pipe_barrier(PIPE_V);}
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
 if(last)TSTORE(go,bf);else TSTORE(gy,x);pipe_barrier(PIPE_ALL);
}
#endif
// Key-owned mode visits group heads then query blocks in a fixed order.
template<bool KEY>
__global__ AICORE void StreamingBackward(__gm__ uint64_t* ffts,__gm__ bfloat16_t* q,__gm__ bfloat16_t* k,
 __gm__ bfloat16_t* v,__gm__ bfloat16_t* out,__gm__ bfloat16_t* dy,__gm__ float* m,__gm__ float* l,
 __gm__ float* triangle,__gm__ bfloat16_t* dq,__gm__ bfloat16_t* dk,__gm__ bfloat16_t* dv,
 __gm__ uint8_t* workspace,uint32_t n,uint32_t h,uint32_t kvh,uint32_t logical){
 set_atomic_none();set_mask_norm();
#ifdef __DAV_CUBE__
 set_l1_3d_size(0);set_padding(0);
#else
 set_vector_mask(uint64_t(-1),uint64_t(-1));
#endif
 set_ffts_base_addr(reinterpret_cast<uint64_t>(ffts));
 uint32_t nb=n/128,group=h/kvh;
 for(uint64_t work=get_block_idx();work<logical;work+=get_block_num()){
  uint32_t owned=work%nb,head=(work/nb)%(KEY?kvh:h),batch=work/(nb*(KEY?kvh:h));
  auto* base=workspace+get_block_idx()*BACK_SLOT;
  auto* score=reinterpret_cast<__gm__ float*>(base);auto* dp=score+16384;
  auto* p=reinterpret_cast<__gm__ bfloat16_t*>(base+131072);auto* ds=p+16384;
  auto* part=reinterpret_cast<__gm__ float*>(base+196608);auto* partv=part+16384;
  auto* acc=partv+16384;auto* accv=acc+16384;auto* delta=accv+16384;
  uint32_t count=KEY?group*(nb-owned):owned+1;
  for(uint32_t iter=0;iter<count;++iter){
   uint32_t qb=KEY?owned+iter%(nb-owned):owned,kb=KEY?owned:iter;
   uint32_t qh=KEY?head*group+iter/(nb-owned):head,kv=KEY?head:head/group;
   uint64_t qr=(uint64_t(batch)*h+qh)*n+qb*128,kr=(uint64_t(batch)*kvh+kv)*n+kb*128;
#ifdef __DAV_CUBE__
   Qwen3Qk128<128>(score,q+qr*128,k+kr*128,128);Qwen3Qk128<128>(dp,dy+qr*128,v+kr*128,128);
   ffts_cross_core_sync(PIPE_FIX,0x21|(0<<8));wait_flag_dev(1);
   if(KEY){TransposeProduct(part,ds,q+qr*128);TransposeProduct(partv,p,dy+qr*128);}else Qwen3PvFullV9<128>(part,ds,k+kr*128,2,128);
   ffts_cross_core_sync(PIPE_FIX,0x21|(2<<8));wait_flag_dev(3);
#else
   uint32_t off=get_subblockid()*64;
   wait_flag_dev(0);Delta(out+(qr+off)*128,dy+(qr+off)*128,delta+off);
   Recompute(score+off*128,dp+off*128,m+qr+off,l+qr+off,delta+off,triangle+off*128,p+off*128,ds+off*128,qb==kb);
   ffts_cross_core_sync(PIPE_MTE3,0x21|(1<<8));wait_flag_dev(2);
   AddGradient(part+off*128,acc+off*128,(KEY?dk+(kr+off)*128:dq+(qr+off)*128),iter==0,iter+1==count);
   if(KEY)AddGradient(partv+off*128,accv+off*128,dv+(kr+off)*128,iter==0,iter+1==count);
   ffts_cross_core_sync(PIPE_MTE3,0x21|(3<<8));
#endif
  }
  pipe_barrier(PIPE_ALL);
 }
}
extern "C" int streaming_backward(void* stream,void* q,void* k,void* v,void* out,void* dy,void* m,void* l,void* triangle,
 void* dq,void* dk,void* dv,void* workspace,uint64_t bytes,uint32_t b,uint32_t h,uint32_t kv,uint32_t n){
 if(!stream||!q||!k||!v||!out||!dy||!m||!l||!triangle||!dq||!dk||!dv||!workspace)return -78101;
 if(!b||b>4||!kv||h%kv||!n||n%128||n>8192)return -78102;
 uint32_t group=h/kv;if(group!=2&&group!=4&&group!=5&&group!=8)return -78103;
 uint32_t logical=b*h*(n/128),blocks=logical<20?logical:20;if(bytes<blocks*BACK_SLOT)return -78104;
 uint64_t addr=0;uint32_t len=0;auto st=rtGetC2cCtrlAddr(&addr,&len);if(st)return st;if(!addr||!len)return -78105;
 StreamingBackward<false><<<blocks,nullptr,stream>>>((uint64_t*)addr,(bfloat16_t*)q,(bfloat16_t*)k,(bfloat16_t*)v,(bfloat16_t*)out,(bfloat16_t*)dy,(float*)m,(float*)l,(float*)triangle,(bfloat16_t*)dq,(bfloat16_t*)dk,(bfloat16_t*)dv,(uint8_t*)workspace,n,h,kv,logical);
 st=rtPeekAtLastError(RT_THREAD_LEVEL);if(st)return st;
 logical=b*kv*(n/128);blocks=logical<20?logical:20;
 StreamingBackward<true><<<blocks,nullptr,stream>>>((uint64_t*)addr,(bfloat16_t*)q,(bfloat16_t*)k,(bfloat16_t*)v,(bfloat16_t*)out,(bfloat16_t*)dy,(float*)m,(float*)l,(float*)triangle,(bfloat16_t*)dq,(bfloat16_t*)dk,(bfloat16_t*)dv,(uint8_t*)workspace,n,h,kv,logical);
 return int(rtPeekAtLastError(RT_THREAD_LEVEL));
}
