// EXPERIMENTAL128-query x256-key tiles. Not integrated or device-qualified.
// Cube QK helper is adapted from the included Huawei-licensed attention_math_v3.h.
// Vector score/probability alias after rowmax; mask/tmp alias after masking.
// All explicit UB allocations end below162KiB; implicit184..192KiB remains free.
// Base implementation is supplied by the including translation unit.
constexpr uint64_t WIDE_SLOT_BYTES=329728;
#ifdef __DAV_CUBE__
AICORE inline void Qwen3QkWide256(__gm__ float *output,
    __gm__ bfloat16_t *query, __gm__ bfloat16_t *key, uint32_t columns)
{
    constexpr int M = 128, D = 128, N = 256;
    const uint64_t block = 0;
    using QGlobal = GlobalTensor<bfloat16_t, Shape<1,1,1,M,D>, Stride<M*D,M*D,M*D,D,1>>;
    using KGlobal = GlobalTensor<bfloat16_t, Shape<1,1,1,D,N>, Stride<D*N,D*N,D*N,1,D>, Layout::DN>;
    using OGlobal = GlobalTensor<float, Shape<1,1,1,M,N>, Stride<-1,-1,-1,-1,1>>;
    QGlobal q(query + block*M*D);
    KGlobal k(key + block*N*D);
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
    TASSIGN(km,128*128*2);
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

#else
AICORE inline void Online256(__gm__ float* scores,__gm__ bfloat16_t* probs,
 __gm__ float* m,__gm__ float* l,__gm__ float* alpha,
 __gm__ float* triangle,bool first,bool diagonal){
 using M=Tile<TileType::Vec,float,64,256,BLayout::RowMajor,64,256>;
 using F=Tile<TileType::Vec,float,1,16384,BLayout::RowMajor,1,16384>;
 using BF=Tile<TileType::Vec,bfloat16_t,1,16384,BLayout::RowMajor,1,16384>;
 using BM=Tile<TileType::Vec,bfloat16_t,64,256,BLayout::RowMajor,64,256>;
 using R=Tile<TileType::Vec,float,1,64,BLayout::RowMajor,1,64>;
 using C=Tile<TileType::Vec,float,64,1,BLayout::ColMajor,64,1>;
 using G=GlobalTensor<float,Shape<1,1,1,64,256>,Stride<16384,16384,16384,256,1>>;
 using GR=GlobalTensor<float,Shape<1,1,1,1,64>,Stride<64,64,64,64,1>>;
 using GB=GlobalTensor<bfloat16_t,Shape<1,1,1,64,256>,Stride<16384,16384,16384,256,1>>;
 M x,mask,p,tmp;R mr,lr,nr,ar,sr,work;C nc,sc;F pf;BF bf;BM bm;
 TASSIGN(x,0);TASSIGN(mask,65536);TASSIGN(p,0);TASSIGN(tmp,65536);
 TASSIGN(mr,163840);TASSIGN(lr,164096);TASSIGN(nr,164352);TASSIGN(ar,164608);TASSIGN(sr,164864);TASSIGN(work,165120);TASSIGN(bf,131072);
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

#endif
__global__ AICORE void StreamingForward256(__gm__ uint64_t* ffts,__gm__ bfloat16_t* q,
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
  auto* base=workspace+get_block_idx()*WIDE_SLOT_BYTES;
  auto* score=reinterpret_cast<__gm__ float*>(base);
  auto* p=reinterpret_cast<__gm__ bfloat16_t*>(base+131072);
  auto* pv=reinterpret_cast<__gm__ float*>(base+196608);
  auto* acc=reinterpret_cast<__gm__ float*>(base+262144);
  auto* m=reinterpret_cast<__gm__ float*>(base+327680);auto* l=m+128;auto* alpha=l+128;
  uint64_t row=(batch*h+head)*n+qb*128,kvrow=(batch*kvh+kv)*n;
  for(uint32_t kb=0;kb<=qb/2;++kb){
#ifdef __DAV_CUBE__
   Qwen3QkWide256(score,q+row*128,k+(kvrow+kb*256)*128,256);
   ffts_cross_core_sync(PIPE_FIX,0x21|(0<<8));wait_flag_dev(1);
   Qwen3PvFullV9<128>(pv,p,v+(kvrow+kb*256)*128,4,256);
   ffts_cross_core_sync(PIPE_FIX,0x21|(2<<8));wait_flag_dev(3);
#else
   uint32_t off=get_subblockid()*64;
   wait_flag_dev(0);Online256(score+off*256,p+off*256,m+off,l+off,alpha+off,triangle+(qb%2)*32768+off*256,kb==0,kb==qb/2);
   ffts_cross_core_sync(PIPE_MTE3,0x21|(1<<8));wait_flag_dev(2);
   Update(pv+off*128,acc+off*128,alpha+off,l+off,m+off,out+(row+off)*128,saved_m+row+off,saved_l+row+off,kb==0,kb==qb/2);
   ffts_cross_core_sync(PIPE_MTE3,0x21|(3<<8));
#endif
  }
  pipe_barrier(PIPE_ALL);
 }
}
extern "C" int streaming_forward256(void* stream,void* q,void* k,void* v,void* out,void* m,void* l,void* triangle,void* workspace,uint64_t bytes,uint32_t b,uint32_t h,uint32_t kv,uint32_t n){
 if(!stream||!q||!k||!v||!out||!m||!l||!triangle||!workspace)return -78001;
 if(!b||b>4||!kv||h%kv||!n||n%256||n>8192)return -78002;
 uint32_t group=h/kv;if(group!=2&&group!=4&&group!=5&&group!=8)return -78003;
 uint32_t logical=b*h*(n/128),blocks=logical<20?logical:20;if(bytes<blocks*WIDE_SLOT_BYTES)return -78004;
 uint64_t addr=0;uint32_t len=0;auto st=rtGetC2cCtrlAddr(&addr,&len);if(st)return st;if(!addr||!len)return -78005;
 StreamingForward256<<<blocks,nullptr,stream>>>((uint64_t*)addr,(bfloat16_t*)q,(bfloat16_t*)k,(bfloat16_t*)v,(bfloat16_t*)out,(float*)m,(float*)l,(float*)triangle,(uint8_t*)workspace,n,h,kv,logical);
 return int(rtPeekAtLastError(RT_THREAD_LEVEL));
}

extern "C" uint64_t streaming_forward256_workspace(uint32_t b,uint32_t h,uint32_t n){
 uint32_t logical=b*h*(n/128),blocks=logical<20?logical:20;return blocks*WIDE_SLOT_BYTES;
}
