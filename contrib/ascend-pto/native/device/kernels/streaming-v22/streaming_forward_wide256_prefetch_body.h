// EXPERIMENTAL one-block QK lookahead; original wide256 mathematics unchanged.
// Adds one128x256FP32 score buffer per active Cube/Vector group (128KiB).
// No new publication or transaction semantics; raw kernel must be qualified.

constexpr uint64_t PREFETCH_SLOT_BYTES=WIDE_SLOT_BYTES+128*256*4;
__global__ AICORE void StreamingForward256Prefetch(__gm__ uint64_t* ffts,__gm__ bfloat16_t* q,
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
  auto* base=workspace+get_block_idx()*PREFETCH_SLOT_BYTES;
  auto* score=reinterpret_cast<__gm__ float*>(base);
  auto* p=reinterpret_cast<__gm__ bfloat16_t*>(base+131072);
  auto* pv=reinterpret_cast<__gm__ float*>(base+196608);
  auto* acc=reinterpret_cast<__gm__ float*>(base+262144);
  auto* m=reinterpret_cast<__gm__ float*>(base+327680);auto* l=m+128;auto* alpha=l+128;
  uint64_t row=(batch*h+head)*n+qb*128,kvrow=(batch*kvh+kv)*n;
  for(uint32_t kb=0;kb<=qb/2;++kb){
   score=reinterpret_cast<__gm__ float*>(base+((kb&1)?WIDE_SLOT_BYTES:0));
#ifdef __DAV_CUBE__
   // Current score is already complete after the preceding iteration's prefetch.
   if(kb==0)Qwen3QkWide256(score,q+row*128,k+kvrow*128,256);
   ffts_cross_core_sync(PIPE_FIX,0x21|(0<<8));
   // Independent score buffer: overlap the next QK with current vector softmax.
   // Qwen3QkWide256 ends with PIPE_ALL, so prefetched GM writes finish before
   // the next iteration signals readiness. P/PV/stats remain disjoint.
   if(kb<qb/2){
    auto* next_score=reinterpret_cast<__gm__ float*>(base+(((kb+1)&1)?WIDE_SLOT_BYTES:0));
    Qwen3QkWide256(next_score,q+row*128,k+(kvrow+(kb+1)*256)*128,256);
   }
   wait_flag_dev(1);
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
extern "C" int streaming_forward256_prefetch(void* stream,void* q,void* k,void* v,void* out,void* m,void* l,void* triangle,void* workspace,uint64_t bytes,uint32_t b,uint32_t h,uint32_t kv,uint32_t n){
 if(!stream||!q||!k||!v||!out||!m||!l||!triangle||!workspace)return -78001;
 if(!b||b>4||!kv||h%kv||!n||n%256||n>8192)return -78002;
 uint32_t group=h/kv;if(group!=2&&group!=4&&group!=5&&group!=8)return -78003;
 uint32_t logical=b*h*(n/128),blocks=logical<20?logical:20;if(bytes<blocks*PREFETCH_SLOT_BYTES)return -78004;
 uint64_t addr=0;uint32_t len=0;auto st=rtGetC2cCtrlAddr(&addr,&len);if(st)return st;if(!addr||!len)return -78005;
 StreamingForward256Prefetch<<<blocks,nullptr,stream>>>((uint64_t*)addr,(bfloat16_t*)q,(bfloat16_t*)k,(bfloat16_t*)v,(bfloat16_t*)out,(float*)m,(float*)l,(float*)triangle,(uint8_t*)workspace,n,h,kv,logical);
 return int(rtPeekAtLastError(RT_THREAD_LEVEL));
}

extern "C" uint64_t streaming_forward256_prefetch_workspace(uint32_t b,uint32_t h,uint32_t n){
 uint32_t logical=b*h*(n/128),blocks=logical<20?logical:20;return blocks*PREFETCH_SLOT_BYTES;
}
