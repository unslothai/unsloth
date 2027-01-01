#include <pto/pto-inst.hpp>
#include <initializer_list>
#include "runtime/rt.h"
#include "runtime/config.h"
#include "attention_math_v2.h"
#include "backward_math_v5.h"
#include "backward_abi_v5.h"
using namespace pto;

#ifndef __DAV_CUBE__
AICORE inline void FillSkippedDp(__gm__ float* pointer,uint32_t columns){
 using T=Tile<TileType::Vec,float,32,64,BLayout::RowMajor,32,64>;
 using G=GlobalTensor<float,Shape<1,1,1,32,64>,Stride<-1,-1,-1,-1,1>>;
 T tile;TASSIGN(tile,0);TEXPANDS(tile,0.0f);
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
 G target(pointer,{}, {32*columns,32*columns,32*columns,columns,1});TSTORE(target,tile);pipe_barrier(PIPE_ALL);
}
#endif

constexpr uint64_t kDkvBlockBytes=262144;
AICORE inline void P5v3CompleteCubeStageV1(__gm__ uint64_t* ffts)
{
    set_ffts_base_addr(reinterpret_cast<uint64_t>(ffts));
#ifdef __DAV_CUBE__
    ffts_cross_core_sync(PIPE_FIX, 0x21 | (0 << 8));
    wait_flag_dev(1);
#else
    wait_flag_dev(0);
    ffts_cross_core_sync(PIPE_MTE3, 0x21 | (1 << 8));
#endif
}

AICORE inline void P5v3CompleteVectorStageV1(__gm__ uint64_t* ffts)
{
    set_ffts_base_addr(reinterpret_cast<uint64_t>(ffts));
#ifdef __DAV_CUBE__
    wait_flag_dev(0);
    ffts_cross_core_sync(PIPE_FIX, 0x21 | (1 << 8));
#else
    ffts_cross_core_sync(PIPE_MTE3, 0x21 | (0 << 8));
    wait_flag_dev(1);
#endif
}


__global__ AICORE void QueryBackwardV5(__gm__ uint64_t* ffts,__gm__ uint8_t* workspace,
 __gm__ bfloat16_t* q,__gm__ bfloat16_t* k,__gm__ bfloat16_t* v,__gm__ bfloat16_t* dy,
 __gm__ float* saved,__gm__ bfloat16_t* dq,uint32_t stride,uint32_t physical,uint32_t logical,uint32_t causal){
 set_atomic_none();set_mask_norm();
#ifdef __DAV_CUBE__
 set_l1_3d_size(0);set_padding(0);
#else
 set_vector_mask(uint64_t(-1),uint64_t(-1));
#endif
 set_ffts_base_addr(reinterpret_cast<uint64_t>(ffts));
 uint64_t persistent=uint64_t(logical)*64*stride*4;
 uint64_t scratch_bytes=uint64_t(64)*(stride<128?128:stride)*4;
 auto* dp=reinterpret_cast<__gm__ float*>(workspace+persistent+get_block_idx()*scratch_bytes);
 for(uint64_t work=get_block_idx();work<logical;work+=get_block_num()){
  const uint64_t heads=logical/(stride/64);
  const uint64_t block=(work%heads)*(stride/64)+work/heads;
  uint64_t qb=block%(stride/64),head=(block/(stride/64))%32,batch=block/(stride/64*32),kv=head/4;
  auto* prob=saved+block*64*stride;
  auto* p16=reinterpret_cast<__gm__ bfloat16_t*>(workspace+block*64*stride*4);
  auto* ds=p16+64*stride;
  auto* grad=dy+((batch*32+head)*stride+qb*64)*128;
#ifdef __DAV_CUBE__
  for(uint32_t kb=0;kb<(causal?qb+1:stride/64);++kb)Qwen3QkBlocks(dp+kb*64,grad,v+((batch*8+kv)*stride+kb*64)*128,stride);
#endif
  P5v3CompleteCubeStageV1(ffts);
#ifndef __DAV_CUBE__
  {
 auto* half_dp=dp+get_subblockid()*32*stride;
 auto* half_prob=prob+get_subblockid()*32*stride;
 auto* half_ds=ds+get_subblockid()*32*stride;
 auto* half_p16=p16+get_subblockid()*32*stride;
 if(causal)for(uint32_t kb=qb+1;kb<stride/64;++kb)FillSkippedDp(half_dp+kb*64,stride);
 switch(stride/64){
case 1: P5v3FullSoftmaxGradientV1<64,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 2: P5v3FullSoftmaxGradientV1<128,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 3: P5v3FullSoftmaxGradientV1<192,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 4: P5v3FullSoftmaxGradientV1<256,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 5: P5v3FullSoftmaxGradientV1<320,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 6: P5v3FullSoftmaxGradientV1<384,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 7: P5v3FullSoftmaxGradientV1<448,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 8: P5v3FullSoftmaxGradientV1<512,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 9: P5v3FullSoftmaxGradientV1<576,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 10: P5v3FullSoftmaxGradientV1<640,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 11: P5v3FullSoftmaxGradientV1<704,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 12: P5v3FullSoftmaxGradientV1<768,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 13: P5v3FullSoftmaxGradientV1<832,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 14: P5v3FullSoftmaxGradientV1<896,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 15: P5v3FullSoftmaxGradientV1<960,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 16: P5v3FullSoftmaxGradientV1<1024,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 17: P5v3FullSoftmaxGradientV1<1088,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 18: P5v3FullSoftmaxGradientV1<1152,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 19: P5v3FullSoftmaxGradientV1<1216,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 20: P5v3FullSoftmaxGradientV1<1280,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 21: P5v3FullSoftmaxGradientV1<1344,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 22: P5v3FullSoftmaxGradientV1<1408,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 23: P5v3FullSoftmaxGradientV1<1472,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 24: P5v3FullSoftmaxGradientV1<1536,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 25: P5v3FullSoftmaxGradientV1<1600,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 26: P5v3FullSoftmaxGradientV1<1664,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 27: P5v3FullSoftmaxGradientV1<1728,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 28: P5v3FullSoftmaxGradientV1<1792,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 29: P5v3FullSoftmaxGradientV1<1856,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 30: P5v3FullSoftmaxGradientV1<1920,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 31: P5v3FullSoftmaxGradientV1<1984,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
case 32: P5v3FullSoftmaxGradientV1<2048,32>(half_prob,half_dp,half_ds,physical,0.08838834764831845f,half_p16);break;
  }}
#endif
  P5v3CompleteVectorStageV1(ffts);
#ifdef __DAV_CUBE__
  Qwen3PvFullV9(dp,ds,k+(batch*8+kv)*stride*128,causal?qb+1:stride/64,stride);
#endif
  P5v3CompleteCubeStageV1(ffts);
#ifndef __DAV_CUBE__
  CastPvV9<32>(dp+get_subblockid()*32*128,dq+((batch*32+head)*stride+qb*64+get_subblockid()*32)*128);
#endif
  P5v3CompleteVectorStageV1(ffts);pipe_barrier(PIPE_ALL);
 }
}
__global__ AICORE void PtoBackwardDkvV1(__gm__ uint64_t* ffts,__gm__ uint8_t* workspace,__gm__ bfloat16_t* q,__gm__ bfloat16_t* dy,uint64_t off,uint32_t stride,uint32_t causal){
 const uint32_t columns=stride;
#ifdef __DAV_CUBE__
 set_atomic_none();set_mask_norm();set_l1_3d_size(0);set_padding(0);
 uint64_t block=get_block_idx(),kb=block%(stride/64),kv=(block/(stride/64))%8,batch=block/(stride/64*8);
 auto* scratch=reinterpret_cast<__gm__ float*>(workspace+off+block*kDkvBlockBytes);
 for(uint32_t g=0;g<4;++g){
 P5v3TransposeLeftAccumulateV1(scratch+g*8192,workspace,q,(uint64_t(64)*columns*2),batch,kv,kb,stride/64,stride,g,causal);
 P5v3TransposeLeftAccumulateV1(scratch+32768+g*8192,workspace,dy,0,batch,kv,kb,stride/64,stride,g,causal);}
#endif
 P5v3CompleteCubeStageV1(ffts);
}
__global__ AICORE void PtoBackwardCastDkvV1(__gm__ uint64_t* ffts,__gm__ uint8_t* workspace,__gm__ bfloat16_t* dk,__gm__ bfloat16_t* dv,uint64_t off,uint32_t stride){
 const uint32_t columns=stride;
#ifndef __DAV_CUBE__
 if(get_subblockid()==0){set_atomic_none();set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
 uint64_t block=get_block_idx(),kb=block%(stride/64),kv=(block/(stride/64))%8,batch=block/(stride/64*8);
 auto* scratch=reinterpret_cast<__gm__ float*>(workspace+off+block*kDkvBlockBytes);auto pos=((batch*8+kv)*stride+kb*64)*128;
 ReduceGroupRoundedV1(scratch,dk+pos);ReduceGroupRoundedV1(scratch+32768,dv+pos);}
#endif
 P5v3CompleteVectorStageV1(ffts);
}

extern "C" uint64_t pto_attention_backward_workspace_v5(uint32_t b,uint32_t n){
 uint64_t logical=uint64_t(b)*32*(n/64),slots=logical<20?logical:20;
 return logical*64*n*4+slots*64*(n<128?128:n)*4+uint64_t(b)*8*(n/64)*kDkvBlockBytes;
}
extern "C" int pto_attention_backward_v5(void* stream,const PtoAttentionBackwardArgsV5* a){
 if(!stream||!a||a->version!=5||a->struct_bytes!=sizeof(*a))return -73401;
 uint32_t b=a->batch,s=a->sequence,n=a->padded_sequence;
 if(a->causal>1)return -73506;
 if((b!=1&&b!=2&&b!=4)||s<1||s>(b==1?2048:(b==2?1024:768))||n!=(s+63)/64*64||a->storage_columns!=n||a->query_rows!=64)return -73402;
 if(a->workspace_bytes<pto_attention_backward_workspace_v5(b,n))return -73403;
 for(auto p:{a->q,a->k,a->v,a->grad_output,a->saved_probability,a->grad_q,a->grad_k,a->grad_v,a->workspace})if(!p||p%32)return -73404;
 auto pre=rtGetLastError(RT_THREAD_LEVEL);if(pre)return int(pre);uint64_t addr=0;uint32_t len=0;auto status=rtGetC2cCtrlAddr(&addr,&len);if(status)return int(status);if(!addr||!len)return -73405;
 auto* ffts=reinterpret_cast<uint64_t*>(addr);auto* ws=reinterpret_cast<uint8_t*>(a->workspace);
 auto* q=reinterpret_cast<bfloat16_t*>(a->q);auto* k=reinterpret_cast<bfloat16_t*>(a->k);auto* v=reinterpret_cast<bfloat16_t*>(a->v);auto* dy=reinterpret_cast<bfloat16_t*>(a->grad_output);
 auto* dq=reinterpret_cast<bfloat16_t*>(a->grad_q);auto* dk=reinterpret_cast<bfloat16_t*>(a->grad_k);auto* dv=reinterpret_cast<bfloat16_t*>(a->grad_v);auto* saved=reinterpret_cast<float*>(a->saved_probability);
 uint32_t logical=b*32*(n/64),slots=logical<20?logical:20,dkvb=b*8*(n/64);
 uint64_t off=uint64_t(logical)*64*n*4+uint64_t(slots)*64*(n<128?128:n)*4;
 QueryBackwardV5<<<slots,nullptr,stream>>>(ffts,ws,q,k,v,dy,saved,dq,n,s,logical,a->causal);
 auto rc=rtPeekAtLastError(RT_THREAD_LEVEL);if(rc)return int(rc);
 PtoBackwardDkvV1<<<dkvb,nullptr,stream>>>(ffts,ws,q,dy,off,n,a->causal);
 rc=rtPeekAtLastError(RT_THREAD_LEVEL);if(rc)return int(rc);
 PtoBackwardCastDkvV1<<<dkvb,nullptr,stream>>>(ffts,ws,dk,dv,off,n);
 return int(rtPeekAtLastError(RT_THREAD_LEVEL));
}
