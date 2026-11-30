// Independent dynamic-training ABI and device layout. Selected fixed kernels unchanged.
#include <pto/pto-inst.hpp>
#include <initializer_list>
#include "runtime/rt.h"
#include "runtime/config.h"
#include "attention_math_v3.h"
#include "attention_abi_v5.h"
using namespace pto;

#ifndef __DAV_CUBE__
template<int ROWS>
AICORE inline void FillSkipped(__gm__ float* pointer,uint32_t columns){
 using T=Tile<TileType::Vec,float,ROWS,64,BLayout::RowMajor,ROWS,64>;
 using G=GlobalTensor<float,Shape<1,1,1,ROWS,64>,Stride<-1,-1,-1,-1,1>>;
 T tile;TASSIGN(tile,0);TEXPANDS(tile,-__builtin_inff());
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
 G target(pointer,{}, {ROWS*columns,ROWS*columns,ROWS*columns,columns,1});TSTORE(target,tile);pipe_barrier(PIPE_ALL);
}
#endif

inline uint64_t ForwardBytes(uint32_t n,uint32_t rows){return uint64_t(rows)*n*6+rows*128*4;}
template<int QROWS>
__global__ AICORE void PtoTrainingAttentionForwardV5(__gm__ uint64_t* ffts,
 __gm__ bfloat16_t* out,__gm__ bfloat16_t* q,__gm__ bfloat16_t* k,__gm__ bfloat16_t* v,
 __gm__ float* mask,__gm__ float* saved,__gm__ uint8_t* workspace,
 uint32_t stride,uint32_t physical,uint32_t logical_blocks,uint32_t flags) {
 const uint32_t causal=flags&1;const bool save_probability=(flags&2)==0;
 set_atomic_none();set_mask_norm();
#ifdef __DAV_CUBE__
 set_l1_3d_size(0);set_padding(0);
#else
 set_vector_mask(uint64_t(-1),uint64_t(-1));
#endif
 set_ffts_base_addr(reinterpret_cast<uint64_t>(ffts));
 for(uint64_t work=get_block_idx();work<logical_blocks;work+=get_block_num()){
 const uint64_t heads=logical_blocks/(stride/QROWS);
 const uint64_t block=(work%heads)*(stride/QROWS)+work/heads;
 uint64_t qb=block%(stride/QROWS),head=(block/(stride/QROWS))%32,batch=block/(stride/QROWS*32),kv=head/4;
 uint64_t ws=uint64_t(QROWS)*stride*6+QROWS*128*4;auto* base=workspace+get_block_idx()*ws;auto* scores=reinterpret_cast<__gm__ float*>(base);
 auto* p=reinterpret_cast<__gm__ bfloat16_t*>(base+QROWS*stride*4);
 auto* pv=reinterpret_cast<__gm__ float*>(base+QROWS*stride*6);
 auto* query=q+((batch*32+head)*stride+qb*QROWS)*128;
 auto* value=v+(batch*8+kv)*stride*128;
 auto* output=out+((batch*32+head)*stride+qb*QROWS)*128;
 auto* p32=save_probability?saved+((batch*32+head)*stride+qb*QROWS)*stride:saved;
 uint32_t active=causal?(qb+1)*QROWS/64:stride/64;
 for(uint64_t kb=0;kb<active;){
  uint32_t span=kb+2<=active?2:1;
  auto* key=k+((batch*8+kv)*stride+kb*64)*128;
#ifdef __DAV_CUBE__
  if(span==2)Qwen3Qk128<QROWS>(scores+kb*64,query,key,stride);else Qwen3QkBlocks<QROWS>(scores+kb*64,query,key,stride);
  ffts_cross_core_sync(PIPE_FIX,0x21|(0<<8));wait_flag_dev(1);
#else
  wait_flag_dev(0);
  for(uint32_t sub=0;sub<span;++sub)QuantizeAndMaskScoresV9<QROWS/2>(scores+get_subblockid()*(QROWS/2)*stride+(kb+sub)*64,mask+(batch*stride+qb*QROWS+get_subblockid()*(QROWS/2))*stride+kb*64+sub*64,0.08838834764831845f,stride);
  ffts_cross_core_sync(PIPE_MTE3,0x21|(1<<8));
#endif
  kb+=span;
 }
#ifdef __DAV_CUBE__
 wait_flag_dev(0);Qwen3PvFullV9<QROWS>(pv,p,value,active,stride);
 ffts_cross_core_sync(PIPE_FIX,0x21|(1<<8));wait_flag_dev(2);
#else
 {
 auto* half_scores=scores+get_subblockid()*(QROWS/2)*stride;
 auto* half_p=p+get_subblockid()*(QROWS/2)*stride;
 auto* half_p32=save_probability?p32+get_subblockid()*(QROWS/2)*stride:p32;
 for(uint32_t kb=active;kb<stride/64;++kb)FillSkipped<QROWS/2>(half_scores+kb*64,stride);
 switch(stride/64){case 1: FullSoftmaxV9<64,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 2: FullSoftmaxV9<128,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 3: FullSoftmaxV9<192,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 4: FullSoftmaxV9<256,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 5: FullSoftmaxV9<320,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 6: FullSoftmaxV9<384,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 7: FullSoftmaxV9<448,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 8: FullSoftmaxV9<512,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 9: FullSoftmaxV9<576,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 10: FullSoftmaxV9<640,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 11: FullSoftmaxV9<704,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 12: FullSoftmaxV9<768,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 13: FullSoftmaxV9<832,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 14: FullSoftmaxV9<896,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 15: FullSoftmaxV9<960,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 16: FullSoftmaxV9<1024,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 17: FullSoftmaxV9<1088,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 18: FullSoftmaxV9<1152,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 19: FullSoftmaxV9<1216,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 20: FullSoftmaxV9<1280,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 21: FullSoftmaxV9<1344,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 22: FullSoftmaxV9<1408,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 23: FullSoftmaxV9<1472,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 24: FullSoftmaxV9<1536,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 25: FullSoftmaxV9<1600,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 26: FullSoftmaxV9<1664,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 27: FullSoftmaxV9<1728,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 28: FullSoftmaxV9<1792,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 29: FullSoftmaxV9<1856,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 30: FullSoftmaxV9<1920,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 31: FullSoftmaxV9<1984,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;
case 32: FullSoftmaxV9<2048,QROWS/2>(half_scores,half_p,physical,half_p32,save_probability);break;}}
 ffts_cross_core_sync(PIPE_MTE3,0x21|(0<<8));wait_flag_dev(1);
 CastPvV9<QROWS/2>(pv+get_subblockid()*(QROWS/2)*128,output+get_subblockid()*(QROWS/2)*128);
 ffts_cross_core_sync(PIPE_MTE3,0x21|(2<<8));
#endif
 pipe_barrier(PIPE_ALL);
 }
}
extern "C" uint64_t pto_attention_workspace_total_v4(uint32_t batch,uint32_t n,uint32_t rows){uint64_t blocks=uint64_t(batch)*32*(n/rows);return (blocks<20?blocks:20)*ForwardBytes(n,rows);}
extern "C" int pto_attention_forward_v5(void* stream,const PtoAttentionForwardArgsV5* a){
 if(!stream||!a||(a->version!=5&&a->version!=6)||a->struct_bytes!=sizeof(*a))return -73101;
 if(a->causal>(a->version==5?1u:3u))return -73108;
 if(a->batch!=1&&a->batch!=2&&a->batch!=4)return -73102;
 uint32_t limit=a->batch==1?2048:(a->batch==2?1024:768);
 if(a->sequence<1||a->sequence>limit||a->padded_sequence!=(a->sequence+63)/64*64)return -73103;
 if(a->storage_columns!=a->padded_sequence||(a->query_rows!=64&&a->query_rows!=128)||a->padded_sequence%a->query_rows)return -73107;
 uint32_t logical=uint32_t(a->batch)*32*(a->padded_sequence/a->query_rows),blocks=logical<20?logical:20;
 if(a->workspace_bytes<blocks*ForwardBytes(a->padded_sequence,a->query_rows))return -73104;
 for(auto ptr:{a->q,a->k,a->v,a->mask,a->output,a->saved_probability,a->workspace})if(!ptr||ptr%32)return -73105;
 auto prior=rtGetLastError(RT_THREAD_LEVEL);if(prior)return int(prior);
 uint64_t addr=0;uint32_t len=0;auto status=rtGetC2cCtrlAddr(&addr,&len);
 if(status)return int(status);if(!addr||!len)return -73106;
 if(a->query_rows==128){ PtoTrainingAttentionForwardV5<128><<<blocks,nullptr,stream>>>(reinterpret_cast<uint64_t*>(addr),
 reinterpret_cast<bfloat16_t*>(a->output),reinterpret_cast<bfloat16_t*>(a->q),reinterpret_cast<bfloat16_t*>(a->k),reinterpret_cast<bfloat16_t*>(a->v),reinterpret_cast<float*>(a->mask),reinterpret_cast<float*>(a->saved_probability),reinterpret_cast<uint8_t*>(a->workspace),a->padded_sequence,a->sequence,logical,a->causal);
 }else{ PtoTrainingAttentionForwardV5<64><<<blocks,nullptr,stream>>>(reinterpret_cast<uint64_t*>(addr),
 reinterpret_cast<bfloat16_t*>(a->output),reinterpret_cast<bfloat16_t*>(a->q),reinterpret_cast<bfloat16_t*>(a->k),reinterpret_cast<bfloat16_t*>(a->v),reinterpret_cast<float*>(a->mask),reinterpret_cast<float*>(a->saved_probability),reinterpret_cast<uint8_t*>(a->workspace),a->padded_sequence,a->sequence,logical,a->causal);
 }
 return int(rtPeekAtLastError(RT_THREAD_LEVEL));
}
