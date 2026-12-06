// One active query padded to 64; independent KV stride up to 768. Inference only.
#include <pto/pto-inst.hpp>
#include <initializer_list>
#include "runtime/rt.h"
#include "runtime/config.h"
#include "decode_math_v2.h"
#include "decode_abi_v3.h"
using namespace pto;
inline uint64_t DecodeBytes(uint32_t n){return uint64_t(16)*n*6+16*128*4;}
__global__ AICORE void PtoDecodeForwardV3(__gm__ uint64_t* ffts,
 __gm__ bfloat16_t* out,__gm__ bfloat16_t* q,__gm__ bfloat16_t* k,__gm__ bfloat16_t* v,
 __gm__ float* mask,__gm__ float* saved,__gm__ uint8_t* workspace,
 uint32_t stride,uint32_t physical) {
 set_atomic_none();set_mask_norm();
#ifdef __DAV_CUBE__
 set_l1_3d_size(0);set_padding(0);
#else
 set_vector_mask(uint64_t(-1),uint64_t(-1));
#endif
 set_ffts_base_addr(reinterpret_cast<uint64_t>(ffts));
 uint64_t block=get_block_idx(),head=block%32,batch=block/32,kv=head/4;
 uint64_t ws=uint64_t(16)*stride*6+16*128*4;auto* base=workspace+block*ws;auto* scores=reinterpret_cast<__gm__ float*>(base);
 auto* p=reinterpret_cast<__gm__ bfloat16_t*>(base+16*stride*4);
 auto* pv=reinterpret_cast<__gm__ float*>(base+16*stride*6);
 auto* query=q+((batch*32+head)*16)*128;
 auto* value=v+(batch*8+kv)*stride*128;
 auto* output=out+((batch*32+head)*16)*128;
 auto* p32=saved+((batch*32+head)*16)*stride;
 for(uint64_t kb=0;kb<stride/64;){
  uint32_t span=kb+2<=stride/64?2:1;
  auto* key=k+((batch*8+kv)*stride+kb*64)*128;
#ifdef __DAV_CUBE__
  if(span==2)Qwen3Qk128(scores+kb*64,query,key,stride);else Qwen3QkBlocks(scores+kb*64,query,key,stride);
  ffts_cross_core_sync(PIPE_FIX,0x21|(0<<8));wait_flag_dev(1);
#else
  wait_flag_dev(0);
  if(get_subblockid()==0)for(uint32_t sub=0;sub<span;++sub)QuantizeAndMaskScoresV9(scores+(kb+sub)*64,mask+(batch*16)*stride+kb*64+sub*64,0.08838834764831845f,stride);
  ffts_cross_core_sync(PIPE_MTE3,0x21|(1<<8));
#endif
  kb+=span;
 }
#ifdef __DAV_CUBE__
 wait_flag_dev(0);Qwen3PvFullV9(pv,p,value,stride/64,stride);
 ffts_cross_core_sync(PIPE_FIX,0x21|(1<<8));wait_flag_dev(2);
#else
 if(get_subblockid()==0){switch(stride/64){case 1: FullSoftmaxV9<64>(scores,p,physical,p32);break;
case 2: FullSoftmaxV9<128>(scores,p,physical,p32);break;
case 3: FullSoftmaxV9<192>(scores,p,physical,p32);break;
case 4: FullSoftmaxV9<256>(scores,p,physical,p32);break;
case 5: FullSoftmaxV9<320>(scores,p,physical,p32);break;
case 6: FullSoftmaxV9<384>(scores,p,physical,p32);break;
case 7: FullSoftmaxV9<448>(scores,p,physical,p32);break;
case 8: FullSoftmaxV9<512>(scores,p,physical,p32);break;
case 9: FullSoftmaxV9<576>(scores,p,physical,p32);break;
case 10: FullSoftmaxV9<640>(scores,p,physical,p32);break;
case 11: FullSoftmaxV9<704>(scores,p,physical,p32);break;
case 12: FullSoftmaxV9<768>(scores,p,physical,p32);break;
case 13: FullSoftmaxV9<832>(scores,p,physical,p32);break;
case 14: FullSoftmaxV9<896>(scores,p,physical,p32);break;
case 15: FullSoftmaxV9<960>(scores,p,physical,p32);break;
case 16: FullSoftmaxV9<1024>(scores,p,physical,p32);break;
case 17: FullSoftmaxV9<1088>(scores,p,physical,p32);break;
case 18: FullSoftmaxV9<1152>(scores,p,physical,p32);break;
case 19: FullSoftmaxV9<1216>(scores,p,physical,p32);break;
case 20: FullSoftmaxV9<1280>(scores,p,physical,p32);break;
case 21: FullSoftmaxV9<1344>(scores,p,physical,p32);break;
case 22: FullSoftmaxV9<1408>(scores,p,physical,p32);break;
case 23: FullSoftmaxV9<1472>(scores,p,physical,p32);break;
case 24: FullSoftmaxV9<1536>(scores,p,physical,p32);break;
case 25: FullSoftmaxV9<1600>(scores,p,physical,p32);break;
case 26: FullSoftmaxV9<1664>(scores,p,physical,p32);break;
case 27: FullSoftmaxV9<1728>(scores,p,physical,p32);break;
case 28: FullSoftmaxV9<1792>(scores,p,physical,p32);break;
case 29: FullSoftmaxV9<1856>(scores,p,physical,p32);break;
case 30: FullSoftmaxV9<1920>(scores,p,physical,p32);break;
case 31: FullSoftmaxV9<1984>(scores,p,physical,p32);break;
case 32: FullSoftmaxV9<2048>(scores,p,physical,p32);break;}}
 ffts_cross_core_sync(PIPE_MTE3,0x21|(0<<8));wait_flag_dev(1);
 if(get_subblockid()==0)CastPvV9(pv,output);
 ffts_cross_core_sync(PIPE_MTE3,0x21|(2<<8));
#endif
 pipe_barrier(PIPE_ALL);
}
extern "C" uint64_t pto_decode_workspace_per_block_v2(uint32_t n){return DecodeBytes(n);}
extern "C" int pto_decode_forward_v3(void* stream,const PtoDecodeArgsV3* a){
 if(!stream||!a||a->version!=3||a->struct_bytes!=sizeof(*a))return -73301;
 if(a->batch!=1&&a->batch!=2&&a->batch!=4)return -73302;
 uint32_t limit=768;
 if(a->key_length<1||a->key_length>limit||a->padded_key_length!=(a->key_length+63)/64*64)return -73303;
 if(a->storage_columns!=a->padded_key_length||a->query_rows!=16)return -73307;
 uint64_t blocks=uint64_t(a->batch)*32;
 if(a->workspace_bytes<blocks*DecodeBytes(a->padded_key_length))return -73304;
 for(auto ptr:{a->q,a->k,a->v,a->mask,a->output,a->probability_scratch,a->workspace})if(!ptr||ptr%32)return -73305;
 auto prior=rtGetLastError(RT_THREAD_LEVEL);if(prior)return int(prior);
 uint64_t addr=0;uint32_t len=0;auto status=rtGetC2cCtrlAddr(&addr,&len);
 if(status)return int(status);if(!addr||!len)return -73306;
 PtoDecodeForwardV3<<<blocks,nullptr,stream>>>(reinterpret_cast<uint64_t*>(addr),
 reinterpret_cast<bfloat16_t*>(a->output),reinterpret_cast<bfloat16_t*>(a->q),reinterpret_cast<bfloat16_t*>(a->k),reinterpret_cast<bfloat16_t*>(a->v),reinterpret_cast<float*>(a->mask),reinterpret_cast<float*>(a->probability_scratch),reinterpret_cast<uint8_t*>(a->workspace),a->padded_key_length,a->key_length);
 return int(rtPeekAtLastError(RT_THREAD_LEVEL));
}
