// Four Q heads sharing one KV head in the first four rows of an M16 tile. Inference only.
#include <pto/pto-inst.hpp>
#include <initializer_list>
#include "runtime/rt.h"
#include "runtime/config.h"
#include "decode_math_v2.h"
#include "decode_abi_v3.h"
#include "fused_prepare_v16.h"
using namespace pto;
inline uint64_t DecodeBytes(uint32_t n){return uint64_t(16)*n*6+16*64*4;}
__global__ AICORE void PtoDecodeFusedV16(__gm__ uint64_t* ffts,
 __gm__ bfloat16_t* out,__gm__ bfloat16_t* q,__gm__ bfloat16_t* k,__gm__ bfloat16_t* v,
 __gm__ float* mask,__gm__ float* saved,__gm__ uint8_t* workspace,
 uint32_t stride,uint32_t physical,uint32_t mode,uint32_t groups,CopyDesc cq,CopyDesc ck,CopyDesc cv,GuardDesc g0,GuardDesc g1,GuardDesc g2,GuardDesc g3) {
 set_atomic_none();set_mask_norm();
#ifdef __DAV_CUBE__
 set_l1_3d_size(0);set_padding(0);
#else
 set_vector_mask(uint64_t(-1),uint64_t(-1));
#endif
 set_ffts_base_addr(reinterpret_cast<uint64_t>(ffts));
 uint64_t block=2*get_block_idx();
#ifndef __DAV_CUBE__
 block+=get_subblockid();
#endif
 uint64_t kvh=ck.heads,total=cq.batch*kvh;bool active=block<total;uint64_t safeBlock=active?block:0;
 uint64_t kv=safeBlock%kvh,batch=safeBlock/kvh;
 bool directK=mode==15&&ck.ss>=64&&ck.ss<=65535&&ck.ss%16==0;
 bool directV=mode==15&&cv.ss>=64&&cv.ss<=65535&&cv.ss%16==0;
#ifdef __DAV_CUBE__
 wait_flag_dev(3);
#else
 {
  if(active){CopyGroupV16(cq,batch,kv);CopyGroupV16(ck,batch,kv,directK?(physical/128)*128:0);CopyGroupV16(cv,batch,kv,directV?(physical/64)*64:0);
  if(block==0){Guard(g0);Guard(g1);Guard(g2);Guard(g3);}}
 }
 // Each group consumes only its own owned copies. This block-local V->C
 // dependency commits the actual stores before its QK/PV reads.
 ffts_cross_core_sync(PIPE_MTE3,0x21|(3<<8));
#endif

 uint64_t ws=uint64_t(16)*stride*6+16*64*4;auto* base=workspace+safeBlock*ws;auto* scores=reinterpret_cast<__gm__ float*>(base);
 auto* p=reinterpret_cast<__gm__ bfloat16_t*>(base+16*stride*4);
 auto* pv=reinterpret_cast<__gm__ float*>(base+16*stride*6);
 auto* query=q+((batch*kvh+kv)*16)*64;
 auto* value=v+(batch*kvh+kv)*stride*64;
 auto* output=out+((batch*kvh+kv)*groups)*64;
 auto* p32=saved; // Unused compatibility argument; no null-pointer arithmetic.
#ifdef __DAV_CUBE__
 for(uint64_t pair=0;pair<2;++pair){
  uint64_t group=block+pair; if(group>=total)continue; uint64_t groupKv=group%kvh,groupBatch=group/kvh;
  auto* groupScores=reinterpret_cast<__gm__ float*>(workspace+group*ws);
  auto* groupQuery=q+group*16*64;
  for(uint64_t kb=0;kb<stride/64;){
   uint32_t span=kb+2<=stride/64?2:1;
   auto* key=k+(group*stride+kb*64)*64;
   uint32_t keyStride=64;
   if(directK&&(kb+span)*64<=physical){key=reinterpret_cast<__gm__ bfloat16_t*>(ck.src)+groupBatch*ck.sb+groupKv*ck.sh+kb*64*ck.ss;keyStride=ck.ss;}
   if(span==2)Qwen3Qk128(groupScores+kb*64,groupQuery,key,stride,keyStride);else Qwen3QkBlocks(groupScores+kb*64,groupQuery,key,stride,keyStride);
   kb+=span;
  }
 }
 // All disjoint QK score blocks are complete before Vector normalization.
 ffts_cross_core_sync(PIPE_FIX,0x21|(0<<8));
 wait_flag_dev(0);
 for(uint64_t pair=0;pair<2;++pair){
  uint64_t group=block+pair; if(group>=total)continue; uint64_t groupKv=group%kvh,groupBatch=group/kvh;
  auto* groupBase=workspace+group*ws;
  auto* groupP=reinterpret_cast<__gm__ bfloat16_t*>(groupBase+16*stride*4);
  auto* groupPv=reinterpret_cast<__gm__ float*>(groupBase+16*stride*6);
  auto* groupValue=v+group*stride*64;
  auto* originalValue=reinterpret_cast<__gm__ bfloat16_t*>(cv.src)+groupBatch*cv.sb+groupKv*cv.sh;
  Qwen3PvFullV9(groupPv,groupP,groupValue,stride/64,stride,originalValue,directV?cv.ss:0,physical);
 }
 ffts_cross_core_sync(PIPE_FIX,0x21|(1<<8));wait_flag_dev(2);
#else
 wait_flag_dev(0);
 if(active){switch(stride/64){case 1: FullSoftmaxV9<64>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 2: FullSoftmaxV9<128>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 3: FullSoftmaxV9<192>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 4: FullSoftmaxV9<256>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 5: FullSoftmaxV9<320>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 6: FullSoftmaxV9<384>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 7: FullSoftmaxV9<448>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 8: FullSoftmaxV9<512>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 9: FullSoftmaxV9<576>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 10: FullSoftmaxV9<640>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 11: FullSoftmaxV9<704>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 12: FullSoftmaxV9<768>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 13: FullSoftmaxV9<832>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 14: FullSoftmaxV9<896>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 15: FullSoftmaxV9<960>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 16: FullSoftmaxV9<1024>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 17: FullSoftmaxV9<1088>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 18: FullSoftmaxV9<1152>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 19: FullSoftmaxV9<1216>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 20: FullSoftmaxV9<1280>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 21: FullSoftmaxV9<1344>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 22: FullSoftmaxV9<1408>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 23: FullSoftmaxV9<1472>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 24: FullSoftmaxV9<1536>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 25: FullSoftmaxV9<1600>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 26: FullSoftmaxV9<1664>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 27: FullSoftmaxV9<1728>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 28: FullSoftmaxV9<1792>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 29: FullSoftmaxV9<1856>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 30: FullSoftmaxV9<1920>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 31: FullSoftmaxV9<1984>(scores,p,physical,p32,mask+(batch*16)*stride);break;
case 32: FullSoftmaxV9<2048>(scores,p,physical,p32,mask+(batch*16)*stride);break;}}
 ffts_cross_core_sync(PIPE_MTE3,0x21|(0<<8));wait_flag_dev(1);
 if(active) switch(groups){case 3:CastPvGqaV13<3>(pv,output);break;case 7:CastPvGqaV13<7>(pv,output);break;case 2:CastPvGqaV13<2>(pv,output);break;case 4:CastPvGqaV13<4>(pv,output);break;case 5:CastPvGqaV13<5>(pv,output);break;case 6:CastPvGqaV13<6>(pv,output);break;case 8:CastPvGqaV13<8>(pv,output);break;}
 ffts_cross_core_sync(PIPE_MTE3,0x21|(2<<8));
#endif
 pipe_barrier(PIPE_ALL);
}
extern "C" uint64_t pto_decode_workspace_per_block_v2(uint32_t n){return DecodeBytes(n);}
extern "C" int pto_decode_fused_forward_v16(void* stream,const PtoDecodeArgsV3* a,const PrepareArgs* prep){
 if(!stream||!a||!prep||(a->version!=13&&a->version!=14&&a->version!=15)||a->struct_bytes!=sizeof(*a))return -73301;
 if(a->batch!=1&&a->batch!=2&&a->batch!=4)return -73302;
 uint32_t limit=768;
 if(a->key_length<1||a->key_length>limit||a->padded_key_length!=(a->key_length+63)/64*64)return -73303;
 if(a->storage_columns!=a->padded_key_length||a->query_rows!=16)return -73307;
 if(prep->version!=1||prep->bytes!=sizeof(PrepareArgs))return -81601;
 uint64_t groups=prep->copies[0].sequence,kvh=prep->copies[0].heads;
 if(!((kvh==2&&groups==7)||((kvh==3||kvh==5)&&groups==3)))return -81604;
 for(int i=0;i<3;++i){const auto& c=prep->copies[i];
  if(!c.src||c.src%32||c.dst!=(i==0?a->q:(i==1?a->k:a->v))||c.batch!=a->batch||c.heads!=kvh||c.sequence!=(i==0?groups:a->key_length)||c.padded!=(i==0?16:a->padded_key_length))return -81602;}
 for(const auto& g:prep->guards)if(g.base&&(g.base%32||g.elements<256||g.kind>2))return -81603;
 uint64_t blocks=uint64_t(a->batch)*kvh;
 if(a->workspace_bytes<blocks*DecodeBytes(a->padded_key_length))return -73304;
 if(a->version==13&&(!a->probability_scratch||a->probability_scratch%32))return -73305;
 if((a->version==14||a->version==15)&&a->probability_scratch)return -73305;
 for(auto ptr:{a->q,a->k,a->v,a->mask,a->output,a->workspace})if(!ptr||ptr%32)return -73305;
 auto prior=rtGetLastError(RT_THREAD_LEVEL);if(prior)return int(prior);
 uint64_t addr=0;uint32_t len=0;auto status=rtGetC2cCtrlAddr(&addr,&len);
 if(status)return int(status);if(!addr||!len)return -73306;
 PtoDecodeFusedV16<<<(blocks+1)/2,nullptr,stream>>>(reinterpret_cast<uint64_t*>(addr),
 reinterpret_cast<bfloat16_t*>(a->output),reinterpret_cast<bfloat16_t*>(a->q),reinterpret_cast<bfloat16_t*>(a->k),reinterpret_cast<bfloat16_t*>(a->v),reinterpret_cast<float*>(a->mask),reinterpret_cast<float*>(a->probability_scratch),reinterpret_cast<uint8_t*>(a->workspace),a->padded_key_length,a->key_length,a->version,uint32_t(groups),prep->copies[0],prep->copies[1],prep->copies[2],prep->guards[0],prep->guards[1],prep->guards[2],prep->guards[3]);
 return int(rtPeekAtLastError(RT_THREAD_LEVEL));
}
