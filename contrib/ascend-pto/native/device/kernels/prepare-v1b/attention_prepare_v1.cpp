// Independent preparation prototype. Not selected or measured yet.
// Real stride-aware BF16 copies + zero padded rows + all typed guard bytes.
#include <pto/pto-inst.hpp>
#include "runtime/rt.h"
#include "runtime/config.h"
using namespace pto;
struct CopyDesc {uint64_t src,dst,batch,heads,sequence,padded,sb,sh,ss;};
struct GuardDesc {uint64_t base,elements,kind,value;};
struct PrepareArgs {uint32_t version,bytes;CopyDesc copies[3];GuardDesc guards[4];};
static_assert(sizeof(PrepareArgs)==352,"explicit prepare ABI1");
#ifndef __DAV_CUBE__
AICORE inline void CopyRows(CopyDesc a){
 if(!a.src)return;
 using T=Tile<TileType::Vec,bfloat16_t,16,128,BLayout::RowMajor,16,128>;
 using G=GlobalTensor<bfloat16_t,Shape<1,1,1,16,128>,Stride<-1,-1,-1,-1,1>>;
 using R=Tile<TileType::Vec,bfloat16_t,1,128,BLayout::RowMajor,1,128>;
 using RG=GlobalTensor<bfloat16_t,Shape<1,1,1,1,128>,Stride<128,128,128,128,1>>;
 T tile;R tail;TASSIGN(tile,0);TASSIGN(tail,4096);
 for(uint64_t block=get_block_idx();block<a.batch*a.heads*(a.padded/16);block+=get_block_num()){
  uint64_t s=(block%(a.padded/16))*16,h=(block/(a.padded/16))%a.heads,b=block/(a.padded/16*a.heads);
  auto* source=reinterpret_cast<__gm__ bfloat16_t*>(a.src)+b*a.sb+h*a.sh+s*a.ss;
  auto* dest=reinterpret_cast<__gm__ bfloat16_t*>(a.dst)+((b*a.heads+h)*a.padded+s)*128;
  G output(dest,{}, {2048,2048,2048,128,1});
  if(s+16<=a.sequence){
   G input(source,{}, {int64_t(16*a.ss),int64_t(16*a.ss),int64_t(16*a.ss),int64_t(a.ss),1});TLOAD(tile,input);
   set_flag(PIPE_MTE2,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_MTE3,EVENT_ID0);
   TSTORE(output,tile);pipe_barrier(PIPE_ALL);
  }else{
   TEXPANDS(tile,bfloat16_t(0));set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
   TSTORE(output,tile);pipe_barrier(PIPE_ALL);
   for(uint64_t row=0;row<16&&s+row<a.sequence;++row){
    RG input(source+row*a.ss),single(dest+row*128);TLOAD(tail,input);
    set_flag(PIPE_MTE2,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_MTE3,EVENT_ID0);
    TSTORE(single,tail);pipe_barrier(PIPE_ALL);
   }
  }
 }
}
template<typename D>
AICORE inline void FillGuard(GuardDesc a){
 using T=Tile<TileType::Vec,D,1,128,BLayout::RowMajor,1,128>;
 using G=GlobalTensor<D,Shape<1,1,1,1,128>,Stride<128,128,128,128,1>>;
 T tile;TASSIGN(tile,0);TEXPANDS(tile,D(a.value));
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
 auto* base=reinterpret_cast<__gm__ D*>(a.base);G first(base),last(base+a.elements-128);TSTORE(first,tile);TSTORE(last,tile);pipe_barrier(PIPE_ALL);
}
AICORE inline void Guard(GuardDesc a){
 if(!a.base)return;
 if(a.kind==1)FillGuard<uint16_t>(a);
 else if(a.kind==2)FillGuard<uint32_t>(a);
 else FillGuard<uint8_t>(a);
}
#endif

struct PolicyPrepareArgs {PrepareArgs prep;uint64_t saved,rows,saved_bytes;};
static_assert(sizeof(PolicyPrepareArgs)==376,"separate policy preparation ABI");
#ifndef __DAV_CUBE__
AICORE inline void PolicyMasks(uint64_t saved,uint64_t rows,uint64_t saved_bytes){
 if(!saved)return;
 using I=Tile<TileType::Vec,int32_t,1,1024,BLayout::RowMajor,1,1024>;
 using F=Tile<TileType::Vec,float,1,1024,BLayout::RowMajor,1,1024>;
 using F256=Tile<TileType::Vec,float,1,256,BLayout::RowMajor,1,256>;
 using M=Tile<TileType::Vec,uint8_t,1,128,BLayout::RowMajor,1,128>;
 using M32=Tile<TileType::Vec,uint8_t,1,32,BLayout::RowMajor,1,32>;
 using GF=GlobalTensor<float,Shape<1,1,1,1,256>,Stride<256,256,256,256,1>>;
 using GM=GlobalTensor<uint8_t,Shape<1,1,1,1,128>,Stride<128,128,128,128,1>>;
 I index;F sequence;F256 short_sequence,zero,output,tmp;M bits;M32 short_bits;
 TASSIGN(index,0);TASSIGN(sequence,4096);TASSIGN(short_sequence,4096);
 TASSIGN(bits,8192);TASSIGN(short_bits,8192);TASSIGN(zero,8448);TASSIGN(output,9472);TASSIGN(tmp,11264);
 TCI<I,int32_t,0>(index,0);
 set_flag(PIPE_S,PIPE_V,EVENT_ID0);wait_flag(PIPE_S,PIPE_V,EVENT_ID0);
 TCVT(sequence,index,RoundMode::CAST_RINT);TEXPANDS(zero,0.0f);pipe_barrier(PIPE_V);
 // The general backward reads the original 128x128 additive triangle.
 // Store the first128 lanes of the same vector comparison used by wide masks.
 using F128=Tile<TileType::Vec,float,1,128,BLayout::RowMajor,1,128>;
 using GF128=GlobalTensor<float,Shape<1,1,1,1,128>,Stride<128,128,128,128,1>>;
 F128 old_output;TASSIGN(old_output,9472);
 for(uint32_t row=get_block_idx();row<128;row+=get_block_num()){
  TCMPS(short_bits,short_sequence,float(int32_t(row)),CmpMode::LE);pipe_barrier(PIPE_V);
  TSELS(output,short_bits,zero,tmp,-__builtin_inff());
  set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
  GF128 dest(reinterpret_cast<__gm__ float*>(saved+rows*8)+row*128);TSTORE(dest,old_output);pipe_barrier(PIPE_ALL);
 }
 for(uint32_t row=get_block_idx();row<256;row+=get_block_num()){
  uint32_t triangle=row/128,r=row%128;
  TCMPS(short_bits,short_sequence,float(int32_t(r+128*triangle)),CmpMode::LE);pipe_barrier(PIPE_V);
  TSELS(output,short_bits,zero,tmp,-__builtin_inff());
  set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
  GF dest(reinterpret_cast<__gm__ float*>(saved+rows*8+65536)+row*256);TSTORE(dest,output);pipe_barrier(PIPE_ALL);
 }
 for(uint32_t row=get_block_idx();row<1024;row+=get_block_num()){
  uint32_t triangle=row/128,r=row%128;
  TCMPS(bits,sequence,float(int32_t(r+128*triangle)),CmpMode::LE);
  set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
  GM dest(reinterpret_cast<__gm__ uint8_t*>(saved+saved_bytes-131072)+row*128);TSTORE(dest,bits);pipe_barrier(PIPE_ALL);
 }
}
#endif

__global__ AICORE void PrepareKernel(__gm__ uint64_t* ffts,CopyDesc a,CopyDesc b,CopyDesc c,GuardDesc g0,GuardDesc g1,GuardDesc g2,GuardDesc g3,uint64_t saved,uint64_t rows,uint64_t saved_bytes){
 set_atomic_none();set_mask_norm();set_ffts_base_addr(reinterpret_cast<uint64_t>(ffts));
#ifndef __DAV_CUBE__
 if(get_subblockid()==0){
  set_vector_mask(uint64_t(-1),uint64_t(-1));CopyRows(a);CopyRows(b);CopyRows(c);
  if(get_block_idx()==0){Guard(g0);Guard(g1);Guard(g2);Guard(g3);}
  PolicyMasks(saved,rows,saved_bytes);
 }
#endif
 pipe_barrier(PIPE_ALL);
#ifdef __DAV_CUBE__
 wait_flag_dev(0);ffts_cross_core_sync(PIPE_FIX,0x21|(1<<8));
#else
 ffts_cross_core_sync(PIPE_MTE3,0x21|(0<<8));wait_flag_dev(1);
#endif
}
extern "C" int pto_attention_prepare_v1(void* stream,const PrepareArgs* a){
 if(!stream||!a||a->version!=1||a->bytes!=sizeof(*a))return -73601;
 for(const auto& c:a->copies)if(c.src&&(!c.dst||c.src%32||c.dst%32||!c.batch||c.batch>4||!c.heads||c.heads>32||!c.sequence||c.padded>2048||c.sequence>c.padded||c.padded%16))return -73602;
 for(const auto& g:a->guards)if(g.base&&(g.base%32||g.elements<256||g.kind>2))return -73603;
 auto prior=rtGetLastError(RT_THREAD_LEVEL);if(prior)return int(prior);
 uint64_t addr=0;uint32_t len=0;auto rc=rtGetC2cCtrlAddr(&addr,&len);if(rc)return int(rc);if(!addr||!len)return -73604;
 PrepareKernel<<<32,nullptr,stream>>>(reinterpret_cast<uint64_t*>(addr),a->copies[0],a->copies[1],a->copies[2],a->guards[0],a->guards[1],a->guards[2],a->guards[3],0,0,0);
 return int(rtPeekAtLastError(RT_THREAD_LEVEL));
}

extern "C" int pto_attention_prepare_policy_v1(void* stream,const PolicyPrepareArgs* a){
 if(!stream||!a||a->prep.version!=1||a->prep.bytes!=sizeof(PrepareArgs))return -73611;
 if(!a->saved||a->saved%32||!a->rows||a->rows>4*64*8192||a->rows%256||a->saved_bytes!=a->rows*264+458752)return -73612;
 for(const auto& c:a->prep.copies)if(c.src)return -73613;
 for(const auto& g:a->prep.guards)if(g.base&&(g.base%32||g.elements<256||g.kind>2))return -73614;
 auto prior=rtGetLastError(RT_THREAD_LEVEL);if(prior)return int(prior);
 uint64_t addr=0;uint32_t len=0;auto rc=rtGetC2cCtrlAddr(&addr,&len);if(rc)return int(rc);if(!addr||!len)return -73615;
 PrepareKernel<<<32,nullptr,stream>>>(reinterpret_cast<uint64_t*>(addr),a->prep.copies[0],a->prep.copies[1],a->prep.copies[2],a->prep.guards[0],a->prep.guards[1],a->prep.guards[2],a->prep.guards[3],a->saved,a->rows,a->saved_bytes);
 return int(rtPeekAtLastError(RT_THREAD_LEVEL));
}
