// v16 actual per-group owned copies. Same BF16 copy and full guard semantics.
#pragma once
struct CopyDesc {uint64_t src,dst,batch,heads,sequence,padded,sb,sh,ss;};
struct GuardDesc {uint64_t base,elements,kind,value;};
struct PrepareArgs {uint32_t version,bytes;CopyDesc copies[3];GuardDesc guards[4];};
static_assert(sizeof(PrepareArgs)==352,"explicit prepare ABI1");
#ifndef __DAV_CUBE__
AICORE inline void CopyGroupV16(CopyDesc a,uint64_t b,uint64_t h,uint64_t begin=0){
 if(!a.src)return;
 using T=Tile<TileType::Vec,bfloat16_t,16,128,BLayout::RowMajor,16,128>;
 using G=GlobalTensor<bfloat16_t,Shape<1,1,1,16,128>,Stride<-1,-1,-1,-1,1>>;
 using R=Tile<TileType::Vec,bfloat16_t,1,128,BLayout::RowMajor,1,128>;
 using RG=GlobalTensor<bfloat16_t,Shape<1,1,1,1,128>,Stride<128,128,128,128,1>>;
 T tile;R tail;TASSIGN(tile,0);TASSIGN(tail,4096);
 for(uint64_t s=begin;s<a.padded;s+=16){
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
