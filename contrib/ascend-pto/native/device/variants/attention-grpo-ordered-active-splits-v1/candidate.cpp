#include <initializer_list>
// EXPERIMENTAL direct ordered dK/dV partial stores; no production dispatch change.
// UNQUALIFIED Q128/K256 backward; dQ partial accumulation returns to GM.
// Triangle contract: contiguous128x128 then two128x256 masks (diagonals1,129).
// Non256-aligned lengths use original adaptive5 implementation and mask prefix.
#include "../../kernels/streaming_backward_dqacc_adaptive5.cpp"
#include "../../kernels/streaming_forward_wide256_body.h"
constexpr uint64_t KV256_SLOT=2098176;
#ifdef __DAV_CUBE__
AICORE inline void DqQ256CachedK(__gm__ float* output,__gm__ bfloat16_t* ds,uint32_t bank,bool first){
 using AG=GlobalTensor<bfloat16_t,Shape<1,1,1,128,128>,Stride<131072,131072,131072,1024,1>>;
 using BG=GlobalTensor<bfloat16_t,Shape<1,1,1,128,128>,Stride<16384,16384,16384,128,1>>;
 using OG=GlobalTensor<float,Shape<1,1,1,128,128>,Stride<16384,16384,16384,128,1>>;
 using MT=Tile<TileType::Mat,bfloat16_t,128,128,BLayout::ColMajor,128,128,SLayout::RowMajor,512>;
 MT am[4],bm[4];TileLeft<bfloat16_t,128,128,128,128> left[2];TileRight<bfloat16_t,128,128,128,128> right[2];TileAcc<float,128,128,128,128> acc[2];
 for(uint32_t i=0;i<4;++i){TASSIGN(am[i],131072+i*32768);}
 for(uint32_t i=0;i<4;++i){TASSIGN(bm[i],bank*262144+i*32768);}
 TASSIGN(left[0],0);TASSIGN(left[1],32768);TASSIGN(right[0],0);TASSIGN(right[1],32768);TASSIGN(acc[0],0);TASSIGN(acc[1],65536);

 set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID0);set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID1);
 set_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);set_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
 for(uint32_t qi=0;qi<2;++qi){
  event_t out_slot=static_cast<event_t>(qi&1);
  for(uint32_t ki=0;ki<4;++ki){
   event_t slot=static_cast<event_t>(ki&1);AG a(ds+qi*131072+ki*128+(ki/2)*256);
   wait_flag(PIPE_MTE1,PIPE_MTE2,slot);TLOAD(am[ki],a);set_flag(PIPE_MTE2,PIPE_MTE1,slot);
   wait_flag(PIPE_M,PIPE_MTE1,slot);wait_flag(PIPE_MTE2,PIPE_MTE1,slot);
   TEXTRACT(left[ki&1],am[ki],0,0);TEXTRACT(right[ki&1],bm[ki],0,0);
   set_flag(PIPE_MTE1,PIPE_MTE2,slot);set_flag(PIPE_MTE1,PIPE_M,slot);wait_flag(PIPE_MTE1,PIPE_M,slot);
   if(ki==0){if(qi>=2)wait_flag(PIPE_FIX,PIPE_M,out_slot);TMATMUL(acc[qi&1],left[ki&1],right[ki&1]);}
   else TMATMUL_ACC(acc[qi&1],acc[qi&1],left[ki&1],right[ki&1]);
   set_flag(PIPE_M,PIPE_MTE1,slot);
  }
  set_flag(PIPE_M,PIPE_FIX,out_slot);wait_flag(PIPE_M,PIPE_FIX,out_slot);OG o(output+qi*16384);
  TSTORE<TileAcc<float,128,128,128,128>,OG,AtomicType::AtomicAdd>(o,acc[qi&1]);
  set_flag(PIPE_FIX,PIPE_M,out_slot);
 }
 wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID1);
 wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
 wait_flag(PIPE_FIX,PIPE_M,EVENT_ID0);wait_flag(PIPE_FIX,PIPE_M,EVENT_ID1);pipe_barrier(PIPE_ALL);
}
AICORE inline void ScoresQ256K512(__gm__ float* score,__gm__ float* dp,
 __gm__ bfloat16_t* q,__gm__ bfloat16_t* k,__gm__ bfloat16_t* dy,__gm__ bfloat16_t* v,bool load_query,uint32_t bank){
 using AG=GlobalTensor<bfloat16_t,Shape<1,1,1,256,128>,Stride<32768,32768,32768,128,1>>;
 using BG=GlobalTensor<bfloat16_t,Shape<1,1,1,128,128>,Stride<16384,16384,16384,1,128>,Layout::DN>;
 using OG=GlobalTensor<float,Shape<1,1,1,128,128>,Stride<65536,65536,65536,512,1>>;
 using AM=Tile<TileType::Mat,bfloat16_t,256,128,BLayout::ColMajor,256,128,SLayout::RowMajor,512>;
 using BM=Tile<TileType::Mat,bfloat16_t,128,128,BLayout::RowMajor,128,128,SLayout::ColMajor,512>;
 AM am[2];BM bm[8];TileLeft<bfloat16_t,128,128,128,128> left[2];TileRight<bfloat16_t,128,128,128,128> right[2];TileAcc<float,128,128,128,128> acc[2];
 TASSIGN(am[0],393216);TASSIGN(am[1],458752);
 TASSIGN(bm[0],bank*262144+0);
 TASSIGN(bm[1],bank*262144+32768);
 TASSIGN(bm[2],bank*262144+65536);
 TASSIGN(bm[3],bank*262144+98304);
 TASSIGN(bm[4],131072);
 TASSIGN(bm[5],163840);
 TASSIGN(bm[6],196608);
 TASSIGN(bm[7],229376);
 TASSIGN(left[0],0);TASSIGN(left[1],32768);TASSIGN(right[0],0);TASSIGN(right[1],32768);TASSIGN(acc[0],0);TASSIGN(acc[1],65536);
 if(load_query){AG aq(q),ady(dy);TLOAD(am[0],aq);TLOAD(am[1],ady);}
 BG b0(k+0);TLOAD(bm[0],b0);set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID0);
 BG b1(k+16384);TLOAD(bm[1],b1);set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID1);
 BG b2(k+32768);TLOAD(bm[2],b2);set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID2);
 BG b3(k+49152);TLOAD(bm[3],b3);set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID3);
 BG b4(v+0);TLOAD(bm[4],b4);set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID4);
 BG b5(v+16384);TLOAD(bm[5],b5);set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID5);
 BG b6(v+32768);TLOAD(bm[6],b6);set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID6);
 BG b7(v+49152);TLOAD(bm[7],b7);set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID7);

 for(uint32_t qi=0;qi<2;++qi){
  for(uint32_t i=0;i<8;++i){
   event_t slot=static_cast<event_t>(i&1);
   if(qi==0)wait_flag(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(i));
   if(qi*8+i>=2)wait_flag(PIPE_M,PIPE_MTE1,slot);
   TEXTRACT(right[i&1],bm[i],0,0);if(!(i%4))TEXTRACT(left[i/4],am[i/4],qi*128,0);
   set_flag(PIPE_MTE1,PIPE_M,slot);wait_flag(PIPE_MTE1,PIPE_M,slot);
   if(qi*8+i>=2)wait_flag(PIPE_FIX,PIPE_M,slot);
   TMATMUL(acc[i&1],left[i/4],right[i&1]);set_flag(PIPE_M,PIPE_MTE1,slot);
   set_flag(PIPE_M,PIPE_FIX,slot);wait_flag(PIPE_M,PIPE_FIX,slot);
   OG o((i<4?score:dp)+qi*65536+(i%4)*128);TSTORE(o,acc[i&1]);set_flag(PIPE_FIX,PIPE_M,slot);
  }
  if(qi==0){if(bank)ffts_cross_core_sync(PIPE_FIX,0x21|(7<<8));else ffts_cross_core_sync(PIPE_FIX,0x21|(3<<8));}
 }
 wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
 wait_flag(PIPE_FIX,PIPE_M,EVENT_ID0);wait_flag(PIPE_FIX,PIPE_M,EVENT_ID1);pipe_barrier(PIPE_ALL);
}
AICORE inline void DkdvQ256K512(__gm__ float* dk,__gm__ float* dv,
 __gm__ bfloat16_t* ds,__gm__ bfloat16_t* p,uint32_t bank,bool first){
 using AG=GlobalTensor<bfloat16_t,Shape<1,1,1,128,128>,Stride<131072,131072,131072,1,1024>,Layout::DN>;
 using OG=GlobalTensor<float,Shape<1,1,1,128,128>,Stride<16384,16384,16384,128,1>>;
 using AM=Tile<TileType::Mat,bfloat16_t,128,128,BLayout::RowMajor,128,128,SLayout::ColMajor,512>;
 using BM=Tile<TileType::Mat,bfloat16_t,256,128,BLayout::ColMajor,256,128,SLayout::RowMajor,512>;
 AM am[2],cached_ds[4];BM bm[2];TileLeft<bfloat16_t,128,128,128,128> left[2];TileRight<bfloat16_t,128,128,128,128> right[2];TileRight<bfloat16_t,256,128,256,128> right_full;TileAcc<float,128,128,128,128> acc[2];
 TASSIGN(am[0],bank*262144);TASSIGN(am[1],bank*262144+32768);
 for(uint32_t i=0;i<4;++i){TASSIGN(cached_ds[i],131072+i*32768);}
 TASSIGN(bm[0],393216);TASSIGN(bm[1],458752);TASSIGN(right_full,0);
 TASSIGN(left[0],0);TASSIGN(left[1],32768);TASSIGN(right[0],0);TASSIGN(right[1],32768);TASSIGN(acc[0],0);TASSIGN(acc[1],65536);
 set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID0);set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID1);
 set_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);set_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
 for(uint32_t output=0;output<8;++output){
  event_t out_slot=static_cast<event_t>(output&1);
  for(uint32_t qi=0;qi<2;++qi){
   event_t slot=static_cast<event_t>(qi&1);AG a((output<4?ds:p)+qi*131072+(output%4)*128+((output%4)/2)*256);
   bool cached=(output<4 && qi==1);
   if(!cached){wait_flag(PIPE_MTE1,PIPE_MTE2,slot);TLOAD(am[qi&1],a);set_flag(PIPE_MTE2,PIPE_MTE1,slot);}
   wait_flag(PIPE_M,PIPE_MTE1,slot);
   if(cached)TEXTRACT(left[qi&1],cached_ds[output],0,0);
   else {wait_flag(PIPE_MTE2,PIPE_MTE1,slot);TEXTRACT(left[qi&1],am[qi&1],0,0);}
   if(qi==0 && !(output%4)){
    // Full L0B overwrite must wait for both K128 operand users.
    wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);TEXTRACT(right_full,bm[output/4],0,0);set_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
   }
   if(!cached)set_flag(PIPE_MTE1,PIPE_MTE2,slot);set_flag(PIPE_MTE1,PIPE_M,slot);wait_flag(PIPE_MTE1,PIPE_M,slot);
   if(qi==0){if(output>=2)wait_flag(PIPE_FIX,PIPE_M,out_slot);TMATMUL(acc[output&1],left[qi&1],right[qi&1]);}
   else TMATMUL_ACC(acc[output&1],acc[output&1],left[qi&1],right[qi&1]);
   set_flag(PIPE_M,PIPE_MTE1,slot);
  }
  set_flag(PIPE_M,PIPE_FIX,out_slot);wait_flag(PIPE_M,PIPE_FIX,out_slot);
  OG o((output<4?dk:dv)+(output%4)*16384);
  TSTORE<TileAcc<float,128,128,128,128>,OG,AtomicType::AtomicAdd>(o,acc[output&1]);
  set_flag(PIPE_FIX,PIPE_M,out_slot);
 }
  wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID1);
  wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
 wait_flag(PIPE_FIX,PIPE_M,EVENT_ID0);wait_flag(PIPE_FIX,PIPE_M,EVENT_ID1);pipe_barrier(PIPE_ALL);
}

AICORE inline void DqQ256CachedKClipped(__gm__ float* output,__gm__ bfloat16_t* ds,uint32_t bank,bool first){
 constexpr uint32_t keyBlocks=2;
 using AG=GlobalTensor<bfloat16_t,Shape<1,1,1,128,128>,Stride<131072,131072,131072,1024,1>>;
 using BG=GlobalTensor<bfloat16_t,Shape<1,1,1,128,128>,Stride<16384,16384,16384,128,1>>;
 using OG=GlobalTensor<float,Shape<1,1,1,128,128>,Stride<16384,16384,16384,128,1>>;
 using MT=Tile<TileType::Mat,bfloat16_t,128,128,BLayout::ColMajor,128,128,SLayout::RowMajor,512>;
 MT am[4],bm[4];TileLeft<bfloat16_t,128,128,128,128> left[2];TileRight<bfloat16_t,128,128,128,128> right[2];TileAcc<float,128,128,128,128> acc[2];
 for(uint32_t i=0;i<4;++i){TASSIGN(am[i],131072+i*32768);}
 for(uint32_t i=0;i<4;++i){TASSIGN(bm[i],bank*262144+i*32768);}
 TASSIGN(left[0],0);TASSIGN(left[1],32768);TASSIGN(right[0],0);TASSIGN(right[1],32768);TASSIGN(acc[0],0);TASSIGN(acc[1],65536);

 set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID0);set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID1);
 set_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);set_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
 for(uint32_t qi=0;qi<2;++qi){
  event_t out_slot=static_cast<event_t>(qi&1);
  for(uint32_t ki=0;ki<keyBlocks;++ki){
   event_t slot=static_cast<event_t>(ki&1);AG a(ds+qi*131072+ki*128+(ki/2)*256);
   wait_flag(PIPE_MTE1,PIPE_MTE2,slot);TLOAD(am[ki],a);set_flag(PIPE_MTE2,PIPE_MTE1,slot);
   wait_flag(PIPE_M,PIPE_MTE1,slot);wait_flag(PIPE_MTE2,PIPE_MTE1,slot);
   TEXTRACT(left[ki&1],am[ki],0,0);TEXTRACT(right[ki&1],bm[ki],0,0);
   set_flag(PIPE_MTE1,PIPE_MTE2,slot);set_flag(PIPE_MTE1,PIPE_M,slot);wait_flag(PIPE_MTE1,PIPE_M,slot);
   if(ki==0){if(qi>=2)wait_flag(PIPE_FIX,PIPE_M,out_slot);TMATMUL(acc[qi&1],left[ki&1],right[ki&1]);}
   else TMATMUL_ACC(acc[qi&1],acc[qi&1],left[ki&1],right[ki&1]);
   set_flag(PIPE_M,PIPE_MTE1,slot);
  }
  set_flag(PIPE_M,PIPE_FIX,out_slot);wait_flag(PIPE_M,PIPE_FIX,out_slot);OG o(output+qi*16384);
  TSTORE<TileAcc<float,128,128,128,128>,OG,AtomicType::AtomicAdd>(o,acc[qi&1]);
  set_flag(PIPE_FIX,PIPE_M,out_slot);
 }
 wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID1);
 wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
 wait_flag(PIPE_FIX,PIPE_M,EVENT_ID0);wait_flag(PIPE_FIX,PIPE_M,EVENT_ID1);pipe_barrier(PIPE_ALL);
}
AICORE inline void ScoresQ256K512Clipped(__gm__ float* score,__gm__ float* dp,
 __gm__ bfloat16_t* q,__gm__ bfloat16_t* k,__gm__ bfloat16_t* dy,__gm__ bfloat16_t* v,bool load_query,uint32_t bank){
 constexpr uint32_t keyBlocks=2;
 using AG=GlobalTensor<bfloat16_t,Shape<1,1,1,256,128>,Stride<32768,32768,32768,128,1>>;
 using BG=GlobalTensor<bfloat16_t,Shape<1,1,1,128,128>,Stride<16384,16384,16384,1,128>,Layout::DN>;
 using OG=GlobalTensor<float,Shape<1,1,1,128,128>,Stride<65536,65536,65536,512,1>>;
 using AM=Tile<TileType::Mat,bfloat16_t,256,128,BLayout::ColMajor,256,128,SLayout::RowMajor,512>;
 using BM=Tile<TileType::Mat,bfloat16_t,128,128,BLayout::RowMajor,128,128,SLayout::ColMajor,512>;
 AM am[2];BM bm[8];TileLeft<bfloat16_t,128,128,128,128> left[2];TileRight<bfloat16_t,128,128,128,128> right[2];TileAcc<float,128,128,128,128> acc[2];
 TASSIGN(am[0],393216);TASSIGN(am[1],458752);
 TASSIGN(bm[0],bank*262144+0);
 TASSIGN(bm[1],bank*262144+32768);
 TASSIGN(bm[2],bank*262144+65536);
 TASSIGN(bm[3],bank*262144+98304);
 TASSIGN(bm[4],131072);
 TASSIGN(bm[5],163840);
 TASSIGN(bm[6],196608);
 TASSIGN(bm[7],229376);
 TASSIGN(left[0],0);TASSIGN(left[1],32768);TASSIGN(right[0],0);TASSIGN(right[1],32768);TASSIGN(acc[0],0);TASSIGN(acc[1],65536);
 if(load_query){AG aq(q),ady(dy);TLOAD(am[0],aq);TLOAD(am[1],ady);}
 BG b0(k+0);TLOAD(bm[0],b0);set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID0);
 BG b1(k+16384);TLOAD(bm[1],b1);set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID1);
 if(keyBlocks>2){BG b2(k+32768);TLOAD(bm[2],b2);set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID2);}
 if(keyBlocks>2){BG b3(k+49152);TLOAD(bm[3],b3);set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID3);}
 BG b4(v+0);TLOAD(bm[4],b4);set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID4);
 BG b5(v+16384);TLOAD(bm[5],b5);set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID5);
 if(keyBlocks>2){BG b6(v+32768);TLOAD(bm[6],b6);set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID6);}
 if(keyBlocks>2){BG b7(v+49152);TLOAD(bm[7],b7);set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID7);}

 for(uint32_t qi=0;qi<2;++qi){
  for(uint32_t i=0;i<8;++i){
   if(i%4>=keyBlocks)continue;
   event_t slot=static_cast<event_t>(i&1);
   if(qi==0)wait_flag(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(i));
   if(qi*8+i>=2)wait_flag(PIPE_M,PIPE_MTE1,slot);
   TEXTRACT(right[i&1],bm[i],0,0);if(!(i%4))TEXTRACT(left[i/4],am[i/4],qi*128,0);
   set_flag(PIPE_MTE1,PIPE_M,slot);wait_flag(PIPE_MTE1,PIPE_M,slot);
   if(qi*8+i>=2)wait_flag(PIPE_FIX,PIPE_M,slot);
   TMATMUL(acc[i&1],left[i/4],right[i&1]);set_flag(PIPE_M,PIPE_MTE1,slot);
   set_flag(PIPE_M,PIPE_FIX,slot);wait_flag(PIPE_M,PIPE_FIX,slot);
   OG o((i<4?score:dp)+qi*65536+(i%4)*128);TSTORE(o,acc[i&1]);set_flag(PIPE_FIX,PIPE_M,slot);
  }
  if(qi==0){if(bank)ffts_cross_core_sync(PIPE_FIX,0x21|(7<<8));else ffts_cross_core_sync(PIPE_FIX,0x21|(3<<8));}
 }
 wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
 wait_flag(PIPE_FIX,PIPE_M,EVENT_ID0);wait_flag(PIPE_FIX,PIPE_M,EVENT_ID1);pipe_barrier(PIPE_ALL);
}
AICORE inline void DkdvQ256K512Clipped(__gm__ float* dk,__gm__ float* dv,
 __gm__ bfloat16_t* ds,__gm__ bfloat16_t* p,uint32_t bank,bool first){
 constexpr uint32_t keyBlocks=2;
 using AG=GlobalTensor<bfloat16_t,Shape<1,1,1,128,128>,Stride<131072,131072,131072,1,1024>,Layout::DN>;
 using OG=GlobalTensor<float,Shape<1,1,1,128,128>,Stride<16384,16384,16384,128,1>>;
 using AM=Tile<TileType::Mat,bfloat16_t,128,128,BLayout::RowMajor,128,128,SLayout::ColMajor,512>;
 using BM=Tile<TileType::Mat,bfloat16_t,256,128,BLayout::ColMajor,256,128,SLayout::RowMajor,512>;
 AM am[2],cached_ds[4];BM bm[2];TileLeft<bfloat16_t,128,128,128,128> left[2];TileRight<bfloat16_t,128,128,128,128> right[2];TileRight<bfloat16_t,256,128,256,128> right_full;TileAcc<float,128,128,128,128> acc[2];
 TASSIGN(am[0],bank*262144);TASSIGN(am[1],bank*262144+32768);
 for(uint32_t i=0;i<4;++i){TASSIGN(cached_ds[i],131072+i*32768);}
 TASSIGN(bm[0],393216);TASSIGN(bm[1],458752);TASSIGN(right_full,0);
 TASSIGN(left[0],0);TASSIGN(left[1],32768);TASSIGN(right[0],0);TASSIGN(right[1],32768);TASSIGN(acc[0],0);TASSIGN(acc[1],65536);
 set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID0);set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID1);
 set_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);set_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
 for(uint32_t output=0;output<8;++output){
  if(output%4>=keyBlocks)continue;
  event_t out_slot=static_cast<event_t>(output&1);
  for(uint32_t qi=0;qi<2;++qi){
   event_t slot=static_cast<event_t>(qi&1);AG a((output<4?ds:p)+qi*131072+(output%4)*128+((output%4)/2)*256);
   bool cached=(output<4 && qi==1);
   if(!cached){wait_flag(PIPE_MTE1,PIPE_MTE2,slot);TLOAD(am[qi&1],a);set_flag(PIPE_MTE2,PIPE_MTE1,slot);}
   wait_flag(PIPE_M,PIPE_MTE1,slot);
   if(cached)TEXTRACT(left[qi&1],cached_ds[output],0,0);
   else {wait_flag(PIPE_MTE2,PIPE_MTE1,slot);TEXTRACT(left[qi&1],am[qi&1],0,0);}
   if(qi==0 && !(output%4)){
    // Full L0B overwrite must wait for both K128 operand users.
    wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);TEXTRACT(right_full,bm[output/4],0,0);set_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
   }
   if(!cached)set_flag(PIPE_MTE1,PIPE_MTE2,slot);set_flag(PIPE_MTE1,PIPE_M,slot);wait_flag(PIPE_MTE1,PIPE_M,slot);
   if(qi==0){if(output>=2)wait_flag(PIPE_FIX,PIPE_M,out_slot);TMATMUL(acc[output&1],left[qi&1],right[qi&1]);}
   else TMATMUL_ACC(acc[output&1],acc[output&1],left[qi&1],right[qi&1]);
   set_flag(PIPE_M,PIPE_MTE1,slot);
  }
  set_flag(PIPE_M,PIPE_FIX,out_slot);wait_flag(PIPE_M,PIPE_FIX,out_slot);
  OG o((output<4?dk:dv)+(output%4)*16384);
  TSTORE<TileAcc<float,128,128,128,128>,OG,AtomicType::AtomicAdd>(o,acc[output&1]);
  set_flag(PIPE_FIX,PIPE_M,out_slot);
 }
  wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID1);
  wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
 wait_flag(PIPE_FIX,PIPE_M,EVENT_ID0);wait_flag(PIPE_FIX,PIPE_M,EVENT_ID1);pipe_barrier(PIPE_ALL);
}

#else
AICORE inline void RecomputeRows32(__gm__ float* scores,__gm__ float* dp,__gm__ float* m,__gm__ float* l,
 __gm__ float* delta,__gm__ bfloat16_t* p,__gm__ bfloat16_t* ds){
 using M=Tile<TileType::Vec,float,32,256,BLayout::RowMajor,32,256>;
 using F=Tile<TileType::Vec,float,1,8192,BLayout::RowMajor,1,8192>;
 using BF=Tile<TileType::Vec,bfloat16_t,1,8192,BLayout::RowMajor,1,8192>;
 using BM=Tile<TileType::Vec,bfloat16_t,32,256,BLayout::RowMajor,32,256>;
 using R=Tile<TileType::Vec,float,1,64,BLayout::RowMajor,1,64>;
 using C=Tile<TileType::Vec,float,32,1,BLayout::ColMajor,32,1>;
 using G=GlobalTensor<float,Shape<1,1,1,32,256>,Stride<16384,16384,16384,512,1>>;
 using GR=GlobalTensor<float,Shape<1,1,1,1,64>,Stride<64,64,64,64,1>>;
 using GB=GlobalTensor<bfloat16_t,Shape<1,1,1,32,256>,Stride<32768,32768,32768,1024,1>>;
 M s[2],d[2];R mr,lr,dr;C mc[2],lc[2],dc[2];F sf,df;BF pb,db;BM pm,dm;
 TASSIGN(s[0],0);TASSIGN(d[0],32768);TASSIGN(s[1],65536);TASSIGN(d[1],98304);
 TASSIGN(pb,131072);TASSIGN(db,147456);TASSIGN(mr,163840);TASSIGN(lr,164096);TASSIGN(dr,164352);
 TASSIGN(mc[0],163840);TASSIGN(mc[1],163968);TASSIGN(lc[0],164096);TASSIGN(lc[1],164224);TASSIGN(dc[0],164352);TASSIGN(dc[1],164480);
 GR gm(m),gl(l),gdelta(delta);TLOAD(mr,gm);TLOAD(lr,gl);TLOAD(dr,gdelta);
 G gs0(scores),gd0(dp),gs1(scores+16384),gd1(dp+16384);
 TLOAD(s[0],gs0);TLOAD(d[0],gd0);set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
 TLOAD(s[1],gs1);TLOAD(d[1],gd1);set_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
 for(uint32_t chunk=0;chunk<2;++chunk){
  wait_flag(PIPE_MTE2,PIPE_V,static_cast<event_t>(chunk));
  TMULS(s[chunk],s[chunk],0.08838834764831845f);pipe_barrier(PIPE_V);
  TROWEXPANDSUB(s[chunk],s[chunk],mc[chunk]);pipe_barrier(PIPE_V);TEXP(s[chunk],s[chunk]);pipe_barrier(PIPE_V);TROWEXPANDDIV(s[chunk],s[chunk],lc[chunk]);pipe_barrier(PIPE_V);
  TROWEXPANDSUB(d[chunk],d[chunk],dc[chunk]);pipe_barrier(PIPE_V);TMUL(d[chunk],d[chunk],s[chunk]);pipe_barrier(PIPE_V);TMULS(d[chunk],d[chunk],0.08838834764831845f);pipe_barrier(PIPE_V);
  if(chunk==1)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID0);
  TRESHAPE(sf,s[chunk]);TRESHAPE(df,d[chunk]);TCVT(pb,sf,RoundMode::CAST_RINT);TCVT(db,df,RoundMode::CAST_RINT);TRESHAPE(pm,pb);TRESHAPE(dm,db);
  set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
  GB gp(p+chunk*32768),gds(ds+chunk*32768);TSTORE(gp,pm);TSTORE(gds,dm);
  if(chunk==0)set_flag(PIPE_MTE3,PIPE_V,EVENT_ID0);
 }
 pipe_barrier(PIPE_ALL);
}
AICORE inline void Recompute512Half(__gm__ float* scores,__gm__ float* dp,__gm__ float* m,__gm__ float* l,
 __gm__ float* delta,__gm__ float* triangle,__gm__ bfloat16_t* p,__gm__ bfloat16_t* ds,bool diagonal,bool inactive){
 if(!diagonal && !inactive){RecomputeRows32(scores,dp,m,l,delta,p,ds);return;}
 using M=Tile<TileType::Vec,float,64,256,BLayout::RowMajor,64,256>;
 using F=Tile<TileType::Vec,float,1,16384,BLayout::RowMajor,1,16384>;
 using BF=Tile<TileType::Vec,bfloat16_t,1,16384,BLayout::RowMajor,1,16384>;
 using BM=Tile<TileType::Vec,bfloat16_t,64,256,BLayout::RowMajor,64,256>;
 using R=Tile<TileType::Vec,float,1,64,BLayout::RowMajor,1,64>;
 using C=Tile<TileType::Vec,float,64,1,BLayout::ColMajor,64,1>;
 using G=GlobalTensor<float,Shape<1,1,1,64,256>,Stride<32768,32768,32768,512,1>>;
 using GR=GlobalTensor<float,Shape<1,1,1,1,64>,Stride<64,64,64,64,1>>;
 using GB=GlobalTensor<bfloat16_t,Shape<1,1,1,64,256>,Stride<65536,65536,65536,1024,1>>;
 M s,d,t;R mr,lr,dr;C mc,lc,dc;F sf,df;BF pb,db;BM pm,dm;
 TASSIGN(s,0);TASSIGN(d,65536);TASSIGN(t,131072);TASSIGN(mr,131072);TASSIGN(lr,131328);TASSIGN(dr,131584);TASSIGN(pb,131072);TASSIGN(db,163840);
 using GT=GlobalTensor<float,Shape<1,1,1,64,256>,Stride<16384,16384,16384,256,1>>;
 G gs(scores),gd(dp);GT gt(triangle);GR gm(m),gl(l),gdelta(delta);GB gp(p),gds(ds);
 if(inactive){
  TRESHAPE(sf,s);TEXPANDS(sf,0.0f);pipe_barrier(PIPE_V);TCVT(pb,sf,RoundMode::CAST_RINT);TRESHAPE(pm,pb);
  set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);TSTORE(gp,pm);TSTORE(gds,pm);pipe_barrier(PIPE_ALL);return;
 }
 TLOAD(s,gs);TLOAD(d,gd);if(diagonal)TLOAD(t,gt);
 set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
 TMULS(s,s,0.08838834764831845f);pipe_barrier(PIPE_V);if(diagonal){TADD(s,s,t);pipe_barrier(PIPE_V);}
 // Mask is dead before statistics reuse its UB range. BF16 outputs reuse it only after all row operations.
 set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
 TLOAD(mr,gm);TLOAD(lr,gl);TLOAD(dr,gdelta);
 set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
 TRESHAPE(mc,mr);TRESHAPE(lc,lr);TRESHAPE(dc,dr);
 TROWEXPANDSUB(s,s,mc);pipe_barrier(PIPE_V);TEXP(s,s);pipe_barrier(PIPE_V);TROWEXPANDDIV(s,s,lc);pipe_barrier(PIPE_V);
 TROWEXPANDSUB(d,d,dc);pipe_barrier(PIPE_V);TMUL(d,d,s);pipe_barrier(PIPE_V);TMULS(d,d,0.08838834764831845f);pipe_barrier(PIPE_V);
 TRESHAPE(sf,s);TRESHAPE(df,d);TCVT(pb,sf,RoundMode::CAST_RINT);TCVT(db,df,RoundMode::CAST_RINT);TRESHAPE(pm,pb);TRESHAPE(dm,db);
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);TSTORE(gp,pm);TSTORE(gds,dm);pipe_barrier(PIPE_ALL);
}
#endif
__global__ AICORE void GqaSharedDqkvZero(__gm__ uint64_t* ffts,__gm__ float* ptr,uint32_t tiles){
 set_atomic_none();set_mask_norm();set_ffts_base_addr(reinterpret_cast<uint64_t>(ffts));
#ifndef __DAV_CUBE__
 set_vector_mask(uint64_t(-1),uint64_t(-1));
 using F=Tile<TileType::Vec,float,1,8192,BLayout::RowMajor,1,8192>;
 using G=GlobalTensor<float,Shape<1,1,1,1,8192>,Stride<8192,8192,8192,8192,1>>;
 F z;TASSIGN(z,0);TEXPANDS(z,0.f);
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
 for(uint32_t tile=get_block_idx()*2+get_subblockid();tile<tiles;tile+=get_block_num()*2){G gd(ptr+uint64_t(tile)*8192);TSTORE(gd,z);}
#endif
 pipe_barrier(PIPE_ALL);
#ifdef __DAV_CUBE__
 wait_flag_dev(0);ffts_cross_core_sync(PIPE_FIX,0x21|(1<<8));
#else
 ffts_cross_core_sync(PIPE_MTE3,0x21|(0<<8));wait_flag_dev(1);
#endif
}
__global__ AICORE void GqaSharedDqkvCast(__gm__ uint64_t* ffts,__gm__ float* pq,__gm__ float* pk,__gm__ float* pv,
 __gm__ bfloat16_t* dq,__gm__ bfloat16_t* dk,__gm__ bfloat16_t* dv,uint32_t b,uint32_t h,uint32_t kv,
 uint32_t n,uint32_t parts,uint32_t total_tiles){
 set_atomic_none();set_mask_norm();set_ffts_base_addr(reinterpret_cast<uint64_t>(ffts));
#ifndef __DAV_CUBE__
 set_vector_mask(uint64_t(-1),uint64_t(-1));
 uint32_t perhead=n/64,qtiles=b*h*perhead,ktiles=b*kv*perhead;uint64_t qcount=uint64_t(b)*h*n*128;
 for(uint32_t tile=get_block_idx()*2+get_subblockid();tile<total_tiles;tile+=get_block_num()*2){
  if(tile<qtiles){uint64_t offset=uint64_t(tile)*8192;ReducePartials(pq+offset,qcount,parts,dq+offset);}
  else{
   bool value=tile>=qtiles+ktiles;uint32_t local=tile-qtiles-(value?ktiles:0);
   uint32_t rowblock=local%perhead,head=(local/perhead)%kv,batch=local/(perhead*kv);
   uint64_t first=((uint64_t(batch)*h+head*(h/kv))*n+rowblock*64)*128;
   ReducePartials((value?pv:pk)+first,uint64_t(n)*128,h/kv,(value?dv:dk)+uint64_t(local)*8192);
  }
 }
#endif
 pipe_barrier(PIPE_ALL);
#ifdef __DAV_CUBE__
 wait_flag_dev(0);ffts_cross_core_sync(PIPE_FIX,0x21|(1<<8));
#else
 ffts_cross_core_sync(PIPE_MTE3,0x21|(0<<8));wait_flag_dev(1);
#endif
}
// Reorder independent whole head/partition jobs; owned tiles and reductions stay identical.
AICORE inline uint32_t BalancedS1024H12(uint32_t slot){switch(slot){case 0:return 0;case 1:return 2;case 2:return 4;case 3:return 6;case 4:return 8;case 5:return 10;case 6:return 12;case 7:return 14;case 8:return 16;case 9:return 18;case 10:return 20;case 11:return 22;case 12:return 1;case 13:return 3;case 14:return 5;case 15:return 7;case 16:return 9;case 17:return 11;case 18:return 13;case 19:return 15;case 32:return 17;case 33:return 19;case 34:return 21;case 35:return 23;default:return 24;}}
AICORE inline uint32_t BalancedS1024H16(uint32_t slot){switch(slot){case 0:return 0;case 1:return 2;case 2:return 4;case 3:return 6;case 4:return 8;case 5:return 10;case 6:return 12;case 7:return 14;case 8:return 16;case 9:return 18;case 10:return 20;case 11:return 22;case 12:return 24;case 13:return 26;case 14:return 28;case 15:return 30;case 16:return 1;case 17:return 3;case 18:return 5;case 19:return 7;case 20:return 25;case 21:return 27;case 22:return 29;case 23:return 31;case 36:return 9;case 37:return 11;case 38:return 13;case 39:return 15;case 56:return 17;case 57:return 19;case 58:return 21;case 59:return 23;default:return 32;}}
AICORE inline uint32_t BalancedS1024H32(uint32_t slot){switch(slot){case 0:return 0;case 1:return 2;case 2:return 4;case 3:return 6;case 4:return 8;case 5:return 10;case 6:return 12;case 7:return 14;case 8:return 16;case 9:return 18;case 10:return 20;case 11:return 22;case 12:return 24;case 13:return 26;case 14:return 28;case 15:return 30;case 16:return 32;case 17:return 34;case 18:return 36;case 19:return 38;case 20:return 40;case 21:return 42;case 22:return 44;case 23:return 46;case 24:return 48;case 25:return 50;case 26:return 52;case 27:return 54;case 28:return 56;case 29:return 58;case 30:return 60;case 31:return 62;case 32:return 1;case 33:return 3;case 34:return 5;case 35:return 7;case 36:return 9;case 37:return 11;case 38:return 13;case 39:return 15;case 40:return 49;case 41:return 51;case 42:return 53;case 43:return 55;case 44:return 57;case 45:return 59;case 46:return 61;case 47:return 63;case 52:return 17;case 53:return 19;case 54:return 21;case 55:return 23;case 56:return 25;case 57:return 27;case 58:return 29;case 59:return 31;case 72:return 33;case 73:return 35;case 74:return 37;case 75:return 39;case 76:return 41;case 77:return 43;case 78:return 45;case 79:return 47;default:return 64;}}
AICORE inline uint32_t BalancedS1024H40(uint32_t slot){switch(slot){case 0:return 0;case 1:return 2;case 2:return 4;case 3:return 6;case 4:return 8;case 5:return 10;case 6:return 12;case 7:return 14;case 8:return 16;case 9:return 18;case 10:return 20;case 11:return 22;case 12:return 24;case 13:return 26;case 14:return 28;case 15:return 30;case 16:return 32;case 17:return 34;case 18:return 36;case 19:return 38;case 20:return 40;case 21:return 42;case 22:return 44;case 23:return 46;case 24:return 48;case 25:return 50;case 26:return 52;case 27:return 54;case 28:return 56;case 29:return 58;case 30:return 60;case 31:return 62;case 32:return 64;case 33:return 66;case 34:return 68;case 35:return 70;case 36:return 72;case 37:return 74;case 38:return 76;case 39:return 78;case 40:return 1;case 41:return 3;case 42:return 5;case 43:return 7;case 44:return 9;case 45:return 11;case 46:return 13;case 47:return 15;case 48:return 17;case 49:return 19;case 50:return 21;case 51:return 23;case 52:return 25;case 53:return 27;case 54:return 29;case 55:return 31;case 56:return 33;case 57:return 35;case 58:return 37;case 59:return 39;case 60:return 41;case 61:return 43;case 62:return 45;case 63:return 47;case 64:return 49;case 65:return 51;case 66:return 53;case 67:return 55;case 68:return 57;case 69:return 59;case 70:return 61;case 71:return 63;case 72:return 65;case 73:return 67;case 74:return 69;case 75:return 71;case 76:return 73;case 77:return 75;case 78:return 77;case 79:return 79;default:return 80;}}
__global__ AICORE void Q256BackwardGqaSharedDqkv(__gm__ uint64_t* ffts,__gm__ bfloat16_t* q,__gm__ bfloat16_t* k,
 __gm__ bfloat16_t* v,__gm__ bfloat16_t* out,__gm__ bfloat16_t* dy,__gm__ float* m,__gm__ float* l,
 __gm__ float* triangle,__gm__ uint8_t* scratch,__gm__ float* pq,__gm__ float* pk,__gm__ float* pv,
 uint32_t b,uint32_t h,uint32_t kvh,uint32_t n,uint32_t parts,uint32_t logical){
 set_atomic_none();set_mask_norm();set_ffts_base_addr(reinterpret_cast<uint64_t>(ffts));
#ifdef __DAV_CUBE__
 set_l1_3d_size(0);set_padding(0);
#else
 set_vector_mask(uint64_t(-1),uint64_t(-1));
#endif
 uint32_t nb=n/256,group=h/kvh;uint64_t qcount=uint64_t(b)*h*n*128;
 const bool balanced=b==1 && n==1024 && parts==2 && logical==2*h && get_block_num()==20 && ((h==12&&kvh==2)||((h==16||h==32||h==40)&&kvh==8));
 const uint32_t scheduled=balanced?(h==12?40u:(h==16?60u:80u)):logical;
 for(uint64_t ordinal=get_block_idx();ordinal<scheduled;ordinal+=get_block_num()){
  uint64_t work=ordinal;
  if(balanced){
   work=h==12?BalancedS1024H12(ordinal):(h==16?BalancedS1024H16(ordinal):(h==32?BalancedS1024H32(ordinal):BalancedS1024H40(ordinal)));
   if(work>=logical)continue;
  }
  if(b==1 && h==32 && kvh==8 && n==8192 && parts==3 && logical==96){
   uint64_t lane=ordinal%20,iteration=ordinal/20;
   if(lane>=16)work=(16+4*(lane-16)+iteration)*3;
   else if(iteration==0)work=lane*3;
   else work=(lane+((iteration==2||iteration==4)?16:0))*3+((iteration==1||iteration==2)?1:2);
  }
  uint32_t head=(work/parts)%h,split=(work%parts+(parts==5?2*head:0))%parts,batch=work/(parts*h),kv=head/group;
  auto* base=scratch+get_block_idx()*KV256_SLOT;
  auto* score=reinterpret_cast<__gm__ float*>(base);auto* dp=reinterpret_cast<__gm__ float*>(base+524288);
  auto* partk=reinterpret_cast<__gm__ float*>(base+1048576);auto* partv=reinterpret_cast<__gm__ float*>(base+1572864);
  auto* p=reinterpret_cast<__gm__ bfloat16_t*>(score);auto* ds=reinterpret_cast<__gm__ bfloat16_t*>(dp);
  auto* delta=reinterpret_cast<__gm__ float*>(base+2097152);
  for(uint32_t qb=0;qb<nb;++qb){
   uint64_t qr=(uint64_t(batch)*h+head)*n+qb*256;
   auto* dqpart=pq+uint64_t(split)*qcount+qr*128;
   if(qb<2*split){
#ifndef __DAV_CUBE__
    // Shared dQ is prezeroed before main; inactive splits must not write it.
#endif
    continue;
   }
#ifndef __DAV_CUBE__
   uint32_t off=get_subblockid()*64;
   // Delta depends only on this query tile and is reused for its key partition.
   for(uint32_t qi=0;qi<2;++qi)Delta(out+(qr+qi*128+off)*128,dy+(qr+qi*128+off)*128,delta+qi*128+off);
#endif
   uint32_t tile_count=(qb/2-split)/parts+1;
   for(uint32_t kb=split;kb<=qb/2;kb+=parts){
    uint32_t iteration=(kb-split)/parts;bool odd=iteration&1;
    auto* current_score=odd?partk:score;auto* current_dp=odd?partv:dp;
    auto* current_p=odd?reinterpret_cast<__gm__ bfloat16_t*>(partk):p;
    auto* current_ds=odd?reinterpret_cast<__gm__ bfloat16_t*>(partv):ds;
    uint64_t kr=(uint64_t(batch)*kvh+kv)*n+kb*512;
    uint64_t partial_krow=(uint64_t(batch)*h+head)*n+kb*512;
    uint32_t keyBlocks=qb==2*kb?2:4;
#ifdef __DAV_CUBE__
    if(iteration==0){
     if((keyBlocks)==2) ScoresQ256K512Clipped(current_score,current_dp,q+qr*128,k+kr*128,dy+qr*128,v+kr*128,true,0); else ScoresQ256K512(current_score,current_dp,q+qr*128,k+kr*128,dy+qr*128,v+kr*128,true,0);
     ffts_cross_core_sync(PIPE_FIX,0x21|(0<<8));
    }
    if(kb+parts<=qb/2){
     uint64_t next_kr=(uint64_t(batch)*kvh+kv)*n+(kb+parts)*512;
     if((qb==2*(kb+parts)?2:4)==2) ScoresQ256K512Clipped(odd?score:partk,odd?dp:partv,q+qr*128,k+next_kr*128,dy+qr*128,v+next_kr*128,false,odd?0:1); else ScoresQ256K512(odd?score:partk,odd?dp:partv,q+qr*128,k+next_kr*128,dy+qr*128,v+next_kr*128,false,odd?0:1);
     if(odd)ffts_cross_core_sync(PIPE_FIX,0x21|(0<<8));
     else ffts_cross_core_sync(PIPE_FIX,0x21|(4<<8));
    }
    if(odd)wait_flag_dev(5);else wait_flag_dev(1);
    if((keyBlocks)==2) DqQ256CachedKClipped(dqpart,current_ds,odd?1:0,kb==split); else DqQ256CachedK(dqpart,current_ds,odd?1:0,kb==split);
    if((keyBlocks)==2) DkdvQ256K512Clipped(pk+partial_krow*128,pv+partial_krow*128,current_ds,current_p,odd?1:0,qb==2*kb); else DkdvQ256K512(pk+partial_krow*128,pv+partial_krow*128,current_ds,current_p,odd?1:0,qb==2*kb);
    // Per-slot release: never overwritten before Vector consumes this token.
    if(odd)ffts_cross_core_sync(PIPE_FIX,0x21|(6<<8));
    else ffts_cross_core_sync(PIPE_FIX,0x21|(2<<8));
#else
    // Reusing P/dS slot requires completion of gradients two iterations earlier.
    if(iteration>=2){if(odd)wait_flag_dev(6);else wait_flag_dev(2);}
    if(odd)wait_flag_dev(7);else wait_flag_dev(3);
    for(uint32_t qi=0;qi<2;++qi){
     if(qi==1){if(odd)wait_flag_dev(4);else wait_flag_dev(0);}
     for(uint32_t half=0;half<2;++half){
      bool last=(qb/2==kb),inactive=last && half>qb%2;
      bool diagonal=last && half==qb%2;
      uint32_t r=qi*128+off;
      if(inactive){continue;}
      Recompute512Half(current_score+r*512+half*256,current_dp+r*512+half*256,m+qr+r,l+qr+r,delta+r,triangle+16384+(qi%2)*32768+off*256,current_p+r*1024+half*512,current_ds+r*1024+half*512,diagonal,inactive);
     }
    }
    if(odd)ffts_cross_core_sync(PIPE_MTE3,0x21|(5<<8));
    else ffts_cross_core_sync(PIPE_MTE3,0x21|(1<<8));
#endif
   }
#ifndef __DAV_CUBE__
   // Drain the last release of each occupied slot before next query's Delta/UB use.
   wait_flag_dev(2);if(tile_count>=2)wait_flag_dev(6);
#endif
  }
  pipe_barrier(PIPE_ALL);
 }
}
extern "C" uint64_t streaming_kv256_workspace(uint32_t b,uint32_t h,uint32_t n){
 if(n%256)return streaming_dqacc_adaptive5_workspace(b,h,n);
 uint32_t parts=((n+511)/512),logical=b*h*parts,blocks=logical<20?logical:20;
 return blocks*KV256_SLOT+uint64_t(b)*h*n*128*4*(parts+2);
}
extern "C" int streaming_backward_kv256(void* stream,void* q,void* k,void* v,void* out,void* dy,void* m,void* l,void* triangle,
 void* dq,void* dk,void* dv,void* workspace,uint64_t bytes,uint32_t b,uint32_t h,uint32_t kv,uint32_t n){
 if((b!=1&&b!=2&&b!=4)||!(((h==16||h==32||h==40||h==64)&&kv==8)||(h==12&&kv==2&&n<=2048))||!n||n%256||n>8192)return -78512;
 if(!stream||!q||!k||!v||!out||!dy||!m||!l||!triangle||!dq||!dk||!dv||!workspace)return -78301;
 if(!b||b>4||!kv||kv>8||!h||h>64||h%kv||!n||n%128||n>8192)return -78302;
 uint32_t group=h/kv;if(group!=2&&group!=4&&group!=5&&group!=8&&group!=6)return -78303;
 if(n%256)return streaming_backward_dqacc_adaptive5(stream,q,k,v,out,dy,m,l,triangle,dq,dk,dv,workspace,bytes,b,h,kv,n);
 if(bytes<streaming_kv256_workspace(b,h,n))return -78304;
 uint32_t parts=((n+511)/512),logical=b*h*parts,blocks=logical<20?logical:20;
 uint64_t addr=0;uint32_t len=0;auto st=rtGetC2cCtrlAddr(&addr,&len);if(st)return st;if(!addr||!len)return -78305;
 auto* scratch=reinterpret_cast<uint8_t*>(workspace);uint64_t qcount=uint64_t(b)*h*n*128;
 auto* pq=reinterpret_cast<float*>(scratch+blocks*KV256_SLOT);auto* pk=pq+qcount*parts;auto* pv=pk+qcount;
 GqaSharedDqkvZero<<<blocks,nullptr,stream>>>((uint64_t*)addr,pq,b*h*(parts+2)*(n/64));
 st=rtPeekAtLastError(RT_THREAD_LEVEL);if(st)return st;
 Q256BackwardGqaSharedDqkv<<<blocks,nullptr,stream>>>((uint64_t*)addr,(bfloat16_t*)q,(bfloat16_t*)k,(bfloat16_t*)v,(bfloat16_t*)out,(bfloat16_t*)dy,(float*)m,(float*)l,(float*)triangle,scratch,pq,pk,pv,b,h,kv,n,parts,logical);
 st=rtPeekAtLastError(RT_THREAD_LEVEL);if(st)return st;
 uint32_t tiles=b*(h+2*kv)*(n/64),rblocks=(tiles+1)/2;if(rblocks>20)rblocks=20;
 GqaSharedDqkvCast<<<rblocks,nullptr,stream>>>((uint64_t*)addr,pq,pk,pv,(bfloat16_t*)dq,(bfloat16_t*)dk,(bfloat16_t*)dv,b,h,kv,n,parts,tiles);
 return int(rtPeekAtLastError(RT_THREAD_LEVEL));
}

// General saved-state adapter; preserve legacy float-mask and output offsets.
struct GeneralBackwardArgs {
 uint32_t version,bytes,b,h,kv,n,valid,flags;
 uint64_t q,k,v,dy,saved,dq,dk,dv,workspace,workspace_bytes;
};
static_assert(sizeof(GeneralBackwardArgs)==112,"general backward ABI");
extern "C" int general_ordered_backward_ticket(void* stream,const GeneralBackwardArgs* a){
 if(!a||a->version!=1||a->bytes!=112||a->flags||!a->valid||a->valid>a->n)return -78311;
 for(auto ptr:{a->q,a->k,a->v,a->dy,a->saved,a->dq,a->dk,a->dv,a->workspace})if(!ptr||ptr%32)return -78312;
 uint64_t rows=uint64_t(a->b)*a->h*a->n;auto* m=reinterpret_cast<float*>(a->saved);auto* l=m+rows;auto* mask=l+rows;
 auto* out=reinterpret_cast<uint8_t*>(a->saved)+rows*8+327680;
 return streaming_backward_kv256(stream,(void*)a->q,(void*)a->k,(void*)a->v,out,(void*)a->dy,m,l,mask,(void*)a->dq,(void*)a->dk,(void*)a->dv,(void*)a->workspace,a->workspace_bytes,a->b,a->h,a->kv,a->n);
}
