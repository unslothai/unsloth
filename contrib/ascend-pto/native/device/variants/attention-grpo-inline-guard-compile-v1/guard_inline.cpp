// Independent Stage B PTO-ISA kernels. BF16 operation boundaries match Qwen3 eager math.
#include <pto/pto-inst.hpp>
#include "runtime/rt.h"
#include "runtime/config.h"
#include <cstdint>
#include <algorithm>
using namespace pto;

struct Args {
    uint64_t x, weight_or_up, grad, out, grad_second;
    uint32_t rows, width, operation, version;
    float epsilon;
    uint32_t reserved;
};
static_assert(sizeof(Args)==64,"stage B explicit ABI v1");
AICORE inline void Complete(__gm__ uint64_t* ffts) {
    set_ffts_base_addr(reinterpret_cast<uint64_t>(ffts));
#ifdef __DAV_CUBE__
    wait_flag_dev(0); ffts_cross_core_sync(PIPE_FIX,0x21|(1<<8));
#else
    ffts_cross_core_sync(PIPE_MTE3,0x21|(0<<8)); wait_flag_dev(1);
#endif
}
__global__ AICORE void GuardSemanticKernel(__gm__ uint64_t* ffts,__gm__ uint64_t* pointers,__gm__ bfloat16_t* output,uint32_t guards) {
#ifndef __DAV_CUBE__
    if(get_subblockid()==0) {
        set_atomic_none();set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
        uint32_t index=get_block_idx();
        if(index<guards){
        auto* head=reinterpret_cast<__gm__ bfloat16_t*>(pointers[index*2]);
        auto* tail=reinterpret_cast<__gm__ bfloat16_t*>(pointers[index*2+1]);
        using T=Tile<TileType::Vec,bfloat16_t,1,32,BLayout::RowMajor,1,32>;
        using G=GlobalTensor<bfloat16_t,Shape<1,1,1,1,32>,Stride<32,32,32,32,1>>;
        T h,t;TASSIGN(h,0);TASSIGN(t,64);
        G hg(head),tg(tail),ho(output+index*64),to(output+index*64+32);
        TLOAD(h,hg);TLOAD(t,tg);
        set_flag(PIPE_MTE2,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_MTE3,EVENT_ID0);
        TSTORE(ho,h);TSTORE(to,t);pipe_barrier(PIPE_ALL);
        }else{
            uint32_t i=index-guards;
            auto* flag=reinterpret_cast<__gm__ uint8_t*>(pointers[guards*2+i]);
            auto* dst=reinterpret_cast<__gm__ uint8_t*>(output)+guards*128+i*32;
            using B=Tile<TileType::Vec,uint8_t,1,32,BLayout::RowMajor,1,1>;
            using G1=GlobalTensor<uint8_t,Shape<1,1,1,1,1>,Stride<1,1,1,1,1>>;
            B value;TASSIGN(value,0);G1 in(flag),out(dst);
            TLOAD(value,in);
            set_flag(PIPE_MTE2,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_MTE3,EVENT_ID0);
            TSTORE(out,value);pipe_barrier(PIPE_ALL);
        }
    }
#endif
    Complete(ffts);
}
extern "C" __attribute__((visibility("default"))) int pto_guard_semantics_v1(uint64_t pointers,uint64_t output,uint32_t guards,uint32_t flags,void* stream) {
 if(!pointers||!output||pointers%32||output%32||!guards||guards>256||flags>64||!stream)return -76201;
 int status=rtPeekAtLastError(RT_THREAD_LEVEL);if(status)return status;
 uint64_t address=0;uint32_t length=0;status=rtGetC2cCtrlAddr(&address,&length);if(status)return status;if(!address||!length)return -76202;
 GuardSemanticKernel<<<guards+flags,nullptr,stream>>>(reinterpret_cast<uint64_t*>(address),reinterpret_cast<uint64_t*>(pointers),reinterpret_cast<bfloat16_t*>(output),guards);
 return rtPeekAtLastError(RT_THREAD_LEVEL);
}

struct InlineGuardPointers { uint64_t values[448]; };
static_assert(sizeof(InlineGuardPointers)==3584,"bounded inline ABI");
__global__ AICORE void InlineGuardSemanticKernel(__gm__ uint64_t* ffts,InlineGuardPointers pointers,__gm__ bfloat16_t* output,uint32_t guards) {
#ifndef __DAV_CUBE__
    if(get_subblockid()==0) {
        set_atomic_none();set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
        uint32_t index=get_block_idx();
        if(index<guards){
        auto* head=reinterpret_cast<__gm__ bfloat16_t*>(pointers.values[index*2]);
        auto* tail=reinterpret_cast<__gm__ bfloat16_t*>(pointers.values[index*2+1]);
        using T=Tile<TileType::Vec,bfloat16_t,1,32,BLayout::RowMajor,1,32>;
        using G=GlobalTensor<bfloat16_t,Shape<1,1,1,1,32>,Stride<32,32,32,32,1>>;
        T h,t;TASSIGN(h,0);TASSIGN(t,64);
        G hg(head),tg(tail),ho(output+index*64),to(output+index*64+32);
        TLOAD(h,hg);TLOAD(t,tg);
        set_flag(PIPE_MTE2,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_MTE3,EVENT_ID0);
        TSTORE(ho,h);TSTORE(to,t);pipe_barrier(PIPE_ALL);
        }else{
            uint32_t i=index-guards;
            auto* flag=reinterpret_cast<__gm__ uint8_t*>(pointers.values[guards*2+i]);
            auto* dst=reinterpret_cast<__gm__ uint8_t*>(output)+guards*128+i*32;
            using B=Tile<TileType::Vec,uint8_t,1,32,BLayout::RowMajor,1,1>;
            using G1=GlobalTensor<uint8_t,Shape<1,1,1,1,1>,Stride<1,1,1,1,1>>;
            B value;TASSIGN(value,0);G1 in(flag),out(dst);
            TLOAD(value,in);
            set_flag(PIPE_MTE2,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_MTE3,EVENT_ID0);
            TSTORE(out,value);pipe_barrier(PIPE_ALL);
        }
    }
#endif
    Complete(ffts);
}

extern "C" __attribute__((visibility("default"))) int pto_guard_semantics_inline_v1(const uint64_t* pointers,uint64_t output,uint32_t guards,uint32_t flags,void* stream) {
 if(!pointers||!output||output%32||!guards||guards>192||flags>64||!stream)return -76211;
 int status=rtPeekAtLastError(RT_THREAD_LEVEL);if(status)return status;
 uint64_t address=0;uint32_t length=0;status=rtGetC2cCtrlAddr(&address,&length);if(status)return status;if(!address||!length)return -76212;
 InlineGuardPointers args{};for(uint32_t i=0;i<guards*2+flags;++i)args.values[i]=pointers[i];
 InlineGuardSemanticKernel<<<guards+flags,nullptr,stream>>>(reinterpret_cast<uint64_t*>(address),args,reinterpret_cast<bfloat16_t*>(output),guards);
 return rtPeekAtLastError(RT_THREAD_LEVEL);
}
