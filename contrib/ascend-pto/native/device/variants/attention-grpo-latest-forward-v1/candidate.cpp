// POD adapters for the existing owned native transaction queue. Saved storage is
// linear: max[B,H,N], sum[B,H,N], constant triangle[128,128], output[B,H,N,128].
#include <initializer_list>
#include "../../kernels/streaming_backward_kv256.cpp"
#include "candidate_body.h"
// Select only geometry passing both independent reverse-order raw rounds.
// n is the padded sequence length; tails in the same tile require qualification.
inline bool Kv256Selected(uint32_t b,uint32_t h,uint32_t n){return b==1&&h==32&&n==8192;}
extern "C" uint64_t streaming_kv256_selected_workspace(uint32_t b,uint32_t h,uint32_t n){
 return Kv256Selected(b,h,n)?streaming_kv256_workspace(b,h,n):streaming_dqacc_adaptive5_workspace(b,h,n);
}
struct TicketForward {
 uint32_t version,bytes,b,h,kv,n,valid,flags;
 uint64_t q,k,v,saved,workspace,workspace_bytes,saved_bytes,reserved;
};
struct TicketBackward {
 uint32_t version,bytes,b,h,kv,n,valid,flags;
 uint64_t q,k,v,dy,saved,dq,dk,dv,workspace,workspace_bytes;
};
static_assert(sizeof(TicketForward)==96&&sizeof(TicketBackward)==112,"owned queue ABI");
inline bool Geometry(uint32_t b,uint32_t h,uint32_t kv,uint32_t n,uint32_t valid){
 if(!b||b>4||!kv||kv>8||!h||h>64||h%kv||!n||n>8192||n%256||!valid||valid>n)return false;
 auto g=h/kv;return g==2||g==4||g==5||g==8||(h==12&&kv==2&&n<=2048);
}
extern "C" int streaming_forward_ticket(void* stream,const TicketForward* a){
 if(!a||a->version!=1||a->bytes!=96||a->flags||a->reserved)return -78201;
 if(!Geometry(a->b,a->h,a->kv,a->n,a->valid))return -78202;
 for(auto p:{a->q,a->k,a->v,a->saved,a->workspace})if(!p||p%32)return -78203;
 uint64_t rows=uint64_t(a->b)*a->h*a->n,stats=rows*8,mask=327680;
 if(a->saved_bytes<stats+mask+rows*128*2+131072)return -78204;
 auto* m=reinterpret_cast<float*>(a->saved);auto* l=m+rows;auto* triangle=l+rows;
 auto* out=reinterpret_cast<uint8_t*>(a->saved)+stats+mask;
 return streaming_forward256_prefetch(stream,(void*)a->q,(void*)a->k,(void*)a->v,out,m,l,out+rows*128*2,(void*)a->workspace,a->workspace_bytes,a->b,a->h,a->kv,a->n);
}
extern "C" int streaming_backward_ticket(void* stream,const TicketBackward* a){
 if(!a||a->version!=1||a->bytes!=112||a->flags)return -78301;
 if(!Geometry(a->b,a->h,a->kv,a->n,a->valid))return -78302;
 for(auto p:{a->q,a->k,a->v,a->dy,a->saved,a->dq,a->dk,a->dv,a->workspace})if(!p||p%32)return -78303;
 uint64_t rows=uint64_t(a->b)*a->h*a->n;
 auto* m=reinterpret_cast<float*>(a->saved);auto* l=m+rows;auto* triangle=l+rows;
 auto* out=reinterpret_cast<uint8_t*>(a->saved)+rows*8+327680;
 return (Kv256Selected(a->b,a->h,a->n)?streaming_backward_kv256:streaming_backward_dqacc_adaptive5)(stream,(void*)a->q,(void*)a->k,(void*)a->v,out,(void*)a->dy,m,l,triangle,(void*)a->dq,(void*)a->dk,(void*)a->dv,(void*)a->workspace,a->workspace_bytes,a->b,a->h,a->kv,a->n);
}
