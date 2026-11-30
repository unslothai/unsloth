#pragma once
#include <array>
#include <optional>
namespace decoded_state {
struct CopyDesc {uint64_t src,dst,batch,heads,sequence,padded,sb,sh,ss;};
static_assert(sizeof(CopyDesc)==72);
static at::Tensor owned_empty(int64_t n,at::ScalarType dtype,c10::Device device){
 static auto op=c10::Dispatcher::singleton().findSchemaOrThrow("aten::empty","memory_format");
 c10::List<int64_t> shape;shape.push_back(n);c10::Stack stack;stack.emplace_back(shape);stack.emplace_back(int64_t(dtype));stack.emplace_back(int64_t(at::kStrided));stack.emplace_back(device);stack.emplace_back(false);stack.emplace_back();op.callBoxed(stack);return std::move(stack[0]).toTensor();
}

struct Buffers {std::optional<c10_npu::NPUStream> arena_creator;std::array<at::Tensor,3> tensors;uint64_t qptr=0,kptr=0,vptr=0,workspace=0,workspace_bytes=0;std::array<CopyDesc,3> copies;int64_t b=0,s=0,n=0;};
template<class WorkspaceAllocator> static bool build(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,int64_t padded,Buffers& result,WorkspaceAllocator&& allocate_workspace){
  TORCH_CHECK(q.dim()==4&&k.dim()==4&&v.dim()==4,"BHSD required");
  const int64_t b=q.size(0),h=q.size(1),d=q.size(3),kv=k.size(1),group=kv?h/kv:0,s=k.size(2),n=padded;
  TORCH_CHECK((b==1||b==2||b==4)&&((d==128&&(((h==16||h==32||h==40||h==64)&&kv==8)||(h==12&&kv==2)))||(d==64&&((h==14&&kv==2)||(h==9&&kv==3)||(h==15&&kv==5))))&&q.size(2)==1&&(d==64||d==128)&&k.size(0)==b&&k.size(1)==kv&&k.size(3)==d&&v.sizes()==k.sizes()&&s>=1&&s<=768&&n==(s+63)/64*64,"decode shape contract");
  static auto format_op=c10::Dispatcher::singleton().findSchemaOrThrow("npu::get_npu_format", "").typed<int64_t(const at::Tensor&)>();
  for(const auto* t:{&q,&k,&v}){
   TORCH_CHECK(t->scalar_type()==at::kBFloat16&&t->device()==q.device()&&t->device().type()==c10::DeviceType::PrivateUse1,"base-format NPU BF16 required");
   auto format=format_op.call(*t);TORCH_CHECK(format==0||format==2,"base-format NPU BF16 required");
  }
  for(const auto* t:{&q,&k,&v}){
   if(t->stride(3)!=1||reinterpret_cast<uintptr_t>(t->data_ptr())%32||t->stride(2)>65535||t->stride(0)%16||t->stride(1)%16||t->stride(2)%16)return false;
  }
  const int64_t qc=b*kv*16*d,kc=b*kv*n*d,oc=b*h*d,wc=b*kv*(16*n*6+16*d*4);
  auto options=q.options().requires_grad(false);
  // One BF16 arena holds real prepared Q/K/V plus an independently guarded output view.
  auto arena_creator=c10_npu::getCurrentNPUStream(q.device().index());
  auto arena=owned_empty(qc+2*kc+oc+384,at::kBFloat16,q.device());
  auto og=arena.as_strided({oc+256},{1},qc+2*kc+128);auto out=arena.as_strided({b,h,1,d},{h*d,d,d,1},qc+2*kc+256);
  // No inference FP32 probability mirror allocation.
  auto wg=allocate_workspace(wc+256,q.device());
  result.qptr=reinterpret_cast<uint64_t>(arena.data_ptr());result.kptr=result.qptr+qc*2;result.vptr=result.qptr+(qc+kc)*2;result.workspace=reinterpret_cast<uint64_t>(wg.data_ptr())+128;result.workspace_bytes=wc;
  std::array<CopyDesc,3> copies;const at::Tensor* inputs[]={&q,&k,&v};const uint64_t destinations[]={result.qptr,result.kptr,result.vptr};const int64_t padded_sequences[]={16,n,n};
  for(int i=0;i<3;++i){const auto& x=*inputs[i];copies[i]={reinterpret_cast<uint64_t>(x.data_ptr()),destinations[i],uint64_t(b),uint64_t(x.size(1)),uint64_t(x.size(2)),uint64_t(padded_sequences[i]),uint64_t(x.stride(0)),uint64_t(x.stride(1)),uint64_t(x.stride(2))};}
  // Group adjacent Q heads into group logical source rows; still a real CopyRows launch.
  copies[0]={reinterpret_cast<uint64_t>(q.data_ptr()),result.qptr,uint64_t(b),uint64_t(kv),uint64_t(group),16,uint64_t(q.stride(0)),uint64_t(q.stride(1)*group),uint64_t(q.stride(1))};
  std::array<at::Tensor,3> tensors={out,og,wg};

result.arena_creator=arena_creator;result.tensors=std::move(tensors);result.copies=copies;result.b=b;result.s=s;result.n=n;return true;
}
}
