#include <array>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
// Owned native attention transaction. Original device ABIs and all guard bytes retained.
#include <Python.h>
#include <torch/csrc/autograd/python_variable.h>
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/grad_mode.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUEvent.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <dlfcn.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <atomic>
#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <mutex>
#include <memory>
#include <vector>
#include <limits>
#include "decode_state_buffers.h"
namespace {
void need(bool p,const char* s){if(!p)throw std::runtime_error(s);}
uint32_t version(const at::Tensor& t){return t.unsafeGetTensorImpl()->version_counter().current_version();}
at::Tensor tensor(PyObject* p){need(THPVariable_Check(p),"ordinary Tensor required");return THPVariable_Unpack(p);}
at::Tensor empty(int64_t n,at::ScalarType dtype,c10::Device device,bool pinned=false){
 static auto op=c10::Dispatcher::singleton().findSchemaOrThrow("aten::empty","memory_format");
 c10::List<int64_t> shape;shape.push_back(n);c10::Stack stack;stack.emplace_back(shape);stack.emplace_back(int64_t(dtype));stack.emplace_back(int64_t(at::kStrided));stack.emplace_back(device);stack.emplace_back(pinned);stack.emplace_back();op.callBoxed(stack);return std::move(stack[0]).toTensor();
}
struct Seq{PyObject* p;explicit Seq(PyObject* x):p(PySequence_Fast(x,"sequence required")){need(p,"sequence required");}~Seq(){Py_DECREF(p);}Py_ssize_t size()const{return PySequence_Fast_GET_SIZE(p);}PyObject* at(Py_ssize_t i)const{return PySequence_Fast_GET_ITEM(p,i);}};
struct Copy{uint64_t src,dst,batch,heads,sequence,padded,sb,sh,ss;};
struct GuardDesc{uint64_t base,elements,kind,value;};
struct Prepare{uint32_t version=1,bytes=352;Copy copies[3]{};GuardDesc guards[4]{};};
static_assert(sizeof(Copy)==72&&sizeof(Prepare)==352,"device preparation ABI");
using FusedKernel=int(*)(void*,const void*,const void*);using Kernel=int(*)(void*,const void*);using GuardKernel=int(*)(uint64_t,uint64_t,uint32_t,void*);
using GuardSemanticKernel=int(*)(uint64_t,uint64_t,uint32_t,uint32_t,void*);
struct PolicyPrepare{Prepare prep;uint64_t saved,rows,saved_bytes;};
static_assert(sizeof(PolicyPrepare)==376,"policy prepare ABI");
struct Guard{at::Tensor base;int value;};
using QKKernel=int(*)(void*,void*,void*,void*,void*,void*,void*,void*,void*,float);
struct QKArgs {void *q,*k,*qw,*kw,*cos,*sin,*qo,*ko;float eps;};
struct Ticket{
 std::vector<Prepare> group_preps;std::vector<PolicyPrepare> group_policy;
 QKKernel qk_kernel=nullptr;QKArgs qk{};

 uint64_t policy_saved=0,policy_rows=0,policy_bytes=0;
 // Identity is valid only while this ticket retains its original arena views.
 c10::StorageImpl* arena_storage=nullptr;
 std::optional<c10_npu::NPUStream> arena_creator;
 bool on_arena_creator(const at::Tensor& x,c10_npu::NPUStream current)const{
  return arena_creator&&*arena_creator==current&&x.has_storage()&&x.storage().unsafeGetStorageImpl()==arena_storage;
 }

 c10_npu::NPUStream stream;std::unique_ptr<c10_npu::NPUEvent> event;
 std::vector<c10_npu::NPUStream> consumers;
 std::vector<at::Tensor> refs,checks;std::vector<std::pair<at::Tensor,uint32_t>> versions;std::vector<Guard> guards;
 std::vector<uint64_t> args;Prepare prep;Kernel kernel=nullptr;void* handle=nullptr;uint64_t id=0,bytes=0,enqueue_tid=0,callback_tid=0,callbacks=0;
 std::atomic<int> state{0};int result=0;bool checked=false;std::string kind;
 explicit Ticket(c10_npu::NPUStream s,bool published=true):stream(s),event(published?std::make_unique<c10_npu::NPUEvent>():nullptr){}
};
struct DecodeMaskCache {
 using Weak=c10::weak_intrusive_ptr<c10::TensorImpl,c10::UndefinedTensorImpl>;
 std::unique_ptr<Weak> root;
 std::vector<int64_t> key;
 at::Tensor full;std::vector<at::Tensor> checks;
 c10_npu::NPUStream producer;
 std::unique_ptr<c10_npu::NPUEvent> ready;
 explicit DecodeMaskCache(c10_npu::NPUStream s):producer(s),ready(std::make_unique<c10_npu::NPUEvent>()){}
 uint64_t owned_bytes()const{uint64_t n=full.storage().nbytes();for(auto& x:checks)n+=x.storage().nbytes();return n;}
};
std::vector<int64_t> mask_key(PyObject* pm,int64_t b,int64_t s,int64_t n,c10::Device device,int64_t groups,int64_t kv,int64_t d){
 std::vector<int64_t> key={b,s,n,groups,kv,d,int64_t(device.type()),device.index(),pm==Py_None};
 if(pm!=Py_None){
  need(Py_TYPE(pm)==reinterpret_cast<PyTypeObject*>(THPVariableClass),"ordinary same-device mask required");
  auto m=tensor(pm);need(m.device()==device,"ordinary same-device mask required");
  key.insert(key.end(),{int64_t(m.scalar_type()),m.storage_offset(),version(m),m.dim()});
  key.insert(key.end(),m.sizes().begin(),m.sizes().end());key.insert(key.end(),m.strides().begin(),m.strides().end());
 }
 return key;
}
const at::TensorBase& mask_root(const at::TensorBase& m){const at::TensorBase* r=&m;while(r->is_view())r=&r->_base();return *r;}
bool cache_matches(const DecodeMaskCache& c,PyObject* pm,const std::vector<int64_t>& key){
 if(c.key!=key)return false;
 if(pm==Py_None)return !c.root;
 auto m=tensor(pm);auto root=c.root?c.root->lock():c10::intrusive_ptr<c10::TensorImpl,c10::UndefinedTensorImpl>();
 return root&&root.get()==mask_root(m).unsafeGetTensorImpl();
}

using InlineGuardKernel=int(*)(const uint64_t*,uint64_t,uint32_t,uint32_t,void*);
struct Runtime;
std::vector<std::shared_ptr<Runtime>>& quarantine(){static auto* q=new std::vector<std::shared_ptr<Runtime>>;return *q;}
std::mutex& quarantine_mutex(){static auto* m=new std::mutex;return *m;}
struct Runtime:std::enable_shared_from_this<Runtime>{
 at::Tensor workspace_slab;int64_t slab_span=0,slab_stride=0,slab_used=0,slab_slots=0;
 void clear_workspace_slab(){std::lock_guard<std::recursive_mutex> l(mu);workspace_slab=at::Tensor();slab_span=slab_stride=slab_used=slab_slots=0;}
 at::Tensor allocate_workspace_slice(int64_t n,c10::Device device){
  std::lock_guard<std::recursive_mutex> l(mu);healthy();
  need(n>0&&n<=2621696,"bounded workspace span");
  const int64_t stride=(n+511)/512*512,slots=std::min<uint64_t>(8,max_tickets);
  const uint64_t total=uint64_t(stride)*slots;
  if(slots<=1||total>max_bytes){++counts["workspace_slab_fallbacks"];return decoded_state::owned_empty(n,at::kByte,device);}
  if(!workspace_slab.defined()||slab_span!=n||slab_slots!=slots||workspace_slab.device()!=device){
   reserve(total);
   workspace_slab=decoded_state::owned_empty(total,at::kByte,device);
   slab_span=n;slab_stride=stride;slab_slots=slots;slab_used=0;++counts["workspace_slab_allocations"];
  }
  auto result=workspace_slab.as_strided({n},{1},slab_used*slab_stride);
  ++slab_used;++counts["workspace_slab_slices"];
  // A slice is never reissued. Drop the allocator's root at exhaustion;
  // outstanding states, tickets or debug views retain their own storage owners.
  if(slab_used==slab_slots)workspace_slab=at::Tensor();
  return result;
 }

 std::unique_ptr<DecodeMaskCache> decode_cache;
 std::recursive_mutex mu;std::vector<void*> libs;Kernel prepare=nullptr,policy_prepare=nullptr;GuardKernel guard=nullptr;GuardSemanticKernel guard_semantics=nullptr;InlineGuardKernel inline_guard=nullptr;
 std::vector<std::shared_ptr<Ticket>> pending;std::map<uint64_t,std::weak_ptr<Ticket>> publications;std::map<std::string,uint64_t> counts;std::map<std::vector<int64_t>,std::vector<uint8_t>> guard_templates;uint64_t bytes=0,peak_bytes=0,peak_tickets=0,serial=0,max_tickets,max_bytes,pending_guard_chunks=0,peak_guard_chunks=0;
 QKKernel qk_kernel=nullptr,qk_shared_kernel=nullptr;
 QKKernel qk16=nullptr,qk16_shared=nullptr,qk40=nullptr,qk40_shared=nullptr;bool poisoned=false;int fault=0;std::vector<at::Tensor> check_refs;std::vector<std::unique_ptr<c10_npu::NPUEvent>> frontiers;std::unique_ptr<c10_npu::NPUEvent> completion;
 explicit Runtime(uint64_t tickets,uint64_t cap):max_tickets(tickets),max_bytes(cap){}
 ~Runtime(){for(auto p:libs)dlclose(p);}
 void healthy(){need(!poisoned,"quarantined native attention queue; owners retained");}
 void poison(){if(!poisoned){poisoned=true;std::lock_guard<std::mutex> l(quarantine_mutex());quarantine().push_back(shared_from_this());}}
 void reserve(uint64_t estimate){std::lock_guard<std::recursive_mutex> l(mu);healthy();if(!pending.empty()&&(pending.size()>=max_tickets||estimate>max_bytes-bytes))drain();}
 void versions_ok(const Ticket& t){for(auto& v:t.versions)need(version(v.first)==v.second,"input mutated before checked completion");}
 std::shared_ptr<Ticket> submit(std::shared_ptr<Ticket> t){
  std::lock_guard<std::recursive_mutex> l(mu);healthy();at::NoGradGuard ng;
  if(t->kind=="decode_fused"&&!t->event&&t->refs.size()<=32){
   std::array<c10::TensorImpl*,32> seen{};size_t used=0;
   std::vector<at::Tensor> unique;unique.reserve(t->refs.size());
   for(auto& x:t->refs){
    auto* impl=x.unsafeGetTensorImpl();size_t i=0;while(i<used&&seen[i]!=impl)++i;
    if(i==used){seen[used++]=impl;unique.push_back(x);}
   }
   counts["duplicate_owner_entries_removed"]+=t->refs.size()-unique.size();t->refs=std::move(unique);
   std::array<std::pair<uintptr_t,uint64_t>,32> stores{};size_t store_count=0;
   for(auto& x:t->refs){
    need(x.has_storage(),"owner lacks storage");auto s=x.storage();auto ptr=reinterpret_cast<uintptr_t>(s.data_ptr().get());
    need(s.nbytes()<=std::numeric_limits<uintptr_t>::max()-ptr,"storage overflow");
    size_t i=0;while(i<store_count&&stores[i].first!=ptr)++i;
    if(i==store_count)stores[store_count++]={ptr,uint64_t(s.nbytes())};
    else stores[i].second=std::max(stores[i].second,uint64_t(s.nbytes()));
   }
   for(size_t i=0;i<store_count;++i){need(stores[i].second<=std::numeric_limits<uint64_t>::max()-t->bytes,"byte accounting overflow");t->bytes+=stores[i].second;}
   ++counts["bounded_owner_submissions"];
  }else{
  std::set<c10::TensorImpl*> seen;std::vector<at::Tensor> unique;for(auto& x:t->refs)if(seen.insert(x.unsafeGetTensorImpl()).second)unique.push_back(x);counts["duplicate_owner_entries_removed"]+=t->refs.size()-unique.size();t->refs=std::move(unique);
  std::map<uintptr_t,uint64_t> stores;
  for(auto& x:t->refs){need(x.has_storage(),"owner lacks storage");auto s=x.storage();auto p=reinterpret_cast<uintptr_t>(s.data_ptr().get());need(s.nbytes()<=std::numeric_limits<uintptr_t>::max()-p,"storage overflow");stores[p]=std::max(stores[p],uint64_t(s.nbytes()));}
  for(auto& s:stores){need(s.second<=std::numeric_limits<uint64_t>::max()-t->bytes,"byte accounting overflow");t->bytes+=s.second;}
   ++counts["generic_owner_submissions"];
  }
  if(!t->group_preps.empty())need(t->bytes<=max_bytes,"group owned storage exceeds byte budget");
  uint64_t guard_chunks=0;
  for(auto& g:t->guards){need(g.base.numel()>=256&&g.base.is_contiguous(),"invalid complete guard");guard_chunks+=2*g.base.element_size();}
  need(guard_chunks>0&&guard_chunks<=256,"ticket guard pack capacity exceeded");
  if(!pending.empty()&&guard_chunks>256-pending_guard_chunks){++counts["guard_capacity_drains"];drain();}
  reserve(t->bytes);t->id=++serial;pending.push_back(t);pending_guard_chunks+=guard_chunks;peak_guard_chunks=std::max(peak_guard_chunks,pending_guard_chunks);publications[t->id]=t;bytes+=t->bytes;peak_bytes=std::max(peak_bytes,bytes);peak_tickets=std::max(peak_tickets,uint64_t(pending.size()));
  try{
   versions_ok(*t);auto current=c10_npu::getCurrentNPUStream(t->stream.device_index());++counts["live_stream_queries"];
   need(current==t->stream&&!current.isSyncLaunchStream(),"stream changed or unsupported synchronous stream");
   for(auto& x:t->refs){if(t->on_arena_creator(x,current))++counts["owned_creator_submit_omissions"];else{x.record_stream(current.unwrap());++counts["record_stream_calls"];}}
   t->handle=current.stream(false);need(t->handle,"null queue stream");t->enqueue_tid=syscall(SYS_gettid);t->state.store(1,std::memory_order_release);
   auto owner=shared_from_this();int selected_fault=fault;
   at_npu::native::OpCommand::RunOpApi("PTOAttentionOwnedV13",[owner,t,selected_fault](){
    t->state.store(2,std::memory_order_release);t->callback_tid=syscall(SYS_gettid);++t->callbacks;
    try{int rc=0;if(!t->group_preps.empty()){for(size_t i=0;i<t->group_preps.size()&&!rc;++i){if(!t->group_policy.empty())rc=owner->policy_prepare(t->handle,&t->group_policy[i]);else rc=owner->prepare(t->handle,&t->group_preps[i]);}if(!rc)rc=t->kernel(t->handle,t->args.data());}else if(t->kind=="decode_fused")rc=reinterpret_cast<FusedKernel>(t->kernel)(t->handle,t->args.data(),&t->prep);else{if(t->policy_saved){PolicyPrepare p{t->prep,t->policy_saved,t->policy_rows,t->policy_bytes};rc=owner->policy_prepare(t->handle,&p);}else rc=owner->prepare(t->handle,&t->prep);if(!rc){if(t->qk_kernel){auto& a=t->qk;rc=t->qk_kernel(t->handle,a.q,a.k,a.qw,a.kw,a.cos,a.sin,a.qo,a.ko,a.eps);}else rc=t->kernel(t->handle,t->args.data());}}if(selected_fault==2&&!rc)rc=-81302;t->result=rc;t->state.store(3,std::memory_order_release);return 0;}
    catch(...){t->result=-81303;t->state.store(3,std::memory_order_release);return 0;}
   });
   if(t->policy_saved)++counts["policy_device_mask_submissions"];
   counts["policy_device_mask_submissions"]+=t->group_policy.size();
   ++counts[t->kind+"_submissions"];counts[t->kind=="decode_fused"?"fused_prepare_decode_submissions":"device_preparation_submissions"]+=t->group_preps.empty()?1:t->group_preps.size();if(!t->group_preps.empty())counts[t->kind+"_samples"]+=t->group_preps.size();
   if(fault==1)throw std::runtime_error("injected failure after actual enqueue");
   if(t->event){t->event->record(current);++counts["completion_events"];}else ++counts["private_decode_events_deferred"];
   if(t->bytes>max_bytes)drain();return t;
  }catch(...){poison();throw;}
 }
 void consume(const std::shared_ptr<Ticket>& t,c10_npu::NPUStream stream,const std::vector<at::Tensor>& tensors){
  std::lock_guard<std::recursive_mutex> l(mu);healthy();
  try{
   need(t->state.load(std::memory_order_acquire)>=1,"unpublished saved values");
   if(stream!=t->stream){t->event->block(stream);++counts["cross_stream_publication_waits"];}else ++counts["same_stream_publication_orderings"];
   for(auto& x:tensors){need(x.device().index()==stream.device_index(),"consumer device mismatch");x.record_stream(stream.unwrap());++counts["record_stream_calls"];}
   if(std::find(t->consumers.begin(),t->consumers.end(),stream)==t->consumers.end())t->consumers.push_back(stream);
   ++counts["saved_value_consumers"];
  }catch(...){poison();throw;}
 }
 void drain(){
  std::lock_guard<std::recursive_mutex> l(mu);healthy();if(pending.empty())return;at::NoGradGuard ng;
  try{
   auto current=c10_npu::getCurrentNPUStream(pending[0]->stream.device_index());++counts["live_stream_queries"];
   std::vector<c10_npu::NPUStream> streams;
   for(auto& t:pending){for(auto s:t->consumers)if(std::find(streams.begin(),streams.end(),s)==streams.end())streams.push_back(s);if(std::find(streams.begin(),streams.end(),t->stream)==streams.end())streams.push_back(t->stream);}
   for(auto s:streams){auto e=std::make_unique<c10_npu::NPUEvent>();e->record(s);if(s!=current)e->block(current);frontiers.push_back(std::move(e));++counts["consumer_frontier_events"];}
   std::vector<int64_t> signature;for(auto& t:pending)for(auto& g:t->guards){signature.push_back(int64_t(g.base.scalar_type()));signature.push_back(g.value);}
   auto cached=guard_templates.find(signature);bool hit=cached!=guard_templates.end();std::vector<uint8_t> fresh;const std::vector<uint8_t>* expected=hit?&cached->second:&fresh;++counts[hit?"guard_template_hits":"guard_template_misses"];
   std::vector<uint64_t> pointers;std::vector<at::Tensor> flags;
   for(auto& t:pending){
    for(auto& g:t->guards){
     if(t->on_arena_creator(g.base,current))++counts["owned_creator_guard_omissions"];else{g.base.record_stream(current.unwrap());++counts["record_stream_calls"];}const auto elem=g.base.element_size();uint64_t size=128*elem;need(size%64==0&&g.base.is_contiguous()&&g.base.numel()>=256,"invalid complete guard");uint32_t bits=0;
     if(g.base.scalar_type()==at::kByte)bits=g.value;else{float value=float(g.value);std::memcpy(&bits,&value,4);if(g.base.scalar_type()==at::kBFloat16)bits>>=16;else need(g.base.scalar_type()==at::kFloat,"guard dtype");}
     auto first=reinterpret_cast<uint64_t>(g.base.data_ptr()),last=first+g.base.numel()*elem-size;
     for(uint64_t offset=0;offset<size;offset+=64){pointers.push_back(first+offset);pointers.push_back(last+offset);if(!hit)for(int side=0;side<2;++side)for(int j=0;j<64;++j)fresh.push_back(uint8_t(bits>>(8*(j%elem))));}
    }
    for(auto& x:t->checks)if(x.dim()!=0||std::none_of(flags.begin(),flags.end(),[&](const at::Tensor& f){return f.unsafeGetTensorImpl()==x.unsafeGetTensorImpl();})) flags.push_back(x.dim()==0?x:(x.numel()==1?x.reshape({}):x.all()));
   }
   auto count=pointers.size()/2;need(count==pending_guard_chunks&&count>0&&count<=256,"guard pack capacity exceeded");auto device=pending[0]->refs[0].device();
   bool fused_checks=guard_semantics&&flags.size()<=64;
   for(auto& t:pending)if(t->kind!="decode_fused"&&t->kind!="decode")fused_checks=false;
   for(auto& f:flags)if(f.dim()!=0||f.scalar_type()!=at::kBool||f.device()!=device||!f.is_contiguous()||reinterpret_cast<uint64_t>(f.data_ptr())%32)fused_checks=false;
   bool policy_empty=flags.empty();for(auto& t:pending)if(t->kind!="forward"&&t->kind!="backward"&&t->kind!="group_forward"&&t->kind!="group_backward")policy_empty=false;
   if(fused_checks)for(auto& f:flags)pointers.push_back(reinterpret_cast<uint64_t>(f.data_ptr()));
   bool inline_checks=fused_checks&&inline_guard&&count<=192;at::Tensor cpu,addresses;
   if(!inline_checks){cpu=empty(pointers.size(),at::kLong,c10::Device(c10::DeviceType::CPU));std::memcpy(cpu.data_ptr(),pointers.data(),pointers.size()*8);addresses=empty(pointers.size(),at::kLong,device);}
   auto packed=empty(count*128+(fused_checks?flags.size()*32:0),at::kByte,device);
   auto packed_host=empty(packed.numel(),at::kByte,c10::Device(c10::DeviceType::CPU),true);
   at::Tensor checked,host;
   if(fused_checks){if(inline_checks){check_refs={packed,packed_host};++counts["inline_guard_batches"];}else check_refs={cpu,addresses,packed,packed_host};++counts["fused_guard_semantic_batches"];counts["fused_semantic_flags"]+=flags.size();}
   else if(policy_empty){check_refs={cpu,addresses,packed,packed_host};++counts["policy_empty_semantic_batches"];}
   else{checked=flags.empty()?empty(1,at::kBool,device):at::stack(flags);if(flags.empty())checked.fill_(true);host=empty(checked.numel(),at::kBool,c10::Device(c10::DeviceType::CPU),true);check_refs={cpu,addresses,packed,checked,host,packed_host};++counts["separate_guard_semantic_batches"];}
   for(auto& f:flags){check_refs.push_back(f);if(fused_checks)f.record_stream(current.unwrap());}
   if(!inline_checks)addresses.record_stream(current.unwrap());packed.record_stream(current.unwrap());if(!fused_checks&&!policy_empty)checked.record_stream(current.unwrap());if(!inline_checks)addresses.copy_(cpu,true);else ++counts["guard_address_h2d_eliminations"];
   // Raw launch uses a draining handle only here, after actual managed copies.
   int rc=inline_checks?inline_guard(pointers.data(),reinterpret_cast<uint64_t>(packed.data_ptr()),count,flags.size(),current.stream()):fused_checks?guard_semantics(reinterpret_cast<uint64_t>(addresses.data_ptr()),reinterpret_cast<uint64_t>(packed.data_ptr()),count,flags.size(),current.stream()):guard(reinterpret_cast<uint64_t>(addresses.data_ptr()),reinterpret_cast<uint64_t>(packed.data_ptr()),count,current.stream());need(rc==0,"guard pack launch failed");++counts["guard_pack_submissions"];counts["guard_bytes_checked"]+=count*128;
   if(fault==3)throw std::runtime_error("injected after actual guard submission");
   // Retain all pinned/device buffers before either copy; the event follows
   // both copies, and full host checks precede publication/retirement.
   if(!fused_checks&&!policy_empty)host.copy_(checked,true);packed_host.copy_(packed,true);counts["pinned_d2h_submissions"]+=(fused_checks||policy_empty)?1:2;
   if(fault==4)throw std::runtime_error("injected after actual asynchronous D2H submission");
   completion=std::make_unique<c10_npu::NPUEvent>();completion->record(current);completion->synchronize();++counts["terminal_d2h_event_waits"];++counts["batched_host_checks"];
   if(fused_checks){for(size_t i=0;i<flags.size();++i)need(packed_host.data_ptr<uint8_t>()[count*128+i*32]!=0,"semantic mask validation failed");}else if(!policy_empty)for(int64_t i=0;i<host.numel();++i)need(host.data_ptr<bool>()[i],"semantic mask validation failed");need(std::memcmp(packed_host.data_ptr(),expected->data(),expected->size())==0,"attention guard corrupted");
   for(auto& t:pending){need(t->state.load(std::memory_order_acquire)==3&&t->result==0&&t->callbacks==1&&t->enqueue_tid!=t->callback_tid,"actual queue callback incomplete or failed");versions_ok(*t);t->checked=true;counts["guard_checks"]+=t->guards.size();++counts["queue_callbacks_completed"];}
   if(!hit&&guard_templates.size()<64)guard_templates.emplace(std::move(signature),std::move(fresh));
   counts["retired_tickets"]+=pending.size();
   for(auto& t:pending){t->arena_storage=nullptr;t->arena_creator.reset();t->refs.clear();t->guards.clear();t->checks.clear();t->versions.clear();t->args.clear();t->group_preps.clear();t->group_policy.clear();t->consumers.clear();}
   pending.clear();for(auto it=publications.begin();it!=publications.end();){if(it->second.expired())it=publications.erase(it);else ++it;}bytes=0;pending_guard_chunks=0;check_refs.clear();frontiers.clear();completion.reset();
  }catch(...){poison();throw;}
 }
};
struct Publication{std::shared_ptr<Runtime> runtime;std::shared_ptr<Ticket> ticket;};
const char* RC="pto_owned_attention_runtime_v13";const char* PC="pto_owned_publication_v13";
std::shared_ptr<Runtime> runtime(PyObject* p){auto* r=static_cast<std::shared_ptr<Runtime>*>(PyCapsule_GetPointer(p,RC));need(r,"runtime capsule required");return *r;}
Publication* publication(PyObject* p){auto* r=static_cast<Publication*>(PyCapsule_GetPointer(p,PC));need(r,"publication capsule required");return r;}
PyObject* wrap(std::shared_ptr<Runtime> r,std::shared_ptr<Ticket> t){try{std::lock_guard<std::recursive_mutex> lock(r->mu);if(!t->event){t->event=std::make_unique<c10_npu::NPUEvent>();t->event->record(t->stream);++r->counts["completion_events"];++r->counts["private_decode_events_materialized"];}auto p=std::make_unique<Publication>(Publication{r,t});auto* cap=PyCapsule_New(p.get(),PC,[](PyObject* x){delete static_cast<Publication*>(PyCapsule_GetPointer(x,PC));});need(cap,"publication allocation failed");p.release();return cap;}catch(...){r->poison();throw;}}
PyObject* error(){try{throw;}catch(const std::exception& e){PyErr_SetString(PyExc_RuntimeError,e.what());}catch(...){PyErr_SetString(PyExc_RuntimeError,"native attention failure");}return nullptr;}
PyObject* create(PyObject*,PyObject* args){PyObject* paths;unsigned long long n,bytes;if(!PyArg_ParseTuple(args,"OKK",&paths,&n,&bytes))return nullptr;
 try{need(n&&n<=32&&bytes,"queue capacity");auto r=std::make_shared<Runtime>(n,bytes);Seq p(paths);need(p.size()>=5,"all callback libraries must be retained");for(int i=0;i<p.size();++i){const char* name=PyUnicode_AsUTF8(p.at(i));need(name,"library path");void* lib=dlopen(name,RTLD_NOW|RTLD_LOCAL);need(lib,"native transaction library unavailable");r->libs.push_back(lib);}r->prepare=reinterpret_cast<Kernel>(dlsym(r->libs[0],"pto_attention_prepare_v1"));r->policy_prepare=reinterpret_cast<Kernel>(dlsym(r->libs[0],"pto_attention_prepare_policy_v1"));r->guard=reinterpret_cast<GuardKernel>(dlsym(r->libs[1],"pto_guard_copy_v1"));r->guard_semantics=reinterpret_cast<GuardSemanticKernel>(dlsym(r->libs.back(),"pto_guard_semantics_v1"));r->inline_guard=reinterpret_cast<InlineGuardKernel>(dlsym(r->libs.back(),"pto_guard_semantics_inline_v1"));need(r->prepare&&r->guard,"required device ABI missing");return PyCapsule_New(new std::shared_ptr<Runtime>(r),RC,[](PyObject* p){auto* r=static_cast<std::shared_ptr<Runtime>*>(PyCapsule_GetPointer(p,RC));if(r&&!(*r)->pending.empty())(*r)->poison();delete r;});}catch(...){return error();}}
PyObject* submit(PyObject*,PyObject* args){PyObject *cap,*blob,*copies,*owners,*guards,*versions,*checks,*policy_saved=Py_None;const char* kind;unsigned long long fn;long long stream_id;int device;
 if(!PyArg_ParseTuple(args,"OsKOOOOOOiL|O",&cap,&kind,&fn,&blob,&copies,&owners,&guards,&versions,&checks,&device,&stream_id,&policy_saved))return nullptr;
 try{auto r=runtime(cap);auto stream=c10_npu::getCurrentNPUStream(device);need(stream.id()==stream_id,"live stream mismatch");auto t=std::make_shared<Ticket>(stream);t->kernel=reinterpret_cast<Kernel>(fn);t->kind=kind;need(fn&&(t->kind=="forward"||t->kind=="backward"||t->kind=="decode"||t->kind=="decode_fused"),"kernel kind");need(PyBytes_Check(blob)&&PyBytes_Check(copies),"copied POD bytes required");auto n=PyBytes_GET_SIZE(blob);need(n==(t->kind=="backward"?112:96),"operation POD ABI mismatch");t->args.resize(n/8);std::memcpy(t->args.data(),PyBytes_AS_STRING(blob),n);auto cn=PyBytes_GET_SIZE(copies);need(cn>=0&&cn<=216&&cn%72==0,"copy POD ABI mismatch");std::memcpy(t->prep.copies,PyBytes_AS_STRING(copies),cn);
  Seq refs(owners);for(int i=0;i<refs.size();++i)t->refs.push_back(tensor(refs.at(i)));need(!t->refs.empty(),"owners required");
  Seq vs(versions);for(int i=0;i<vs.size();++i){Seq v(vs.at(i));need(v.size()==2,"version pair");auto x=tensor(v.at(0));t->versions.emplace_back(x,PyLong_AsUnsignedLong(v.at(1)));t->refs.push_back(x);}
  Seq gs(guards);need(gs.size()>0&&gs.size()<=4,"guard count");for(int i=0;i<gs.size();++i){Seq g(gs.at(i));need(g.size()==2,"guard pair");auto x=tensor(g.at(0));int v=PyLong_AsLong(g.at(1));t->guards.push_back({x,v});t->refs.push_back(x);uint32_t bits=0;uint64_t tag;
   if(x.scalar_type()==at::kByte){tag=0;bits=v;}else{float f=float(v);std::memcpy(&bits,&f,4);if(x.scalar_type()==at::kBFloat16){tag=1;bits>>=16;}else{need(x.scalar_type()==at::kFloat,"guard dtype");tag=2;}}
   t->prep.guards[i]={reinterpret_cast<uint64_t>(x.data_ptr()),uint64_t(x.numel()),tag,bits};}
  Seq cs(checks);for(int i=0;i<cs.size();++i){auto x=tensor(cs.at(i));t->checks.push_back(x);t->refs.push_back(x);}
  if(policy_saved!=Py_None){
   need(t->kind=="forward"&&r->policy_prepare&&cn==0,"policy preparation requires forward and separate ABI");
   auto x=tensor(policy_saved);auto* u=reinterpret_cast<const uint32_t*>(t->args.data());auto* w=t->args.data();
   need(u[0]==1&&u[1]==96&&(u[2]==1||u[2]==2||u[2]==4)&&(((u[3]==16||u[3]==32||u[3]==40||u[3]==64)&&u[4]==8)||(((u[3]==12&&u[4]==2)||(u[3]==14&&u[4]==2)||(u[3]==9&&u[4]==3)||(u[3]==15&&u[4]==5))&&u[5]<=2048))&&u[5]>0&&u[5]<=8192&&u[5]%256==0&&u[6]>0&&u[6]<=u[5]&&u[7]==0&&w[11]==0,"policy forward geometry");
   uint64_t rows=uint64_t(u[2])*u[3]*u[5],bytes=rows*264+458752;
   need(x.device()==stream.device()&&x.scalar_type()==at::kByte&&x.dim()==1&&x.is_contiguous()&&uint64_t(x.numel())==bytes&&!x.is_inference(),"policy saved Tensor geometry");
   need(w[7]==reinterpret_cast<uint64_t>(x.data_ptr())&&w[10]==bytes&&w[7]%32==0,"policy saved pointer mismatch");
   bool owned=false,guarded=false;
   for(auto& y:t->refs)owned|=y.unsafeGetTensorImpl()==x.unsafeGetTensorImpl();
   for(auto& g:t->guards)guarded|=g.base.scalar_type()==at::kByte&&g.base.is_contiguous()&&g.base.numel()==x.numel()+256&&g.base.storage().unsafeGetStorageImpl()==x.storage().unsafeGetStorageImpl()&&reinterpret_cast<uintptr_t>(g.base.data_ptr())+128==reinterpret_cast<uintptr_t>(x.data_ptr());
   need(owned&&guarded,"policy saved owner and exact guard required");
   t->policy_saved=w[7];t->policy_rows=rows;t->policy_bytes=bytes;
  }
need(!PyErr_Occurred(),"invalid native argument");return wrap(r,r->submit(t));
 }catch(...){return error();}}
struct DecodeState {
 std::shared_ptr<Runtime> owner;
 std::vector<at::Tensor> originals;
 std::vector<std::pair<at::Tensor,uint32_t>> versions;
 decoded_state::Buffers buffers;
 bool used=false;
};
const char* DC="pto_private_decode_descriptor_buffers_v1";
std::unique_ptr<DecodeState> prepare_decode_owned(const std::shared_ptr<Runtime>& r,PyObject* pq,PyObject* pk,PyObject* pv,PyObject* pm,long padded){
  r->healthy();
  // The same budget reservation previously performed immediately before this
  // call. Geometry is bounded before computing the estimate for direct callers.
  auto q=tensor(pq),k=tensor(pk);need(q.dim()==4&&k.dim()==4,"decode reserve rank");
  int64_t b=q.size(0),s=k.size(2),n=padded;need((b==1||b==2||b==4)&&s>=1&&s<=768&&n==(s+63)/64*64,"decode reserve geometry");
  int64_t h=q.size(1),kv=k.size(1),d=q.size(3);need(((d==128&&(((h==16||h==32||h==40||h==64)&&kv==8)||(h==12&&kv==2)))||(d==64&&((h==14&&kv==2)||(h==9&&kv==3)||(h==15&&kv==5)))),"decode reserve heads");
  r->reserve(b*kv*(16*n*6+16*d*4)+b*h*16*n*4+b*(h+2*kv)*n*d*2+16384);
  if(pm!=Py_None){need(Py_TYPE(pm)==reinterpret_cast<PyTypeObject*>(THPVariableClass),"ordinary same-device mask required");need(tensor(pm).device()==q.device(),"ordinary same-device mask required");}
  auto state=std::make_unique<DecodeState>();state->owner=r;
  state->originals={tensor(pq),tensor(pk),tensor(pv)};if(pm!=Py_None)state->originals.push_back(tensor(pm));
  for(auto& x:state->originals)state->versions.emplace_back(x,version(x));
  if(!decoded_state::build(state->originals[0],state->originals[1],state->originals[2],padded,state->buffers,[&](int64_t n,c10::Device device){return r->allocate_workspace_slice(n,device);}))return nullptr;
  return state;
}
PyObject* prepare_decode_state(PyObject*,PyObject* args){
 PyObject *cap,*pq,*pk,*pv,*pm;long padded;
 if(!PyArg_ParseTuple(args,"OOOOOl",&cap,&pq,&pk,&pv,&pm,&padded))return nullptr;
 try{
  auto state=prepare_decode_owned(runtime(cap),pq,pk,pv,pm,padded);if(!state)Py_RETURN_NONE;
  auto* result=PyCapsule_New(state.get(),DC,[](PyObject* p){delete static_cast<DecodeState*>(PyCapsule_GetPointer(p,DC));});
  need(result,"decode state allocation failed");state.release();return result;
 }catch(...){return error();}
}
struct NativeDecodeArgs {
 uint32_t version,struct_bytes,batch,key_length,padded_key_length,storage_columns,query_rows;
 uint64_t q,k,v,mask,output,probability_scratch,workspace,workspace_bytes;
};
static_assert(sizeof(NativeDecodeArgs)==96,"decode ABI");
PyObject* submit_decode_owned(const std::shared_ptr<Runtime>& r,DecodeState* state,PyObject* pf,PyObject* checks,unsigned long long fn,int device,long long stream_id){
  need(state->owner==r,"foreign decode state");need(!state->used,"decode state already consumed");state->used=true;
  auto full=tensor(pf);auto& z=state->buffers.tensors;auto& g=state->buffers;
  need(fn&&device==z[0].device().index(),"decode device/kernel mismatch");
  need(full.device()==z[0].device()&&full.scalar_type()==at::kFloat&&full.is_contiguous()&&full.dim()==3&&full.size(0)==g.b&&full.size(1)==16&&full.size(2)==g.n,"prepared mask layout");
  auto stream=c10_npu::getCurrentNPUStream(device);need(stream.id()==stream_id,"live stream mismatch");
  auto t=std::make_shared<Ticket>(stream,false);t->kernel=reinterpret_cast<Kernel>(fn);t->kind="decode_fused";
  NativeDecodeArgs blob{};blob.version=15;blob.struct_bytes=96;blob.batch=g.b;blob.key_length=g.s;blob.padded_key_length=g.n;blob.storage_columns=g.n;blob.query_rows=16;
  blob.q=g.qptr;blob.k=g.kptr;blob.v=g.vptr;blob.mask=reinterpret_cast<uint64_t>(full.data_ptr());blob.output=reinterpret_cast<uint64_t>(z[0].data_ptr());blob.probability_scratch=0;blob.workspace=g.workspace;blob.workspace_bytes=g.workspace_bytes;
  need(blob.output%512==0,"GQA output must be 512-byte aligned");
  t->args.resize(12);std::memcpy(t->args.data(),&blob,sizeof(blob));std::memcpy(t->prep.copies,g.copies.data(),sizeof(t->prep.copies));
  t->arena_storage=z[0].storage().unsafeGetStorageImpl();t->arena_creator=g.arena_creator;
  t->refs=state->originals;
  t->refs.insert(t->refs.end(),{full,z[0],z[1],z[2]});
  t->versions=state->versions;for(auto& v:t->versions)t->refs.push_back(v.first);
  const int values[]={17,83};
  for(int i=0;i<2;++i){auto x=z[1+i];int v=values[i];t->guards.push_back({x,v});t->refs.push_back(x);uint32_t bits=0;uint64_t tag;
   if(x.scalar_type()==at::kByte){tag=0;bits=v;}else{float f=float(v);std::memcpy(&bits,&f,4);if(x.scalar_type()==at::kBFloat16){tag=1;bits>>=16;}else{need(x.scalar_type()==at::kFloat,"guard dtype");tag=2;}}
   t->prep.guards[i]={reinterpret_cast<uint64_t>(x.data_ptr()),uint64_t(x.numel()),tag,bits};
  }
  Seq cs(checks);for(int i=0;i<cs.size();++i){auto x=tensor(cs.at(i));t->checks.push_back(x);t->refs.push_back(x);}
  need(!PyErr_Occurred(),"invalid native argument");r->submit(t);++r->counts["descriptor_buffer_submissions"];
  auto* out=THPVariable_Wrap(z[0]);if(!out){r->poison();return nullptr;}
  state->originals.clear();state->versions.clear();for(auto& x:z)x=at::Tensor();
  return out;
}
PyObject* submit_decode_state(PyObject*,PyObject* args){
 PyObject *cap,*prepared,*pf,*checks;unsigned long long fn;int device;long long stream_id;
 if(!PyArg_ParseTuple(args,"OOOOKiL",&cap,&prepared,&pf,&checks,&fn,&device,&stream_id))return nullptr;
 try{
  auto r=runtime(cap);r->healthy();auto* state=static_cast<DecodeState*>(PyCapsule_GetPointer(prepared,DC));need(state,"decode state required");
  return submit_decode_owned(r,state,pf,checks,fn,device,stream_id);
 }catch(...){return error();}
}

PyObject* clear_decode_cache(PyObject*,PyObject* cap){try{auto r=runtime(cap);r->healthy();r->decode_cache.reset();Py_RETURN_NONE;}catch(...){return error();}}
PyObject* submit_decode_cached(PyObject*,PyObject* args){
 PyObject *cap,*prepared,*pf,*checks;unsigned long long fn;int device;long long stream_id;
 if(!PyArg_ParseTuple(args,"OOOOKiL",&cap,&prepared,&pf,&checks,&fn,&device,&stream_id))return nullptr;
 try{
  auto r=runtime(cap);r->healthy();auto* state=static_cast<DecodeState*>(PyCapsule_GetPointer(prepared,DC));need(state,"decode state required");
  need(state->owner==r&&!state->used,"foreign or consumed decode state");
  for(auto& v:state->versions)need(version(v.first)==v.second,"input mutated before mask cache publication");
  auto stream=c10_npu::getCurrentNPUStream(device);need(stream.id()==stream_id,"live stream mismatch");
  auto cache=std::make_unique<DecodeMaskCache>(stream);auto& g=state->buffers;
  PyObject* pm=state->originals.size()==4?THPVariable_Wrap(state->originals[3]):Py_NewRef(Py_None);
  need(pm,"mask wrapper allocation failed");
  try{cache->key=mask_key(pm,g.b,g.s,g.n,state->originals[0].device(),g.copies[0].sequence,g.copies[0].heads,state->originals[0].size(3));
   if(pm!=Py_None)cache->root=std::make_unique<DecodeMaskCache::Weak>(mask_root(state->originals[3]).getIntrusivePtr());
  }catch(...){Py_DECREF(pm);throw;}Py_DECREF(pm);
  cache->full=tensor(pf);Seq cs(checks);for(int i=0;i<cs.size();++i)cache->checks.push_back(tensor(cs.at(i)));
  // Record precisely after mask preparation, before submitting attention.
  // Never create a late producer frontier when a foreign stream hits.
  cache->ready->record(stream);r->decode_cache=std::move(cache);++r->counts["native_mask_cache_publications"];
  return submit_decode_owned(r,state,pf,checks,fn,device,stream_id);
 }catch(...){return error();}
}
PyObject* decode_cached_hit(PyObject*,PyObject* args){
 PyObject *cap,*pq,*pk,*pv,*pm;long n;unsigned long long fn;int device;long long stream_id;
 if(!PyArg_ParseTuple(args,"OOOOOlKiL",&cap,&pq,&pk,&pv,&pm,&n,&fn,&device,&stream_id))return nullptr;
 try{
  auto r=runtime(cap);r->healthy();
  if(!r->decode_cache){++r->counts["native_mask_cache_misses"];Py_RETURN_NONE;}
  auto q=tensor(pq),k=tensor(pk);need(q.dim()==4&&k.dim()==4,"decode cache rank");
  need(k.size(1)>0,"decode KV heads must be positive");
   auto key=mask_key(pm,q.size(0),k.size(2),n,q.device(),q.size(1)/k.size(1),k.size(1),q.size(3));
  if(!cache_matches(*r->decode_cache,pm,key)){++r->counts["native_mask_cache_misses"];Py_RETURN_NONE;}
  auto state=prepare_decode_owned(r,pq,pk,pv,pm,n);if(!state)Py_RETURN_NONE;
  // reserve may drain internally; source versions are now captured before use.
  need(r->decode_cache&&cache_matches(*r->decode_cache,pm,key),"mask cache changed during preparation");
  auto& c=*r->decode_cache;auto stream=c10_npu::getCurrentNPUStream(device);need(stream.id()==stream_id,"live stream mismatch");
  if(stream!=c.producer){c.ready->block(stream);++r->counts["mask_cross_stream_waits"];}
  c.full.record_stream(stream.unwrap());for(auto& x:c.checks)x.record_stream(stream.unwrap());
  auto* pf=THPVariable_Wrap(c.full);need(pf,"cached mask wrapper allocation failed");
  auto* checks=PyTuple_New(c.checks.size());if(!checks){Py_DECREF(pf);throw std::runtime_error("cached checks allocation failed");}
  for(size_t i=0;i<c.checks.size();++i){auto* x=THPVariable_Wrap(c.checks[i]);if(!x){Py_DECREF(checks);Py_DECREF(pf);throw std::runtime_error("cached check wrapper allocation failed");}PyTuple_SET_ITEM(checks,i,x);}
  PyObject* out=nullptr;
  try{out=submit_decode_owned(r,state.get(),pf,checks,fn,device,stream_id);}catch(...){Py_DECREF(checks);Py_DECREF(pf);throw;}
  Py_DECREF(checks);Py_DECREF(pf);if(out){++r->counts["native_mask_cache_hits"];++r->counts["mask_cache_hits"];}return out;
 }catch(...){return error();}
}

PyObject* reserve(PyObject*,PyObject* args){PyObject* cap;unsigned long long bytes;if(!PyArg_ParseTuple(args,"OK",&cap,&bytes))return nullptr;try{runtime(cap)->reserve(bytes);Py_RETURN_NONE;}catch(...){return error();}}
PyObject* drain(PyObject*,PyObject* cap){try{auto r=runtime(cap);r->drain();r->decode_cache.reset();r->clear_workspace_slab();Py_RETURN_NONE;}catch(...){return error();}}
PyObject* consume(PyObject*,PyObject* args){PyObject *cap,*pub,*values;int device;long long id;if(!PyArg_ParseTuple(args,"OOiLO",&cap,&pub,&device,&id,&values))return nullptr;try{auto r=runtime(cap);auto p=publication(pub);need(r==p->runtime,"foreign publication");auto stream=c10_npu::getCurrentNPUStream(device);need(stream.id()==id,"consumer live stream mismatch");Seq xs(values);std::vector<at::Tensor> refs;for(int i=0;i<xs.size();++i)refs.push_back(tensor(xs.at(i)));r->consume(p->ticket,stream,refs);Py_RETURN_NONE;}catch(...){return error();}}
PyObject* checked(PyObject*,PyObject* pub){try{return PyBool_FromLong(publication(pub)->ticket->checked);}catch(...){return error();}}
void set(PyObject* d,const char* key,uint64_t n){auto* p=PyLong_FromUnsignedLongLong(n);PyDict_SetItemString(d,key,p);Py_DECREF(p);}
PyObject* summary(PyObject*,PyObject* cap){try{auto r=runtime(cap);std::lock_guard<std::recursive_mutex> l(r->mu);auto* d=PyDict_New();set(d,"pending_guard_chunks",r->pending_guard_chunks);set(d,"peak_guard_chunks",r->peak_guard_chunks);set(d,"guard_chunk_capacity",256);set(d,"workspace_slab_owned_bytes",r->workspace_slab.defined()?r->workspace_slab.storage().nbytes():0);set(d,"workspace_slab_unused_slots",r->workspace_slab.defined()?r->slab_slots-r->slab_used:0);set(d,"native_mask_cache_entries",r->decode_cache?1:0);set(d,"native_mask_cache_owned_bytes",r->decode_cache?r->decode_cache->owned_bytes():0);set(d,"pending",r->pending.size());set(d,"pending_bytes",r->bytes);set(d,"peak_pending_bytes",r->peak_bytes);set(d,"peak_pending_tickets",r->peak_tickets);set(d,"max_tickets",r->max_tickets);set(d,"max_bytes",r->max_bytes);set(d,"poisoned",r->poisoned);set(d,"quarantined",r->poisoned?r->pending.size():0);set(d,"guard_refs",r->check_refs.size());uint64_t pubs=0;for(auto& p:r->publications)pubs+=!p.second.expired();set(d,"live_publications",pubs);auto* c=PyDict_New();for(auto& kv:r->counts)set(c,kv.first.c_str(),kv.second);PyDict_SetItemString(d,"counts",c);Py_DECREF(c);return d;}catch(...){return error();}}
PyObject* configure(PyObject*,PyObject* args){PyObject* cap;unsigned long long n,bytes;int fault;if(!PyArg_ParseTuple(args,"OKKi",&cap,&n,&bytes,&fault))return nullptr;try{auto r=runtime(cap);need(r->pending.empty(),"cannot change active queue limits");need(n&&n<=32&&bytes,"invalid limits");r->clear_workspace_slab();r->max_tickets=n;r->max_bytes=bytes;r->fault=fault;Py_RETURN_NONE;}catch(...){return error();}}
PyObject* debug(PyObject*,PyObject* cap){try{auto r=runtime(cap);auto* out=PyList_New(0);for(auto& t:r->pending){auto* d=PyDict_New();auto* p=wrap(r,t);PyDict_SetItemString(d,"publication_handle",p);Py_DECREF(p);auto* guards=PyList_New(0);for(auto& g:t->guards){auto* pair=PyTuple_New(2);PyTuple_SET_ITEM(pair,0,THPVariable_Wrap(g.base));PyTuple_SET_ITEM(pair,1,PyLong_FromLong(g.value));PyList_Append(guards,pair);Py_DECREF(pair);}PyDict_SetItemString(d,"guards",guards);Py_DECREF(guards);set(d,"id",t->id);set(d,"bytes",t->bytes);PyList_Append(out,d);Py_DECREF(d);}return out;}catch(...){return error();}}

PyObject* policy_forward_buffers(PyObject*,PyObject* args){
 PyObject *cap,*pq;unsigned long long saved_bytes,workspace;long long padded;
 if(!PyArg_ParseTuple(args,"OOKKL",&cap,&pq,&saved_bytes,&workspace,&padded))return nullptr;
 try{
  auto r=runtime(cap);std::lock_guard<std::recursive_mutex> lock(r->mu);r->healthy();
  if(at::GradMode::is_enabled()||workspace==0||workspace>512*1024*1024)Py_RETURN_NONE;
  if(Py_TYPE(pq)!=reinterpret_cast<PyTypeObject*>(THPVariableClass))Py_RETURN_NONE;
  auto q=tensor(pq);
  if(q.dim()!=4||q.scalar_type()!=at::kBFloat16||q.device().type()!=c10::DeviceType::PrivateUse1||q.layout()!=at::kStrided||q.is_inference()||!q.has_storage())Py_RETURN_NONE;
  const int64_t b=q.size(0),h=q.size(1),n=padded,d=q.size(3);
  const bool admitted=(d==64&&(h==9||h==14||h==15))||(d==128&&(h==12||h==16||h==32||h==40));
  if((b!=1&&b!=2&&b!=4)||!admitted||q.size(2)<1||q.size(2)>2048||n<256||n>2048||n%256)Py_RETURN_NONE;
  auto format=at_npu::native::get_npu_format(q);if(format!=ACL_FORMAT_ND&&format!=ACL_FORMAT_NCHW)Py_RETURN_NONE;
  const int64_t rows=b*h*n,expected=rows*264+327680+131072;
  if(saved_bytes!=uint64_t(expected))Py_RETURN_NONE;
  at::NoGradGuard ng;
  auto base=empty(expected+256,at::kByte,q.device());
  auto saved=base.as_strided({expected},{1},128);
  auto output_bytes=base.as_strided({rows*d*2},{1},128+rows*8+327680);
  auto out=output_bytes.view(at::kBFloat16).view({b,h,n,d});
  auto storage=empty(workspace+767,at::kByte,q.device());
  const int64_t shift=(512-(reinterpret_cast<uintptr_t>(storage.data_ptr())+128)%512)%512;
  auto guard=storage.as_strided({int64_t(workspace)+256},{1},shift);
  auto ws=storage.as_strided({int64_t(workspace)},{1},shift+128);
  need(reinterpret_cast<uintptr_t>(ws.data_ptr())%512==0,"workspace alignment contract");
  using Obj=std::unique_ptr<PyObject,decltype(&Py_DecRef)>;
  Obj result(PyTuple_New(5),Py_DecRef);need(bool(result),"forward buffer tuple allocation failed");
  auto put=[&](int i,const at::Tensor& x){auto* value=THPVariable_Wrap(x);need(value,"forward tensor wrapper allocation failed");PyTuple_SET_ITEM(result.get(),i,value);};
  put(0,saved);put(2,ws);put(4,out);
  auto pair=[&](int i,const at::Tensor& x,int value){auto* wrapped=THPVariable_Wrap(x);need(wrapped,"forward guard wrapper allocation failed");auto* g=Py_BuildValue("(Ni)",wrapped,value);need(g,"forward guard pair allocation failed");PyTuple_SET_ITEM(result.get(),i,g);};
  pair(1,base,53);pair(3,guard,83);
  ++r->counts["policy_forward_buffer_groups"];return result.release();
 }catch(...){return error();}
}

PyObject* policy_backward_buffers(PyObject*,PyObject* args){
 PyObject *cap,*pq,*pk,*pv;unsigned long long workspace;
 if(!PyArg_ParseTuple(args,"OOOOK",&cap,&pq,&pk,&pv,&workspace))return nullptr;
 try{
  auto r=runtime(cap);std::lock_guard<std::recursive_mutex> lock(r->mu);r->healthy();
  if(at::GradMode::is_enabled()||workspace==0||workspace>512*1024*1024)Py_RETURN_NONE;
  for(auto x:{pq,pk,pv})if(Py_TYPE(x)!=reinterpret_cast<PyTypeObject*>(THPVariableClass))Py_RETURN_NONE;
  auto q=tensor(pq),k=tensor(pk),v=tensor(pv);
  if(q.dim()!=4||k.dim()!=4||v.dim()!=4)Py_RETURN_NONE;
  const int64_t b=q.size(0),n=q.size(2),d=q.size(3),h=q.size(1),kv=k.size(1);
  const bool short128=(b==1||b==2||b==4)&&d==128&&((kv==8&&(h==16||h==32||h==40))||(h==12&&kv==2))&&n>0&&n<=2048&&n%256==0;
  const bool head64=(b==1||b==2||b==4)&&d==64&&((h==14&&kv==2)||(h==9&&kv==3)||(h==15&&kv==5))&&n>0&&n<=2048&&n%256==0;
  if((!short128&&!head64)||k.size(0)!=b||k.size(2)!=n||k.size(3)!=d||v.sizes()!=k.sizes())Py_RETURN_NONE;
  for(auto* x:{&q,&k,&v})if(x->scalar_type()!=at::kBFloat16||x->device()!=q.device()||x->device().type()!=c10::DeviceType::PrivateUse1||x->is_inference())Py_RETURN_NONE;
  at::NoGradGuard ng;std::vector<at::Tensor> outputs,guards;
  for(auto* x:{&q,&k,&v}){
   auto base=empty(x->numel()+256,at::kBFloat16,q.device());
   const int64_t heads=x->size(1);
   outputs.push_back(base.as_strided({b,heads,n,d},{heads*n*d,n*d,d,1},128));guards.push_back(base);
  }
  auto storage=empty(workspace+767,at::kByte,q.device());
  const int64_t shift=(512-(reinterpret_cast<uintptr_t>(storage.data_ptr())+128)%512)%512;
  auto guard=storage.as_strided({int64_t(workspace)+256},{1},shift);
  auto ws=storage.as_strided({int64_t(workspace)},{1},shift+128);guards.push_back(guard);
  need(reinterpret_cast<uintptr_t>(ws.data_ptr())%512==0,"workspace alignment contract");
  using Obj=std::unique_ptr<PyObject,decltype(&Py_DecRef)>;
  Obj out(PyList_New(3),Py_DecRef),gs(PyList_New(4),Py_DecRef);need(out&&gs,"buffer tuple allocation failed");
  for(int i=0;i<3;++i){auto* x=THPVariable_Wrap(outputs[i]);need(x,"buffer wrapper allocation failed");PyList_SET_ITEM(out.get(),i,x);}
  for(int i=0;i<4;++i){auto* x=THPVariable_Wrap(guards[i]);need(x,"guard wrapper allocation failed");auto* pair=Py_BuildValue("(Ni)",x,i==3?87:23);need(pair,"guard pair allocation failed");PyList_SET_ITEM(gs.get(),i,pair);}
  auto* w=THPVariable_Wrap(ws);need(w,"workspace wrapper allocation failed");
  auto* result=Py_BuildValue("(NNN)",out.release(),gs.release(),w);need(result,"result allocation failed");++r->counts["policy_backward_buffer_groups"];return result;
 }catch(...){return error();}
}


PyObject* load_qknorm_rope(PyObject*,PyObject* args){
 PyObject* cap;const char* path;if(!PyArg_ParseTuple(args,"Os",&cap,&path))return nullptr;
 try{auto r=runtime(cap);std::lock_guard<std::recursive_mutex> lock(r->mu);r->healthy();
  need(r->pending.empty()&&!r->qk_kernel,"qknorm library already loaded or queue active");
  void* lib=dlopen(path,RTLD_NOW|RTLD_LOCAL);need(lib,"qknorm library unavailable");
  auto fn=reinterpret_cast<QKKernel>(dlsym(lib,"pto_qknorm_rope_b4"));
  auto shared_fn=reinterpret_cast<QKKernel>(dlsym(lib,"pto_qknorm_rope_shared_b4"));
  if(!fn||!shared_fn){dlclose(lib);throw std::runtime_error("qknorm shared ABI missing");}
  try{r->libs.push_back(lib);}catch(...){dlclose(lib);throw;}
  r->qk_kernel=fn;r->qk_shared_kernel=shared_fn;
  r->qk16=reinterpret_cast<QKKernel>(dlsym(lib,"pto_qknorm_rope_h16_b4"));
  r->qk16_shared=reinterpret_cast<QKKernel>(dlsym(lib,"pto_qknorm_rope_h16_shared_b4"));
  r->qk40=reinterpret_cast<QKKernel>(dlsym(lib,"pto_qknorm_rope_h40_b4"));
  r->qk40_shared=reinterpret_cast<QKKernel>(dlsym(lib,"pto_qknorm_rope_h40_shared_b4"));
  Py_RETURN_NONE;
 }catch(...){return error();}
}
PyObject* qknorm_rope(PyObject*,PyObject* args){
 PyObject *cap,*pq,*pk,*pqw,*pkw,*pc,*ps;double eps;
 if(!PyArg_ParseTuple(args,"OOOOOOOd",&cap,&pq,&pk,&pqw,&pkw,&pc,&ps,&eps))return nullptr;
 std::shared_ptr<Runtime> r;bool submitted=false;
 try{
  r=runtime(cap);std::lock_guard<std::recursive_mutex> lock(r->mu);r->healthy();
  need(r->qk_kernel,"qknorm library not loaded");
  need(!at::GradMode::is_enabled()&&eps>0&&eps<=.001,"generation-only qknorm requires no-grad and supported epsilon");
  std::vector<at::Tensor> inputs;for(auto p:{pq,pk,pqw,pkw,pc,ps}){need(THPVariable_CheckExact(p),"ordinary Tensor or Parameter required");inputs.push_back(tensor(p));}
  auto& q=inputs[0];auto& k=inputs[1];
  need(q.dim()==4,"qknorm Q rank");const int64_t qheads=q.size(2);
  need((qheads==16||qheads==32||qheads==40)&&q.sizes()==at::IntArrayRef({4,1,qheads,128})&&k.sizes()==at::IntArrayRef({4,1,8,128}),"qknorm Q/K geometry");
  need(inputs[2].sizes()==at::IntArrayRef({128})&&inputs[3].sizes()==at::IntArrayRef({128}),"qknorm weights geometry");
  bool shared_rotary=inputs[4].sizes()==at::IntArrayRef({1,1,128});
  need((shared_rotary||inputs[4].sizes()==at::IntArrayRef({4,1,128}))&&inputs[5].sizes()==inputs[4].sizes(),"qknorm rotary geometry");
  for(auto& v:inputs){
   need(v.device().type()==c10::DeviceType::PrivateUse1&&v.device()==q.device()&&v.scalar_type()==at::kBFloat16&&v.layout()==at::kStrided&&v.is_contiguous()&&v.has_storage()&&!v.is_inference()&&!v.requires_grad(),"qknorm input contract");
   auto format=at_npu::native::get_npu_format(v);need(format==ACL_FORMAT_ND||format==ACL_FORMAT_NCHW,"qknorm base format required");
   need(v.storage_offset()>=0&&(static_cast<unsigned __int128>(v.storage_offset())+v.numel())*2<=v.storage().nbytes(),"qknorm input extent");
   need(v.data_ptr()&&reinterpret_cast<uintptr_t>(v.data_ptr())%32==0,"qknorm input alignment");
  }
  auto stream=c10_npu::getCurrentNPUStream(q.device().index());auto t=std::make_shared<Ticket>(stream);
  t->kind="qknorm_rope";
  t->qk_kernel=qheads==16?(shared_rotary?r->qk16_shared:r->qk16):qheads==40?(shared_rotary?r->qk40_shared:r->qk40):(shared_rotary?r->qk_shared_kernel:r->qk_kernel);
  need(t->qk_kernel,"qknorm head ABI unavailable");t->refs=inputs;
  for(auto& v:inputs)t->versions.emplace_back(v,version(v));
  std::vector<at::Tensor> outputs;
  for(int i=0;i<2;++i){
   auto base=empty(inputs[i].numel()+256,at::kBFloat16,q.device());
   need(base.is_contiguous()&&base.storage_offset()==0,"qknorm owned allocation");
   auto begin=reinterpret_cast<uintptr_t>(base.storage().data_ptr().get());
   auto end=static_cast<unsigned __int128>(begin)+base.storage().nbytes();need(end<=std::numeric_limits<uintptr_t>::max(),"qknorm storage overflow");
   for(auto& old:t->refs){auto b=reinterpret_cast<uintptr_t>(old.storage().data_ptr().get());auto e=static_cast<unsigned __int128>(b)+old.storage().nbytes();need(end<=b||e<=begin,"qknorm owned storage overlap");}
   const int64_t heads=i?8:qheads;auto out=base.as_strided({4,heads,1,128},{heads*128,128,128,1},128);
   need(reinterpret_cast<uintptr_t>(out.data_ptr())%32==0,"qknorm output alignment");
   t->refs.push_back(base);t->refs.push_back(out);t->guards.push_back({base,51});outputs.push_back(out);
   float value=51;uint32_t bits;std::memcpy(&bits,&value,4);
   t->prep.guards[i]={reinterpret_cast<uint64_t>(base.data_ptr()),uint64_t(base.numel()),1,uint64_t(bits>>16)};
  }
  t->qk={q.data_ptr(),k.data_ptr(),inputs[2].data_ptr(),inputs[3].data_ptr(),inputs[4].data_ptr(),inputs[5].data_ptr(),outputs[0].data_ptr(),outputs[1].data_ptr(),float(eps)};
  // Existing submit owns all inputs, outputs, versions and complete guards before enqueue.
  r->submit(t);submitted=true;++r->counts[shared_rotary?"qknorm_shared_rotary_submissions":"qknorm_batched_rotary_submissions"];
  using Obj=std::unique_ptr<PyObject,decltype(&Py_DecRef)>;
  Obj result(PyTuple_New(3),Py_DecRef);need(bool(result),"qknorm result allocation failed");
  for(int i=0;i<2;++i){auto* o=THPVariable_Wrap(outputs[i]);need(o,"qknorm output wrapping failed");PyTuple_SET_ITEM(result.get(),i,o);}
  auto* pub=wrap(r,t);need(pub,"qknorm publication failed");PyTuple_SET_ITEM(result.get(),2,pub);
  return result.release();
 }catch(...){if(submitted&&r)r->poison();return error();}
}

struct GroupForwardItem {uint32_t version,bytes,b,h,kv,n,valid,flags;uint64_t q,k,v,saved,workspace,workspace_bytes,saved_bytes,reserved;};
struct GroupBackwardItem {uint32_t version,bytes,b,h,kv,n,valid,flags;uint64_t q,k,v,dy,saved,dq,dk,dv,workspace,workspace_bytes;};
static_assert(sizeof(GroupForwardItem)==96&&sizeof(GroupBackwardItem)==112,"group item ABI");
PyObject* submit_group(PyObject*,PyObject* args){
 PyObject *cap,*blob,*owners,*guards,*versions;const char* kind;unsigned long long fn;int device;long long id;
 if(!PyArg_ParseTuple(args,"OsKOOOOiL",&cap,&kind,&fn,&blob,&owners,&guards,&versions,&device,&id))return nullptr;
 try{
  auto r=runtime(cap);r->healthy();need(!at::GradMode::is_enabled(),"group submit requires no-grad");auto stream=c10_npu::getCurrentNPUStream(device);need(stream.id()==id,"group stream mismatch");
  const bool forward=std::strcmp(kind,"group_forward")==0;need(fn&&(forward||std::strcmp(kind,"group_backward")==0),"group kind/kernel");need(PyBytes_Check(blob),"group copied POD required");
  const size_t size=forward?392:456;need(size_t(PyBytes_GET_SIZE(blob))==size,"group POD size");
  auto t=std::make_shared<Ticket>(stream);t->kind=kind;t->kernel=reinterpret_cast<Kernel>(fn);t->args.resize(size/8);std::memcpy(t->args.data(),PyBytes_AS_STRING(blob),size);
  uint32_t head[2];std::memcpy(head,t->args.data(),8);const uint32_t count=head[0];need(count&&count<=4&&!head[1],"group count/header");
  Seq refs(owners);for(int i=0;i<refs.size();++i){need(Py_TYPE(refs.at(i))==reinterpret_cast<PyTypeObject*>(THPVariableClass),"ordinary group owners required");auto x=tensor(refs.at(i));need(x.device().type()==c10::DeviceType::PrivateUse1&&x.device().index()==device&&!x.is_inference(),"group owner device/version");t->refs.push_back(x);}
  Seq vs(versions);for(int i=0;i<vs.size();++i){Seq v(vs.at(i));need(v.size()==2,"group version pair");auto x=tensor(v.at(0));need(x.device().type()==c10::DeviceType::PrivateUse1&&x.device().index()==device&&!x.is_inference(),"group version device");auto ver=PyLong_AsUnsignedLong(v.at(1));need(ver<=std::numeric_limits<uint32_t>::max(),"group version overflow");t->versions.emplace_back(x,uint32_t(ver));t->refs.push_back(x);}
  Seq gs(guards);const int per=forward?2:4;need(gs.size()==count*per,"group guard count");t->group_preps.resize(count);std::set<c10::StorageImpl*> guard_stores;
  for(int i=0;i<gs.size();++i){Seq g(gs.at(i));need(g.size()==2,"group guard pair");auto x=tensor(g.at(0));int value=PyLong_AsLong(g.at(1));need(x.device().type()==c10::DeviceType::PrivateUse1&&x.device().index()==device&&x.is_contiguous()&&x.numel()>=256&&!x.is_inference(),"group guard layout");need(guard_stores.insert(x.storage().unsafeGetStorageImpl()).second,"independent group guard storages required");uint32_t bits=0;uint64_t tag;
   if(x.scalar_type()==at::kByte){tag=0;bits=value;}else{need(x.scalar_type()==at::kBFloat16,"group guard dtype");tag=1;float f=float(value);std::memcpy(&bits,&f,4);bits>>=16;}
   t->guards.push_back({x,value});t->refs.push_back(x);t->group_preps[i/per].guards[i%per]={reinterpret_cast<uint64_t>(x.data_ptr()),uint64_t(x.numel()),tag,bits};
  }
  auto owned=[&](uint64_t ptr,at::ScalarType type,uint64_t elements,bool input){
   need(ptr&&ptr%32==0,"group pointer alignment");
   for(auto& x:t->refs)if(reinterpret_cast<uint64_t>(x.data_ptr())==ptr&&x.scalar_type()==type&&x.is_contiguous()&&uint64_t(x.numel())==elements){
    need(x.device().type()==c10::DeviceType::PrivateUse1&&x.device().index()==device&&x.has_storage()&&!x.is_inference(),"group pointer owner");
    need(uint64_t(x.storage_offset())<=x.storage().nbytes()/x.element_size()&&elements<=x.storage().nbytes()/x.element_size()-uint64_t(x.storage_offset()),"group owner extent");
    if(input&&!std::any_of(t->versions.begin(),t->versions.end(),[&](const auto& v){return v.first.unsafeGetTensorImpl()==x.unsafeGetTensorImpl();}))continue;return x;
   }
   throw std::runtime_error("group pointer lacks exact owner");
  };
  auto guarded=[&](const at::Tensor& x,int index,int value){auto& g=t->guards[index];need(g.value==value&&g.base.scalar_type()==x.scalar_type()&&g.base.numel()==x.numel()+256&&g.base.storage().unsafeGetStorageImpl()==x.storage().unsafeGetStorageImpl()&&reinterpret_cast<uint64_t>(g.base.data_ptr())+128*x.element_size()==reinterpret_cast<uint64_t>(x.data_ptr()),"group exact guard ownership");};
  for(uint32_t i=0;i<count;++i){
   uint32_t fields[8];const auto* raw=reinterpret_cast<const uint8_t*>(t->args.data())+8+i*(forward?96:112);std::memcpy(fields,raw,32);uint32_t n=fields[5];need(fields[0]==1&&fields[1]==(forward?96:112)&&fields[2]==1&&fields[3]==32&&fields[4]==8&&n&&n<=768&&n%256==0&&fields[6]&&fields[6]<=n&&!fields[7],"group item geometry");const uint64_t rows=32*n,saved_bytes=rows*264+458752;
   if(forward){GroupForwardItem a;std::memcpy(&a,raw,sizeof(a));need(!a.reserved&&a.saved_bytes==saved_bytes&&a.workspace_bytes&&a.workspace_bytes<=r->max_bytes&&a.workspace%512==0&&r->policy_prepare,"group forward extents");owned(a.q,at::kBFloat16,rows*128,true);owned(a.k,at::kBFloat16,8*n*128,true);owned(a.v,at::kBFloat16,8*n*128,true);auto saved=owned(a.saved,at::kByte,saved_bytes,false);auto ws=owned(a.workspace,at::kByte,a.workspace_bytes,false);guarded(saved,i*2,53);guarded(ws,i*2+1,83);t->group_policy.push_back(PolicyPrepare{t->group_preps[i],a.saved,rows,saved_bytes});
   }else{GroupBackwardItem a;std::memcpy(&a,raw,sizeof(a));need(a.workspace_bytes&&a.workspace_bytes<=r->max_bytes&&a.workspace%512==0,"group backward extent");owned(a.q,at::kBFloat16,rows*128,true);owned(a.k,at::kBFloat16,8*n*128,true);owned(a.v,at::kBFloat16,8*n*128,true);owned(a.dy,at::kBFloat16,rows*128,true);owned(a.saved,at::kByte,saved_bytes,true);auto dq=owned(a.dq,at::kBFloat16,rows*128,false);auto dk=owned(a.dk,at::kBFloat16,8*n*128,false);auto dv=owned(a.dv,at::kBFloat16,8*n*128,false);auto ws=owned(a.workspace,at::kByte,a.workspace_bytes,false);guarded(dq,i*4,23);guarded(dk,i*4+1,23);guarded(dv,i*4+2,23);guarded(ws,i*4+3,87);}
  }
  need(!PyErr_Occurred(),"invalid group argument");return wrap(r,r->submit(t));
 }catch(...){return error();}
}


// One Python boundary, ordinary ATen zeros/copy semantics, no custom device launch.
PyObject* policy_pack_many(PyObject*,PyObject* args){
 PyObject *cap,*ptensors,*pspans;if(!PyArg_ParseTuple(args,"OOO",&cap,&ptensors,&pspans))return nullptr;
 try{
  auto r=runtime(cap);std::lock_guard<std::recursive_mutex> lock(r->mu);r->healthy();
  if(at::GradMode::is_enabled())Py_RETURN_NONE;
  Seq tensors(ptensors),spans(pspans);const auto count=tensors.size();
  if(count<1||count>12||spans.size()!=count)Py_RETURN_NONE;
  std::vector<at::Tensor> inputs;std::vector<std::array<int64_t,3>> ranges;
  for(Py_ssize_t i=0;i<count;++i){
   auto obj=tensors.at(i);if(Py_TYPE(obj)!=reinterpret_cast<PyTypeObject*>(THPVariableClass))Py_RETURN_NONE;
   auto x=tensor(obj);if(x.dim()!=4)Py_RETURN_NONE;
   const bool short128=(x.size(0)==1||x.size(0)==2||x.size(0)==4)&&(x.size(1)==2||x.size(1)==8||x.size(1)==12||x.size(1)==16||x.size(1)==32||x.size(1)==40)&&x.size(3)==128;
   const bool d64=(x.size(0)==1||x.size(0)==2||x.size(0)==4)&&x.size(3)==64&&(x.size(1)==2||x.size(1)==3||x.size(1)==5||x.size(1)==9||x.size(1)==14||x.size(1)==15);
   const int64_t limit=2048;
   if((!short128&&!d64)||x.size(2)<1||x.size(2)>limit||x.scalar_type()!=at::kBFloat16||x.device().type()!=c10::DeviceType::PrivateUse1||x.layout()!=at::kStrided||x.is_inference()||!x.has_storage())Py_RETURN_NONE;
   if(i&&x.device()!=inputs[0].device())Py_RETURN_NONE;
   auto format=at_npu::native::get_npu_format(x);if(format!=ACL_FORMAT_ND&&format!=ACL_FORMAT_NCHW)Py_RETURN_NONE;
   Seq span(spans.at(i));if(span.size()!=3)Py_RETURN_NONE;std::array<int64_t,3> range;
   for(int j=0;j<3;++j){if(!PyLong_CheckExact(span.at(j)))Py_RETURN_NONE;range[j]=PyLong_AsLongLong(span.at(j));need(!PyErr_Occurred(),"packing range overflow");}
   auto start=range[0],end=range[1],n=range[2];if(start<0||start>=end||end>x.size(2)||n<(end-start)||n>limit||n%256)Py_RETURN_NONE;
   unsigned __int128 last=x.storage_offset();if(x.storage_offset()<0)Py_RETURN_NONE;
   for(int j=0;j<4;++j){if(x.stride(j)<0)Py_RETURN_NONE;last+=static_cast<unsigned __int128>(x.size(j)-1)*x.stride(j);}
   if((last+1)*x.element_size()>x.storage().nbytes())Py_RETURN_NONE;
   inputs.push_back(x);ranges.push_back(range);
  }
  // All admission precedes allocation and enqueue. ATen retains ordinary tensor lifetimes.
  using Obj=std::unique_ptr<PyObject,decltype(&Py_DecRef)>;Obj result(PyTuple_New(count),Py_DecRef);need(bool(result),"packing result allocation failed");
  for(Py_ssize_t i=0;i<count;++i){auto& x=inputs[i];auto& v=ranges[i];auto source=x.slice(2,v[0],v[1]);at::Tensor packed;
   if(v[1]-v[0]==v[2])packed=source.contiguous();
   else{packed=at::zeros({x.size(0),x.size(1),v[2],x.size(3)},x.options());packed.slice(2,0,v[1]-v[0]).copy_(source);}
   auto* output=THPVariable_Wrap(packed);need(output,"packing tensor wrapping failed");PyTuple_SET_ITEM(result.get(),i,output);
  }
  return result.release();
 }catch(...){return error();}
}
PyMethodDef methods[]={{"policy_forward_buffers",policy_forward_buffers,METH_VARARGS,nullptr},{"policy_pack_many",policy_pack_many,METH_VARARGS,nullptr},{"submit_group",submit_group,METH_VARARGS,nullptr},{"load_qknorm_rope",load_qknorm_rope,METH_VARARGS,nullptr},{"qknorm_rope",qknorm_rope,METH_VARARGS,nullptr},{"policy_backward_buffers",policy_backward_buffers,METH_VARARGS,nullptr},{"decode_cached_hit",decode_cached_hit,METH_VARARGS,nullptr},{"submit_decode_cached",submit_decode_cached,METH_VARARGS,nullptr},{"clear_decode_cache",clear_decode_cache,METH_O,nullptr},{"prepare_decode_state",prepare_decode_state,METH_VARARGS,nullptr},{"submit_decode_state",submit_decode_state,METH_VARARGS,nullptr},{"create",create,METH_VARARGS,nullptr},{"submit",submit,METH_VARARGS,nullptr},{"reserve",reserve,METH_VARARGS,nullptr},{"drain",drain,METH_O,nullptr},{"consume",consume,METH_VARARGS,nullptr},{"checked",checked,METH_O,nullptr},{"summary",summary,METH_O,nullptr},{"configure",configure,METH_VARARGS,nullptr},{"debug",debug,METH_O,nullptr},{nullptr,nullptr,0,nullptr}};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_pto_attention_queue_v13",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__pto_attention_queue_v13(){return PyModule_Create(&module);}
