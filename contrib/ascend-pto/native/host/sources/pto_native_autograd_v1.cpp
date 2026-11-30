// Native transaction and Autograd for the same guarded PTO elementwise ABI.
#include <Python.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/custom_class.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/grad_mode.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUEvent.h>
#include <dlfcn.h>
#include <mutex>
#include <map>
#include <set>
#include <vector>
#include <memory>
#include <cstring>
#include <limits>
#include <sstream>
#include <atomic>
#include <array>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
namespace {
void need(bool x,const char* msg){if(!x)throw std::runtime_error(msg);}
struct Args {uint64_t x,w,g,out,second;uint32_t rows,width,op,version;float eps;uint32_t reserved;};
struct Snapshot {uint32_t state;int32_t host_status,result;uint32_t operation;uint64_t enqueue_tid,callback_tid;int64_t stream_id;uint64_t stream_handle,callback_count,reserved;};
static_assert(sizeof(Args)==64&&sizeof(Snapshot)==64,"frozen POD ABI");
using Submit=int(*)(void*,void*,uint32_t,int32_t,int64_t,uint64_t,uint64_t*);
using Snap=int(*)(uint64_t,Snapshot*,uint32_t);
using Release=int(*)(uint64_t,uint32_t);
using Guard=int(*)(uint64_t,uint64_t,uint32_t,void*);
using Kernel=int(*)(const Args*,uint32_t,void*);
std::atomic<void*> fault_original{nullptr};
int fail_callback(const Args* a,uint32_t bytes,void* stream){auto f=reinterpret_cast<Kernel>(fault_original.load());if(!f)return -77356;int r=f(a,bytes,stream);return r?r:-77355;}
struct Runtime;
struct Ticket {
 std::shared_ptr<Runtime> owner;
 std::vector<at::Tensor> refs,stores;
 c10_npu::NPUStream stream;
 c10_npu::NPUEvent event;
 Args args{};uint64_t queue_id=0,handle=0;bool recorded=false,accounted=false;
 explicit Ticket(c10_npu::NPUStream s):stream(s){}
};
std::mutex& ledger_mu(){static auto* x=new std::mutex;return *x;}
std::map<uint64_t,std::shared_ptr<Ticket>>& live(){static auto* x=new std::map<uint64_t,std::shared_ptr<Ticket>>;return *x;}
uint64_t next_ticket(){static uint64_t n=0;std::lock_guard<std::mutex> g(ledger_mu());return ++n;}
at::Tensor empty(int64_t count,at::ScalarType dtype,c10::Device device){
 static auto op=c10::Dispatcher::singleton().findSchemaOrThrow("aten::empty","memory_format");
 c10::List<int64_t> shape;shape.push_back(count);c10::Stack stack;stack.reserve(6);
 stack.emplace_back(shape);stack.emplace_back(static_cast<int64_t>(dtype));stack.emplace_back(static_cast<int64_t>(at::kStrided));stack.emplace_back(device);stack.emplace_back(false);stack.emplace_back();
 op.callBoxed(stack);need(stack.size()==1&&stack[0].isTensor(),"empty ABI drift");return std::move(stack[0]).toTensor();
}
void base(const at::Tensor& t,const at::Tensor& x){
 need(t.defined()&&t.device()==x.device()&&t.device().type()==c10::DeviceType::PrivateUse1,"NPU device required");
 need(t.scalar_type()==at::kBFloat16&&t.layout()==c10::kStrided&&t.has_storage(),"BF16 strided Storage required");
 need(t.is_contiguous()&&t.numel()>0&&t.storage_offset()>=0,"contiguous nonempty required");
 auto f=at_npu::native::get_npu_format(t);need(f==ACL_FORMAT_ND||f==ACL_FORMAT_NCHW,"base format required");
 auto end=(static_cast<unsigned __int128>(t.storage_offset())+t.numel())*t.element_size();
 need(end<=t.storage().nbytes()&&t.data_ptr()&&reinterpret_cast<uintptr_t>(t.data_ptr())%32==0,"Storage extent/alignment invalid");
}
struct Span {uintptr_t begin;unsigned __int128 end;};
Span span(const at::Tensor& t){auto s=t.storage();auto p=reinterpret_cast<uintptr_t>(s.data_ptr().get());auto e=static_cast<unsigned __int128>(p)+s.nbytes();need(e<=std::numeric_limits<uintptr_t>::max(),"Storage overflow");return {p,e};}
uint32_t version(const at::Tensor& t){return t.unsafeGetTensorImpl()->version_counter().current_version();}
struct Runtime:std::enable_shared_from_this<Runtime> {
 std::recursive_mutex mu;void *device_lib=nullptr,*queue_lib=nullptr,*kernel=nullptr;Submit submit=nullptr;Snap snapshot=nullptr;Release release=nullptr;Guard guard=nullptr;uint64_t(*queue_live)()=nullptr;
 std::vector<uint64_t> pending;std::map<std::string,uint64_t> counts;std::set<uint64_t> enqueue_tids,callback_tids;
 std::vector<at::Tensor> guard_refs;std::unique_ptr<c10_npu::NPUEvent> guard_event;
 uint64_t pending_bytes=0;bool poisoned=false;int fault=0;
 Runtime(const char* device,const char* queue){
  device_lib=dlopen(device,RTLD_NOW|RTLD_LOCAL);need(device_lib,"device dlopen failed");queue_lib=dlopen(queue,RTLD_NOW|RTLD_LOCAL);need(queue_lib,"queue dlopen failed");
  kernel=dlsym(device_lib,"pto_elementwise_v1");guard=(Guard)dlsym(device_lib,"pto_guard_copy_v1");auto probe=(uint32_t(*)())dlsym(device_lib,"pto_ordered_guard_init_v1");need(kernel&&guard&&probe&&probe()==1,"ordered-guard device ABI required");
  submit=(Submit)dlsym(queue_lib,"pto_queue_submit_v1");snapshot=(Snap)dlsym(queue_lib,"pto_queue_snapshot_v1");release=(Release)dlsym(queue_lib,"pto_queue_release_v1");queue_live=(uint64_t(*)())dlsym(queue_lib,"pto_queue_live_v1");need(submit&&snapshot&&release&&queue_live,"queue ABI missing");
 }
 ~Runtime(){if(queue_lib)dlclose(queue_lib);if(device_lib)dlclose(device_lib);}
 std::vector<at::Tensor> launch(int op,const at::Tensor& x,const at::Tensor& w,const at::Tensor& grad,double eps){
  std::lock_guard<std::recursive_mutex> lock(mu);need(!poisoned,"runtime poisoned");at::NoGradGuard ng;
  need(op>=0&&op<=3,"invalid operation");base(x,x);base(w,x);if(grad.defined())base(grad,x);
  need(x.dim()>=2,"explicit dimensions required");auto width=x.size(-1),rows=x.numel()/width;
  need(rows<=((op<2&&width==128)?2097152:98304)&&((op<2)?(width==576||width==896||width==960||width==1536||width==128||width==1024||width==2048||width==2560||width==4096||width==5120):(width==1536||width==2560||width==4864||width==8960||width==3072||width==6144||width==9728||width==12288||width==17408||width==25600)),"unsupported shape");
  need((op%2)==grad.defined(),"gradient presence invalid");if(grad.defined())need(grad.sizes()==x.sizes(),"gradient shape mismatch");
  if(op<2){need(w.dim()==1&&w.numel()==width&&!w.requires_grad(),"frozen norm weight required");need(eps>0&&eps<=.001,"epsilon unsupported");}else need(x.sizes()==w.sizes(),"gate/up shape mismatch");
  uint64_t bytes=(x.numel()+288)*2*(op==3?2:1);if(!pending.empty()&&(pending.size()>=128||pending_bytes+bytes>536870912))drain();
  auto stream=c10_npu::getCurrentNPUStream(x.device().index());++counts["native_stream_queries_completed"];
  auto t=std::make_shared<Ticket>(stream);t->owner=shared_from_this();t->refs={x,w};if(grad.defined())t->refs.push_back(grad);
  std::vector<uint32_t> versions;std::vector<Span> spans;
  for(auto& input:t->refs){versions.push_back(version(input));spans.push_back(span(input));}
  auto inputs=t->refs;std::vector<at::Tensor> outputs;
  for(int i=0;i<(op==3?2:1);++i){
   // 224 BF16 elements of allocator slack place the existing 32-element
   // prefix guard immediately before a 512-byte-aligned payload. The guard
   // window remains exactly [prefix32, payload, suffix32]; no guard is skipped.
   auto allocation=empty(x.numel()+288,at::kBFloat16,x.device());base(allocation,x);
   need(allocation.storage_offset()==0 && reinterpret_cast<uintptr_t>(allocation.data_ptr())%512==0,"owned allocation alignment changed");
   auto store=allocation.as_strided({x.numel()+64},{1},224);base(store,x);
   auto s=span(store);for(auto q:spans)need(s.end<=q.begin||q.end<=s.begin,"owned Storage overlaps input/output");spans.push_back(s);
   auto out=allocation.as_strided(x.sizes(),x.strides(),256);base(out,x);need(reinterpret_cast<uintptr_t>(out.data_ptr())%512==0,"payload alignment invalid");t->stores.push_back(store);outputs.push_back(out);
  }
  for(auto& v:t->stores)t->refs.push_back(v);for(auto& v:outputs)t->refs.push_back(v);
  counts["ticket_owned_reference_holds"]+=t->refs.size();
  ++counts["native_host_prepare_calls"];
  t->args={reinterpret_cast<uint64_t>(x.data_ptr()),reinterpret_cast<uint64_t>(w.data_ptr()),grad.defined()?reinterpret_cast<uint64_t>(grad.data_ptr()):0,reinterpret_cast<uint64_t>(outputs[0].data_ptr()),op==3?reinterpret_cast<uint64_t>(outputs[1].data_ptr()):0,uint32_t(rows),uint32_t(width),uint32_t(op),1,float(eps),0};
  auto id=next_ticket();auto updated=pending;updated.push_back(id);
  {std::lock_guard<std::mutex> g(ledger_mu());live().emplace(id,t);}pending.swap(updated);pending_bytes+=bytes;
  try {
   if(fault==6)c10_npu::setCurrentNPUStream(c10_npu::getNPUStreamFromPool(x.device().index()));
   if(fault==7)x.add_(1);
   for(size_t i=0;i<inputs.size();++i)need(version(inputs[i])==versions[i],"input mutated during prepare");
   auto current=c10_npu::getCurrentNPUStream(x.device().index());++counts["native_stream_queries_completed"];need(current==stream,"stream changed before submit");
   t->handle=reinterpret_cast<uint64_t>(current.stream(false));need(t->handle,"null stream");auto fields=stream.pack3();
   void* selected_kernel=kernel;if(fault==5){fault_original.store(kernel);selected_kernel=reinterpret_cast<void*>(fail_callback);}
   int code=submit(selected_kernel,&t->args,64,x.device().index(),fields.stream_id,t->handle,&t->queue_id);
   ++counts["enqueue_"+std::to_string(op)];need(code==0&&t->queue_id,"queue enqueue failed");
   if(fault==1)throw std::runtime_error("injected after actual enqueue");
   if(fault==3)throw std::bad_alloc();
   t->event.record(stream);t->recorded=true;++counts["events_recorded"];
   return outputs;
  }catch(...){poisoned=true;if(fault==6)c10_npu::setCurrentNPUStream(stream);throw;}
 }
 void inc(const char* name){std::lock_guard<std::recursive_mutex> lock(mu);++counts[name];}
 void drain(){
  std::lock_guard<std::recursive_mutex> lock(mu);need(!poisoned,"runtime poisoned");if(pending.empty())return;at::NoGradGuard ng;
  try {
   std::vector<std::shared_ptr<Ticket>> tickets;std::vector<at::Tensor> stores;
   {std::lock_guard<std::mutex> g(ledger_mu());for(auto id:pending)tickets.push_back(live().at(id));}
   for(auto& t:tickets){
    need(t->recorded,"missing completion event");t->event.synchronize();++counts["events_waited"];
    Snapshot s{};need(snapshot(t->queue_id,&s,64)==0,"queue receipt unavailable");auto fields=t->stream.pack3();
    need(s.state==3&&s.host_status==0&&s.result==0&&s.operation==t->args.op&&s.callback_count==1&&s.stream_id==fields.stream_id&&s.stream_handle==t->handle&&s.enqueue_tid!=s.callback_tid,"actual queue receipt invalid");
    if(!t->accounted){++counts["submit_"+std::to_string(t->args.op)];++counts["queue_callbacks_completed"];enqueue_tids.insert(s.enqueue_tid);callback_tids.insert(s.callback_tid);t->accounted=true;}
    for(auto& store:t->stores)stores.push_back(store);
   }
   auto stream=c10_npu::getCurrentNPUStream(stores[0].device().index());auto cpu=empty(stores.size()*2,at::kLong,c10::Device(c10::DeviceType::CPU));
   auto* pointers=cpu.data_ptr<int64_t>();for(size_t i=0;i<stores.size();++i){pointers[2*i]=reinterpret_cast<int64_t>(stores[i].data_ptr());pointers[2*i+1]=pointers[2*i]+(stores[i].numel()-32)*2;}
   auto device=empty(stores.size()*2,at::kLong,stores[0].device());auto packed=empty(stores.size()*64,at::kBFloat16,stores[0].device());auto checked=empty(stores.size()*64,at::kBFloat16,c10::Device(c10::DeviceType::CPU));
   guard_refs={cpu,device,packed,checked};for(auto& v:stores)guard_refs.push_back(v);guard_event=std::make_unique<c10_npu::NPUEvent>();
   device.copy_(cpu,false);++counts["guard_pointer_h2d_calls"];counts["guard_owned_reference_holds"]+=2+stores.size();
   auto handle=stream.stream();int code=guard(reinterpret_cast<uint64_t>(device.data_ptr()),reinterpret_cast<uint64_t>(packed.data_ptr()),stores.size(),handle);
   ++counts["guard_copy_submits"];need(code==0,"guard copy submission failed");if(fault==2)throw std::runtime_error("injected after guard submit");
   guard_event->record(stream);++counts["guard_events_recorded"];guard_event->synchronize();++counts["guard_events_waited"];
   checked.copy_(packed,false);stream.synchronize();++counts["guard_copies_completed"];
   auto* values=checked.data_ptr<at::BFloat16>();for(size_t i=0;i<stores.size();++i)for(int j=0;j<64;++j)need(float(values[i*64+j])==(j<32?19.0f:-23.0f),"guard corrupted");
   counts["guard_stores_checked"]+=stores.size();
   for(auto& t:tickets){need(release(t->queue_id,1)==0,"queue retirement failed");++counts["queue_tickets_retired"];++counts["complete_"+std::to_string(t->args.op)];}
   {std::lock_guard<std::mutex> g(ledger_mu());for(auto id:pending)live().erase(id);}pending.clear();pending_bytes=0;guard_refs.clear();guard_event.reset();
  }catch(...){poisoned=true;throw;}
 }
};
struct OwnerCapsule:torch::CustomClassHolder {std::shared_ptr<Runtime> runtime;explicit OwnerCapsule(std::shared_ptr<Runtime> x):runtime(std::move(x)){};};
std::shared_ptr<Runtime> saved(torch::autograd::AutogradContext* c){return c10::static_intrusive_pointer_cast<OwnerCapsule>(c->saved_data.at("owner").toCapsule())->runtime;}
class Norm:public torch::autograd::Function<Norm>{public:
 static at::Tensor forward(torch::autograd::AutogradContext* c,at::Tensor x,at::Tensor w,double eps,std::shared_ptr<Runtime> r){c->save_for_backward({x,w});c->saved_data["eps"]=eps;c->saved_data["owner"]=c10::IValue::make_capsule(c10::make_intrusive<OwnerCapsule>(r));r->inc("native_autograd_forward");return r->launch(0,x,w,{},eps)[0];}
 static torch::autograd::variable_list backward(torch::autograd::AutogradContext* c,torch::autograd::variable_list gs){auto v=c->get_saved_variables();auto r=saved(c);r->inc("native_autograd_backward");auto out=r->launch(1,v[0],v[1],gs[0].contiguous(),c->saved_data.at("eps").toDouble());return {out[0],{},{},{}};}
};
class Silu:public torch::autograd::Function<Silu>{public:
 static at::Tensor forward(torch::autograd::AutogradContext* c,at::Tensor x,at::Tensor w,std::shared_ptr<Runtime> r){c->save_for_backward({x,w});c->saved_data["owner"]=c10::IValue::make_capsule(c10::make_intrusive<OwnerCapsule>(r));r->inc("native_autograd_forward");return r->launch(2,x,w,{},1e-6)[0];}
 static torch::autograd::variable_list backward(torch::autograd::AutogradContext* c,torch::autograd::variable_list gs){auto v=c->get_saved_variables();auto r=saved(c);r->inc("native_autograd_backward");auto out=r->launch(3,v[0],v[1],gs[0].contiguous(),1e-6);return {out[0],out[1],{}};}
};
const char* capname="pto_native_runtime_v1";
std::shared_ptr<Runtime> get(PyObject* cap){auto* p=static_cast<std::shared_ptr<Runtime>*>(PyCapsule_GetPointer(cap,capname));need(p,"runtime capsule invalid");return *p;}
void destroy(PyObject* cap){auto* p=static_cast<std::shared_ptr<Runtime>*>(PyCapsule_GetPointer(cap,capname));delete p;}
at::Tensor tensor(PyObject* x){need(THPVariable_CheckExact(x),"ordinary Tensor or Parameter required");return THPVariable_Unpack(x);}
template<class F> PyObject* safe(F f){try{return f();}catch(const std::bad_alloc&){if(!PyErr_Occurred())PyErr_NoMemory();return nullptr;}catch(const std::exception& e){if(!PyErr_Occurred())PyErr_SetString(PyExc_RuntimeError,e.what());return nullptr;}}
PyObject* create(PyObject*,PyObject* args){const char *d,*q;if(!PyArg_ParseTuple(args,"ss",&d,&q))return nullptr;return safe([&](){auto p=std::make_unique<std::shared_ptr<Runtime>>(std::make_shared<Runtime>(d,q));auto* cap=PyCapsule_New(p.get(),capname,destroy);if(cap)p.release();return cap;});}
PyObject* apply_norm(PyObject*,PyObject* args){PyObject *cap,*x,*w;double eps;if(!PyArg_ParseTuple(args,"OOOd",&cap,&x,&w,&eps))return nullptr;return safe([&](){auto r=get(cap);auto result=Norm::apply(tensor(x),tensor(w),eps,r);if(r->fault==4){r->poisoned=true;PyErr_NoMemory();return (PyObject*)nullptr;}auto* out=THPVariable_Wrap(result);if(!out)r->poisoned=true;return out;});}
PyObject* apply_silu(PyObject*,PyObject* args){PyObject *cap,*x,*w;if(!PyArg_ParseTuple(args,"OOO",&cap,&x,&w))return nullptr;return safe([&](){auto r=get(cap);auto result=Silu::apply(tensor(x),tensor(w),r);if(r->fault==4){r->poisoned=true;PyErr_NoMemory();return (PyObject*)nullptr;}auto* out=THPVariable_Wrap(result);if(!out)r->poisoned=true;return out;});}
PyObject* launch(PyObject*,PyObject* args){PyObject *cap,*x,*w,*g;int op;double eps;if(!PyArg_ParseTuple(args,"OiOOOd",&cap,&op,&x,&w,&g,&eps))return nullptr;return safe([&](){auto r=get(cap);auto out=r->launch(op,tensor(x),tensor(w),g==Py_None?at::Tensor():tensor(g),eps);if(r->fault==4){r->poisoned=true;PyErr_NoMemory();return (PyObject*)nullptr;}auto* tuple=PyTuple_New(out.size());if(!tuple){r->poisoned=true;return (PyObject*)nullptr;}for(size_t i=0;i<out.size();++i){auto* v=THPVariable_Wrap(out[i]);if(!v){r->poisoned=true;Py_DECREF(tuple);return (PyObject*)nullptr;}PyTuple_SET_ITEM(tuple,i,v);}return tuple;});}
PyObject* drain(PyObject*,PyObject* cap){return safe([&](){get(cap)->drain();Py_RETURN_NONE;});}
PyObject* diagnostic(PyObject*,PyObject* cap){return safe([&](){auto r=get(cap);std::lock_guard<std::recursive_mutex> l(r->mu);auto* d=PyDict_New();auto* c=PyDict_New();for(auto& kv:r->counts){auto* v=PyLong_FromUnsignedLongLong(kv.second);PyDict_SetItemString(c,kv.first.c_str(),v);Py_DECREF(v);}PyDict_SetItemString(d,"counts",c);Py_DECREF(c);auto put=[&](const char* k,uint64_t n){auto* v=PyLong_FromUnsignedLongLong(n);PyDict_SetItemString(d,k,v);Py_DECREF(v);};put("pending",r->pending.size());put("pending_bytes",r->pending_bytes);put("guard_refs_live",r->guard_refs.size());put("poisoned",r->poisoned);put("queue_registry_live",r->queue_live());for(auto name:{"queue_enqueue_tids","queue_callback_tids"}){auto* list=PyList_New(0);for(auto n:std::string(name)=="queue_enqueue_tids"?r->enqueue_tids:r->callback_tids){auto* v=PyLong_FromUnsignedLongLong(n);PyList_Append(list,v);Py_DECREF(v);}PyDict_SetItemString(d,name,list);Py_DECREF(list);}return d;});}
PyObject* fault(PyObject*,PyObject* args){PyObject* cap;int mode;if(!PyArg_ParseTuple(args,"Oi",&cap,&mode))return nullptr;return safe([&](){auto r=get(cap);need(mode>=0&&mode<=7,"fault unsupported");r->fault=mode;Py_RETURN_NONE;});}
PyObject* corrupt(PyObject*,PyObject* cap){return safe([&](){auto r=get(cap);std::lock_guard<std::recursive_mutex> l(r->mu);need(!r->pending.empty(),"no pending guard");std::shared_ptr<Ticket> t;{std::lock_guard<std::mutex> g(ledger_mu());t=live().at(r->pending.front());}t->stores[0].narrow(0,0,1).fill_(7);Py_RETURN_NONE;});}
PyObject* global_summary(PyObject*,PyObject*){return safe([&](){
 std::vector<std::pair<uint64_t,std::shared_ptr<Ticket>>> items;{std::lock_guard<std::mutex> g(ledger_mu());for(auto& item:live())items.push_back(item);}
 auto* out=PyList_New(0);need(out,"list allocation failed");
 for(auto& item:items){auto& t=item.second;std::lock_guard<std::recursive_mutex> lock(t->owner->mu);Snapshot snap{};int code=t->queue_id?t->owner->snapshot(t->queue_id,&snap,64):-1;
  auto* pointers=PyList_New(0);for(auto& v:t->refs){auto* p=PyLong_FromUnsignedLongLong(reinterpret_cast<uint64_t>(v.data_ptr()));PyList_Append(pointers,p);Py_DECREF(p);}
  auto* d=Py_BuildValue("{s:K,s:K,s:i,s:i,s:i,s:i,s:i,s:K,s:K,s:O}","id",item.first,"queue_id",t->queue_id,"event_recorded",int(t->recorded),"poisoned",int(t->owner->poisoned),"snapshot_code",code,"callback_state",int(snap.state),"raw_result",snap.result,"enqueue_tid",snap.enqueue_tid,"callback_tid",snap.callback_tid,"retained_tensor_pointers",pointers);Py_DECREF(pointers);need(d,"diagnostic allocation failed");PyList_Append(out,d);Py_DECREF(d);
 }
 return out;
});}
// Experimental component only: retain every original capture ticket, including
// event and Tensor owners, until the graph has been reset. The initial physical
// queue submissions still retire through the original event/receipt/guard path.
struct GraphGuardRecord {uint64_t prefix,suffix,storage_begin,storage_bytes;};
struct GraphLease {std::shared_ptr<Runtime> runtime;std::vector<std::shared_ptr<Ticket>> tickets;std::vector<GraphGuardRecord> records;std::vector<at::Tensor> external_owners;c10_npu::MempoolId_t pool{0,0};c10::Device device{c10::DeviceType::CPU};PyObject* graph_owner=nullptr;bool retired=false,released=false;uint64_t checks=0;~GraphLease(){Py_XDECREF(graph_owner);}};
bool pool_owns(const c10_npu::NPUCachingAllocator::SnapshotInfo& snap,c10_npu::MempoolId_t pool,int device,uint64_t p,uint64_t bytes){
 for(const auto& segment:snap.segments)if(segment.device==device&&segment.owner_private_pool_id==pool&&p>=uint64_t(segment.address)&&static_cast<unsigned __int128>(p)+bytes<=static_cast<unsigned __int128>(segment.address)+segment.total_size)return true;
 return false;
}

const char* lease_name="pto_model_norm_graph_lease_v1";
GraphLease* get_lease(PyObject* cap){auto* p=reinterpret_cast<GraphLease*>(PyCapsule_GetPointer(cap,lease_name));need(p,"graph lease invalid");return p;}
void destroy_lease(PyObject* cap){auto* p=reinterpret_cast<GraphLease*>(PyCapsule_GetPointer(cap,lease_name));delete p;}
PyObject* hold_graph_tickets(PyObject*,PyObject* cap){return safe([&](){auto r=get(cap);std::lock_guard<std::recursive_mutex> lock(r->mu);need(!r->poisoned&&!r->pending.empty(),"capture tickets required");auto p=std::make_unique<GraphLease>();p->runtime=r;{std::lock_guard<std::mutex> g(ledger_mu());for(auto id:r->pending)p->tickets.push_back(live().at(id));}auto* out=PyCapsule_New(p.get(),lease_name,destroy_lease);if(out)p.release();return out;});}
PyObject* retire_graph_tickets(PyObject*,PyObject* cap){return safe([&](){auto* l=get_lease(cap);need(!l->retired,"already retired");l->runtime->drain();l->retired=true;Py_RETURN_NONE;});}
PyObject* check_graph_guards(PyObject*,PyObject* cap){return safe([&](){auto* l=get_lease(cap);auto r=l->runtime;std::lock_guard<std::recursive_mutex> lock(r->mu);need(l->retired&&!r->poisoned,"retired healthy graph lease required");at::NoGradGuard ng;try{
 std::vector<at::Tensor> stores;std::vector<GraphGuardRecord> records;
 if(l->released){records=l->records;auto snap=c10_npu::NPUCachingAllocator::snapshot();for(auto& rec:records)need(pool_owns(snap,l->pool,l->device.index(),rec.storage_begin,rec.storage_bytes),"graph private pool ownership lost");}
 else{for(auto& t:l->tickets)for(auto& store:t->stores)stores.push_back(store);for(auto& store:stores){auto storage=store.storage();records.push_back({reinterpret_cast<uint64_t>(store.data_ptr()),reinterpret_cast<uint64_t>(store.data_ptr())+(store.numel()-32)*2,reinterpret_cast<uint64_t>(storage.data_ptr().get()),storage.nbytes()});}}
 need(!records.empty(),"empty graph guard set");auto selected_device=l->released?l->device:stores[0].device();auto stream=c10_npu::getCurrentNPUStream(selected_device.index());auto cpu=empty(records.size()*2,at::kLong,c10::Device(c10::DeviceType::CPU));auto* pointers=cpu.data_ptr<int64_t>();for(size_t i=0;i<records.size();++i){pointers[2*i]=records[i].prefix;pointers[2*i+1]=records[i].suffix;}
 auto device=empty(records.size()*2,at::kLong,selected_device);auto packed=empty(records.size()*64,at::kBFloat16,selected_device);auto checked=empty(records.size()*64,at::kBFloat16,c10::Device(c10::DeviceType::CPU));device.copy_(cpu,false);int code=r->guard(reinterpret_cast<uint64_t>(device.data_ptr()),reinterpret_cast<uint64_t>(packed.data_ptr()),records.size(),stream.stream());need(code==0,"graph guard copy failed");checked.copy_(packed,false);stream.synchronize();auto* values=checked.data_ptr<at::BFloat16>();for(size_t i=0;i<records.size();++i)for(int j=0;j<64;++j)need(float(values[i*64+j])==(j<32?19.0f:-23.0f),"graph guard corrupted");++l->checks;
 Py_RETURN_NONE;
 }catch(...){r->poisoned=true;throw;}});}
PyObject* release_graph_tensor_owners(PyObject*,PyObject* args){PyObject *cap,*graph,*owners;if(!PyArg_ParseTuple(args,"OOO",&cap,&graph,&owners))return nullptr;return safe([&](){auto* l=get_lease(cap);auto r=l->runtime;std::lock_guard<std::recursive_mutex> lock(r->mu);need(l->retired&&l->checks&&!l->released&&!r->poisoned,"checked retired lease required");need(PyTuple_CheckExact(owners),"external Tensor owner tuple required");PyObject* pool_object=PyObject_CallMethod(graph,"pool",nullptr);if(!pool_object)return (PyObject*)nullptr;need(PyTuple_CheckExact(pool_object)&&PyTuple_GET_SIZE(pool_object)==2,"actual graph pool pair required");auto first=PyLong_AsLongLong(PyTuple_GET_ITEM(pool_object,0)),second=PyLong_AsLongLong(PyTuple_GET_ITEM(pool_object,1));Py_DECREF(pool_object);need(!PyErr_Occurred()&&(first||second),"nonzero actual graph private pool required");c10_npu::MempoolId_t pool{first,second};auto snap=c10_npu::NPUCachingAllocator::snapshot();std::vector<at::Tensor> external;for(Py_ssize_t i=0;i<PyTuple_GET_SIZE(owners);++i)external.push_back(tensor(PyTuple_GET_ITEM(owners,i)));std::vector<GraphGuardRecord> records;auto device=l->tickets[0]->stores[0].device();
 for(auto& t:l->tickets){for(auto& store:t->stores){auto storage=store.storage();uint64_t p=reinterpret_cast<uint64_t>(storage.data_ptr().get()),bytes=storage.nbytes();need(pool_owns(snap,pool,device.index(),p,bytes),"guard storage is not owned by supplied graph pool");records.push_back({reinterpret_cast<uint64_t>(store.data_ptr()),reinterpret_cast<uint64_t>(store.data_ptr())+(store.numel()-32)*2,p,bytes});}
 for(auto& ref:t->refs){auto storage=ref.storage();uint64_t p=reinterpret_cast<uint64_t>(storage.data_ptr().get()),bytes=storage.nbytes();if(pool_owns(snap,pool,device.index(),p,bytes))continue;bool owned=false;for(auto& ext:external){auto es=ext.storage();if(ref.device()==ext.device()&&p==reinterpret_cast<uint64_t>(es.data_ptr().get())&&bytes<=es.nbytes()){owned=true;break;}}need(owned,"non-pool input lacks explicit external Tensor owner");}}
 // Retain graph/pool and every external input before releasing capture Tensor
 // references. Original tickets continue to own their events and Runtime.
 Py_INCREF(graph);l->graph_owner=graph;l->pool=pool;l->device=device;l->external_owners=std::move(external);l->records=std::move(records);for(auto& t:l->tickets){t->refs.clear();t->stores.clear();}l->released=true;Py_RETURN_NONE;});}
PyObject* corrupt_graph_guard(PyObject*,PyObject* cap){return safe([&](){auto* l=get_lease(cap);need(l->retired&&!l->tickets.empty(),"retired graph lease required");if(!l->released)l->tickets[0]->stores[0].narrow(0,0,1).fill_(7);else{auto snap=c10_npu::NPUCachingAllocator::snapshot();auto& rec=l->records[0];need(pool_owns(snap,l->pool,l->device.index(),rec.storage_begin,rec.storage_bytes),"graph pool owner missing before fault injection");auto stream=c10_npu::getCurrentNPUStream(l->device.index());stream.synchronize();using Copy=int(*)(void*,size_t,const void*,size_t,int);auto copy=reinterpret_cast<Copy>(dlsym(RTLD_DEFAULT,"aclrtMemcpy"));need(copy,"pinned synchronous copy API missing");std::array<at::BFloat16,32> values;for(auto& v:values)v=at::BFloat16(7.f);need(copy(reinterpret_cast<void*>(rec.prefix),64,values.data(),64,int(ACL_MEMCPY_HOST_TO_DEVICE))==0,"graph fault copy failed");}Py_RETURN_NONE;});}
PyObject* graph_lease_summary(PyObject*,PyObject* cap){return safe([&](){auto* l=get_lease(cap);uint64_t refs=0,stores=0;for(auto& t:l->tickets){refs+=t->refs.size();stores+=t->stores.size();}return Py_BuildValue("{s:K,s:K,s:K,s:K,s:i,s:i,s:K}","original_tickets_held",uint64_t(l->tickets.size()),"tensor_refs_held",refs,"guard_stores_held",stores,"replay_guard_checks",l->checks,"initial_physical_receipts_retired",int(l->retired),"tensor_owners_released",int(l->released),"raw_guard_stores",uint64_t(l->records.size()));});}
struct GenericGuardChecker {void* library=nullptr;Guard pack=nullptr;bool poisoned=false;uint64_t checks=0;~GenericGuardChecker(){if(library)dlclose(library);}};
const char* checker_name="pto_complete_attention_graph_guard_checker_v1";
GenericGuardChecker* checker(PyObject* cap){auto* p=reinterpret_cast<GenericGuardChecker*>(PyCapsule_GetPointer(cap,checker_name));need(p,"generic guard checker invalid");return p;}
void destroy_checker(PyObject* cap){delete checker(cap);}
PyObject* create_guard_checker(PyObject*,PyObject* args){const char* path;if(!PyArg_ParseTuple(args,"s",&path))return nullptr;return safe([&](){auto p=std::make_unique<GenericGuardChecker>();p->library=dlopen(path,RTLD_NOW|RTLD_LOCAL);need(p->library,"guard library missing");p->pack=reinterpret_cast<Guard>(dlsym(p->library,"pto_guard_copy_v1"));need(p->pack,"complete guard pack ABI missing");auto* cap=PyCapsule_New(p.get(),checker_name,destroy_checker);if(cap)p.release();return cap;});}
PyObject* check_tensor_guards(PyObject*,PyObject* args){PyObject *cap,*pairs;if(!PyArg_ParseTuple(args,"OO",&cap,&pairs))return nullptr;return safe([&](){auto* c=checker(cap);need(!c->poisoned,"graph guard checker poisoned");try{need(PyList_CheckExact(pairs)||PyTuple_CheckExact(pairs),"complete guard pairs required");Py_ssize_t n=PyList_CheckExact(pairs)?PyList_GET_SIZE(pairs):PyTuple_GET_SIZE(pairs);need(n>0&&n<=1024,"bounded nonempty graph guards required");std::vector<at::Tensor> owners;std::vector<uint64_t> pointers;std::vector<uint8_t> expected;at::NoGradGuard ng;
 for(Py_ssize_t i=0;i<n;++i){PyObject* pair=PyList_CheckExact(pairs)?PyList_GET_ITEM(pairs,i):PyTuple_GET_ITEM(pairs,i);need(PyTuple_CheckExact(pair)&&PyTuple_GET_SIZE(pair)==2,"guard Tensor/value pair required");auto t=tensor(PyTuple_GET_ITEM(pair,0));int value=PyLong_AsLong(PyTuple_GET_ITEM(pair,1));need(!PyErr_Occurred()&&t.device().type()==c10::DeviceType::PrivateUse1&&t.is_contiguous()&&t.numel()>=256,"complete contiguous NPU guard required");if(!owners.empty())need(t.device()==owners[0].device(),"guard device mismatch");owners.push_back(t);uint64_t elem=t.element_size(),size=128*elem;uint32_t bits=0;if(t.scalar_type()==at::kByte)bits=value;else{float f=float(value);std::memcpy(&bits,&f,4);if(t.scalar_type()==at::kBFloat16)bits>>=16;else need(t.scalar_type()==at::kFloat,"guard dtype mismatch");}auto first=reinterpret_cast<uint64_t>(t.data_ptr()),last=first+t.numel()*elem-size;
 for(uint64_t offset=0;offset<size;offset+=64){pointers.push_back(first+offset);pointers.push_back(last+offset);for(int side=0;side<2;++side)for(int j=0;j<64;++j)expected.push_back(uint8_t(bits>>(8*(j%elem))));}}
 auto count=pointers.size()/2;auto device=owners[0].device();auto stream=c10_npu::getCurrentNPUStream(device.index());auto cpu=empty(pointers.size(),at::kLong,c10::Device(c10::DeviceType::CPU));std::memcpy(cpu.data_ptr(),pointers.data(),pointers.size()*8);auto addresses=empty(pointers.size(),at::kLong,device);auto packed=empty(count*128,at::kByte,device);auto host=empty(count*128,at::kByte,c10::Device(c10::DeviceType::CPU));addresses.copy_(cpu,false);for(uint64_t start=0;start<count;start+=256){auto batch=std::min<uint64_t>(256,count-start);need(c->pack(reinterpret_cast<uint64_t>(addresses.data_ptr())+start*16,reinterpret_cast<uint64_t>(packed.data_ptr())+start*128,batch,stream.stream())==0,"complete graph guard pack failed");}host.copy_(packed,false);stream.synchronize();need(std::memcmp(host.data_ptr(),expected.data(),expected.size())==0,"complete attention graph guard corrupted");++c->checks;Py_RETURN_NONE;
 }catch(...){c->poisoned=true;throw;}});}
PyObject* merge_graph_leases(PyObject*,PyObject* sequence){return safe([&](){need(PyTuple_CheckExact(sequence)&&PyTuple_GET_SIZE(sequence)>0,"nonempty lease tuple required");auto p=std::make_unique<GraphLease>();auto* first=get_lease(PyTuple_GET_ITEM(sequence,0));p->runtime=first->runtime;p->retired=true;for(Py_ssize_t i=0;i<PyTuple_GET_SIZE(sequence);++i){auto* l=get_lease(PyTuple_GET_ITEM(sequence,i));need(l->retired&&!l->released&&l->runtime.get()==p->runtime.get(),"matching retired full-owner leases required");p->tickets.insert(p->tickets.end(),l->tickets.begin(),l->tickets.end());}auto* out=PyCapsule_New(p.get(),lease_name,destroy_lease);if(out)p.release();return out;});}

struct GuardPoolLease {GenericGuardChecker* checker;PyObject* checker_owner=nullptr;PyObject* graph_owner=nullptr;c10_npu::MempoolId_t pool;int device;std::vector<GraphGuardRecord> records;std::vector<uint64_t> pointers;std::vector<uint8_t> expected;uint64_t checks=0;~GuardPoolLease(){Py_XDECREF(checker_owner);Py_XDECREF(graph_owner);}};
const char* raw_guard_name="pto_owned_complete_graph_attention_guards_v1";
void destroy_raw_guard(PyObject* o){delete reinterpret_cast<GuardPoolLease*>(PyCapsule_GetPointer(o,raw_guard_name));}
PyObject* seal_tensor_guards(PyObject*,PyObject* args){PyObject *cap,*pairs,*graph;if(!PyArg_ParseTuple(args,"OOO",&cap,&pairs,&graph))return nullptr;return safe([&](){auto* c=checker(cap);need(!c->poisoned&&PyList_CheckExact(pairs),"healthy checker and actual guard list required");auto p=std::make_unique<GuardPoolLease>();p->checker=c;auto* pool_object=PyObject_CallMethod(graph,"pool",nullptr);if(!pool_object)return (PyObject*)nullptr;need(PyTuple_CheckExact(pool_object)&&PyTuple_GET_SIZE(pool_object)==2,"actual graph pool required");p->pool={PyLong_AsLongLong(PyTuple_GET_ITEM(pool_object,0)),PyLong_AsLongLong(PyTuple_GET_ITEM(pool_object,1))};Py_DECREF(pool_object);need(!PyErr_Occurred()&&(p->pool.first||p->pool.second),"actual nonzero private pool required");auto snap=c10_npu::NPUCachingAllocator::snapshot();need(PyList_GET_SIZE(pairs)>0,"nonempty guard list required");
 for(Py_ssize_t i=0;i<PyList_GET_SIZE(pairs);++i){auto* pair=PyList_GET_ITEM(pairs,i);need(PyTuple_CheckExact(pair)&&PyTuple_GET_SIZE(pair)==2,"guard pair required");auto t=tensor(PyTuple_GET_ITEM(pair,0));int value=PyLong_AsLong(PyTuple_GET_ITEM(pair,1));need(!PyErr_Occurred()&&t.is_contiguous()&&t.device().type()==c10::DeviceType::PrivateUse1&&t.numel()>=256,"complete guard tensor required");if(i==0)p->device=t.device().index();else need(p->device==t.device().index(),"guard device mismatch");auto storage=t.storage();uint64_t address=reinterpret_cast<uint64_t>(storage.data_ptr().get()),bytes=storage.nbytes();need(pool_owns(snap,p->pool,p->device,address,bytes),"attention guard storage lacks actual graph private-pool ownership");uint64_t elem=t.element_size(),size=128*elem;uint32_t bits=0;if(t.scalar_type()==at::kByte)bits=value;else{float f=float(value);std::memcpy(&bits,&f,4);if(t.scalar_type()==at::kBFloat16)bits>>=16;else need(t.scalar_type()==at::kFloat,"guard dtype mismatch");}uint64_t first=reinterpret_cast<uint64_t>(t.data_ptr()),last=first+t.numel()*elem-size;p->records.push_back({first,last,address,bytes});for(uint64_t offset=0;offset<size;offset+=64){p->pointers.push_back(first+offset);p->pointers.push_back(last+offset);for(int side=0;side<2;++side)for(int j=0;j<64;++j)p->expected.push_back(uint8_t(bits>>(8*(j%elem))));}}
 Py_INCREF(cap);p->checker_owner=cap;Py_INCREF(graph);p->graph_owner=graph;auto* out=PyCapsule_New(p.get(),raw_guard_name,destroy_raw_guard);if(out)p.release();return out;});}
PyObject* check_guard_lease(PyObject*,PyObject* cap){return safe([&](){auto* p=reinterpret_cast<GuardPoolLease*>(PyCapsule_GetPointer(cap,raw_guard_name));need(p&&!p->checker->poisoned,"healthy attention raw lease required");auto* c=p->checker;try{at::NoGradGuard ng;auto snap=c10_npu::NPUCachingAllocator::snapshot();for(auto& r:p->records)need(pool_owns(snap,p->pool,p->device,r.storage_begin,r.storage_bytes),"attention graph pool owner lost");auto device=c10::Device(c10::DeviceType::PrivateUse1,p->device);auto stream=c10_npu::getCurrentNPUStream(p->device);uint64_t count=p->pointers.size()/2;auto cpu=empty(p->pointers.size(),at::kLong,c10::Device(c10::DeviceType::CPU));std::memcpy(cpu.data_ptr(),p->pointers.data(),p->pointers.size()*8);auto addresses=empty(p->pointers.size(),at::kLong,device);auto packed=empty(count*128,at::kByte,device);auto host=empty(count*128,at::kByte,c10::Device(c10::DeviceType::CPU));addresses.copy_(cpu,false);for(uint64_t start=0;start<count;start+=256){auto n=std::min<uint64_t>(256,count-start);need(c->pack(reinterpret_cast<uint64_t>(addresses.data_ptr())+start*16,reinterpret_cast<uint64_t>(packed.data_ptr())+start*128,n,stream.stream())==0,"attention raw guard pack failed");}host.copy_(packed,false);stream.synchronize();need(std::memcmp(host.data_ptr(),p->expected.data(),p->expected.size())==0,"attention raw guard corrupted");++p->checks;Py_RETURN_NONE;}catch(...){c->poisoned=true;throw;}});}

PyMethodDef methods[]={{"seal_tensor_guards",seal_tensor_guards,METH_VARARGS,nullptr},{"check_guard_lease",check_guard_lease,METH_O,nullptr},{"merge_graph_leases",merge_graph_leases,METH_O,nullptr},{"create_guard_checker",create_guard_checker,METH_VARARGS,nullptr},{"check_tensor_guards",check_tensor_guards,METH_VARARGS,nullptr},{"release_graph_tensor_owners",release_graph_tensor_owners,METH_VARARGS,nullptr},{"hold_graph_tickets",hold_graph_tickets,METH_O,nullptr},{"retire_graph_tickets",retire_graph_tickets,METH_O,nullptr},{"check_graph_guards",check_graph_guards,METH_O,nullptr},{"corrupt_graph_guard",corrupt_graph_guard,METH_O,nullptr},{"graph_lease_summary",graph_lease_summary,METH_O,nullptr},{"global_summary",global_summary,METH_NOARGS,nullptr},{"create",create,METH_VARARGS,nullptr},{"norm",apply_norm,METH_VARARGS,nullptr},{"silu",apply_silu,METH_VARARGS,nullptr},{"launch",launch,METH_VARARGS,nullptr},{"drain",drain,METH_O,nullptr},{"summary",diagnostic,METH_O,nullptr},{"fault",fault,METH_VARARGS,nullptr},{"corrupt",corrupt,METH_O,nullptr},{nullptr,nullptr,0,nullptr}};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_pto_native_autograd_v1",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__pto_native_autograd_v1(){return PyModule_Create(&module);}
