// Private Torch queue bridge. Only copied C/POD and retained function pointers cross ABI.
#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <sys/syscall.h>
#include <unistd.h>
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#define API extern "C" __attribute__((visibility("default")))
struct Args {uint64_t x,w,g,out,second;uint32_t rows,width,operation,version;float epsilon;uint32_t reserved;};
using Kernel=int(*)(const Args*,uint32_t,void*);
struct Snapshot {uint32_t state;int32_t host_status,result;uint32_t operation;uint64_t enqueue_tid,callback_tid;int64_t stream_id;uint64_t stream_handle,callback_count,reserved;};
static_assert(sizeof(Args)==64&&sizeof(Snapshot)==64,"explicit queue ABI");
struct Context {
 Args args;std::atomic<uint32_t> state{0};std::atomic<int32_t> host_status{0};
 int32_t result=0;uint64_t enqueue_tid=0,callback_tid=0,callback_count=0;int64_t stream_id=0;void* stream=nullptr;
};
static std::mutex lock_;static std::unordered_map<uint64_t,std::shared_ptr<Context>> live;static uint64_t serial=1;
API int pto_queue_submit_v1(Kernel kernel,const Args* args,uint32_t bytes,int32_t device,int64_t selected_id,uint64_t selected_handle,uint64_t* ticket) {
 if(!kernel||!args||!ticket||bytes!=64||args->version!=1||args->reserved||args->operation>3)return -77201;
 *ticket=0;std::shared_ptr<Context> owner;
 try {
  auto stream=c10_npu::getCurrentNPUStream(device);
  if(stream.isSyncLaunchStream()||stream.id()!=selected_id)return -77202;
  // This non-draining handle is used ONLY in the copied callback on this framework queue.
  void* handle=stream.stream(false);if(!handle||reinterpret_cast<uint64_t>(handle)!=selected_handle)return -77203;
  owner=std::make_shared<Context>();owner->args=*args;owner->enqueue_tid=syscall(SYS_gettid);owner->stream_id=stream.id();owner->stream=handle;
  {std::lock_guard<std::mutex> guard(lock_);if(live.size()>=512)return -77204;*ticket=serial++;live.emplace(*ticket,owner);}
  owner->state.store(1,std::memory_order_release);
  at_npu::native::OpCommand::RunOpApi("PTOElementwiseQueueV1",[owner,kernel](){
   owner->state.store(2,std::memory_order_release);owner->callback_tid=syscall(SYS_gettid);++owner->callback_count;
   int result=kernel(&owner->args,sizeof(Args),owner->stream);owner->result=result;
   owner->state.store(3,std::memory_order_release);return result;
  });
  return 0;
 } catch(...) {if(owner)owner->host_status.store(-77290,std::memory_order_release);return -77290;}
}
API int pto_queue_snapshot_v1(uint64_t ticket,Snapshot* out,uint32_t bytes) {
 if(!out||bytes!=64)return -77201;
 std::lock_guard<std::mutex> guard(lock_);auto it=live.find(ticket);if(it==live.end())return -77205;
 auto owner=it->second;*out={};out->state=owner->state.load(std::memory_order_acquire);out->host_status=owner->host_status.load(std::memory_order_acquire);
 out->operation=owner->args.operation;out->enqueue_tid=owner->enqueue_tid;out->stream_id=owner->stream_id;out->stream_handle=reinterpret_cast<uint64_t>(owner->stream);
 if(out->state==3){out->result=owner->result;out->callback_tid=owner->callback_tid;out->callback_count=owner->callback_count;}
 return 0;
}
API int pto_queue_release_v1(uint64_t ticket,uint32_t fenced_and_guard_checked) {
 std::lock_guard<std::mutex> guard(lock_);auto it=live.find(ticket);if(it==live.end())return -77205;
 if(fenced_and_guard_checked!=1||it->second->state.load(std::memory_order_acquire)!=3||it->second->host_status.load()!=0||it->second->result!=0)return -77206;
 live.erase(it);return 0;
}
API uint64_t pto_queue_live_v1(){std::lock_guard<std::mutex> guard(lock_);return live.size();}
