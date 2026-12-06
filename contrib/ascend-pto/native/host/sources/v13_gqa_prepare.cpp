#include <Python.h>
#include <ATen/ATen.h>
#include <torch/csrc/autograd/python_variable.h>
#include <array>
#include <ATen/core/dispatch/Dispatcher.h>
#include <cstdint>
struct CopyDesc {uint64_t src,dst,batch,heads,sequence,padded,sb,sh,ss;};
static_assert(sizeof(CopyDesc)==72);
static at::Tensor owned_empty(int64_t n,at::ScalarType dtype,c10::Device device){
 static auto op=c10::Dispatcher::singleton().findSchemaOrThrow("aten::empty","memory_format");
 c10::List<int64_t> shape;shape.push_back(n);c10::Stack stack;stack.emplace_back(shape);stack.emplace_back(int64_t(dtype));stack.emplace_back(int64_t(at::kStrided));stack.emplace_back(device);stack.emplace_back(false);stack.emplace_back();op.callBoxed(stack);return std::move(stack[0]).toTensor();
}
static PyObject* prepare(PyObject*,PyObject* args){
 PyObject *pq,*pk,*pv;long padded;
 if(!PyArg_ParseTuple(args,"OOOl",&pq,&pk,&pv,&padded))return nullptr;
 try{
  TORCH_CHECK(THPVariable_Check(pq)&&THPVariable_Check(pk)&&THPVariable_Check(pv),"tensor arguments required");
  const auto& q=THPVariable_Unpack(pq);const auto& k=THPVariable_Unpack(pk);const auto& v=THPVariable_Unpack(pv);
  TORCH_CHECK(q.dim()==4&&k.dim()==4&&v.dim()==4,"BHSD required");
  const int64_t b=q.size(0),h=q.size(1),group=h/8,s=k.size(2),n=padded;
  TORCH_CHECK((b==1||b==2||b==4)&&(h==16||h==32||h==40||h==64)&&q.size(2)==1&&q.size(3)==128&&k.size(0)==b&&k.size(1)==8&&k.size(3)==128&&v.sizes()==k.sizes()&&s>=1&&s<=768&&n==(s+63)/64*64,"decode shape contract");
  static auto format_op=c10::Dispatcher::singleton().findSchemaOrThrow("npu::get_npu_format", "").typed<int64_t(const at::Tensor&)>();
  for(const auto* t:{&q,&k,&v}){
   TORCH_CHECK(t->scalar_type()==at::kBFloat16&&t->device()==q.device()&&t->device().type()==c10::DeviceType::PrivateUse1,"base-format NPU BF16 required");
   auto format=format_op.call(*t);TORCH_CHECK(format==0||format==2,"base-format NPU BF16 required");
  }
  for(const auto* t:{&q,&k,&v}){
   if(t->stride(3)!=1||reinterpret_cast<uintptr_t>(t->data_ptr())%32||t->stride(2)>65535||t->stride(0)%16||t->stride(1)%16||t->stride(2)%16)Py_RETURN_NONE;
  }
  const int64_t qc=b*8*16*128,kc=b*8*n*128,oc=b*h*128,pc=b*8*16*n,wc=b*8*(16*n*6+16*128*4);
  auto options=q.options().requires_grad(false);
  // One BF16 arena holds real prepared Q/K/V plus an independently guarded output view.
  auto arena=owned_empty(qc+2*kc+oc+384,at::kBFloat16,q.device());
  auto qq=arena.as_strided({b,8,16,128},{8*16*128,16*128,128,1},0);
  auto kk=arena.as_strided({b,8,n,128},{8*n*128,n*128,128,1},qc);
  auto vv=arena.as_strided({b,8,n,128},{8*n*128,n*128,128,1},qc+kc);
  auto og=arena.as_strided({oc+256},{1},qc+2*kc+128);auto out=arena.as_strided({b,h,1,128},{h*128,128,128,1},qc+2*kc+256);
  auto pg=owned_empty(pc+256,at::kFloat,q.device());auto prob=pg.as_strided({b,8,16,n},{8*16*n,16*n,n,1},128);
  auto wg=owned_empty(wc+256,at::kByte,q.device());auto ws=wg.as_strided({wc},{1},128);
  std::array<CopyDesc,3> copies;const at::Tensor* inputs[]={&q,&k,&v};const at::Tensor* outputs[]={&qq,&kk,&vv};
  for(int i=0;i<3;++i){const auto& x=*inputs[i];const auto& y=*outputs[i];copies[i]={reinterpret_cast<uint64_t>(x.data_ptr()),reinterpret_cast<uint64_t>(y.data_ptr()),uint64_t(b),uint64_t(x.size(1)),uint64_t(x.size(2)),uint64_t(y.size(2)),uint64_t(x.stride(0)),uint64_t(x.stride(1)),uint64_t(x.stride(2))};}
  // Group adjacent Q heads into group logical source rows; still a real CopyRows launch.
  copies[0]={reinterpret_cast<uint64_t>(q.data_ptr()),reinterpret_cast<uint64_t>(qq.data_ptr()),uint64_t(b),8,uint64_t(group),16,uint64_t(q.stride(0)),uint64_t(q.stride(1)*group),uint64_t(q.stride(1))};
  std::array<at::Tensor,9> tensors={qq,kk,vv,out,prob,ws,og,pg,wg};
  PyObject* result=PyTuple_New(10);if(!result)return nullptr;
  for(int i=0;i<9;++i){PyObject* wrapped=THPVariable_Wrap(tensors[i]);if(!wrapped){Py_DECREF(result);return nullptr;}PyTuple_SET_ITEM(result,i,wrapped);}
  PyObject* bytes=PyBytes_FromStringAndSize(reinterpret_cast<const char*>(copies.data()),sizeof(copies));if(!bytes){Py_DECREF(result);return nullptr;}PyTuple_SET_ITEM(result,9,bytes);return result;
 }catch(const std::exception& e){PyErr_SetString(PyExc_RuntimeError,e.what());return nullptr;}
}
static PyMethodDef methods[]={{"prepare",prepare,METH_VARARGS,"Owned aligned dynamic decode buffers and fresh true-copy descriptors; no device launch."},{nullptr,nullptr,0,nullptr}};
static PyModuleDef module={PyModuleDef_HEAD_INIT,"_v13_gqa_prepare",nullptr,-1,methods};
PyMODINIT_FUNC PyInit__v13_gqa_prepare(){return PyModule_Create(&module);}
