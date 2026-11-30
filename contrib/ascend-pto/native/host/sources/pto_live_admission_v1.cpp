#include <Python.h>
#include <torch/csrc/autograd/python_variable.h>
#include <ATen/core/Tensor.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cstdint>
#include <unordered_set>
#include <vector>
namespace {
uint64_t dv(PyObject* d){return reinterpret_cast<PyDictObject*>(d)->ma_version_tag;}
struct Class{PyTypeObject* type;PyObject *dict,*mro;uint64_t version;PyObject *snapshot,*ignored;};
struct Function{PyObject *fn,*code;};
// Class dictionary versions are read on every call. Only serialization and
// construction metadata explicitly excluded by the Python caller may vary.
// A changed version requires a full pointer comparison of all remaining keys;
// the immutable original snapshot is retained, including previously absent keys.
bool equivalent(Class& c){
 Py_ssize_t pos=0;PyObject *key,*value;
 for(PyObject* d:{c.snapshot,c.dict}){
  PyObject* other=d==c.snapshot?c.dict:c.snapshot;pos=0;
  while(PyDict_Next(d,&pos,&key,&value)){
   int ignored=PySequence_Contains(c.ignored,key);if(ignored<0){PyErr_Clear();return false;}
   if(!ignored&&PyDict_GetItemWithError(other,key)!=value){PyErr_Clear();return false;}
  }
 }
 return true;
}
struct Token{
 std::vector<Class> classes;std::vector<Function> functions;bool closed=false;
 ~Token(){close();}
 void close(){if(closed)return;closed=true;for(auto& c:classes){Py_DECREF(c.type);Py_DECREF(c.dict);Py_DECREF(c.mro);Py_DECREF(c.snapshot);Py_DECREF(c.ignored);}classes.clear();for(auto& f:functions){Py_DECREF(f.fn);Py_DECREF(f.code);}functions.clear();}
 bool valid(){if(closed)return false;for(auto& c:classes){
  if(c.type->tp_dict!=c.dict||c.type->tp_mro!=c.mro)return false;
  uint64_t version=dv(c.dict);
  if(version!=c.version){if(!equivalent(c))return false;c.version=version;}
 }for(auto& f:functions)if(PyFunction_GetCode(f.fn)!=f.code)return false;return true;}
};
constexpr const char* NAME="pto_live_admission_311_v1";
Token* token(PyObject* cap){return reinterpret_cast<Token*>(PyCapsule_GetPointer(cap,NAME));}
void destroy(PyObject* cap){auto* t=token(cap);if(t)delete t;else PyErr_Clear();}
PyObject* capture(PyObject*,PyObject* args){PyObject *classes,*functions,*ignored=nullptr;if(!PyArg_ParseTuple(args,"OO|O",&classes,&functions,&ignored))return nullptr;if(!PyTuple_CheckExact(classes)||!PyTuple_CheckExact(functions)){PyErr_SetString(PyExc_TypeError,"tuples required");return nullptr;}if(ignored&&!PyDict_CheckExact(ignored)){PyErr_SetString(PyExc_TypeError,"ignored fields must be a dict keyed by actual type");return nullptr;}auto* t=new Token();std::unordered_set<PyTypeObject*> seen;for(Py_ssize_t i=0;i<PyTuple_GET_SIZE(classes);++i){PyObject* cls=PyTuple_GET_ITEM(classes,i);if(!PyType_Check(cls)){delete t;PyErr_SetString(PyExc_TypeError,"types required");return nullptr;}auto* type=reinterpret_cast<PyTypeObject*>(cls);for(Py_ssize_t j=0;j<PyTuple_GET_SIZE(type->tp_mro);++j){auto* c=reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(type->tp_mro,j));if(!seen.insert(c).second)continue;Py_INCREF(c);Py_INCREF(c->tp_dict);Py_INCREF(c->tp_mro);PyObject* skip=ignored?PyDict_GetItem(ignored,reinterpret_cast<PyObject*>(c)):nullptr;if(skip){if(!PyTuple_CheckExact(skip)){delete t;PyErr_SetString(PyExc_TypeError,"ignored fields must be tuple");return nullptr;}Py_INCREF(skip);}else skip=PyTuple_New(0);t->classes.push_back({c,c->tp_dict,c->tp_mro,dv(c->tp_dict),PyDict_Copy(c->tp_dict),skip});}}for(Py_ssize_t i=0;i<PyTuple_GET_SIZE(functions);++i){PyObject* fn=PyTuple_GET_ITEM(functions,i);if(!PyFunction_Check(fn)){delete t;PyErr_SetString(PyExc_TypeError,"Python functions required");return nullptr;}PyObject* code=PyFunction_GetCode(fn);Py_INCREF(fn);Py_INCREF(code);t->functions.push_back({fn,code});}return PyCapsule_New(t,NAME,destroy);}
PyObject* valid(PyObject*,PyObject* cap){auto* t=token(cap);if(!t)return nullptr;return PyBool_FromLong(t->valid());}
PyObject* close(PyObject*,PyObject* cap){auto* t=token(cap);if(!t)return nullptr;t->close();Py_RETURN_NONE;}
bool empty_hooks(PyObject* value){return value&&(PyDict_CheckExact(value)||PyODict_CheckExact(value))&&PyDict_Size(value)==0;}
PyObject* fields_clear(PyObject*,PyObject* args){PyObject *modules,*api,*names;if(!PyArg_ParseTuple(args,"OOO",&modules,&api,&names))return nullptr;if(!PyTuple_CheckExact(modules)||!PyModule_Check(api)||!PyTuple_CheckExact(names)){PyErr_SetString(PyExc_TypeError,"ordinary module tuple/API/names required");return nullptr;}PyObject* global=PyModule_GetDict(api);for(Py_ssize_t i=0;i<PyTuple_GET_SIZE(names);++i){PyObject* v=PyDict_GetItem(global,PyTuple_GET_ITEM(names,i));if(!empty_hooks(v))Py_RETURN_FALSE;}for(Py_ssize_t i=0;i<PyTuple_GET_SIZE(modules);++i){PyObject* d=PyObject_GenericGetDict(PyTuple_GET_ITEM(modules,i),nullptr);if(!d)return nullptr;bool ok=PyDict_CheckExact(d);for(const char* key:{"_forward_hooks","_forward_pre_hooks","_backward_hooks","_backward_pre_hooks"})ok=ok&&empty_hooks(PyDict_GetItemString(d,key));PyObject* compiled=PyDict_GetItemString(d,"_compiled_call_impl");ok=ok&&(!compiled||compiled==Py_None)&&(!i||!PyDict_GetItemString(d,"forward"));Py_DECREF(d);if(!ok)Py_RETURN_FALSE;}Py_RETURN_TRUE;}
PyObject* signature(PyObject*,PyObject* args){PyObject *xo,*qo,*so,*bo,*ao,*zo;int cpu=0;if(!PyArg_ParseTuple(args,"OOOOOO|p",&xo,&qo,&so,&bo,&ao,&zo,&cpu))return nullptr;for(PyObject* o:{xo,qo,so,ao,zo})if(!THPVariable_CheckExact(o))Py_RETURN_NONE;if(bo!=Py_None&&!THPVariable_CheckExact(bo))Py_RETURN_NONE;try{const auto &x=THPVariable_Unpack(xo),&q=THPVariable_Unpack(qo),&s=THPVariable_Unpack(so),&a=THPVariable_Unpack(ao),&z=THPVariable_Unpack(zo);at::Tensor bias;if(bo!=Py_None)bias=THPVariable_Unpack(bo);auto device=x.device();if(device.type()!=(cpu?c10::DeviceType::CPU:c10::DeviceType::PrivateUse1)||x.scalar_type()!=at::kBFloat16||x.dim()!=3||x.size(0)!=4||x.size(1)!=1||!x.is_contiguous()||x.requires_grad()||x.is_inference())Py_RETURN_NONE;if(q.dim()!=2||q.scalar_type()!=at::kChar||q.size(1)!=x.size(2)||s.scalar_type()!=at::kBFloat16||s.dim()!=2||s.size(0)!=q.size(0)||s.size(1)!=1||q.requires_grad()||s.requires_grad())Py_RETURN_NONE;if(a.scalar_type()!=at::kFloat||z.scalar_type()!=at::kFloat||a.dim()!=2||z.dim()!=2||a.size(0)!=8||a.size(1)!=q.size(1)||z.size(0)!=q.size(0)||z.size(1)!=8)Py_RETURN_NONE;for(const at::Tensor* t:{&q,&s,&a,&z})if(t->device()!=device||!t->is_contiguous()||t->is_inference())Py_RETURN_NONE;if(bias.defined()&&(bias.device()!=device||bias.scalar_type()!=at::kBFloat16||bias.dim()!=1||bias.numel()!=q.size(0)||!bias.is_contiguous()||bias.requires_grad()||bias.is_inference()))Py_RETURN_NONE;int64_t stream=cpu?0:c10_npu::getCurrentNPUStream(device.index()).id();PyObject* result=PyTuple_New(14);if(!result)return nullptr;int i=0;for(int64_t v:{int64_t(device.index()),stream,q.size(0),q.size(1)})PyTuple_SET_ITEM(result,i++,PyLong_FromLongLong(v));for(auto item:{std::pair<PyObject*,const at::Tensor*>{qo,&q},{so,&s},{bo,bias.defined()?&bias:nullptr},{ao,&a},{zo,&z}}){PyTuple_SET_ITEM(result,i++,PyLong_FromVoidPtr(item.first==Py_None?nullptr:item.first));PyTuple_SET_ITEM(result,i++,PyLong_FromVoidPtr(item.second?item.second->data_ptr():nullptr));}return result;}catch(const std::exception& e){PyErr_SetString(PyExc_RuntimeError,e.what());return nullptr;}}
PyObject* ownership(PyObject*,PyObject* o){if(!THPVariable_CheckExact(o))Py_RETURN_NONE;const auto& t=THPVariable_Unpack(o);return Py_BuildValue("(KKKL)",uint64_t(Py_REFCNT(o)),uint64_t(t.use_count()),uint64_t(t.has_storage()?t.storage().use_count():0),t.is_inference()?int64_t(-1):int64_t(t.unsafeGetTensorImpl()->version_counter().current_version()));}
PyObject* exclusive(PyObject*,PyObject* o){if(!THPVariable_CheckExact(o))Py_RETURN_FALSE;const auto& t=THPVariable_Unpack(o);return PyBool_FromLong(!t.is_inference()&&t.has_storage()&&Py_REFCNT(o)<=2&&t.use_count()==1&&t.storage().use_count()==1&&t.unsafeGetTensorImpl()->version_counter().current_version()==0);}
void release_tensor(PyObject* cap){auto* t=reinterpret_cast<at::Tensor*>(PyCapsule_GetPointer(cap,"pto_tensor_holder"));if(t)delete t;else PyErr_Clear();}
PyObject* hold(PyObject*,PyObject* o){if(!THPVariable_CheckExact(o)){PyErr_SetString(PyExc_TypeError,"tensor required");return nullptr;}return PyCapsule_New(new at::Tensor(THPVariable_Unpack(o)),"pto_tensor_holder",release_tensor);}
PyMethodDef methods[]={{"capture_types",capture,METH_VARARGS,nullptr},{"valid_types",valid,METH_O,nullptr},{"close_types",close,METH_O,nullptr},{"fields_clear",fields_clear,METH_VARARGS,nullptr},{"weight_signature",signature,METH_VARARGS,nullptr},{"ownership",ownership,METH_O,nullptr},{"exclusive",exclusive,METH_O,nullptr},{"hold",hold,METH_O,nullptr},{nullptr,nullptr,0,nullptr}};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_pto_live_admission_v1",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__pto_live_admission_v1(){return PyModule_Create(&module);}
