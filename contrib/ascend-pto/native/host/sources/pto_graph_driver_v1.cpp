#include <Python.h>
#include <torch/csrc/autograd/python_variable.h>
#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <torch_npu/csrc/core/npu/NPUGraph.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <pybind11/pybind11.h>
#include <memory>
#include <vector>
namespace {
void need(bool b,const char* text){if(!b)throw std::runtime_error(text);}
struct Driver{c10_npu::NPUStream capture_stream;bool capturing=false;explicit Driver(int device):capture_stream(c10_npu::getStreamFromPool(false,device)){};};
struct Graph{std::shared_ptr<Driver> owner;std::unique_ptr<c10_npu::NPUGraph> graph;std::unique_ptr<c10_npu::NPUStreamGuard> guard;bool captured=false;explicit Graph(std::shared_ptr<Driver> r):owner(std::move(r)),graph(std::make_unique<c10_npu::NPUGraph>()){};};
const char* DRIVER="pto_native_graph_driver_v1";const char* GRAPH="pto_native_owned_graph_v1";
template<class F>PyObject* safe(F fn){try{return fn();}catch(const std::exception& e){if(!PyErr_Occurred())PyErr_SetString(PyExc_RuntimeError,e.what());return nullptr;}}
std::shared_ptr<Driver> driver(PyObject* o){auto* p=static_cast<std::shared_ptr<Driver>*>(PyCapsule_GetPointer(o,DRIVER));need(p,"driver capsule invalid");return *p;}
std::shared_ptr<Graph> graph(PyObject* o){auto* p=static_cast<std::shared_ptr<Graph>*>(PyCapsule_GetPointer(o,GRAPH));need(p,"graph capsule invalid");return *p;}
void destroy_driver(PyObject* o){delete static_cast<std::shared_ptr<Driver>*>(PyCapsule_GetPointer(o,DRIVER));}
void destroy_graph(PyObject* o){delete static_cast<std::shared_ptr<Graph>*>(PyCapsule_GetPointer(o,GRAPH));}
PyObject* create_driver(PyObject*,PyObject* args){int device;if(!PyArg_ParseTuple(args,"i",&device))return nullptr;return safe([&](){auto p=std::make_unique<std::shared_ptr<Driver>>(std::make_shared<Driver>(device));auto* out=PyCapsule_New(p.get(),DRIVER,destroy_driver);if(out)p.release();return out;});}
PyObject* create_graph(PyObject*,PyObject* cap){return safe([&](){auto p=std::make_unique<std::shared_ptr<Graph>>(std::make_shared<Graph>(driver(cap)));auto* out=PyCapsule_New(p.get(),GRAPH,destroy_graph);if(out)p.release();return out;});}
PyObject* pool_handle(PyObject*,PyObject*){return safe([&](){auto p=c10_npu::graph_pool_handle();return Py_BuildValue("(LL)",(long long)p.first,(long long)p.second);});}
PyObject* begin(PyObject*,PyObject* args){PyObject *cap,*pool;if(!PyArg_ParseTuple(args,"OO",&cap,&pool))return nullptr;return safe([&](){auto g=graph(cap);need(!g->owner->capturing&&!g->captured,"fresh nonnested graph required");need(PyTuple_CheckExact(pool)&&PyTuple_GET_SIZE(pool)==2,"pool pair required");c10_npu::MempoolId_t p{PyLong_AsLongLong(PyTuple_GET_ITEM(pool,0)),PyLong_AsLongLong(PyTuple_GET_ITEM(pool,1))};need(!PyErr_Occurred(),"invalid pool");{pybind11::gil_scoped_release release;c10_npu::device_synchronize();}g->guard=std::make_unique<c10_npu::NPUStreamGuard>(g->owner->capture_stream);g->owner->capturing=true;try{g->graph->capture_begin(p);}catch(...){g->owner->capturing=false;g->guard.reset();throw;}Py_RETURN_NONE;});}
PyObject* end(PyObject*,PyObject* cap){return safe([&](){auto g=graph(cap);need(g->owner->capturing&&g->guard,"capture not active");try{g->graph->capture_end();g->captured=true;}catch(...){g->owner->capturing=false;g->guard.reset();throw;}g->owner->capturing=false;g->guard.reset();Py_RETURN_NONE;});}
PyObject* replay(PyObject*,PyObject* cap){return safe([&](){auto g=graph(cap);need(g->captured&&!g->owner->capturing,"captured graph required");{pybind11::gil_scoped_release release;g->graph->replay();}Py_RETURN_NONE;});}
PyObject* replay_many(PyObject*,PyObject* sequence){return safe([&](){need(PyTuple_CheckExact(sequence),"graph tuple required");std::vector<std::shared_ptr<Graph>> gs;for(Py_ssize_t i=0;i<PyTuple_GET_SIZE(sequence);++i){auto g=graph(PyTuple_GET_ITEM(sequence,i));need(g->captured&&!g->owner->capturing,"captured graph required");gs.push_back(g);} {pybind11::gil_scoped_release release;for(auto& g:gs)g->graph->replay();}Py_RETURN_NONE;});}
PyObject* reset(PyObject*,PyObject* cap){return safe([&](){auto g=graph(cap);need(!g->owner->capturing,"capture still active");{pybind11::gil_scoped_release release;g->graph->reset();}g->captured=false;Py_RETURN_NONE;});}
PyObject* pool(PyObject*,PyObject* cap){return safe([&](){auto g=graph(cap);auto p=g->graph->pool();return Py_BuildValue("(LL)",(long long)p.first,(long long)p.second);});}
PyObject* clone_many(PyObject*,PyObject* sequence){return safe([&](){need(!at::GradMode::is_enabled()&&PyTuple_CheckExact(sequence),"no-grad Tensor tuple required");std::vector<at::Tensor> values,clones;for(Py_ssize_t i=0;i<PyTuple_GET_SIZE(sequence);++i){auto* x=PyTuple_GET_ITEM(sequence,i);need(THPVariable_CheckExact(x),"ordinary gradient tensor required");values.push_back(THPVariable_Unpack(x));}{pybind11::gil_scoped_release release;for(auto& value:values)clones.push_back(value.clone());}auto* out=PyTuple_New(clones.size());if(!out)return (PyObject*)nullptr;for(size_t i=0;i<clones.size();++i)PyTuple_SET_ITEM(out,i,THPVariable_Wrap(clones[i]));return out;});}
PyMethodDef methods[]={{"create_driver",create_driver,METH_VARARGS,nullptr},{"create_graph",create_graph,METH_O,nullptr},{"pool_handle",pool_handle,METH_NOARGS,nullptr},{"begin",begin,METH_VARARGS,nullptr},{"end",end,METH_O,nullptr},{"replay",replay,METH_O,nullptr},{"replay_many",replay_many,METH_O,nullptr},{"reset",reset,METH_O,nullptr},{"pool",pool,METH_O,nullptr},{"clone_many",clone_many,METH_O,nullptr},{nullptr,nullptr,0,nullptr}};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_pto_graph_driver_v1",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__pto_graph_driver_v1(){return PyModule_Create(&module);}
