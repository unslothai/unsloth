# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

try: import torch
except: raise ImportError('Install torch via `pip install torch`')
from packaging.version import Version as V
import re
v = V(re.match(r"[0-9\.]{3,}", torch.__version__).group(0))
cuda = str(torch.version.cuda)
is_ampere = torch.cuda.get_device_capability()[0] >= 8
USE_ABI = torch._C._GLIBCXX_USE_CXX11_ABI
if cuda not in ("11.8", "12.1", "12.4", "12.6", "12.8", "13.0", "13.2", "13.4", "13.5"): raise RuntimeError(f"CUDA = {cuda} not supported!")
if   v <= V('2.1.0'): raise RuntimeError(f"Torch = {v} too old!")
elif v <= V('2.1.1'): x = 'cu{}{}-torch211'
elif v <= V('2.1.2'): x = 'cu{}{}-torch212'
elif v  < V('2.3.0'): x = 'cu{}{}-torch220'
elif v  < V('2.4.0'): x = 'cu{}{}-torch230'
elif v  < V('2.5.0'): x = 'cu{}{}-torch240'
elif v  < V('2.5.1'): x = 'cu{}{}-torch250'
elif v <= V('2.5.1'): x = 'cu{}{}-torch251'
elif v  < V('2.7.0'): x = 'cu{}{}-torch260'
elif v  < V('2.7.1'): x = 'cu{}{}-torch270'
elif v  < V('2.8.0'): x = 'cu{}{}-torch271'
elif v  < V('2.8.9'): x = 'cu{}{}-torch280'
elif v  < V('2.9.1'): x = 'cu{}{}-torch290'
elif v  < V('2.9.2'): x = 'cu{}{}-torch291'
elif v  < V('2.10.1'): x = 'cu{}{}-torch2100'
elif v  < V('2.11.0'): raise RuntimeError(f"Torch = {v} not supported!")
elif v  < V('2.11.1'): x = 'cu{}{}-torch2110'
elif v  < V('2.12.0'): raise RuntimeError(f"Torch = {v} not supported!")
elif v  < V('2.12.1'): x = 'cu{}{}-torch2120'
elif v  < V('2.12.2'): x = 'cu{}{}-torch2121'
elif v  < V('2.13.0'): raise RuntimeError(f"Torch = {v} not supported!")
# torch2130+ extras pin the stable release, so a pre-release, source or custom build would be replaced.
elif re.fullmatch(r"[0-9\.]{3,}(?:\+cu[0-9]+)?", torch.__version__) is None: raise RuntimeError(f"Torch = {torch.__version__} is a pre-release or custom build; install a stable torch!")
elif v  < V('2.13.1'): x = 'cu{}{}-torch2130'
elif v  < V('2.14.0'): raise RuntimeError(f"Torch = {v} not supported!")
elif v  < V('2.14.1'): x = 'cu{}{}-torch2140'
elif v  < V('2.14.2'): x = 'cu{}{}-torch2141'
elif v  < V('2.15.0'): raise RuntimeError(f"Torch = {v} not supported!")
elif v  < V('2.15.1'): x = 'cu{}{}-torch2150'
elif v  < V('2.16.0'): raise RuntimeError(f"Torch = {v} not supported!")
elif v  < V('2.16.1'): x = 'cu{}{}-torch2160'
else: raise RuntimeError(f"Torch = {v} too new!")
if v < V('2.10.0') and cuda not in ("11.8", "12.6", "12.8", "13.0") + (("12.1", "12.4") if v < V('2.6.9') else ()): raise RuntimeError(f"CUDA = {cuda} not supported!")
if V('2.10.0') <= v < V('2.12.0') and cuda not in ("12.6", "12.8", "13.0"): raise RuntimeError(f"Torch = {v} requires CUDA 12.6, 12.8, or 13.0! Got CUDA = {cuda}")
# The indexes that carry each release. cu126 builds stop at sm_90, so Blackwell needs CUDA 13.
if v >= V('2.12.0'):
    cudas = ("12.6", "13.0") if v < V('2.13.0') else ("12.6", "13.0", "13.2") if v < V('2.15.0') else ("13.2", "13.4") if v < V('2.16.0') else ("13.2", "13.4", "13.5")
    if cuda not in cudas: raise RuntimeError(f"Torch = {v} requires CUDA {', '.join(cudas[:-1])} or {cudas[-1]}! Got CUDA = {cuda}")
x = x.format(cuda.replace(".", ""), "-ampere" if False else "") # is_ampere is broken due to flash-attn
# torch2110+ extras pin +cuNNN builds, which resolve only from the matching index.
extra_index = f' --extra-index-url https://download.pytorch.org/whl/cu{cuda.replace(".", "")}' if (x.endswith(('-torch2110', '-torch2120', '-torch2121', '-torch2130', '-torch2140', '-torch2141', '-torch2150', '-torch2160')) and cuda in ("12.6", "12.8", "13.0", "13.2", "13.4", "13.5")) else ''
print(f'pip install --upgrade pip setuptools wheel && pip install --no-deps git+https://github.com/unslothai/unsloth-zoo.git && pip install "unsloth[{x}] @ git+https://github.com/unslothai/unsloth.git" --no-build-isolation{extra_index}')