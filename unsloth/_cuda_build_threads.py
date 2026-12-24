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

import os
import sys

_ENV = "CUDA_BINARY_LOADER_THREAD_COUNT"
_MAX_THREADS = 8


def _usable_cpus():
    count = getattr(os, "process_cpu_count", None)  # 3.13+
    if count is not None:
        return count() or 1
    try:
        return len(os.sched_getaffinity(0)) or 1
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def build_gpu_code_on_several_threads(environ = None):
    """Lets NVIDIA's driver build GPU code on several CPU threads instead of 1; returns the count it set, else None.

    Driver 620 rebuilds PyTorch's GPU code on RTX 50 cards and one process keeps only part of it, so the first three
    runs after an install each paid for it (RTX 5070, 49 PyTorch operations: 15.6, 16.5, 11.0 s, then 1.7 s; with 8
    threads 12.6 s, then 1.7 s). The driver reads the variable when CUDA starts; any value already set wins. The
    processes of one torchrun share the CPUs."""
    environ = os.environ if environ is None else environ
    if sys.platform == "darwin" or environ.get(_ENV, "").strip():
        return None
    try:
        ranks = max(1, int(environ.get("LOCAL_WORLD_SIZE", "") or 1))
    except ValueError:
        ranks = 1
    cpus = _usable_cpus() // ranks
    if cpus >= 12:
        threads = min(_MAX_THREADS, cpus * 2 // 3)
    else:
        # fewer than the cores of a 4-core PC: the rest of the start needs them too
        threads = max(2, cpus * 3 // 8) if cpus >= 4 else 1
    if threads < 2:
        return None
    environ[_ENV] = str(threads)
    return threads
