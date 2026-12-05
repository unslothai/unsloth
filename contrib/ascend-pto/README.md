# Qwen3 token generation on Ascend

This optional backend prepares exact-length decoder graphs for one Qwen3-1.7B W8A16 PEFT model in a worker. It supports the tested 28-layer, 16-query-head, 8-KV-head, D128 configuration. The frontend exposes token-only generation and delegates normal generation to the loaded model. Model weights, adapters and the Ascend SDK are external inputs.

## Build and install

The native build targets Linux aarch64 with CPython 3.11, dav-c220, CANN 8.5, a compatible Bisheng/C++ toolchain and its GCC 12 openEuler sysroot. Point `PTO_ISA` at the checkout containing `include/pto`. The Python build and runtime use torch 2.6.0, torch-npu 2.6.0.post3, Transformers 4.56.2, PEFT 0.18.0, safetensors 0.8.0, setuptools and wheel. Initialize the external CANN/toolchain environment before building. The output must be a new directory.

From the root of the Core checkout, run the following in the Python environment with the dependencies above installed.

```bash
cd contrib/ascend-pto
python build.py --out "$PWD/build-local" --cann "$CANN" --pto-isa "$PTO_ISA" \
  --sysroot "$SYSROOT" --cxx "$SYSROOT/usr/bin/c++"
python -m pip install --no-index --no-deps --target "$PWD/local-install" build-local/wheels/*.whl
python tests/run.py "$PWD/local-install" "$PWD/cpu-checks"
export PYTHONPATH="$PWD/local-install${PYTHONPATH:+:$PYTHONPATH}"
python -c 'from unsloth_pto_backend import decoder; from unsloth_pto_tokens import generate_tokens'
```

By default both wheels are built with the active Python interpreter. To reproduce the validated packaging environment, use setuptools 80.9.0 and wheel 0.48.0 for the main interpreter and add `--frontend-python /path/to/frontend/python` to the build command. That interpreter used setuptools 84.0.0.

The build compiles 13 device and 7 host libraries and generates their identities. All private C++ translation units and the headers they include are in this source tree. The host objects locate the external Torch and CANN libraries through the runtime environment. The tests import the installed modules, load the real libraries without initializing an NPU, and exercise fallback, ownership, scoping, exact restoration and failure quarantine.

## Call the public API

Ordinary callers can install only the frontend, then call `generate_tokens(model, input_ids, **options)`. For acceleration, set the official FastModel loader option `UNSLOTH_DISABLE_FAST_GENERATION=1` before importing Unsloth. Load a dense BF16 Qwen3-1.7B model with eager attention, attach rank-8 QKVO PEFT adapters, and provide your local model and adapter state. The prepared token path accepts a batch of four equal unpadded prompts and an explicit attention mask. Unsupported options such as a caller-owned cache or rich generation output use the model's native generation route.

```python
from peft import set_peft_model_state_dict
from unsloth_pto_backend import convert_w8, decoder
from unsloth_pto_tokens import generate_tokens

quantization, _ = convert_w8(model, local_model_dir)
assert quantization["module_count"] == 196
set_peft_model_state_dict(model, adapter_state)
model.eval()
with decoder(model) as controller:
    length = input_ids.shape[1]
    ready = controller.prepare_token_range(length + 1, length + max_new_tokens, int(input_ids[0, 0]))
    output = generate_tokens(model, input_ids, controller=controller,
                             attention_mask=mask, max_new_tokens=max_new_tokens, **options)
```

The context manages the model's hooks and releases a healthy controller. A failed native synchronization retains the relevant owners for worker shutdown. The per-call readiness flag and actual replay counters distinguish prepared graph work from a native generation call.

On the tested torch-npu 2.6.0.post3 stack, cold graph preparation advanced the default NPU generator offset from 0 to 12. The eager reference made the same advance during its first prefill. The fixed-seed comparison prepared the graph and then generated tokens without an intervening random draw. In that sequence, the generated IDs, final generator states and subsequent draws matched.
