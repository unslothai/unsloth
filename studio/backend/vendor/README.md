# Vendored third-party source

## truststore 0.10.4 (MIT)

- Upstream: https://github.com/sethmlarson/truststore
- Release: https://pypi.org/project/truststore/0.10.4/
- Taken from `truststore-0.10.4-py3-none-any.whl`,
  sha256 `adaeaecf1cbb5f4de3b1959b42d41f6fab57b2b1666adb59e89cb0b53361d981`
- Licence: `LICENSE` beside this file, copied unmodified from the wheel.

`utils/native_tls.py` uses it to verify TLS against the OS trust store, so Unsloth works behind a
corporate TLS-inspecting proxy. See that module's docstring for the why.

### Why the source is checked in rather than installed

`utils/third_party_source.py` is the usual way this repo consumes pinned third-party source, but it
downloads over `urllib` at first use. That cannot work here: behind the proxy this exists to fix, the
download of truststore would itself fail with `CERTIFICATE_VERIFY_FAILED`. The copy has to be present
before the network is. pip vendors truststore for the same reason.

The files are byte-identical to upstream, except the one local patch below, so they carry no
Unsloth licence header. The linters and
formatters are configured to skip this directory (`[tool.ruff] extend-exclude` in `pyproject.toml`
and the `ruff-format-with-kwargs` hook's `exclude` in `.pre-commit-config.yaml`); without both,
`scripts/enforce_kwargs_spacing.py` rewrites them and they stop matching upstream.

### How it is imported

Only ever by appending this directory to `sys.path` and importing the top-level name:

```python
sys.path.append(".../studio/backend/vendor")
import truststore
```

Never `from studio.backend.vendor import truststore`. This directory has no `__init__.py` precisely
so that dotted route does not exist: it would load the same files under a second module name, and
each copy of `inject_into_ssl()` would wrap an already-wrapped `ssl.SSLContext`. Appending rather
than prepending also means a real installed truststore still wins.

### Local patch

`truststore/_api.py` carries one Unsloth patch (upstream issue
https://github.com/sethmlarson/truststore/issues/209, open as of 0.10.4). On macOS and Windows,
`wrap_socket()` and `wrap_bio()` switch OpenSSL verification off on the shared context while a
handshake is in flight and verify against the OS store afterwards. Two overlapping handshakes on one
context could save and restore each other's temporary `CERT_NONE`, leaving the context unverified,
and the OS verification read the same shared flags and skipped itself. The patch keeps one window
per context with a reference count, holds the caller's `check_hostname` / `verify_mode` aside while
it is open on macOS and Windows (the public getters and setters use those, with the same rules as
`ssl.SSLContext`), and verifies against them. On Linux the flags are never flipped, so settings
still go straight to the context. Handshakes still run in parallel. `truststore_manifest.json` records the upstream hash under `patches`;
`tests/test_truststore_concurrent_policy.py` pins the behaviour. Drop the patch once a release
fixes the issue.

### Updating

This is a static copy. There is no refresh step and nothing updates it automatically, which is the
point: the bytes that verify certificates only change when someone decides they should.

To move to another release, replace `truststore/` with that version's wheel contents, copy its
`LICENSE`, and update `version`, `wheel`, `wheel_sha256` and the per-file hashes in
`truststore_manifest.json`. `tests/test_vendored_truststore.py` fails until the manifest matches, so
a half-finished swap cannot land. Read upstream's changelog first: a 0.x minor is where truststore
has changed verification behaviour, which here applies process-wide.

## laya 0.3.5 (Apache-2.0)

- Upstream: https://huggingface.co/convaiinnovations/laya
- Release: https://pypi.org/project/laya/0.3.5/
- Taken from `laya-0.3.5-py3-none-any.whl`,
  sha256 `4c57f64cbaf893bb5c7b4affddc2bf21a819f55df51941689f11868583be2903`
- Licence: `LICENSE.laya` beside this file, copied unmodified from the wheel. The wheel ships no
  `NOTICE` file, and the source files are unmodified.

`core/systemone/laya_runtime.py` uses it to serve the Decision API (`POST /v1/systemone`). It is pure
Python over torch, transformers, safetensors, huggingface_hub and numpy, all of which Unsloth Studio already
installs, so shipping the source replaces the `laya` pin in `requirements/extras-no-deps.txt` and the
runtime `pip install` the Decision API used to fall back to.

### How it is imported

Only through `laya_runtime._laya()`, which loads `vendor/laya/__init__.py` by file path and registers
it as the top-level `laya` module (its files import each other relatively). It never goes through
`sys.path`, so a `laya` left in the venv by an older Unsloth Studio, or installed by the user, does not replace
this copy: `laya_runtime` drives laya internals (`Agent._to_internal`, `laya.common.collate_items`),
so the version it runs must be the one it was written against.

### Updating

Replace `laya/` with the new wheel's `laya/` directory, copy its licence to `LICENSE.laya`, and update
`version`, `wheel`, `wheel_sha256` and the per-file hashes in `laya_manifest.json`. Then check every
laya internal `laya_runtime.py` reaches into, and run `SYSTEMONE_TEST_LAYA=<snapshot> pytest
tests/test_systemone.py`, which compares the fast path against `laya.Agent.predict`.

## diffusers MiniMax-H3-Image models (Apache-2.0)

- Upstream: https://github.com/huggingface/diffusers/pull/15230, merged into diffusers `main`
- Commit: `875373ac7f5856071e345a3e394c74efccc6b9e6` (the merge; recorded in `diffusers_minimax_h3_image_manifest.json`). Upstream's
  two files are byte-identical at the PR head `529403c21a36d03551f09bfd4d432cb64ab6d450` they were first vendored from.
- Files: `diffusers_minimax_h3_image/transformer_minimax_h3_image.py` (`MiniMaxH3ImageTransformer2DModel`) and
  `diffusers_minimax_h3_image/autoencoder_kl_minimax_h3_image.py` (`AutoencoderKLMiniMaxH3Image`), from
  `src/diffusers/models/` of that commit, with their Apache-2.0 headers.
- Licence: `LICENSE.diffusers` beside this file, copied unmodified from the diffusers repository at that commit.

`core/inference/diffusion_minimax_h3_image.py` uses them only when the installed diffusers does not ship the two
classes (feature-detected by name), so MiniMax-H3-Image runs on the pinned diffusers today and moves to diffusers'
own classes as soon as a release carries them. The pipeline itself (canvas rule, packed layout, sampler, decode) is
ported into that module, not vendored: the PR ships it as Modular Diffusers blocks.

### Local patch

Relative imports (`from ...configuration_utils`, `from ..attention`, `from .vae`) are rewritten onto the installed
`diffusers` package, and `PackedColwiseParallel` (only read by diffusers' tensor-parallel hooks, which diffusers
before 0.43 does not have) falls back to a stub when it cannot be imported. Both files also gain `from __future__ import annotations` after the
licence header: upstream annotates with PEP 604 unions (`int | None`), which Python 3.9 (the backend's floor) cannot
evaluate at import. diffusers' `register_to_config` and `ConfigMixin` read parameter names and defaults through
`inspect.signature`, never the annotations, so the string annotations change nothing at runtime. Nothing else
differs; the upstream hashes are under `patches` in the manifest.

### How it is imported

Only through `diffusion_minimax_h3_image._load_vendored()`, which loads each file by path under a private module
name (`unsloth_studio_vendor_minimax_h3_image.*`), never through `sys.path`. `utils/native_tls.py` appends this
directory to `sys.path` for truststore, so `diffusers_minimax_h3_image/__init__.py` (Unsloth's, not upstream's, listed
under `guard_files` in the manifest) raises `ImportError`: the directory is never importable as a top-level package,
which would load the same classes a second time under another name. `_load_vendored()` never runs it.

### Updating

When diffusers releases the classes, the vendored copy stops being used without a change here; drop it once the
pinned diffusers carries them. To move to a newer PR commit, copy the two files from it, re-apply the import and
`__future__` patch, and update the hashes and `upstream_commit` in `diffusers_minimax_h3_image_manifest.json`;
`tests/test_vendored_truststore.py` and `tests/test_diffusion_minimax_h3_image.py` check the manifest.

## diffusers Ideogram 4.6 pipeline and transformer (Apache-2.0)

- Upstream: https://github.com/huggingface/diffusers/pull/15555, merged into diffusers `main`
- Commit: `9909db35e813ad2cef352dbd80caea7bdade6533` (diffusers `main` when vendored; recorded in
  `diffusers_ideogram4_6_manifest.json`)
- Files: `diffusers_ideogram4_6/transformer_ideogram4_6.py` (`Ideogram46Transformer2DModel`, from
  `src/diffusers/models/transformers/`) and `diffusers_ideogram4_6/pipeline_ideogram4_6.py` (`Ideogram46Pipeline`),
  `diffusers_ideogram4_6/pipeline_output.py` and `diffusers_ideogram4_6/snapback.py` (from
  `src/diffusers/pipelines/ideogram4_6/`), with their Apache-2.0 headers.
- Licence: `LICENSE.diffusers` beside this file (shared with the MiniMax-H3-Image copy; identical sha256 at this
  commit).

`core/inference/diffusion_ideogram4_6.py` uses them only when the installed diffusers does not export
`Ideogram46Pipeline` and `Ideogram46Transformer2DModel` (feature-detected by name, never mixed), so Ideogram 4.6 runs
on the pinned diffusers today and moves to diffusers' own classes as soon as a release carries them.

### Local patch

Relative imports are rewritten onto the installed `diffusers` package, except the pipeline's imports of its siblings
(transformer, output, snapback), which stay relative. `pipeline_ideogram4_6.py` also: imports
`Ideogram46LoraLoaderMixin` only when diffusers has it (an empty mixin otherwise, so LoRA loading is unavailable on
the vendored path), and replaces upstream's `ImportError` below transformers 5.18 with
`_get_text_encoder_hidden_states_layerwise`, used only there: it runs the Qwen3-VL decoder layers one by one (the
diffusers 0.42 Ideogram 4 text path) and taps the same pre-norm outputs that transformers 5.18+ returns with
`tie_last_hidden_states=False`. It first runs the encoder's `enable_model_cpu_offload` hook
(`CpuOffload.pre_forward`), which a direct submodule call would skip, and computes on a resident encoder's own card
(multi-GPU placement), returning the taps to the caller's device. On a tiny random config it matches diffusers `main` bit for bit on CPU, with
transformers 5.5.4 (fallback) and 5.27.1 (upstream path). All four files also gain
`from __future__ import annotations`, so their PEP 604 annotations are not evaluated on Python 3.9.
`transformer_ideogram4_6.py` also accepts `segment_ids=None` (every row is one unpadded segment) and then builds no
attention mask; `_unsloth_optional_segment_ids` marks the class. Text features may also be shorter than the packed
sequence: `pipeline_ideogram4_6.py` ends them at the last text token and `transformer_ideogram4_6.py` projects only those
rows, instead of zero rows for every reference and image token (53,248 values each). Nothing else differs; the upstream
hashes are under `patches` in the manifest.

### How it is imported

Only through `diffusion_ideogram4_6._load_vendored()`, which registers a namespace module
(`unsloth_studio_vendor_ideogram4_6`, `__path__` set to this directory) and loads each file by path under it, never
through `sys.path`. `diffusers_ideogram4_6/__init__.py` (Unsloth's, listed under `guard_files`) raises `ImportError`, so
the directory is never importable as a top-level package; `_load_vendored()` never runs it.

### Updating

When a diffusers release exports both classes the vendored copy stops being used without a change here; drop it once
`diffusers-pin.txt` reaches that release. To move to a newer commit, copy the four files, re-apply the patch above, and
update the hashes and `upstream_commit` in `diffusers_ideogram4_6_manifest.json`; `tests/test_vendored_truststore.py`
and `tests/test_diffusion_ideogram4_6.py` check the manifest and the vendored run.

## oMLX fused Qwen4 runtime (Apache-2.0)

- Upstream: https://github.com/jundot/omlx (oMLX, by jundot and contributors)
- Commit: `020e17c5b327fd263f30bf9251e6922b940ae366` (recorded in `omlx_qwen4_exp_manifest.json`)
- Files: oMLX's vendored `mlx_vlm.models.qwen4_exp` package
  (`omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/*.py`) in `omlx_qwen4_exp/`, and the oMLX
  helper modules it imports (`omlx/patches/{module_cache,row_exact_gemv,row_exact_qmv,moe_verify_gather,kv_roll}.py`,
  `omlx/patches/mlx_vlm_mtp/qwen38_fp8.py`, `omlx/patches/mlx_vlm_qwen4_exp_compat/ple_load_resources.py`) in
  `omlx_qwen4_exp/_omlx/`. Each file keeps its upstream header; oMLX ships no `NOTICE` file. Upstream pins
  Neywa-Labs/mlx-vlm `36494b4` (0.8.1); the package runs on PyPI mlx-vlm 0.8.1.
- Licence: `LICENSE.omlx` beside this file, copied unmodified from the oMLX repository at that commit.

It is oMLX's Qwen4 (qwen4_moe / qwen4_exp) text model with Metal kernels for the hyper-connection inputs and the
dense attention rows (`hc_fused.py`, `attn_fused.py`, `hc_projection.py`), gathered QSA attention (`qsa_fast.py`),
tensor-unit (NAX) prefill kernels for GPUs that have NAX (`qsa_nax.py`, `hc_prefill_nax.py`), compiled hyper-connection decode, the
packed device-side n-gram (PLE) table, and the Lightning MTP head (`Qwen4ExpMTPModule`). Every kernel runs only where
oMLX's own checks allow it (Metal device, GPU class, NAX detection) and falls back to plain MLX ops per call.

### Local patch

oMLX's package imports its server (`omlx.*`). Those imports are rewritten onto `omlx_qwen4_exp/_omlx/`, in
`omlx_qwen4_exp/__init__.py`, `omlx_qwen4_exp/hc_fused.py`, `omlx_qwen4_exp/language.py`, `omlx_qwen4_exp/qsa_fast.py`,
`omlx_qwen4_exp/qsa_nax.py`, `omlx_qwen4_exp/qwen4_exp.py` and `omlx_qwen4_exp/_omlx/kv_roll.py`; nothing else in them
changes. `_omlx/shims.py` (Unsloth's, listed under `local_files` in the manifest) holds what the package needs from
the rest of oMLX: the model-type check, the gathered-prefill route and text-mRoPE check, the KV capacity ladder, the
pure-Python NAX probe and the MTP checkpoint-prefix scan, copied from oMLX, the row-exact verify flag and its
`QuantizedLinear` routing (below), and stubs for what only oMLX's server has. oMLX's batch scheduler hooks
(`install_capacity_methods`), MTP host (`prompt_priming`, draft depth) and compiled kernel extension (`omlx.custom_kernels.{attention,sparse_index}`, a C++/nanobind build) are
reported absent; every call site already checks for them and takes its pure-MLX path, as in an oMLX install without
the extension. oMLX's SSD-backed PLE offload stays in `language.py` but Studio always selects resident PLE.

`omlx_qwen4_exp/qwen4_exp.py` also gains `Model.quantization_path_aliases`. oMLX's `sanitize` reads mlx-lm's Qwen4
layout (unprefixed keys, folded norms, `block_inject_weight` merged into `input_mix_weight_down`, one n-gram table per
head), but the split `block_inject_weight` and the per-head `ngram_embedding.shards.N` have no quantization entry of
their own in such a pack, so a quantized mlx-lm-layout pack failed to load. The aliases point them at the entries they
were split from; mlx-vlm reads them only after the module's own path.

`omlx_qwen4_exp/language.py`'s `LanguageModel.__call__` opens its own speculative cache transaction for a
`return_hidden` call only while oMLX's Lightning MTP runtime is on, which Studio never turns on. Studio drafts through
unsloth-zoo's engine and mlx-vlm's `verify_forward`, which open the transaction around the call themselves; a second
one inside made theirs stale. With the runtime off a `return_hidden` call returns the pre-mixer hyper-connection state as
mlx-vlm's `qwen4_exp` does.

The same `__call__` arms oMLX's row-exact verify mode (`row_exact_verify` in `_omlx/shims.py`) for a batch-one block of
more than one row whose cache is under speculation, which is how Studio's loops present a verify block. oMLX's MTP host
arms it the same way (`omlx/patches/mlx_lm_mtp/batch_generator.py`, for models with `_omlx_mtp_row_exact_verify`):
every multi-row `nn.QuantizedLinear` call then runs `row_exact_qmv` and the attention, indexer and projection arms
take their row-exact paths, so each verify row's logits equal its serial decode step's bit for bit and greedy MTP
output equals MTP-off output. Unarmed, a verify block runs multi-row kernels whose last bits differ from a decode
step's, which flips a greedy pick wherever the top two logits are that close. `shims.install_row_exact_linear` is the
row-exact branch of oMLX's `qwen35_verify_qmm.apply_verify_qmm_patch` (its fast verify kernels are not vendored); it
wraps `nn.QuantizedLinear.__call__` when the fused model is built, marked so unsloth-zoo's pinned scopes still see the
stock call, and changes nothing outside an armed verify. `UNSLOTH_MLX_QWEN4_ROW_EXACT=0` keeps the multi-row
arithmetic. Below two rows the verify arithmetic is not the decode step's either, so
`Qwen4ExpModel.__call__` runs a batch-one, one-row call under speculation (a round trimmed to its pending token) as
the serial decode step, as oMLX's host runs its one-row windows; mlx-vlm's ordinary forward records its cache
transitions in the open transaction. `core/inference/mlx_qwen4_moe.py` also splits a fused verify block wider than
mlx-vlm's `DECODE_BLOCK_SIZE` evenly (9 rows as 5 + 4) instead of leaving mlx-vlm's one-row tail.

`language.py`'s two `model.safetensors.index.json` reads name `encoding="utf-8"` (Studio's text I/O check).

`language.py`'s `_ngram_tables_per_head` also recognizes a per-head (mlx-lm layout) pack that was loaded and saved
again, whose tables are then `language_model.model.layers.N.ple.ple_embedding.ngram_embedding.shards.H`: one shard
per n-gram head and no shard past the last head, where the padded 128-way split has them all.

`omlx_qwen4_exp/hc_projection.py` gains `stock_quantized_linear`, which `hc_fused._quantized_ok` and
`compatible_projections` use in place of `type(projection) is nn.QuantizedLinear`. Studio holds unsloth-zoo's
generation scopes around every request, and on GPUs with NAX its NAX small-row scope (like its dense prefill scope) swaps
each eligible QuantizedLinear's class for a subclass of its own until the request ends. The exact type check then
refused the hyper-connection projections, so Studio decoded on the canonical path while plain mlx-vlm took the fused
kernels. The check accepts only those `unsloth_zoo.*` subclasses, which reroute the call over the same packed tensors
the kernels read.

### How it is imported

Only through `core/inference/mlx_qwen4_moe.py`, which loads `omlx_qwen4_exp/__init__.py` by file path as
`mlx_vlm.models.qwen4_exp` (its files import mlx-vlm relatively, as oMLX's copy does), keeps mlx-vlm's own package
aside to switch back, and never goes through `sys.path`. Unsloth Studio serves mlx-vlm's package unless
`UNSLOTH_MLX_QWEN4_FUSED` asks for this one; `patch_qwen4_moe()` called on its own serves this one unless it is `0`. Imported as a top-level `omlx_qwen4_exp`
(the vendor directory is on `sys.path` for truststore) its relative mlx-vlm imports fail, so it cannot load twice.

### Updating

Copy the same files from a newer oMLX commit, re-apply the import rewrite, add any new `omlx.*` symbol to
`_omlx/shims.py` (or copy the module into `_omlx/` when it is self-contained), and update the hashes and
`upstream_commit` in `omlx_qwen4_exp_manifest.json`. `tests/test_vendored_truststore.py` checks the manifest and
`tests/test_mlx_qwen4_fused.py` that no `omlx.*` import is left and that logits still match mlx-vlm's qwen4_exp.
