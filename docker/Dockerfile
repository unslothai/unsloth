# syntax=docker/dockerfile:1.7
# -----------------------------------------------------------------------------
# Unsloth + unsloth-zoo for every current NVIDIA arch (Turing -> Blackwell),
# on linux/amd64 and linux/arm64.
#
# Why it works:
#   * cu128 wheels ship native SASS (no PTX), verified via `cuobjdump --list-elf`:
#       amd64:  sm_70 sm_75 sm_80 sm_86 sm_90 sm_100 sm_120
#       arm64:  sm_80 sm_90 sm_90a sm_100 sm_100a sm_120 sm_120a
#   * SASS is forward-compatible within a major: sm_86->sm_89 (Ada),
#     sm_100->sm_103 (B300/GB300), sm_120->sm_121 (DGX Spark/GB10), so every
#     non-Jetson GPU on https://developer.nvidia.com/cuda/gpus runs precompiled
#     SASS (torch, llama.cpp, source-built ops).
#   * Triton kernels JIT per-device at first run; the bundled cu12.8 ptxas/NVRTC
#     cannot emit compute_103/compute_121, so the cu13 override below handles
#     amd64 sm_103 and arm64 sm_121 (SASS still runs there via forward-compat, so
#     only JIT-heavy paths need it).
#   * Rare source builds compile against
#     TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;10.0;12.0+PTX"; the host GPU is
#     irrelevant, nvcc emits whatever the arch list says.
#
# Cross-arch build (arm64 / sm_121): built via QEMU binfmt on an x86_64 host
#   (`docker run --privileged --rm tonistiigi/binfmt --install all` once, then
#   `docker buildx build --platform linux/arm64 ...`). QEMU is build-time only;
#   the image runs natively on aarch64. xformers has no cu128 aarch64 wheel, so
#   arm64 falls back to Unsloth's SDPA (~5-10% slower, functionally complete).
#
# Build host needs Docker buildkit + buildx, and QEMU binfmt for arm64-on-x86_64;
# nvidia-container-toolkit only for test-time `--gpus all`. No GPU at build time.
# -----------------------------------------------------------------------------

ARG CUDA_VERSION=12.8.1
ARG UBUNTU_VERSION=24.04
ARG PYTHON_VERSION=3.12

# Stage 1: builder -- toolkit + dev headers, builds any source extensions.
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu${UBUNTU_VERSION} AS builder

# TARGETARCH (buildx: amd64/arm64) selects the unsloth extras matching the
# wheels available for the platform (xformers aarch64 gap -- see header).
ARG TARGETARCH
ARG PYTHON_VERSION
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Cross-compile for every current NVIDIA arch (developer.nvidia.com/cuda/gpus):
    #   sm_75 Turing (T4, RTX 20xx) | sm_80 A100/A30 | sm_86 A40/RTX 30xx
    #   sm_89 Ada (L4/L40/RTX 40xx) | sm_90 Hopper (H100/H200/GH200)
    #   sm_100 Blackwell DC (B100/B200/GB200) | sm_120 Blackwell (RTX 50xx, RTX PRO 6000)
    # sm_103 (B300/GB300) and sm_121 (GB10) omitted: CUDA 12.8 nvcc can't compile
    # them; sm_100/sm_120 SASS covers them via forward-compat. +PTX lets future
    # revisions JIT. Same list on both arches.
    TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;10.0;12.0+PTX" \
    MAX_JOBS=4 \
    CUDA_HOME=/usr/local/cuda \
    # Build-host-independence guards: the build must NEVER introspect a GPU so all
    # hosts yield byte-identical images.
    # 1) no JIT-compiled sm_NNN blob into unsloth_compiled_cache/ at import.
    UNSLOTH_COMPILE_DISABLE=1 \
    UNSLOTH_COMPILE_OVERWRITE=0 \
    # 2) don't probe torch.cuda.is_available() at setup (would silently skip wheels).
    UNSLOTH_DISABLE_GPU_PROBE=1 \
    # 3) empty CUDA_VISIBLE_DEVICES so stray torch.cuda calls see no devices
    #    (re-enabled at runtime via `docker run --gpus all`).
    CUDA_VISIBLE_DEVICES=""

RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common ca-certificates curl git build-essential \
        ninja-build cmake pkg-config \
    && for i in 1 2 3 4 5; do add-apt-repository -y ppa:deadsnakes/ppa && break; \
         [ "$i" = 5 ] && exit 1; echo "add-apt-repository failed (attempt $i), retrying in 30s"; sleep 30; done \
    && apt-get update && apt-get install -y --no-install-recommends \
        python${PYTHON_VERSION} python${PYTHON_VERSION}-venv python${PYTHON_VERSION}-dev \
    && ln -sf /usr/bin/python${PYTHON_VERSION} /usr/local/bin/python \
    && ln -sf /usr/bin/python${PYTHON_VERSION} /usr/local/bin/python3 \
    && rm -rf /var/lib/apt/lists/*

# Isolated prefix; never touch the system Python (PEP 668 externally-managed).
# The venv bootstraps pip via ensurepip and gets uv a few lines below.
ENV VENV=/opt/unsloth-venv
RUN python -m venv ${VENV} && ${VENV}/bin/pip install -U "pip>=26.2.2" wheel setuptools "certifi>=2026.10.19"

# Unified install: torch + triton + bitsandbytes + unsloth + unsloth_zoo in a
# SINGLE uv pass. Mandatory -- splitting it lets bnb's transitive `cuda-toolkit`
# silently upgrade torch to 2.12.0+cu130, breaking the pinned cu128 xformers wheel.
#
# Flags:
#   --index-strategy unsafe-best-match: the PyTorch index serves an old
#     requests==2.28.1 conflicting with datasets>=2.32.2; both indexes are equally
#     trusted, so override uv's first-wins.
#   --extra-index-url .../cu128: torch +cu128 wheels + the xformers/cu128 URLs.
#
# Plain `huggingface` extra + explicit xformers pin (amd64): the cu128 extras on
# main stop at torch2100, conflicting with the torch 2.11.0 held below. Pinning
# xformers==0.0.35 (untied to torch) keeps this self-contained; arm64 stays
# xformers-less (no cu128 aarch64 wheel).
#
# No flash-attn: FA3 is hard-refused on Blackwell (Dao-AILab/flash-attention#1810);
# FA2 has no cu128+torch2.11+cp312 wheel and Unsloth falls back to xformers/SDPA.
# Ampere/Ada/Hopper users can `pip install flash-attn` at deploy time.
ARG UNSLOTH_REF=main
ARG UNSLOTH_ZOO_REF=main
# uv pinned exactly (same as Dockerfile.rocm): a new uv value flag fails the shim selfcheck.
RUN set -eux \
 && case "${TARGETARCH:-amd64}" in \
        amd64) UNSLOTH_EXTRA="huggingface"; XFORMERS_PIN="xformers==0.0.35" ;; \
        arm64) UNSLOTH_EXTRA="huggingface"; XFORMERS_PIN="" ;; \
        *)     echo "ERROR: unsupported TARGETARCH=${TARGETARCH}" >&2; exit 1 ;; \
    esac \
 && echo ">> TARGETARCH=${TARGETARCH:-amd64}, unsloth extra=[${UNSLOTH_EXTRA}], xformers=[${XFORMERS_PIN}]" \
 && ${VENV}/bin/pip install "uv==0.13.17" \
 && ${VENV}/bin/uv pip install \
        --python ${VENV}/bin/python \
        --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        "torch==2.11.0" "torchvision==0.26.0" "torchaudio==2.11.0" \
        ${XFORMERS_PIN} \
        "triton>=3.6.0" \
        "bitsandbytes>=0.49.2,!=0.46.0,!=0.48.0" \
        "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo@${UNSLOTH_ZOO_REF}" \
        "unsloth[${UNSLOTH_EXTRA}] @ git+https://github.com/unslothai/unsloth@${UNSLOTH_REF}" \
        `# structlog is a studio backend dep, not an unsloth[huggingface] dep,` \
        `# but unsloth_cli's train / export / chat / list-checkpoints all import` \
        `# studio.backend.core.*, so without it every one of them dies on` \
        `# ModuleNotFoundError. The last builder stage imports it as a guard.` \
        "timm>=1.0.11" "addict" "structlog"

# vLLM: required by Unsloth's GRPO path (fast_inference=True). A SECOND uv pass so
# torch 2.11.0 settles first; with torch held, uv picks the newest compatible vLLM
# (0.20+ pins torch 2.11.0). PyPI ships x86_64 + aarch64 wheels since 0.17. amd64
# failures abort, arm64 is fail-soft (aarch64 kernels validated on Spark, not CI).
# https://docs.vllm.ai/en/latest/getting_started/installation/gpu/
# https://wheels.vllm.ai/nightly
#
# vLLM is pinned exactly, like uv: an unpinned `vllm` silently moves the image
# whenever a release lands, and every vLLM release narrows the transformers range
# the sidecars below are verified against. 0.26.0 (2026-07-25) is the newest
# release whose torch pin is 2.11.0 (0.27.0 pins torch 2.13.0), so it is also what
# the unpinned resolve picked on every build since. Bump it on purpose, together
# with the torch pin above, and check the sidecar verification log on that build.
ARG INSTALL_VLLM=auto
ARG VLLM_VERSION=0.26.0
RUN set -eux \
 && WANT_VLLM=0 \
 && case "${INSTALL_VLLM}" in \
        auto|1|true|yes) WANT_VLLM=1 ;; \
        0|false|no) WANT_VLLM=0 ;; \
        *) echo "ERROR: invalid INSTALL_VLLM=${INSTALL_VLLM}" >&2; exit 1 ;; \
    esac \
 && if [ "${WANT_VLLM}" = "1" ]; then \
        echo ">> installing vLLM (TARGETARCH=${TARGETARCH:-amd64})"; \
        # Explicit && chain, not `set -e` -- POSIX shells disable errexit inside a
        # condition context (verified on dash), masking install failures.
        # 1: uv resolves vLLM's deps with torch==2.11.0 held (fails loudly if none).
        # 2: vLLM pulls numpy down to 2.2.6 with a broken numpy.testing that breaks
        #    `import unsloth`; upgrade numpy back to a self-consistent release.
        # 3: vLLM pins numba 0.61.2 (refuses numpy>=2.3); lift numba to one
        #    supporting numpy 2.4 (0.65 imports cleanly, vllm still imports).
        { ${VENV}/bin/uv pip install \
            --python ${VENV}/bin/python \
            --pre \
            --index-strategy unsafe-best-match \
            --extra-index-url https://wheels.vllm.ai/nightly \
            --extra-index-url https://download.pytorch.org/whl/cu128 \
            "torch==2.11.0" \
            "vllm==${VLLM_VERSION}" \
       && ${VENV}/bin/uv pip install \
            --python ${VENV}/bin/python \
            --upgrade "numpy>=2.4" \
       && ${VENV}/bin/uv pip install \
            --python ${VENV}/bin/python \
            --upgrade "numba>=0.62" \
       && ${VENV}/bin/python -c "import vllm; print('vllm', vllm.__version__)" \
       && ${VENV}/bin/python -c "import numpy.testing, numpy; print('numpy', numpy.__version__, 'testing ok')" \
       && ${VENV}/bin/python -c "import numba; print('numba', numba.__version__, 'imports ok')" \
        # flashinfer-jit-cache: precompiled cubins so flashinfer ops skip the JIT
        # path (standalone `vllm serve` dies there for fmha_gen on sm_100a). ~1.5 GB.
        # The version MUST equal the flashinfer-python vLLM resolved: flashinfer
        # raises at import when the two disagree, which takes the vLLM EngineCore
        # down with it and breaks Unsloth's GRPO fast_inference path. So read the
        # resolved version instead of pinning a literal that drifts.
       && FI_VER="$(${VENV}/bin/python -c 'from importlib.metadata import version; print(version("flashinfer-python"))')" \
       && echo ">> flashinfer-python ${FI_VER}, matching flashinfer-jit-cache" \
       && { ${VENV}/bin/uv pip install \
            --python ${VENV}/bin/python \
            --index-url https://flashinfer.ai/whl/cu128 \
            "flashinfer-jit-cache==${FI_VER}" \
         || echo ">> flashinfer-jit-cache ${FI_VER} unavailable for ${TARGETARCH:-amd64}; vllm serve may require nvcc for uncached ops"; } \
        # Whatever happened above, flashinfer has to import: a version mismatch
        # here is silent until the first vLLM engine start.
       && ${VENV}/bin/python -c \
            "import flashinfer; print('OK: flashinfer', flashinfer.__version__, 'imports')" \
       && echo ">> vLLM installed (numpy + numba re-upgraded post-vllm)"; \
        } || { \
            if [ "${TARGETARCH:-amd64}" != "amd64" ]; then \
                echo ">> vLLM skipped on ${TARGETARCH}: install or import check failed (fail-soft on non-amd64)"; \
                # A partial install must not poison the base stack: drop vllm and
                # restore the numpy/numba floor it may have moved. arm64 staging CI
                # re-verifies `import unsloth` after this.
                ${VENV}/bin/uv pip uninstall --python ${VENV}/bin/python vllm || true; \
                ${VENV}/bin/uv pip install --python ${VENV}/bin/python \
                    --upgrade "numpy>=2.4" "numba>=0.62"; \
                ${VENV}/bin/python -c "import numpy.testing, numba; print('numpy/numba restored')"; \
            else \
                echo "ERROR: vLLM install failed on amd64" >&2; exit 1; \
            fi; \
        }; \
    else \
        echo ">> vLLM skipped (INSTALL_VLLM=${INSTALL_VLLM}, TARGETARCH=${TARGETARCH:-amd64})"; \
    fi

# JupyterLab so the image runs unslothai/notebooks out of the box:
#   docker run --gpus all -p 8888:8888 unsloth/unsloth \
#       jupyter lab --ip 0.0.0.0 --port 8888 --allow-root --no-browser
# Separate pass AFTER the torch pin: pure-Python, never names torch, so uv can't
# disturb the cu128 pin set. Declared by notebook install cells, so bake them:
#   matplotlib   plotting; some trust_remote_code files import it (DeepSeek-OCR)
#   soundfile    TTS audio read/write (bundles libsndfile)
#   evaluate+jiwer  Whisper WER metric
#   tensorboard  default TrainingArguments report_to backend
#   langid       DeepSeek-R1 GRPO reward language-id check
#   easydict     some vision trust_remote_code modeling files
#   protobuf     slow->fast tokenizer conversion for sentencepiece
#   omegaconf    TTS + NeMo-Gym RL notebook configs
#   einx         TTS codec tensor-rearrange (Llasa/Oute/Spark)
#   librosa      Whisper audio features (pulls numba, already pinned >=0.65)
#   ftfy         Oute TTS text normalisation
# decord is separate below (no aarch64 wheel). Pinned (==) for reproducible
# rebuilds. The resolve must NOT move torch/numpy/numba (asserted below).
RUN ${VENV}/bin/uv pip install \
        --python ${VENV}/bin/python \
        "jupyterlab==4.6.4" "notebook==7.6.3" "ipywidgets==8.1.8" "matplotlib==3.11.0" \
        "soundfile==0.14.0" "evaluate==0.4.6" "jiwer==4.0.0" "tensorboard==2.20.0" \
        "langid==1.1.6" "easydict==1.13" "protobuf==6.33.6" \
        "omegaconf==2.3.1" "einx==0.4.3" "librosa==0.11.0" "ftfy==6.3.1" \
 && ${VENV}/bin/python -c "import torch, numpy, numba; from packaging.version import Version; assert torch.__version__.startswith('2.11.0'), torch.__version__; assert Version(numpy.__version__) >= Version('2.3'), numpy.__version__; assert Version(numba.__version__) >= Version('0.65'), numba.__version__; print('notebook-deps pins OK:', torch.__version__, numpy.__version__, numba.__version__)"

# decord (ERNIE-VL video decode) has wheels only for x86_64. Installed alone:
# HARD on amd64 (a missing wheel is a real regression), fail-soft elsewhere.
RUN if [ "${TARGETARCH:-amd64}" = "amd64" ]; then \
        ${VENV}/bin/uv pip install --python ${VENV}/bin/python "decord==0.6.0"; \
    else \
        ${VENV}/bin/uv pip install --python ${VENV}/bin/python "decord==0.6.0" \
        || echo ">> decord skipped (no matching wheel for ${TARGETARCH:-}); ERNIE-VL video decode unavailable"; \
    fi

# Audio decode out of the box (torchcodec). Three traps: (1) torchcodec 0.11 must
# pair with torch 2.11; (2) the wheel must come from cu128, not the PyPI cu13
# default; (3) its libs dlopen venv torch/NVIDIA libs registered via ld.so.conf.d
# in the runtime stage. Fail-soft on arches without a matching wheel.
RUN set -eux \
 && { ${VENV}/bin/uv pip install \
        --python ${VENV}/bin/python \
        --index-url https://download.pytorch.org/whl/cu128 \
        "torchcodec==0.11.0" \
   && ${VENV}/bin/uv pip install --python ${VENV}/bin/python nvidia-npp-cu12; } \
 || echo ">> torchcodec bake skipped (no matching wheel for ${TARGETARCH:-amd64})"

# transformers SIDECARS for per-notebook version activation (see
# unsloth_nb_compat.py). Each sidecar is transformers==X + matched
# huggingface_hub/tokenizers/safetensors, --no-deps into its own --target under
# ${VENV}/tf-sidecars. Prepending one to sys.path swaps transformers without
# touching the cu128 base. Candidate versions mirror Studio's tiers (4.57.6 +
# 5.3.0/5.5.0/5.10.2). Fail-soft per arch/wheel.
#
# Every candidate is then VERIFIED against the baked vLLM and dropped if it does
# not survive, because vLLM is version-locked to transformers and a sidecar it
# cannot import does not give the notebook an older transformers -- it gives it
# an ImportError at `import unsloth`, before the first model cell. Measured on
# this image (vLLM 0.26.0): 4.57.6 raises "Support for Transformers v4 ... was
# removed in vLLM v0.24.0" and 5.3.0 raises "cannot import name
# 'ALLOWED_LAYER_TYPES'", between them breaking 254 of the 433 shipped notebooks,
# whose transformers pins select exactly those two. 5.5.0 and 5.10.2 pass.
#
# vllm.transformers_utils.config is the gate because it is the vLLM module that
# reads the transformers API, it reproduces BOTH failures, and it imports without
# a GPU (the build host has none, so `import unsloth` cannot be used here).
# Each sidecar also carries its own `kernels` (hub kernels), resolved through the
# transformers kernels extra (`hub-kernels` on 4.x) so it is the release that
# transformers version was built against. The base stack's kernels follows the base
# transformers (5.25+ requires kernels>=0.19.1), and kernels>=0.15 refuses a
# LayerRepository without a revision or version, which the module-level kernel
# mapping of transformers <=5.12 builds: under the base kernels every sidecar from
# 5.3.0 to 5.12.x dies at `import transformers` with "ValueError: Either a revision
# or a version must be specified.", which is how 5.5.0 and 5.10.2 were dropped
# and the build died once the base transformers moved to 5.27.1 (#24582). Without
# vLLM the same import of transformers' hub_kernels module is the gate.
#
# Deriving the kept set instead of hardcoding it means a later vLLM bump that
# widens or narrows the supported range re-tunes the image by itself. The lowest
# survivor is recorded as the selection FLOOR read by unsloth_nb_compat.
RUN set -eux \
 && if ${VENV}/bin/python -c "import vllm" >/dev/null 2>&1; then HAVE_VLLM=1; else HAVE_VLLM=0; fi \
 && if [ "$HAVE_VLLM" = "1" ]; then CHECK="import vllm.transformers_utils.config"; \
    else CHECK="import transformers.integrations.hub_kernels"; fi \
 && echo ">> sidecar verification: baked vLLM importable=${HAVE_VLLM}, gate: ${CHECK}" \
 && KEPT="" \
 && for TFV in 4.57.6 5.3.0 5.5.0 5.10.2; do \
        SCRATCH="$(mktemp -d)"; \
        if ! ${VENV}/bin/uv pip install --python ${VENV}/bin/python \
                --target "$SCRATCH" "transformers[kernels,hub-kernels]==${TFV}" >/dev/null 2>&1; then \
            echo ">> sidecar resolve failed for ${TFV}; skipping"; rm -rf "$SCRATCH"; continue; \
        fi; \
        pin() { ls -d "$SCRATCH/$1"-*.dist-info 2>/dev/null \
            | sed -E "s@.*/$1-([0-9][0-9A-Za-z.]*)\.dist-info@\1@" | head -1; }; \
        HFV="$(pin huggingface_hub)"; TKV="$(pin tokenizers)"; SFV="$(pin safetensors)"; KNV="$(pin kernels)"; \
        rm -rf "$SCRATCH"; \
        DEST="${VENV}/tf-sidecars/t_$(echo "${TFV}" | tr . _)"; \
        ${VENV}/bin/uv pip install --python ${VENV}/bin/python --target "$DEST" --no-deps \
            "transformers==${TFV}" \
            ${HFV:+"huggingface_hub==${HFV}"} \
            ${TKV:+"tokenizers==${TKV}"} \
            ${SFV:+"safetensors==${SFV}"} \
            ${KNV:+"kernels==${KNV}"}; \
        if ! PYTHONPATH="$DEST" ${VENV}/bin/python -c "${CHECK}" >/dev/null 2>&1; then \
            echo ">> sidecar transformers==${TFV} DROPPED -- '${CHECK}' fails under it:"; \
            PYTHONPATH="$DEST" ${VENV}/bin/python -c "${CHECK}" 2>&1 | tail -2 || true; \
            rm -rf "$DEST"; \
            continue; \
        fi; \
        KEPT="${KEPT} ${TFV}"; \
        echo ">> sidecar transformers==${TFV} kept (hf_hub=${HFV} tokenizers=${TKV} safetensors=${SFV} kernels=${KNV})"; \
    done \
 && if [ -z "$KEPT" ]; then \
        echo ">> FATAL: no transformers sidecar survived vLLM verification"; exit 1; \
    fi \
 && if [ "$HAVE_VLLM" = "1" ]; then \
        printf '%s\n' $KEPT | sort -V | head -1 > ${VENV}/tf-sidecars/.vllm_min_transformers; \
    fi \
 && echo ">> sidecars kept:${KEPT} floor=$(cat ${VENV}/tf-sidecars/.vllm_min_transformers 2>/dev/null || echo '(none)')" \
 && { du -sh ${VENV}/tf-sidecars || true; }

# Informational pin record (NOT byte-reproducible: pip freeze omits wheel hashes
# and unsloth/vllm --pre float from VCS/nightly).
RUN ${VENV}/bin/pip freeze --exclude-editable > ${VENV}/requirements.lock.txt \
 && head -50 ${VENV}/requirements.lock.txt

# Strip pip cache & __pycache__ to shrink the runtime layer. The `-name tests`
# strip excludes numpy's tests dirs (numpy 2.4 needs numpy/_core/tests/ or
# `import numpy` breaks). Other verified-safe cuts:
#   * npp: torchcodec dlopens only libnppicc + libnppc; drop the rest (~388MB).
#   * static .a archives (~143MB): link-time only.
#   * nvshmem device .bc (~30MB): device-relink only; host .so kept.
# Do NOT strip headers (torch/include): causal-conv1d / mamba-ssm build against
# them at notebook time with --no-build-isolation.
RUN set -eux \
 && find ${VENV} -depth -type d -name __pycache__ -exec rm -rf {} + \
 && find ${VENV} -depth -type d -name tests \
        ! -path "*numpy/_core/tests*" \
        ! -path "*numpy/tests*" \
        ! -path "*numpy/ma/tests*" \
        -exec rm -rf {} + \
 && rm -rf /root/.cache/pip /root/.cache/uv \
 && SP=${VENV}/lib/python${PYTHON_VERSION}/site-packages \
 && if [ -d "$SP/nvidia/npp/lib" ]; then \
        find "$SP/nvidia/npp/lib" -maxdepth 1 -name 'libnpp*.so.*' \
            ! -name 'libnppicc.so.*' ! -name 'libnppc.so.*' -delete; \
    fi \
 && find ${VENV} -name '*.a' -delete \
 && rm -f "$SP"/nvidia/nvshmem/lib/libnvshmem_device.bc \
    # Cap workers because Python 3.12 sizes the default pool from host CPUs.
 && { ${VENV}/bin/python -m compileall -q -j 4 --invalidation-mode checked-hash -x '/tests/' ${VENV} \
      || echo ">> compileall: bytecode precompilation was incomplete"; } \
 && echo "venv size after prune:" && du -sh ${VENV}

# Build-time verification.
# (1) arch-list check uses the RAW C++ accessor: torch.cuda.get_arch_list()
#     returns [] with no GPU visible (CUDA_VISIBLE_DEVICES is empty here).
# (2) required packages verified via metadata only -- we do NOT import unsloth/
#     unsloth_zoo (their __init__ needs a real CUDA device). Import correctness is
#     exercised at deploy time by smoke_test.py with --gpus all.
RUN TARGETARCH="${TARGETARCH:-amd64}" ${VENV}/bin/python - <<'PY'
import os, platform
target = os.environ.get("TARGETARCH", "amd64")
mach   = platform.machine()
print(f"build target: TARGETARCH={target} platform.machine()={mach}")

import torch
arches = torch._C._cuda_getArchFlags().split()
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("arches:", arches)
assert torch.__version__.startswith("2.11.0"), f"torch silently moved: {torch.__version__}"
assert "+cu128" in torch.__version__, f"cu build silently changed: {torch.__version__}"
assert "sm_100" in arches, f"sm_100 (B200/GB200) missing: {arches}"
# cu128 wheels ship sm_120 native SASS on both amd64 and aarch64. On arm64 DGX
# Spark (sm_121) runs it via forward-compat; sm_121 is never in a cu128 wheel.
assert "sm_120" in arches, f"sm_120 missing: {arches}"
print(f"OK: torch 2.11.0+cu128 with sm_100 + sm_120 native SASS intact ({target})")

from importlib.metadata import version, PackageNotFoundError
# xformers is amd64-only (aarch64 wheel gap -- see header).
REQUIRED = ["torch", "triton", "bitsandbytes", "unsloth",
            "unsloth_zoo", "transformers", "trl", "peft", "accelerate"]
if target == "amd64":
    REQUIRED.insert(2, "xformers")
missing = []
for pkg in REQUIRED:
    try:
        v = version(pkg.replace("_", "-"))
        print(f"  {pkg:14s} {v}")
    except PackageNotFoundError:
        missing.append(pkg)
if missing:
    raise SystemExit(f"FAIL: missing wheels: {missing}")
print("OK: all required wheels present")

# Lightweight imports: these init without touching CUDA, unlike unsloth.
import importlib
LIGHT_IMPORTS = ["bitsandbytes", "triton"]
if target == "amd64":
    LIGHT_IMPORTS.insert(0, "xformers")
for pkg in LIGHT_IMPORTS:
    importlib.import_module(pkg)
print(f"OK: {' + '.join(LIGHT_IMPORTS)} import cleanly on no-GPU host")

# Guard for the studio.backend.core.* closure the unsloth CLI needs (structlog,
# plus starlette via the logging handlers). Runs last in the builder, after vLLM,
# because that is what pulls starlette in.
from studio.backend.core.export import ExportBackend  # noqa: F401
print("OK: the unsloth CLI can reach the studio export backend")
PY

# Stage 2: runtime -- slim, no nvcc, no cuDNN/cuBLAS layers.
# The "-base-" variant drops ~2.7 GB of system CUDA libs we never load: torch
# wheels bake their own cuDNN/cuBLAS into torch/lib/ and resolve via RPATH. The
# base still provides nvidia-smi + libcuda stubs + libnvidia-ml.
FROM nvidia/cuda:${CUDA_VERSION}-base-ubuntu${UBUNTU_VERSION} AS runtime

# The base manifest is multi-arch; buildx picks the right one for
# TARGETPLATFORM at this FROM line, no conditional needed.
ARG TARGETARCH
ARG PYTHON_VERSION
ARG CUDA_VERSION
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/unsloth-venv/bin:${PATH} \
    HF_HOME=/workspace/.cache/huggingface \
    TRITON_CACHE_DIR=/workspace/.cache/triton \
    # Keep the arch list at runtime so an in-container source build gets the same
    # SASS coverage as the builder (10.3 omitted; cu12.8 can't emit it).
    TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;10.0;12.0+PTX"

# The base's cuda>=12.8 makes `--gpus` refuse GeForce / RTX hosts below driver 570; entrypoint.sh select_cuda_driver
# runs them on the host driver. Floor 12.4: llama.cpp's compressed fatbins fail below it (#12842). Base 470/535 clauses kept.
ENV NVIDIA_REQUIRE_CUDA="cuda>=12.4 brand=unknown,driver>=470,driver<471 brand=grid,driver>=470,driver<471 brand=tesla,driver>=470,driver<471 brand=nvidia,driver>=470,driver<471 brand=quadro,driver>=470,driver<471 brand=quadrortx,driver>=470,driver<471 brand=nvidiartx,driver>=470,driver<471 brand=vapps,driver>=470,driver<471 brand=vpc,driver>=470,driver<471 brand=vcs,driver>=470,driver<471 brand=vws,driver>=470,driver<471 brand=cloudgaming,driver>=470,driver<471 brand=unknown,driver>=535,driver<536 brand=grid,driver>=535,driver<536 brand=tesla,driver>=535,driver<536 brand=nvidia,driver>=535,driver<536 brand=quadro,driver>=535,driver<536 brand=quadrortx,driver>=535,driver<536 brand=nvidiartx,driver>=535,driver<536 brand=vapps,driver>=535,driver<536 brand=vpc,driver>=535,driver<536 brand=vcs,driver>=535,driver<536 brand=vws,driver>=535,driver<536 brand=cloudgaming,driver>=535,driver<536"

# System packages needed by the notebooks:
#   zstd    Ollama installer (`curl ollama.com/install.sh | sh`) extracts a zstd tarball
#   ffmpeg  torchcodec dlopens system FFmpeg libs (not bundled in the wheel)
#   wget    notebooks fetch assets with `!wget URL`
#   ninja-build  flashinfer cpp_ext JIT shells out to ninja
#   cuda-nvcc + cudart-dev  flashinfer JIT-compiles CUDA kernels via nvcc for
#                ops with no cached cubin, absent from the -base image
RUN CUDA_PKG="$(echo "${CUDA_VERSION}" | awk -F. '{print $1"-"$2}')" \
    && apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common ca-certificates curl wget git libgomp1 \
        gcc g++ zstd ffmpeg ninja-build \
        "cuda-nvcc-${CUDA_PKG}" "cuda-cudart-dev-${CUDA_PKG}" \
    && for i in 1 2 3 4 5; do add-apt-repository -y ppa:deadsnakes/ppa && break; \
         [ "$i" = 5 ] && exit 1; echo "add-apt-repository failed (attempt $i), retrying in 30s"; sleep 30; done \
    && apt-get update && apt-get install -y --no-install-recommends \
        python${PYTHON_VERSION} python${PYTHON_VERSION}-venv python${PYTHON_VERSION}-dev \
    && ln -sf /usr/bin/python${PYTHON_VERSION} /usr/local/bin/python \
    && ln -sf /usr/bin/python${PYTHON_VERSION} /usr/local/bin/python3 \
    && test -x /usr/local/cuda/bin/nvcc \
    && rm -rf /var/lib/apt/lists/*
# gcc + g++ + python3.12-dev in runtime: Triton's nvidia backend compiles a C
# extension (CudaUtils) on first GPU access; without a compiler + headers the
# first forward pass dies with "Failed to find C compiler". ~250MB.

COPY --from=builder /opt/unsloth-venv /opt/unsloth-venv

# Blackwell JIT fix for sm_103 (amd64) and sm_121 (arm64) -- the cu12.8 JIT gap.
# Two JIT paths need the cu13 override:
#   (1) torch's bundled libnvrtc.so.12 errors on sm_103/sm_121. Fix: stage a cu13
#       NVRTC alias beside the cu12.8 default.
#   (2) Triton's bundled ptxas (12.8) rejects sm_103, downgrades sm_121 to sm_80
#       (triton-lang/triton#8335). Fix: cu13 ptxas via TRITON_PTXAS_PATH.
# Both cu13 tools are CPU-side compilers, but their cubin needs a >=580 driver to
# LOAD, so neither is a global default (would break 570-579 drivers).
# select_cuda_jit_tools in entrypoint.sh activates them per device, only for
# sm_103/sm_121 (>=580 drivers). Both arches carry the ~400 MB.
RUN set -eux; \
        # The base already configures the CUDA apt repo with its own Signed-By
        # keyring; a second cuda-keyring would make apt-get update refuse the repo.
        # The base repo serves 13.x too, so install cu13 packages directly.
        apt-get update; \
        apt-get install -y --no-install-recommends \
            cuda-nvrtc-13-0 \
            cuda-nvcc-13-0; \
        # cu13's postinst flips /usr/local/cuda to cuda-13.0; pin it back (cpp
        # builds resolve /usr/local/cuda/bin/nvcc, and cu13 cubins need driver
        # >= 580 while this image supports 570+). The cu13 tools stay reachable by
        # absolute path; --set also stops later apt ops flipping it again.
        update-alternatives --set cuda /usr/local/cuda-12.8; \
        rm -rf /var/lib/apt/lists/*; \
        # (1) NVRTC staging: keep the wheel's cu12.8 lib as .cu128.orig, point
        #     libnvrtc.so.12 at it, stage .cu13 -> the cu13 lib;
        #     select_cuda_jit_tools retargets the symlink only on sm_103/sm_121.
        NVRTC_DIR=/opt/unsloth-venv/lib/python${PYTHON_VERSION}/site-packages/nvidia/cuda_nvrtc/lib; \
        if [ -f "${NVRTC_DIR}/libnvrtc.so.12" ] && [ ! -L "${NVRTC_DIR}/libnvrtc.so.12" ]; then \
            mv "${NVRTC_DIR}/libnvrtc.so.12" "${NVRTC_DIR}/libnvrtc.so.12.cu128.orig"; \
            ln -s libnvrtc.so.12.cu128.orig "${NVRTC_DIR}/libnvrtc.so.12"; \
            ln -s /usr/local/cuda-13.0/lib64/libnvrtc.so.13 "${NVRTC_DIR}/libnvrtc.so.12.cu13"; \
        fi
# (2) ptxas: the cu13 nvcc package above provides it; TRITON_PTXAS_PATH is set
# per device at boot (select_cuda_jit_tools) for the same driver-floor reason.

# Register the venv's torch + NVIDIA lib dirs with the loader so torchcodec can
# dlopen them. ld.so.conf.d, NOT LD_LIBRARY_PATH: the cache is consulted after
# DT_RUNPATH, so llama.cpp keeps resolving its own $ORIGIN libs first.
# cublas/lib and cu13/lib are here for llama.cpp's libggml-cuda.so, which links
# against libcublas but does not ship it (see the guard after the fetch below).
RUN set -eux \
 && SP=/opt/unsloth-venv/lib/python${PYTHON_VERSION}/site-packages \
 && printf "%s\n" "$SP/torch/lib" "$SP/nvidia/cuda_nvrtc/lib" \
                  "$SP/nvidia/cuda_runtime/lib" "$SP/nvidia/npp/lib" \
                  "$SP/nvidia/cublas/lib" "$SP/nvidia/cu13/lib" \
        > /etc/ld.so.conf.d/zz-unsloth-venv.conf \
 && ldconfig \
 && { /opt/unsloth-venv/bin/python -c \
        "import torchcodec; print('torchcodec', torchcodec.__version__)" \
   || echo ">> torchcodec unavailable on this arch (audio decode falls back)"; }

# Prebuilt llama.cpp so GGUF export works out of the box; without it the first
# export hits install_llama_cpp()'s prompt + slow source build.
#
# NOT studio/install_llama_prebuilt.py: it selects a bundle for the CURRENT host,
# but the build must never introspect the host, so release + asset are pinned by
# build target instead (see fetch_llama_prebuilt.py).
#
# /opt (not /root) so it survives `docker run --user`. Default "latest" resolves
# the newest release; build.sh pins a concrete tag so the cache busts only on new
# releases. --build-arg LLAMA_PREBUILT_TAG=<tag> for a frozen build.
ARG LLAMA_PREBUILT_TAG=latest
COPY fetch_llama_prebuilt.py /tmp/fetch_llama_prebuilt.py
RUN /opt/unsloth-venv/bin/python /tmp/fetch_llama_prebuilt.py \
        "${LLAMA_PREBUILT_TAG}" "${TARGETARCH:-amd64}" /opt/unsloth/llama.cpp \
 && rm -f /tmp/fetch_llama_prebuilt.py \
 && cat /opt/unsloth/llama.cpp/UNSLOTH_PREBUILT_INFO.json

# libggml-cuda.so is loaded with dlopen (ggml_backend_dl), links against
# libcublas, and does not ship it; the CUDA runtime base only carries libcudart.
# A missing libcublas therefore makes the backend fail to load SILENTLY and
# llama.cpp runs on the CPU: measured 1.6 tok/s instead of 222 tok/s for
# gemma-4-E2B UD-Q4_K_XL on a B200, with `--list-devices` printing nothing.
# torch's wheels already ship libcublas for their own CUDA major (registered
# with the loader above); install the bundle's major when it differs. Then fail
# the build on any dependency that is still unresolved, so a silent CPU fallback
# can never ship again. libcuda.so.1 is exempt: that is the driver stub, injected
# by nvidia-container-toolkit at `docker run --gpus`, never present in the image.
# ldd needs no GPU, so this keeps the build host-independent.
#
# The name is not `nvidia-cublas-cu${major}` at every major: NVIDIA dropped the
# suffix at CUDA 13, where `nvidia-cublas-cu13` is only a 0.0.1 sdist whose build
# backend exits 1 with "use nvidia-cublas instead", failing the BUILD, not the
# install. Neither project spans both majors: the unsuffixed one publishes 13.x
# only, and nvidia-cublas-cu12 has no unsuffixed twin. Pin the major so a future
# CUDA 14 cannot install over a 13 bundle; the unresolved-library check below is
# what proves the right wheel landed.
RUN set -eux \
 && CUDA_SO=/opt/unsloth/llama.cpp/libggml-cuda.so \
 && if [ -f "$CUDA_SO" ]; then \
        want="$(ldd "$CUDA_SO" | sed -n 's/^[[:space:]]*\(libcublas\.so\.[0-9]*\)[[:space:]]*=> not found$/\1/p' | head -n1)"; \
        if [ -n "$want" ]; then \
            major="${want##*.}"; \
            if [ "$major" -ge 13 ]; then \
                pkg="nvidia-cublas==${major}.*"; \
            else \
                pkg="nvidia-cublas-cu${major}"; \
            fi; \
            echo ">> $want missing, installing ${pkg}"; \
            /opt/unsloth-venv/bin/uv pip install --python /opt/unsloth-venv/bin/python \
                "${pkg}"; \
            ldconfig; \
        fi; \
        missing="$(ldd "$CUDA_SO" | grep 'not found' | grep -v 'libcuda\.so\.1 ' || true)"; \
        if [ -n "$missing" ]; then \
            echo "ERROR: llama.cpp CUDA backend has unresolved libraries:"; \
            echo "$missing"; \
            echo "GGUF inference would silently fall back to the CPU."; \
            exit 1; \
        fi; \
        echo "OK: llama.cpp CUDA backend dependencies all resolve"; \
    else \
        echo ">> no libggml-cuda.so in this bundle (CPU-only build)"; \
    fi
ENV UNSLOTH_LLAMA_CPP_PATH=/opt/unsloth/llama.cpp

WORKDIR /workspace
# World-writable so `docker run --user <uid>` (documented non-root use) can
# create notebooks and populate the default caches without a bind mount.
RUN mkdir -p ${HF_HOME} ${TRITON_CACHE_DIR} \
 && chmod -R a+rwX /workspace

# Per-notebook transformers version activation -- run unslothai/notebooks
# UNCHANGED (see unsloth_nb_compat.py). Pieces:
#   * unsloth_nb_compat.py: tier detection + sidecar resolution + IPython hook.
#   * pip/uv shim on a PATH dir AHEAD of the venv bin: makes `!pip install` cells
#     safe + idempotent (keeps the baked stack, records requested transformers).
#   * unsloth_nb_pip_magic.py: re-points `%pip`/`%uv` and `!python -m pip` at the
#     same shim so in-process installs can't bypass PATH.
#   * IPython startup hook: activates the right sidecar before the first model cell.
#   * unsloth-run: headless `unsloth-run <notebook|url>`, the robust driven path.
COPY unsloth_nb_compat.py unsloth_pip_shim.py unsloth_root_shim.py unsloth_nb_pip_magic.py unsloth_ipython_startup.py unsloth_run.py unsloth_sync_notebooks.sh unsloth_nb_content_sig.py unsloth_nb_view.py unsloth_nb_strip_colab.py unsloth_colab_compat.py /opt/unsloth-nb/
RUN set -eux \
 && SP=/opt/unsloth-venv/lib/python${PYTHON_VERSION}/site-packages \
 && cp /opt/unsloth-nb/unsloth_nb_compat.py "$SP/unsloth_nb_compat.py" \
 && cp /opt/unsloth-nb/unsloth_nb_pip_magic.py "$SP/unsloth_nb_pip_magic.py" \
 && cp /opt/unsloth-nb/unsloth_colab_compat.py "$SP/unsloth_colab_compat.py" \
 && chmod +x /opt/unsloth-nb/unsloth_pip_shim.py /opt/unsloth-nb/unsloth_root_shim.py /opt/unsloth-nb/unsloth_run.py /opt/unsloth-nb/unsloth_sync_notebooks.sh /opt/unsloth-nb/unsloth_nb_content_sig.py /opt/unsloth-nb/unsloth_nb_view.py /opt/unsloth-nb/unsloth_nb_strip_colab.py \
 && mkdir -p /opt/unsloth-nb/bin \
 && for t in pip pip3 uv; do ln -sf /opt/unsloth-nb/unsloth_pip_shim.py /opt/unsloth-nb/bin/$t; done \
 && for t in apt apt-get dpkg sudo; do ln -sf /opt/unsloth-nb/unsloth_root_shim.py /opt/unsloth-nb/bin/$t; done \
 && ln -sf /opt/unsloth-nb/unsloth_run.py /usr/local/bin/unsloth-run \
 && ln -sf /opt/unsloth-nb/unsloth_sync_notebooks.sh /usr/local/bin/unsloth-sync-notebooks \
 && ln -sf /opt/unsloth-nb/unsloth_nb_content_sig.py /usr/local/bin/unsloth-nb-content-sig \
 && ln -sf /opt/unsloth-nb/unsloth_nb_view.py /usr/local/bin/unsloth-nb-view \
 && ln -sf /opt/unsloth-nb/unsloth_nb_strip_colab.py /usr/local/bin/unsloth-nb-strip-colab \
 && mkdir -p /opt/unsloth-nb/ipython/profile_default/startup \
 && cp /opt/unsloth-nb/unsloth_ipython_startup.py /opt/unsloth-nb/ipython/profile_default/startup/00-unsloth-nb.py \
 && chmod -R a+rX /opt/unsloth-nb/ipython \
 && chmod 1777 /opt/unsloth-nb/ipython /opt/unsloth-nb/ipython/profile_default \
 && /opt/unsloth-venv/bin/python -c "import sys, glob; sys.path.insert(0, '$SP'); import unsloth_nb_compat, unsloth_colab_compat; print('nb-compat OK; baked sidecars:', sorted(glob.glob('/opt/unsloth-venv/tf-sidecars/t_*')))" \
 && /opt/unsloth-venv/bin/python /opt/unsloth-nb/unsloth_pip_shim.py --unsloth-selfcheck-value-flags
# Shim dir AHEAD of the venv bin so `!pip`/`!uv` resolve to the shim, not the real tool.
ENV PATH=/opt/unsloth-nb/bin:${PATH}
# Load the notebook startup hook for EVERY kernel, any uid: IPYTHONDIR points
# IPython at this shared profile, so it loads under `--user <uid>` too (unlike
# /root/.ipython).
#
# The profile has to be WRITABLE by that uid, which is what the 1777 above is for.
# IPython.paths.get_ipython_dir() discards an IPYTHONDIR it cannot write to and
# silently substitutes tempfile.mkdtemp(), and an empty temp profile has no
# startup/ -- so a root-owned 0755 profile did not merely lose history.sqlite, it
# dropped the hook entirely and every kernel under `--user <uid>` ran with no
# sidecar activation, no %pip/%uv magic and no colab-compat. ProfileDir then also
# creates security/, log/, pid/ and db/ INSIDE profile_default, so making only the
# top dir writable is worse still: the kernel dies on PermissionError. The sticky
# bit keeps the shared hook read-only -- 00-unsloth-nb.py and its startup/ dir stay
# a+rX and no other uid can unlink or rename them.
ENV IPYTHONDIR=/opt/unsloth-nb/ipython

# Pre-clone unslothai/notebooks so JupyterLab opens with them present. Baked as a
# READ-ONLY template (~206MB, .git stripped); on boot the entrypoint copies it to
# /workspace/unsloth-notebooks and best-effort refreshes from GitHub, never
# overwriting a user-touched notebook (see unsloth_sync_notebooks.sh).
#
# UNSLOTH_NOTEBOOKS_REF pins ONE commit/branch/tag so a multi-arch publish bakes
# identical templates into both legs; default "main" tracks the tip.
ARG UNSLOTH_NOTEBOOKS_REF=main
RUN set -eux \
 && git init -q /opt/unsloth-notebooks \
 && git -C /opt/unsloth-notebooks remote add origin https://github.com/unslothai/notebooks \
 && git -C /opt/unsloth-notebooks fetch -q --depth 1 origin "${UNSLOTH_NOTEBOOKS_REF}" \
 && git -C /opt/unsloth-notebooks checkout -q FETCH_HEAD \
 && git -C /opt/unsloth-notebooks rev-parse HEAD > /opt/unsloth-notebooks/.unsloth_template_commit \
 && rm -rf /opt/unsloth-notebooks/.git \
 && du -sh /opt/unsloth-notebooks

# Mount a volume on /workspace to persist the notebooks and caches.
EXPOSE 8888

COPY smoke_test.py /workspace/smoke_test.py
COPY entrypoint.sh /usr/local/bin/unsloth-entrypoint
RUN chmod +x /usr/local/bin/unsloth-entrypoint

# Fast GPU pre-flight checks before user code, each with an actionable error (see
# entrypoint.sh). Bypass for offline tooling: docker run -e UNSLOTH_SKIP_GPU_CHECK=1
ENTRYPOINT ["/usr/local/bin/unsloth-entrypoint"]

# Override examples:
#   docker run --gpus all unsloth/unsloth:latest python /workspace/smoke_test.py
#   docker run --gpus all -it unsloth/unsloth:latest bash
CMD ["python"]
