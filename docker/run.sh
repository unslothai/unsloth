#!/usr/bin/env bash
# Convenience wrapper for `docker run unsloth/unsloth`. Sets the easily-forgotten
# flags behind the most confusing failures:
#   --gpus all           attach a GPU (entrypoint refuses to start without one)
#   --ipc=host           ample /dev/shm; the default 64MB crashes DataLoader workers
#   --ulimit memlock=-1  unlimited pinned memory (else multi-GPU training stalls)
#   --ulimit stack=64MB  larger libtorch thread stack (some kernels OOM the 8MB default)
# Plus mounts the host HF + Triton caches so downloads and kernels persist, and the
# LM Studio, Ollama and Hermes model folders it finds, read-only, so Studio lists them.
#
# With no command the image's own CMD runs, which on unsloth/unsloth:latest is the
# Studio (8000) + JupyterLab (8888) launcher, not a REPL. $PWD is at /workspace/host.
#   bash docker/run.sh                                  # start Studio + JupyterLab
#   bash docker/run.sh bash                             # shell in the container
#   bash docker/run.sh python /workspace/host/train.py  # run your training script
#   bash docker/run.sh unsloth-run <notebook URL>       # notebook and saves stay in $PWD
#   UNSLOTH_PORTS="-p 8000:8000 -p 8888:8888" bash docker/run.sh   # publish the ports
#
# JupyterLab on the lean core image (unsloth/unsloth:core):
#   UNSLOTH_PORTS="-p 8888:8888" UNSLOTH_IMAGE=unsloth/unsloth:core \
#       bash docker/run.sh jupyter lab --ip 0.0.0.0 --port 8888 --allow-root
# CPU-only hosts: no --gpus and UNSLOTH_ALLOW_CPU=1. No training, but Studio chat,
# Jupyter and GGUF tooling work:
#   UNSLOTH_GPUS=none UNSLOTH_ALLOW_CPU=1 \
#       UNSLOTH_PORTS="-p 8000:8000 -p 8888:8888" bash docker/run.sh
#
# AMD hosts: a leading --rocm (or UNSLOTH_ROCM=1) runs the ROCm image and passes
# the AMD device nodes instead of --gpus, which is NVIDIA-only.
#   UNSLOTH_WORKSPACE_VOLUME= bash docker/run.sh --rocm python /workspace/smoke_test_rocm.py
# (no /workspace volume: it would keep the first image's copy of the smoke test)
#
# Overridable env:
#   UNSLOTH_IMAGE=unsloth/unsloth:latest    image and tag to pull/run
#   UNSLOTH_GPUS=all                        "all" | "0" | "0,1" | "none"
#   UNSLOTH_ALLOW_CPU=                      set to 1 to allow GPU-less runs
#   UNSLOTH_PORTS=                          extra -p publish flags
#   HF_HOME=$XDG_CACHE_HOME/huggingface     host HF cache dir to mount (XDG default ~/.cache)
#   HF_HUB_CACHE=$HF_HOME/hub               host HF hub cache dir to mount
#   TRITON_CACHE_DIR=...unsloth-triton      host Triton cache dir to mount
#   UNSLOTH_WORKDIR=$PWD                    host dir mounted at /workspace/host
#   UNSLOTH_LMSTUDIO_DIR=<detected>         host LM Studio models dir, "none" to skip
#   UNSLOTH_OLLAMA_DIR=<detected>           host Ollama models dir, "none" to skip
#   UNSLOTH_HERMES_DIR=<detected>           host Hermes models dir, "none" to skip
#   UNSLOTH_MODELS_DIR=                     host dir of GGUFs/model folders for Studio
#   UNSLOTH_RAG_SOURCE_FOLDERS=             JSON array of container folders Studio may link,
#                                           e.g. '["/workspace/host/docs"]'
#   UNSLOTH_STUDIO_VOLUME=unsloth-studio    named volume for Studio's data (accounts,
#                                           chats, outputs) at /opt/unsloth-studio;
#                                           set it empty to run without one
#   UNSLOTH_WORKSPACE_VOLUME=unsloth-workspace  named volume for /workspace (unsloth-workspace-rocm
#                                           under --rocm); empty to skip it
#   UNSLOTH_STUDIO_SHUTDOWN_STOP_TIMEOUT_S=120  how long a training run gets to save a
#                                           checkpoint on docker stop; --stop-timeout is
#                                           set 30s above it
#   UNSLOTH_STUDIO_TRAINING_STOP_TIMEOUT_S=600  when the training stop watchdog gives up
#                                           on a saving worker; raise it alongside the
#                                           budget above, which it caps
# --rocm only:
#   UNSLOTH_ROCM=1                          same as a leading --rocm
#   HSA_OVERRIDE_GFX_VERSION                force a gfx target (e.g. 10.3.0)
#   UNSLOTH_ROCM_GFX_ARCH                   gfx arch override (e.g. gfx1151)
set -euo pipefail

ROCM=0
[[ "${UNSLOTH_ROCM:-}" == "1" ]] && ROCM=1
if [[ $# -gt 0 && "$1" == "--rocm" ]]; then
    ROCM=1
    shift
fi

DEV_ROOT="${UNSLOTH_DEV_ROOT:-}"

wsl_dxg_host() {
    [[ ! -e "$DEV_ROOT/dev/kfd" && -e "$DEV_ROOT/dev/dxg" ]]
}
amd_dxg_flags() {
    printf '%s\n' --device /dev/dxg
    local _so=""
    for _c in "$DEV_ROOT"/opt/rocm/lib/librocdxg.so.1* "$DEV_ROOT"/opt/rocm-*/lib/librocdxg.so.1* \
              "$DEV_ROOT"/opt/rocm/lib64/librocdxg.so.1* ; do
        [[ -e "$_c" ]] && { _so="$_c"; break; }
    done
    if [[ -z "$_so" ]]; then
        printf "\033[1;33mWARN:\033[0m /dev/dxg is present but no librocdxg was found under /opt/rocm.\n" >&2
        printf "      Install ROCm for WSL first:  bash scripts/install_rocm_wsl_strixhalo.sh\n" >&2
        return 0
    fi
    printf '%s\n' -v "${_so}:/usr/lib/x86_64-linux-gnu/librocdxg.so:ro"
    if [[ -d "$DEV_ROOT/usr/lib/wsl/lib" ]]; then
        printf '%s\n' -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro -e LD_LIBRARY_PATH=/usr/lib/wsl/lib
    else
        printf "\033[1;33mWARN:\033[0m /usr/lib/wsl/lib is missing, so librocdxg cannot load libdxcore.\n" >&2
    fi
    printf '%s\n' -e HSA_ENABLE_DXG_DETECTION=1
    return 0
}
TOOLKIT_URL="${UNSLOTH_TOOLKIT_URL:-https://raw.githubusercontent.com/unslothai/unsloth/main/docker/install_nvidia_toolkit.sh}"

amd_device_flags() {
    printf '%s\n' --device /dev/kfd
    if [[ -e "$DEV_ROOT/dev/dri" ]]; then
        printf '%s\n' --device /dev/dri
    else
        printf "\033[1;33mWARN:\033[0m /dev/kfd is present but /dev/dri is not; passing the compute node alone.\n" >&2
    fi
    command -v getent >/dev/null 2>&1 || return 0
    local _grp _gid
    for _grp in video render; do
        _gid="$(getent group "$_grp" | cut -d: -f3)" || _gid=""
        [[ -n "$_gid" ]] && printf '%s\n' --group-add "$_gid"
    done
    return 0
}
collect_amd_device_flags() {
    local _flag
    GPU_FLAG=()
    while IFS= read -r _flag; do
        GPU_FLAG+=("$_flag")
    done < <(amd_device_flags)
}
collect_amd_dxg_flags() {
    local _flag
    GPU_FLAG=()
    while IFS= read -r _flag; do
        GPU_FLAG+=("$_flag")
    done < <(amd_dxg_flags)
}

if [[ $ROCM -eq 1 ]]; then
    IMAGE="${UNSLOTH_IMAGE:-unsloth/unsloth-rocm:latest}"
    GPUS=none
    if [[ -e "$DEV_ROOT/dev/kfd" ]]; then
        collect_amd_device_flags
    elif wsl_dxg_host; then
        collect_amd_dxg_flags
        printf "\033[1;33mNOTE:\033[0m no /dev/kfd; passing /dev/dxg, the WSL2 bridge to the card.\n" >&2
    else
        GPU_FLAG=()
        printf "\033[1;33mWARN:\033[0m /dev/kfd is not present, so no AMD GPU can be passed through.\n" >&2
        printf "      On Linux install the amdgpu driver and add yourself to the video/render\n" >&2
        printf "      groups. On Windows the card is reached over WSL2's /dev/dxg, which only a\n" >&2
        printf "      docker engine running INSIDE your WSL distribution can pass through.\n\n" >&2
    fi
else
IMAGE="${UNSLOTH_IMAGE:-unsloth/unsloth:latest}"
GPUS="${UNSLOTH_GPUS:-all}"
GPU_FLAG=(--gpus "$GPUS")
case "$GPUS" in
    none)       GPU_FLAG=()              ;;
    all|"")                              ;;
    \"device=*)                          ;;
    device=*,*) GPU_FLAG=(--gpus "\"${GPUS}\"") ;;
    device=*)                            ;;
    *[!0-9]*) GPU_FLAG=(--gpus "\"device=${GPUS}\"") ;;
    *)        GPU_FLAG=(--gpus "\"device=${GPUS}\"") ;;
esac
fi
host_path() {
    local path="$1"
    case "$path" in
        \~ | \~/*) path="$HOME${path:1}" ;;
        [A-Za-z]:\\* | [A-Za-z]:/*) path="$(wslpath -u "$path" 2>/dev/null)" || path="" ;;
    esac
    [[ -z "$path" || "$path" == /* ]] || path="$PWD/$path"
    printf '%s' "$path"
}

hf_path() {
    local path
    path="$(host_path "$1")"
    path="${path:-$1}"
    path="$(printf '%s' "$path" | tr -s /)"
    [[ "$path" == */ && "$path" != / ]] && path="${path%/}"
    printf '%s' "$path"
}
HF_CACHE="$(hf_path "${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}")"
HF_HUB="$(hf_path "${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-$HF_CACHE/hub}}")"
HF_HUB_MOUNT=()
if [ "$HF_HUB" != "$HF_CACHE/hub" ]; then
    HF_HUB_MOUNT=(-v "$HF_HUB":/workspace/.cache/huggingface/hub)
    if [ ! -d "$HF_HUB" ]; then
        mkdir -p "$HF_HUB"
        HF_HUB_MOUNT+=(-e UNSLOTH_HF_HUB_CREATED=1)
    fi
fi
TRITON_CACHE="$(hf_path "${TRITON_CACHE_DIR:-$HOME/.cache/unsloth-triton}")"
WORK_DIR="$(hf_path "${UNSLOTH_WORKDIR:-$PWD}")"
STUDIO_VOLUME="${UNSLOTH_STUDIO_VOLUME-unsloth-studio}"
STUDIO_MOUNT=()
if [ -n "$STUDIO_VOLUME" ]; then
    STUDIO_MOUNT=(-v "$STUDIO_VOLUME":/opt/unsloth-studio)
fi
WORKSPACE_DEFAULT=unsloth-workspace
[[ $ROCM -eq 1 ]] && WORKSPACE_DEFAULT=unsloth-workspace-rocm
WORKSPACE_VOLUME="${UNSLOTH_WORKSPACE_VOLUME-$WORKSPACE_DEFAULT}"
WORKSPACE_MOUNT=()
if [ -n "$WORKSPACE_VOLUME" ]; then
    WORKSPACE_MOUNT=(-v "$WORKSPACE_VOLUME":/workspace)
fi

mkdir -p "$HF_CACHE" "$TRITON_CACHE"

first_dir() {
    local dir
    for dir in "$@"; do
        if [[ -n "$dir" && -d "$dir" ]]; then
            printf '%s' "$dir"
            return 0
        fi
    done
}

lmstudio_dir() {
    local settings="$HOME/.lmstudio/settings.json" custom=""
    local re='"downloadsFolder"[[:space:]]*:[[:space:]]*"([^"]*)"'
    if [[ -f "$settings" && "$(<"$settings")" =~ $re ]]; then
        custom="$(printf '%s' "${BASH_REMATCH[1]}" | sed 's/\\\\/\\/g')"
        custom="$(host_path "$custom")"
    fi
    first_dir "$custom" "$HOME/.lmstudio/models" "$HOME/.cache/lm-studio/models"
}

hermes_dir() {
    local native="$HOME/.hermes" root
    root="$(host_path "${HERMES_HOME:-}")"
    root="${root%/}"
    if [[ -z "$root" || "$root" == "$native" || "$root" == "$native"/* ]]; then
        root="$native"
    elif [[ "${root%/*}" == */profiles ]]; then
        root="${root%/profiles/*}"
    fi
    first_dir "$root/models" "$native/models"
}

ollama_dirs() {
    local dir store
    store="$(host_path "${OLLAMA_MODELS:-}")"
    [[ -n "$store" && -d "$store" ]] || store="$HOME/.ollama/models"
    for dir in "$store" "$DEV_ROOT"/usr/share/ollama/.ollama/models "$DEV_ROOT"/var/lib/ollama/.ollama/models; do
        [[ -n "$dir" && -d "$dir" ]] && printf '%s\n' "$dir"
    done
    return 0
}

declare -a MODEL_MOUNTS=()
mount_models() {
    local name="$1" dir="$2" target="$3"
    [[ -z "$dir" || "$dir" == none ]] && return 0
    if [[ ! -d "$dir" ]]; then
        printf "\033[1;33mWARN:\033[0m %s models folder %s does not exist; not mounting it.\n" "$name" "$dir" >&2
        return 0
    fi
    [[ "$dir" == /* ]] || dir="$PWD/$dir"
    MODEL_MOUNTS+=(-v "$dir:$target:ro")
    printf "Mounting %s models from %s (read-only)\n" "$name" "$dir" >&2
}

mount_models "LM Studio" "${UNSLOTH_LMSTUDIO_DIR:-$(lmstudio_dir)}" /root/.lmstudio/models
if [[ -n "${UNSLOTH_OLLAMA_DIR:-}" ]]; then
    mount_models Ollama "$UNSLOTH_OLLAMA_DIR" /root/.ollama/models
else
    ollama_seen=""
    while IFS= read -r dir; do
        real="$(CDPATH='' cd -- "$dir" 2>/dev/null && pwd -P)" || real="$dir"
        [[ "$ollama_seen" == *$'\n'"$real"$'\n'* ]] && continue
        if [[ -z "$ollama_seen" ]]; then
            mount_models Ollama "$dir" /root/.ollama/models
        else
            mount_models Ollama "$dir" "${dir#"$DEV_ROOT"}"
        fi
        ollama_seen+=$'\n'"$real"$'\n'
    done < <(ollama_dirs)
fi
mount_models Hermes "${UNSLOTH_HERMES_DIR:-$(hermes_dir)}" /root/.hermes/models
mount_models local "${UNSLOTH_MODELS_DIR:-}" /workspace/models

host_has_nvidia() {
    local listing
    [[ -e "$DEV_ROOT/dev/nvidiactl" ]] && return 0
    command -v nvidia-smi >/dev/null 2>&1 || return 1
    # buffer before grep -q: under pipefail the producer's SIGPIPE can become the pipeline status, which reads as "no GPU" and silently drops --gpus
    listing="$(nvidia-smi -L 2>/dev/null || true)"
    grep -q '^GPU' <<< "${listing}"
}

if [[ $ROCM -eq 0 && ${#GPU_FLAG[@]} -gt 0 ]] && ! host_has_nvidia; then
    printf "\033[1;33mWARN:\033[0m no NVIDIA GPU on this host; dropping --gpus %s.\n" "$GPUS" >&2
    printf "      'docker run --gpus' would fail at the daemon (exit 125) before the\n" >&2
    printf "      container starts. Set UNSLOTH_GPUS=none to silence this.\n" >&2
    GPU_FLAG=()
    if [[ -e "$DEV_ROOT/dev/kfd" && -d "$DEV_ROOT/dev/dri" ]]; then
        collect_amd_device_flags
        printf "      AMD devices found: passing /dev/kfd and /dev/dri through.\n" >&2
        if [[ "$IMAGE" == unsloth/unsloth || "$IMAGE" == unsloth/unsloth:* ]]; then
            printf "      Nothing in the image uses them yet: torch is cu128 and the bundled\n" >&2
            printf "      llama.cpp has no HIP or Vulkan backend, so this container runs on the CPU.\n" >&2
            if [[ "$IMAGE" == unsloth/unsloth:core* ]]; then
                printf "      :core refuses a CPU-only start unless UNSLOTH_ALLOW_CPU=1 is set (:latest allows it).\n" >&2
            fi
        else
            printf "      The published unsloth/unsloth images cannot use them (cu128 torch, no HIP\n" >&2
            printf "      or Vulkan llama.cpp); whether %s does is up to that image.\n" "$IMAGE" >&2
        fi
    fi
    printf "\n" >&2
fi

DOCKER_INFO=""
DOCKER_ERR=""
if [[ $ROCM -eq 0 && ${#GPU_FLAG[@]} -gt 0 ]] && host_has_nvidia; then
    DOCKER_INFO="$(docker info 2>&1)" || { DOCKER_ERR="$DOCKER_INFO"; DOCKER_INFO=""; }
fi
if [[ -n "$DOCKER_ERR" ]]; then
    printf "\033[1;33mWARN:\033[0m 'docker info' failed, so the GPU runtime could not be checked:\n      %s\n" "${DOCKER_ERR##*$'\n'}" >&2
    printf "      Start the Docker daemon, or add yourself to the docker group (newgrp docker).\n\n" >&2
elif [[ $ROCM -eq 0 && ${#GPU_FLAG[@]} -gt 0 ]] && host_has_nvidia \
        && ! grep -qi 'Runtimes:.*nvidia' <<<"$DOCKER_INFO"; then
    INSTALLER="$(dirname "${BASH_SOURCE[0]}")/install_nvidia_toolkit.sh"
    if [[ ! -f "$INSTALLER" ]]; then
        curl -fsSL "$TOOLKIT_URL" -o "$INSTALLER" 2>/dev/null || { rm -f "$INSTALLER"; INSTALLER=""; }
    fi
    printf "\033[1;33mWARN:\033[0m 'docker info' does not list 'nvidia' as a runtime: the NVIDIA\n" >&2
    printf "      Container Toolkit is not set up, so --gpus %s would fail at the daemon.\n" "$GPUS" >&2
    answer="${UNSLOTH_INSTALL_TOOLKIT:-}"
    if [[ -n "$INSTALLER" && -z "$answer" && -t 0 && -t 1 ]]; then
        read -r -p "      Install it now with sudo (bash $INSTALLER)? [Y/n] " answer </dev/tty || answer=n
        answer="${answer:-y}"
    fi
    [[ -n "$INSTALLER" ]] || answer=n
    case "$answer" in
        1|[Yy]*)
            if [[ "$(id -u)" = 0 ]]; then bash "$INSTALLER" || true; else sudo -E bash "$INSTALLER" || true; fi
            ;;
        *)
            printf "      Install it with one command (Linux, needs root):\n" >&2
            printf "      curl -fsSL %s -o install_nvidia_toolkit.sh && sudo -E bash install_nvidia_toolkit.sh\n\n" "$TOOLKIT_URL" >&2
            ;;
    esac
fi

# Bare -e VAR keeps secrets out of argv; only when set, since empty would shadow the image's.
declare -a ENV_FORWARD=()
[[ -n "${HF_TOKEN:-}"          ]] && ENV_FORWARD+=(-e HF_TOKEN)
[[ -n "${WANDB_API_KEY:-}"     ]] && ENV_FORWARD+=(-e WANDB_API_KEY)
[[ -n "${UNSLOTH_LICENSE:-}"   ]] && ENV_FORWARD+=(-e UNSLOTH_LICENSE)
[[ -n "${UNSLOTH_ALLOW_CPU:-}" ]] && ENV_FORWARD+=(-e UNSLOTH_ALLOW_CPU)
[[ -n "${UNSLOTH_SKIP_GPU_CHECK:-}" ]] && ENV_FORWARD+=(-e UNSLOTH_SKIP_GPU_CHECK)
[[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]] && ENV_FORWARD+=(-e HSA_OVERRIDE_GFX_VERSION)
[[ -n "${UNSLOTH_ROCM_GFX_ARCH:-}"    ]] && ENV_FORWARD+=(-e UNSLOTH_ROCM_GFX_ARCH)
[[ -n "${JUPYTER_PASSWORD:-}"           ]] && ENV_FORWARD+=(-e JUPYTER_PASSWORD)
[[ -n "${JUPYTER_PORT:-}"               ]] && ENV_FORWARD+=(-e JUPYTER_PORT)
[[ -n "${UNSLOTH_STUDIO_PASSWORD:-}"    ]] && ENV_FORWARD+=(-e UNSLOTH_STUDIO_PASSWORD)
[[ -n "${UNSLOTH_STUDIO_PORT:-}"        ]] && ENV_FORWARD+=(-e UNSLOTH_STUDIO_PORT)
[[ -n "${UNSLOTH_STUDIO_BOOTSTRAP_TIMEOUT:-}" ]] && ENV_FORWARD+=(-e UNSLOTH_STUDIO_BOOTSTRAP_TIMEOUT)
[[ -n "${UNSLOTH_STUDIO_KEEP_LEGACY:-}" ]] && ENV_FORWARD+=(-e UNSLOTH_STUDIO_KEEP_LEGACY)
[[ -n "${UNSLOTH_STUDIO_SHUTDOWN_STOP_TIMEOUT_S:-}" ]] && ENV_FORWARD+=(-e UNSLOTH_STUDIO_SHUTDOWN_STOP_TIMEOUT_S)
[[ -n "${UNSLOTH_STUDIO_TRAINING_STOP_TIMEOUT_S:-}" ]] && ENV_FORWARD+=(-e UNSLOTH_STUDIO_TRAINING_STOP_TIMEOUT_S)
[[ -n "${PUBLIC_KEY:-}"                 ]] && ENV_FORWARD+=(-e PUBLIC_KEY)
[[ -n "${SSH_KEY:-}"                    ]] && ENV_FORWARD+=(-e SSH_KEY)
[[ -n "${UNSLOTH_JUPYTER_CLOUDFLARE:-}" ]] && ENV_FORWARD+=(-e UNSLOTH_JUPYTER_CLOUDFLARE)
[[ -n "${UNSLOTH_SKIP_NOTEBOOK_SYNC:-}"    ]] && ENV_FORWARD+=(-e UNSLOTH_SKIP_NOTEBOOK_SYNC)
[[ -n "${UNSLOTH_SKIP_NOTEBOOK_REFRESH:-}" ]] && ENV_FORWARD+=(-e UNSLOTH_SKIP_NOTEBOOK_REFRESH)
[[ -n "${UNSLOTH_STUDIO_SECURE:-}" ]]     && ENV_FORWARD+=(-e UNSLOTH_STUDIO_SECURE)
[[ -n "${UNSLOTH_STUDIO_CLOUDFLARE:-}" ]] && ENV_FORWARD+=(-e UNSLOTH_STUDIO_CLOUDFLARE)
[[ -n "${UNSLOTH_STUDIO_SSL_CERTFILE:-}" ]] && ENV_FORWARD+=(-e UNSLOTH_STUDIO_SSL_CERTFILE)
[[ -n "${UNSLOTH_STUDIO_SSL_KEYFILE:-}" ]]  && ENV_FORWARD+=(-e UNSLOTH_STUDIO_SSL_KEYFILE)
[[ -n "${UNSLOTH_RAG_SOURCE_FOLDERS:-}" ]] && ENV_FORWARD+=(-e UNSLOTH_RAG_SOURCE_FOLDERS)

STOP_BUDGET="${UNSLOTH_STUDIO_SHUTDOWN_STOP_TIMEOUT_S:-120}"
if ! [[ "$STOP_BUDGET" =~ ^[0-9]+$ ]]; then
    printf "\033[1;31mERROR:\033[0m UNSLOTH_STUDIO_SHUTDOWN_STOP_TIMEOUT_S=%s is not a number of seconds.\n" "$STOP_BUDGET" >&2
    exit 1
fi
STOP_TIMEOUT=$(( 10#$STOP_BUDGET + 30 ))

declare -a PORT_FLAGS=()
if [[ -n "${UNSLOTH_PORTS:-}" ]]; then
    # shellcheck disable=SC2206  # intentional word splitting of "-p X -p Y"
    PORT_FLAGS=(${UNSLOTH_PORTS})
fi

TTY_FLAG=()
if [ -t 0 ] && [ -t 1 ]; then
    TTY_FLAG=(-it)
elif [ ! -t 0 ] && { : 9<&0; } 2>/dev/null; then
    TTY_FLAG=(-i)
fi

WORKDIR_FLAG=()
RUN_USER_ENV=()
if [[ $# -gt 0 ]]; then
    case "$1" in
        /workspace/host | /workspace/host/*)
            WORKDIR_FLAG=(-w /workspace/host)
            ;;
        *)
            _args=("$@")
            _runner="${1##*/}"
            _scan_from=1
            case "$_runner" in
                accelerate)
                    _runner=""
                    if [[ "${_args[1]:-}" == launch ]]; then
                        _runner=launcher
                        _scan_from=2
                    fi
                    ;;
                accelerate-launch | torchrun | deepspeed) _runner=launcher ;;
                python | python[0-9]* | pypy | pypy[0-9]*)
                    _runner=""
                    _script=""
                    for (( _i=1; _i < ${#_args[@]}; _i++ )); do
                        _arg="${_args[$_i]}"
                        if [[ "$_arg" =~ ^-([bBdEhiIOPqRsSuvVx]*)([cmWX])(.*)$ ]]; then
                            _kind="${BASH_REMATCH[2]}"
                            _value="${BASH_REMATCH[3]}"
                            case "$_kind" in
                                c) break ;;
                                m)
                                    if [[ -z "$_value" ]]; then
                                        _value="${_args[$((_i + 1))]:-}"
                                        _scan_from=$((_i + 2))
                                    else
                                        _scan_from=$((_i + 1))
                                    fi
                                    case "$_value" in
                                        accelerate.commands.launch | deepspeed.launcher.runner | torch.distributed.launch | torch.distributed.run)
                                            _runner=launcher
                                            ;;
                                    esac
                                    break
                                    ;;
                                W | X)
                                    [[ -z "$_value" ]] && _i=$((_i + 1))
                                    continue
                                    ;;
                            esac
                        fi
                        case "$_arg" in
                            -) break ;;
                            --check-hash-based-pycs) _i=$((_i + 1)) ;;
                            --)
                                _script="${_args[$((_i + 1))]:-}"
                                break
                                ;;
                            -*) ;;
                            *) _script="${_args[$_i]}"; break ;;
                        esac
                    done
                    case "$_script" in
                        /workspace/host | /workspace/host/*) WORKDIR_FLAG=(-w /workspace/host) ;;
                    esac
                    ;;
                bash | sh | zsh)
                    _runner=""
                    _script=""
                    for (( _i=1; _i < ${#_args[@]}; _i++ )); do
                        case "${_args[$_i]}" in
                            -c | -s) break ;;
                            -O | +O | -o | +o | --init-file | --rcfile) _i=$((_i + 1)) ;;
                            --)
                                _script="${_args[$((_i + 1))]:-}"
                                break
                                ;;
                            -* | +*) ;;
                            *) _script="${_args[$_i]}"; break ;;
                        esac
                    done
                    case "$_script" in
                        /workspace/host | /workspace/host/*) WORKDIR_FLAG=(-w /workspace/host) ;;
                    esac
                    ;;
                *) _runner="" ;;
            esac
            if [[ "$_runner" == launcher ]]; then
                _prev=""
                for (( _i=_scan_from; _i < ${#_args[@]}; _i++ )); do
                    _arg="${_args[$_i]}"
                    _arg_case="$_arg"
                    if [[ "$_arg_case" == --* ]]; then
                        _arg_case="${_arg_case#--}"
                        _arg_case="--${_arg_case//-/_}"
                    fi
                    if [[ "$_prev" == -* ]]; then
                        _prev=""
                        continue
                    fi
                    case "$_arg_case" in
                        -m | -q | --bind_cores_to_rank | --cpu | --debug | --downcast_bf16 | --dynamo_use_dynamic | --dynamo_use_fullgraph | --dynamo_use_regional_compilation | --enable_cpu_affinity | --elastic_training | --force_multi | --fp8_use_autocast_during_eval | --module | --multi_gpu | --no_local_rank | --no_python | --no_ssh | --no_ssh_check | --no_tpu_cluster | --quiet | --run_path | --same_network | --save_pid | --standalone | --tpu | --tpu_cluster | --tpu_use_sudo | --use_cpu | --use_deepspeed | --use_env | --use_fsdp | --use_megatron_lm | --use_mps_device | --use_parallelism_config | --use_tp | --use_xpu | --virtual_local_rank)
                            _prev=""
                            continue
                            ;;
                        -- | -H?* | -e?* | -i?* | -r?* | -t?* | -*=*)
                            _prev=""
                            continue
                            ;;
                        -*)
                            _prev="$_arg"
                            continue
                            ;;
                        /workspace/host | /workspace/host/*)
                            WORKDIR_FLAG=(-w /workspace/host)
                            break
                            ;;
                        *) break ;;
                    esac
                done
            fi
            ;;
    esac
fi
if [[ $# -gt 0 && "$1" == "unsloth-run" ]]; then
    _prev=""
    for _arg in "${@:2}"; do
        case "$_prev" in
            --*=*) ;;
            --o* | --ti* | --f* | --tr*) _prev=""; continue ;;
        esac
        _prev="$_arg"
        case "$_arg" in
            http://* | https://* | /workspace/host/*)
                WORKDIR_FLAG=(-w /workspace/host)
                RUN_USER_ENV=(-e "UNSLOTH_RUN_UID=$(id -u)" -e "UNSLOTH_RUN_GID=$(id -g)")
                break
                ;;
        esac
    done
fi

exec docker run --rm ${TTY_FLAG[@]+"${TTY_FLAG[@]}"} \
    ${GPU_FLAG[@]+"${GPU_FLAG[@]}"} \
    --ipc=host \
    --stop-timeout "$STOP_TIMEOUT" \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    ${WORKSPACE_MOUNT[@]+"${WORKSPACE_MOUNT[@]}"} \
    -v "$HF_CACHE":/workspace/.cache/huggingface \
    ${HF_HUB_MOUNT[@]+"${HF_HUB_MOUNT[@]}"} \
    -v "$TRITON_CACHE":/workspace/.cache/triton \
    -v "$WORK_DIR":/workspace/host \
    ${WORKDIR_FLAG[@]+"${WORKDIR_FLAG[@]}"} \
    ${RUN_USER_ENV[@]+"${RUN_USER_ENV[@]}"} \
    ${STUDIO_MOUNT[@]+"${STUDIO_MOUNT[@]}"} \
    ${MODEL_MOUNTS[@]+"${MODEL_MOUNTS[@]}"} \
    ${ENV_FORWARD[@]+"${ENV_FORWARD[@]}"} \
    ${PORT_FLAGS[@]+"${PORT_FLAGS[@]}"} \
    "$IMAGE" "$@"
