#!/usr/bin/env bash
# Container startup checks for Unsloth (AMD ROCm build).
#
# Fails fast with actionable messages when the host GPU is not reachable, in
# the order the failures tend to bite:
#   1. /dev/kfd missing or unreadable   (no --device flags, no --group-add,
#                                        Docker Desktop, amdgpu not loaded)
#   2. what rocm-smi sees, as a note    (it does not list every APU)
#   3. torch is a HIP build and torch.cuda.is_available() is True: the gate
#   4. the card's gfx arch against what this image's wheels carry
#
# Bypass for offline tooling / CI:
#   docker run -e UNSLOTH_SKIP_GPU_CHECK=1 ...
set -euo pipefail

# Relink the Studio code into the home before anything reads the venv; fatal on failure.
if [[ -x /usr/local/bin/unsloth-studio-home ]]; then
    /usr/local/bin/unsloth-studio-home || {
        echo "ERROR: could not link Unsloth Studio's code into ${UNSLOTH_STUDIO_HOME:-/opt/unsloth-studio}; see the messages above" >&2
        exit 1
    }
fi

# Hand root:root downloads in a host-owned HF cache mount back to its owner, keeping group root rwX for Studio's
# capability-less uid 0 tool sandbox; that sandbox writes this cache, hence fd-relative no-follow updates only.
hf_cache_uid="$(stat -c '%u' "${HF_HOME:-}" 2>/dev/null || true)"
hf_hub_uid="$(stat -c '%u' "${HF_HOME:-}/hub" 2>/dev/null || true)"
if [[ "$(id -u):$(id -g)" == 0:0 && -n "${hf_cache_uid}" && "${hf_cache_uid}${hf_hub_uid}" == *[1-9]* ]] && command -v python3 >/dev/null 2>&1; then
    while :; do
        python3 -I -S - "${HF_HOME}" "${hf_cache_uid}" <<'PY' || true
import os, re, stat, sys

top, uid = sys.argv[1], int(sys.argv[2])
src, src_gid = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 0)


def has_acl(fd):
    try:
        return bool(os.getxattr(fd, "system.posix_acl_access"))
    except OSError:
        return False


def still_here(name, dfd, st, is_dir):
    """The name is still this inode, its only link: an unlinked cache name could leave it living outside the cache."""
    try:
        now = os.stat(name, dir_fd = dfd, follow_symlinks = False)
    except OSError:
        return False
    return (now.st_dev, now.st_ino) == (st.st_dev, st.st_ino) and (is_dir or now.st_nlink == 1)


def hand_over(name, dfd, uid):
    st = os.stat(name, dir_fd = dfd, follow_symlinks = False)
    # Symlinks stay root's: removing one only needs the parent directory, and a path-based lchown can be redirected.
    if (st.st_uid, st.st_gid) != (src, src_gid) or stat.S_ISLNK(st.st_mode) or (st.st_nlink > 1 and not stat.S_ISDIR(st.st_mode)):
        return
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd = dfd)
    try:
        st = os.fstat(fd)
        is_dir = stat.S_ISDIR(st.st_mode)
        if (st.st_uid, st.st_gid) != (src, src_gid) or not (is_dir or (stat.S_ISREG(st.st_mode) and st.st_nlink == 1)):
            return
        if not still_here(name, dfd, st, is_dir):
            return
        # Under an ACL the group bits set the mask, not group root's entry, so the grant below would not hold.
        if has_acl(fd):
            return
        mode = stat.S_IMODE(st.st_mode) | (0o070 if is_dir or st.st_mode & 0o111 else 0o060)
        os.fchmod(fd, mode if is_dir else mode & ~0o6000)
        os.fchown(fd, uid, -1)
        if not still_here(name, dfd, st, is_dir):
            os.fchown(fd, src, -1)
            os.fchmod(fd, stat.S_IMODE(st.st_mode))
    finally:
        os.close(fd)


def mount_points():
    try:
        with open("/proc/self/mountinfo", encoding = "utf-8", errors = "surrogateescape") as f:
            return {re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), line.split()[4]) for line in f}
    except (OSError, IndexError):
        return set()


def open_root(fd):
    """A hub run.sh just created gets the group root rwX a handed-over entry has, so the tool sandbox can fill it."""
    try:
        if not has_acl(fd):
            os.fchown(fd, -1, 0)
            os.fchmod(fd, stat.S_IMODE(os.fstat(fd).st_mode) | 0o070)
    except OSError:
        pass


def sweep(walk, owner):
    for _, dirs, files, dfd in walk:
        # Studio resumes only partials it owns; they are handed over once published as blobs.
        for name in dirs + [f for f in files if not f.endswith(".incomplete")]:
            try:
                hand_over(name, dfd, owner)
            except OSError:
                pass


def pruned(walk, skip):
    for step in walk:
        if step[0] == top:
            step[1][:] = [d for d in step[1] if d not in skip]
        yield step


# A mount directly in the cache (run.sh's HF_HUB_CACHE) keeps its own owner; opened no-follow from top, never via a symlink.
nofollow_dir = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
real = os.path.realpath(top)
nested = {os.path.basename(m) for m in mount_points() if os.path.dirname(m) == real}
if uid != 0:
    sweep(pruned(os.fwalk(top, follow_symlinks = False), nested), uid)
try:
    top_fd = os.open(top, nofollow_dir)
except OSError:
    nested = set()
for name in sorted(nested):
    try:
        fd = os.open(name, nofollow_dir, dir_fd = top_fd)
    except OSError:
        continue
    try:
        owner = os.fstat(fd).st_uid
        if owner != 0:
            if name == "hub" and os.environ.get("UNSLOTH_HF_HUB_CREATED") == "1":
                open_root(fd)
            sweep(os.fwalk(".", dir_fd = fd, follow_symlinks = False), owner)
    finally:
        os.close(fd)
PY
        sleep 30
    done </dev/null >/dev/null 2>&1 &
fi

# best-effort, gated by UNSLOTH_SKIP_NOTEBOOK_SYNC, never blocks the container;
# no-op on the base image, which ships no notebooks
sync_notebooks() {
    if [[ -x /usr/local/bin/unsloth-sync-notebooks ]]; then
        /usr/local/bin/unsloth-sync-notebooks || true
    fi
}

err()  { printf "\033[1;31mERROR:\033[0m %s\n" "$*" >&2; }
warn() { printf "\033[1;33mWARN:\033[0m %s\n"  "$*" >&2; }
note() { printf "\033[1;36mNOTE:\033[0m %s\n"  "$*" >&2; }

# UNSLOTH_DEV_ROOT prefixes /dev probes for the regression tests; unset in normal use.
DEV_ROOT="${UNSLOTH_DEV_ROOT:-}"
BUILD_INFO="${UNSLOTH_ROCM_BUILD_INFO:-/etc/unsloth-rocm-build}"
IMAGE_ROCM=""
IMAGE_GFX=""
IMAGE_TORCH_SPEC=""
if [[ -r "$BUILD_INFO" ]]; then
    IMAGE_ROCM="$(sed -n 's/^ROCM_VERSION=//p' "$BUILD_INFO")"
    IMAGE_GFX="$(sed -n 's/^ROCM_GFX=//p' "$BUILD_INFO")"
    IMAGE_TORCH_SPEC="$(sed -n 's/^TORCH_SPEC=//p' "$BUILD_INFO")"
fi
# A per-arch image has native kernels; a leftover HSA_OVERRIDE_GFX_VERSION would present
# an arch the image lacks. Outside Strix/RDNA4 (ROCm 10.1 only) an override that names the
# image's own arch stays: it runs a sibling card on these kernels.
if [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
    case "$IMAGE_GFX" in
        ""|gfx906) _drop_override=0 ;;
        gfx1150|gfx1151|gfx1152|gfx1200|gfx1201) _drop_override=1 ;;
        *)
            _drop_override=1
            if [[ "$HSA_OVERRIDE_GFX_VERSION" =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)$ ]] &&
                [[ "$(printf 'gfx%d%d%x' "${BASH_REMATCH[@]:1}")" == "$IMAGE_GFX" ]]; then
                _drop_override=0
            fi ;;
    esac
    if [[ $_drop_override -eq 1 ]]; then
        warn "ignoring HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION}: this image carries native ${IMAGE_GFX} kernels"
        unset HSA_OVERRIDE_GFX_VERSION
    fi
fi

# The skip flag bypasses diagnostics only; the override cleanup above still applies.
if [[ "${UNSLOTH_SKIP_GPU_CHECK:-0}" == "1" ]]; then
    sync_notebooks
    exec "$@"
fi

# Check 1: /dev/kfd (amdgpu), or /dev/dxg on WSL2 via librocdxg with
# HSA_ENABLE_DXG_DETECTION=1. Check 3 (torch) is the real gate.
UNSLOTH_ROCM_DEV_PATH=kfd
if [[ ! -e "$DEV_ROOT/dev/kfd" && -e "$DEV_ROOT/dev/dxg" ]]; then
    _dxg_lib=""
    # Pins the search for the regression tests.
    for _d in ${UNSLOTH_ROCM_DXG_LIBDIRS:-/opt/rocm/lib /opt/rocm/lib64 /opt/rocm-*/lib \
              /opt/rocm-*/lib64 /usr/lib/x86_64-linux-gnu}; do
        if [[ -e "$_d/librocdxg.so" || -e "$_d/librocdxg.so.1" ]]; then
            _dxg_lib="$_d"
            break
        fi
    done
    if [[ -n "$_dxg_lib" ]]; then
        UNSLOTH_ROCM_DEV_PATH=dxg
        # Exported so a plain `docker run --device /dev/dxg` works.
        export HSA_ENABLE_DXG_DETECTION="${HSA_ENABLE_DXG_DETECTION:-1}"
        note "no /dev/kfd, but /dev/dxg and librocdxg are present: using the WSL2 DXG bridge."
    else
        err "/dev/dxg is present but librocdxg is not, so the DXG bridge cannot load."
        cat >&2 <<'MSG'

This looks like WSL2, where there is no /dev/kfd and the card is reached through
librocdxg instead. The image cannot ship that library (its build needs Windows
SDK headers), so it comes off the host, along with the libdxcore it dlopens from
WSL's own lib directory. The bundled wrapper mounts both; name this image, since
it defaults to the published one, which cannot use the bridge:
  UNSLOTH_IMAGE=unsloth-rocm:latest bash docker/run.sh --rocm <cmd>
Or by hand:
  docker run --device /dev/dxg \
    -v /opt/rocm/lib/librocdxg.so.1:/usr/lib/x86_64-linux-gnu/librocdxg.so:ro \
    -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro -e LD_LIBRARY_PATH=/usr/lib/wsl/lib \
    <other-flags> unsloth-rocm:latest <cmd>

To bypass this check (e.g. offline tooling), set UNSLOTH_SKIP_GPU_CHECK=1.
MSG
        exit 1
    fi
fi

if [[ "$UNSLOTH_ROCM_DEV_PATH" == "kfd" && ! -e "$DEV_ROOT/dev/kfd" ]]; then
    err "/dev/kfd not found inside the container."
    cat >&2 <<'MSG'

The AMD GPU device node is missing. Likely causes:

  1. The container was started without --device /dev/kfd --device /dev/dri.
     Re-launch with the bundled wrapper, which adds them and the group ids:
       bash docker/run.sh --rocm <cmd>
     Or by hand:
       docker run --device /dev/kfd --device /dev/dri \
         --group-add $(getent group video | cut -d: -f3) \
         --group-add $(getent group render | cut -d: -f3) \
         <other-flags> unsloth/unsloth-rocm:latest <cmd>

  2. The host has no /dev/kfd to pass through. On Linux, check the driver:
       lsmod | grep amdgpu
     On Windows there is never one: the card is reached over WSL2's /dev/dxg,
     which only a docker engine running INSIDE your WSL distribution can pass
     through, and only into a per-arch build of this image:
       UNSLOTH_IMAGE=unsloth-rocm:latest bash docker/run.sh --rocm <cmd>
     Docker Desktop's own engine exposes neither node.

To bypass this check (e.g. offline tooling), set UNSLOTH_SKIP_GPU_CHECK=1.
MSG
    exit 1
fi

if [[ "$UNSLOTH_ROCM_DEV_PATH" == "kfd" && ! -r "$DEV_ROOT/dev/kfd" ]]; then
    err "/dev/kfd exists but is not readable by the container user."
    cat >&2 <<'MSG'
Add the host's video and render group ids to the container (NUMERIC: the
names do not exist inside the image):
  --group-add $(getent group video | cut -d: -f3) --group-add $(getent group render | cut -d: -f3)
bash docker/run.sh --rocm does this for you.
MSG
    exit 1
fi

# Check 2 (advisory): rocm-smi misses some APUs and has nothing to read under DXG.
if [[ "$UNSLOTH_ROCM_DEV_PATH" == "dxg" ]]; then
    note "skipping rocm-smi: it reads the amdgpu sysfs, which the DXG bridge does not expose."
elif ! command -v rocm-smi >/dev/null 2>&1; then
    warn "rocm-smi not found inside the container; skipping its listing."
elif ! rocm-smi --showid 2>/dev/null | grep -q 'GPU\['; then
    warn "rocm-smi lists no GPU from inside the container. That is normal for some APUs;"
    warn "if the torch check below fails too, the usual causes are a missing --device /dev/dri,"
    warn "the host's video/render group ids not passed with --group-add (run.sh --rocm does"
    warn "both), or a host amdgpu driver older than the ROCm in this image (rocm-smi --version)."
else
    rocm-smi --showid 2>/dev/null | grep 'GPU\[' | head -4 >&2
fi

# RDNA 2 siblings of gfx1030 segfault unless run as gfx1030 (17147); KFD not torch, the override
# cannot spoof it; never on a mixed host or for gfx1033 (check 4 refuses it); gfx1035/gfx1036 iGPU
# counts only on an APU-only host.
if [[ -z "$IMAGE_GFX" && -z "${HSA_OVERRIDE_GFX_VERSION:-}" && "$UNSLOTH_ROCM_DEV_PATH" == "kfd" ]]; then
    _gfx_all=()
    _gfx103x=()
    _gfx_igpu=()
    _gfx_other=()
    for _props in "${UNSLOTH_KFD_TOPOLOGY:-/sys/class/kfd/kfd/topology/nodes}"/*/properties; do
        [[ -r "$_props" ]] || continue
        _vendor=""
        _gtv=0
        while read -r _key _val; do
            case "$_key" in
                vendor_id) _vendor="$_val" ;;
                gfx_target_version) _gtv="$_val" ;;
            esac
        done < "$_props"
        [[ "$_vendor" == "4098" && "$_gtv" =~ ^[0-9]+$ && "$_gtv" -gt 0 ]] || continue
        _gfx="$(printf 'gfx%d%d%x' $((_gtv / 10000 % 100)) $((_gtv / 100 % 100)) $((_gtv % 100)))"
        _gfx_all+=("$_gfx")
        case "$_gfx" in
            gfx1030) ;;
            gfx1031|gfx1032|gfx1034) _gfx103x+=("$_gfx") ;;
            gfx1035|gfx1036) _gfx_igpu+=("$_gfx") ;;
            *) _gfx_other+=("$_gfx") ;;
        esac
    done
    if [[ ${#_gfx103x[@]} -gt 0 ]]; then
        if [[ ${#_gfx_igpu[@]} -gt 0 ]]; then
            _gfx_other+=("${_gfx_igpu[@]}")
        fi
    elif [[ ${#_gfx_igpu[@]} -gt 0 && ${#_gfx_igpu[@]} -eq ${#_gfx_all[@]} ]]; then
        _gfx103x=("${_gfx_igpu[@]}")
    fi
    if [[ ${#_gfx103x[@]} -gt 0 ]]; then
        if [[ "$IMAGE_TORCH_SPEC" == *device-gfx* ]]; then
            # AMD's ROCm 10 torch lists every arch it can take kernels for, installed or not.
            _wheel_archs="${IMAGE_TORCH_SPEC%%]*}"
            _wheel_archs="${_wheel_archs//[,-]/ } "
        else
            _wheel_archs=" $(python - 2>/dev/null <<'PY' || true
import torch
print(" ".join(torch.cuda.get_arch_list()))
PY
) "
        fi
        _missing=()
        for _gfx in "${_gfx103x[@]}"; do
            [[ "$_wheel_archs" == *" $_gfx "* ]] || _missing+=("$_gfx")
        done
        if [[ ${#_missing[@]} -gt 0 && "$_wheel_archs" == *" gfx1030 "* ]]; then
            if [[ ${#_gfx_other[@]} -eq 0 ]]; then
                export HSA_OVERRIDE_GFX_VERSION=10.3.0
                note "${_missing[*]} has no kernels in this image's torch, which carries gfx1030: running it as"
                note "gfx1030 (HSA_OVERRIDE_GFX_VERSION=10.3.0). Set HSA_OVERRIDE_GFX_VERSION yourself to change this."
            else
                warn "${_missing[*]} has no kernels in this image's torch; not setting HSA_OVERRIDE_GFX_VERSION=10.3.0"
                warn "for it, because it would also apply to ${_gfx_other[*]}."
            fi
        fi
    fi
fi

# Check 3: torch.cuda.is_available() on a HIP build; check torch.version.hip first.
# Checks 3 and 4 share one interpreter: each `python -` re-imports torch (seconds per start).
IMAGE_ROCM="$IMAGE_ROCM" UNSLOTH_ROCM_DEV_PATH="$UNSLOTH_ROCM_DEV_PATH" IMAGE_GFX="$IMAGE_GFX" IMAGE_TORCH_SPEC="$IMAGE_TORCH_SPEC" python - >&2 <<'PY' || exit 1
import os
import re
import sys

import torch

hip_ver = getattr(torch.version, "hip", None)
print(f"torch {torch.__version__}  HIP={hip_ver}")
if hip_ver is None:
    print("ERROR: this torch is not a ROCm build (torch.version.hip is None), so no")
    print("AMD GPU can be used. The image is broken: re-pull unsloth/unsloth-rocm, or")
    print("rebuild it with bash docker/build.sh --rocm.")
    sys.exit(1)

# BEFORE the first torch.cuda call, which is where this would otherwise abort with a
# glog FATAL and no explanation. librocprofiler-sdk enumerates GPUs from the KFD sysfs
# topology; on the DXG bridge there is none, so it finds zero agents, disagrees with the
# HSA agents that are there, and calls abort(). Match that library alone: the
# librocprofiler-register.so beside it is harmless, and torch 2.11+rocm7.2 ships it and
# runs here, so matching "rocprof" refuses a build that works.
if os.environ.get("UNSLOTH_ROCM_DEV_PATH") == "dxg":
    _lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    _prof = sorted(f for f in os.listdir(_lib) if f.startswith("librocprofiler-sdk")) if os.path.isdir(_lib) else []
    if _prof:
        print("ERROR: this image cannot use the WSL2 DXG bridge.")
        print()
        print(f"Its torch bundles {', '.join(_prof)}, which enumerates GPUs through the")
        print("KFD sysfs topology that WSL does not have; it aborts rather than falling back.")
        print("Two builds do work here: AMD's per-arch wheels, which bundle no rocprofiler")
        print("(Strix APUs and RDNA4: gfx1150/1151/1152/1200/1201, no RDNA3 yet),")
        print("  ROCM_GFX=<your gfx, e.g. gfx1201> bash docker/build.sh --rocm")
        print("  UNSLOTH_IMAGE=unsloth-rocm:latest bash docker/run.sh --rocm <cmd>")
        print("or a torch before 2.12 from the same index, which ships only -register.so.")
        print("UNSLOTH_SKIP_GPU_CHECK=1 reaches the abort itself rather than avoiding it.")
        sys.exit(1)

if not torch.cuda.is_available():
    image_rocm = os.environ.get("IMAGE_ROCM") or ".".join(hip_ver.split(".")[:2])
    print("ERROR: torch is a ROCm build but torch.cuda.is_available() is False: HIP could")
    print("not open the device the container was given.")
    print()
    if os.environ.get("UNSLOTH_ROCM_DEV_PATH") == "dxg":
        # WSL has no host amdgpu stack: the Linux driver advice below is wrong here.
        print("This container is on the WSL2 DXG bridge, so the host amdgpu driver is not")
        print("involved. Run rocminfo inside the container:")
        print("  'Failed to load libdxcore.so': /usr/lib/wsl/lib is not mounted or not on")
        print("    LD_LIBRARY_PATH (measured). Both come from")
        print("      UNSLOTH_IMAGE=unsloth-rocm:latest bash docker/run.sh --rocm <cmd>")
        print("  no GPU agent at all: update the Windows AMD driver (a current Adrenalin with")
        print("    ROCm-on-WSL support, as scripts/install_rocm_wsl_strixhalo.sh documents).")
        print("If HSA_OVERRIDE_GFX_VERSION is set, a wrong value also produces this.")
        sys.exit(1)
    print(f"This image was built against ROCm {image_rocm} (HIP {hip_ver}). The host's")
    print("amdgpu driver has to be at least as new. Check the host (NOT the container):")
    print("  rocm-smi --version   or   cat /opt/rocm/.info/version   or   dkms status")
    print()
    print("If the host is older, upgrade its driver, or rebuild with the matching base:")
    print("  ROCM_VERSION=<host version> TORCH_INDEX_URL=https://download.pytorch.org/whl/rocm<X.Y> \\")
    print("    bash docker/build.sh --rocm")
    print("If HSA_OVERRIDE_GFX_VERSION is set, a wrong value also produces this.")
    sys.exit(1)
# Check 3's output must stay ahead of Check 4 warnings (stdout is block buffered).
sys.stdout.flush()

# Check 4 (not a gate): the card's gfx arch vs this image's wheels.
image_gfx = os.environ.get("IMAGE_GFX", "")
image_rocm = os.environ.get("IMAGE_ROCM") or ".".join(torch.version.hip.split(".")[:2])


def rocm_tuple(v):
    try:
        return tuple(int(x) for x in v.split(".")[:2])
    except ValueError:
        return (0, 0)


here = rocm_tuple(image_rocm)
# A ROCm 10 image carries AMD's device kernels for the arches named by its torch extras.
rocm10_devices = set(re.findall(r"device-(gfx[0-9a-z]+)", os.environ.get("IMAGE_TORCH_SPEC", "")))
# Every arch whl-next publishes a device extra for (Dockerfile.rocm's 10.1.0 check).
ROCM10_ARCHES = {"gfx908", "gfx90a", "gfx942", "gfx950", "gfx1010", "gfx1011", "gfx1012", "gfx1200", "gfx1201", "gfx1250"}
ROCM10_ARCHES |= {f"gfx103{i}" for i in range(7)} | {f"gfx110{i}" for i in range(4)} | {f"gfx115{i}" for i in range(4)}

# gfx -> (family, note). Families only: the marketing-name tables live in
# install.sh and studio/, and are kept in parity by their own test.
STRIX = {"gfx1150", "gfx1151", "gfx1152"}
RDNA4 = {"gfx1200", "gfx1201"}
FAMILY = {
    "gfx906": "GCN 5.1 / Vega 20",
    "gfx908": "CDNA 1",
    "gfx90a": "CDNA 2",
    "gfx940": "CDNA 3",
    "gfx941": "CDNA 3",
    "gfx942": "CDNA 3",
    "gfx1030": "RDNA 2",
    "gfx1031": "RDNA 2",
    "gfx1100": "RDNA 3",
    "gfx1101": "RDNA 3",
    "gfx1102": "RDNA 3",
    "gfx1150": "RDNA 3.5 APU",
    "gfx1151": "RDNA 3.5 APU",
    "gfx1152": "RDNA 3.5 APU",
    "gfx1200": "RDNA 4",
    "gfx1201": "RDNA 4",
}


def kfd_physical_archs():
    """gfx arches the KERNEL sees, from KFD topology sysfs. amdkfd writes
    gfx_target_version itself, so HSA_OVERRIDE_GFX_VERSION (a ROCr userland
    spoof, which run.sh forwards) cannot hide the silicon here. Encoding is
    major*10000 + minor*100 + stepping: 100303 is gfx1033, 110501 is gfx1151.
    Same reader as install.sh's _kfd_gfx_targets; empty when sysfs is not there."""
    out = []
    # UNSLOTH_KFD_TOPOLOGY: the regression tests stage a topology; unset in normal use
    root = os.environ.get("UNSLOTH_KFD_TOPOLOGY") or "/sys/class/kfd/kfd/topology/nodes"
    if not os.path.isdir(root):
        return out
    for node in sorted(os.listdir(root)):
        try:
            with open(os.path.join(root, node, "properties"), encoding = "utf-8") as fh:
                props = dict(ln.split(None, 1) for ln in fh if len(ln.split(None, 1)) == 2)
        except OSError:
            continue
        gtv = int(props.get("gfx_target_version", "0").strip() or 0)
        if props.get("vendor_id", "").strip() != "4098" or gtv <= 0:
            continue
        maj, mn, step = gtv // 10000 % 100, gtv // 100 % 100, gtv % 100
        if maj <= 0 or mn > 9 or step > 15:
            continue
        out.append(f"gfx{maj}{mn}{step:x}")
    return out


physical = kfd_physical_archs()
if physical:
    print(f"KFD reports: {' '.join(physical)}")
if "gfx1033" in physical and os.environ.get("HSA_OVERRIDE_GFX_VERSION"):
    print("ERROR: the kernel reports a gfx1033 (Van Gogh, Steam Deck) and HSA_OVERRIDE_GFX_VERSION is")
    print(f"       set ({os.environ['HSA_OVERRIDE_GFX_VERSION']}), which makes ROCm present it as another arch.")
    print("       gfx1033 computes incorrect results under ROCm whatever it is called (training")
    print("       diverges to NaN, studio/ROCM_RDNA2_APU.md), so this image refuses to train on it.")
    print("       UNSLOTH_SKIP_GPU_CHECK=1 bypasses this check; the results stay wrong.")
    sys.exit(1)

for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    arch = getattr(props, "gcnArchName", "").split(":")[0]  # strip e.g. :sramecc+
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}  arch={arch}  bf16={torch.cuda.is_bf16_supported()}")
    if not arch:
        continue
    fam = FAMILY.get(arch)
    if arch == "gfx1033":
        # Van Gogh (Steam Deck): forward math looks fine but training diverges to
        # NaN and fails gradcheck (studio/ROCM_RDNA2_APU.md); install.sh routes it
        # to CPU torch, a HIP-only image can only refuse. Spoofing gfx1030 hides
        # the silicon from this check, not the arithmetic.
        print(f"ERROR: {arch} (Van Gogh, Steam Deck) computes incorrect results under ROCm:")
        print("       training diverges to NaN even though forward passes look valid, so this")
        print("       image refuses to train on it. Use the CPU image path (unsloth/unsloth")
        print("       with UNSLOTH_ALLOW_CPU=1) or llama.cpp over Vulkan for inference.")
        print("       UNSLOTH_SKIP_GPU_CHECK=1 bypasses this check; the results stay wrong.")
        sys.exit(1)
    if here >= (10, 0):
        if arch in rocm10_devices:
            print(f"  -> {fam or arch}: AMD device kernels for {arch} on ROCm {image_rocm}")
        elif arch not in ROCM10_ARCHES:
            print(f"  NOTE: AMD's ROCm 10 wheels have no device kernels for {arch}, so this image cannot run on it.")
            if arch == "gfx906":
                print("        Use the gfx906 image: ROCM_VERSION=6.3.4 bash docker/build.sh --rocm --gfx gfx906")
            else:
                # every arch the ROCm 7 wheels carry is in ROCM10_ARCHES, so none of them has an image either
                print(f"        No prebuilt ROCm 7 wheels carry {arch} either; HSA_OVERRIDE_GFX_VERSION to the")
                print("        nearest built arch on the ROCm 7 image is the only route, and it may not work.")
        else:
            print(f"  NOTE: this ROCm {image_rocm} image carries device kernels for {' '.join(sorted(rocm10_devices))},")
            print(f"        not {arch}. Rebuild: ROCM_VERSION={image_rocm} ROCM_GFX={arch} bash docker/build.sh --rocm")
    elif image_gfx:
        if arch == image_gfx or (arch in RDNA4 and image_gfx in RDNA4):
            print(f"  -> {fam}: this image was built for {image_gfx}")
            if image_gfx == "gfx906":
                print("     (no bitsandbytes: no prebuilt gfx906 kernels, so load_in_4bit is unavailable)")
        elif image_gfx == "gfx906":
            print(f"  NOTE: this image was built for gfx906 (ROCm 6.3, no bitsandbytes), not {arch}.")
            print("        Use the generic image: unsloth/unsloth-rocm:latest (bash docker/build.sh --rocm).")
        elif arch in STRIX or arch in RDNA4:
            print(f"  NOTE: this image carries per-arch wheels for {image_gfx}, not {arch}. Rebuild:")
            print(f"          ROCM_GFX={arch} bash docker/build.sh --rocm")
        else:
            print(f"  NOTE: this image carries per-arch wheels for {image_gfx}, not {arch}, which has")
            print("        no per-arch index. Use the generic image: unsloth/unsloth-rocm:latest")
            print("        (bash docker/build.sh --rocm).")
    elif arch == "gfx906":
        if here >= (6, 4):
            print(f"  NOTE: {arch} ({fam}) has no kernels in ROCm {image_rocm}: AMD dropped it after 6.3,")
            print("        so rocBLAS will fail on the first matmul. Rebuild on the last ROCm that carries it")
            print("        (ROCM_GFX=gfx906 leaves out bitsandbytes, which has no gfx906 kernels):")
            print("          ROCM_GFX=gfx906 ROCM_VERSION=6.3.4 TORCH_INDEX_URL=https://download.pytorch.org/whl/rocm6.3 \\")
            print("            bash docker/build.sh --rocm")
        else:
            print(f"  -> {fam} (no prebuilt bitsandbytes kernels for gfx906: 4-bit needs a source build)")
    elif arch in STRIX or arch in RDNA4:
        print(f"  NOTE: {arch} ({fam}) runs best on AMD's per-arch wheels, which carry Strix/RDNA4")
        print("        fixes the generic rocm index lacks. Build that image with:")
        print(f"          ROCM_GFX={arch} bash docker/build.sh --rocm")
        print("        This generic image may still work; if training crashes, that is the fix.")
    elif fam and arch in (set(getattr(torch.cuda, "get_arch_list", list)()) or {arch}):
        print(f"  -> {fam}")
    else:
        print(f"  NOTE: {arch} is not in the list of arches these wheels are built for.")
        print("        Training may still work if ROCm can JIT-compile for it. If not, set")
        print("        HSA_OVERRIDE_GFX_VERSION to the nearest built arch (RDNA2 cards other")
        print("        than gfx1030: 10.3.0; RDNA3 other than gfx1100: 11.0.0).")

sys.exit(0)
PY

sync_notebooks
exec "$@"
