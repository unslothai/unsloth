#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
. "$SCRIPT_DIR/_harness.sh"
INSTALL_SH="${1:-$SCRIPT_DIR/../../install.sh}"
_FUNC_FILE=$(mktemp)
{
    for fn in _mirror_uv_project_config _mirror_configured _run_bounded _pypi_unsloth_admits_torch _torch_route_open _torch_index_url_leaf _cu130_torch213_route _cu130_torch213_platform _cu130_torch213_host_ok _torchaudio_for_torch_minor _torch_release_in_window _previous_torch_pin _dir_has_entries _macos_torch213_platform _newer_torch_index _install_torch_default_index; do
        sed -n "/^${fn}()/,/^}/p" "$INSTALL_SH"
        echo ""
    done
} > "$_FUNC_FILE"
# shellcheck disable=SC1090
. "$_FUNC_FILE"
rm -f "$_FUNC_FILE"
unset UNSLOTH_TORCH_UPGRADE

VENV_DIR=$(mktemp -d)
mkdir -p "$VENV_DIR/bin"
# $1: -c answer; $2: GIL answer (gil-enabled).
_stub_python() {
    printf '#!/bin/sh\ncase "$2" in *Py_GIL_DISABLED*) echo %s; exit 0 ;; esac\nif [ "$1" = "-c" ]; then echo %s; else exec python3 "$@"; fi\n' "${2:-gil-enabled}" "$1" > "$VENV_DIR/bin/python"
    chmod +x "$VENV_DIR/bin/python"
}
# The host's glibc minor; empty = not a readable glibc (musl).
GLIBC_MINOR=35
_uv_glibc_minor() { [ -n "$GLIBC_MINOR" ] || return 1; echo "$GLIBC_MINOR"; }
CU130="https://download.pytorch.org/whl/cu130"
_pypi_fixture() {
    printf '{"info": {"requires_dist": ["numpy", "%s", "torchvision"]}}' "$1" > "$VENV_DIR/pypi.json"
    export UNSLOTH_PYPI_JSON_URL="file://$VENV_DIR/pypi.json"
}
_pypi_fixture "torch<2.15.0,>=2.4.0"

echo "=== route: only cu130 + Linux/WSL + x86_64/aarch64 + Python 3.13 ==="
_stub_python 3.13
OS=linux; _ARCH=x86_64
assert_eq "linux x86_64 cu130 py3.13"      "yes" "$(_cu130_torch213_route "$CU130")"
assert_eq "trailing slash and query"       "yes" "$(_cu130_torch213_route "$CU130/?token=x")"
OS=wsl
assert_eq "wsl counts as linux"            "yes" "$(_cu130_torch213_route "$CU130")"
OS=linux
for leaf in cu128 cu126 cu124 cu118 cpu rocm7.2 xpu gfx1151; do
    assert_eq "leaf $leaf stays on the old window" "no" "$(_cu130_torch213_route "https://download.pytorch.org/whl/$leaf")"
done
OS=macos
assert_eq "macOS never"                    "no" "$(_cu130_torch213_route "$CU130")"
OS=linux; _ARCH=aarch64
assert_eq "linux aarch64 cu130 py3.13"     "yes" "$(_cu130_torch213_route "$CU130")"
_ARCH=armv7l
assert_eq "32-bit ARM never"               "no" "$(_cu130_torch213_route "$CU130")"
_ARCH=x86_64
for py in 3.11 3.12 3.14; do
    _stub_python "$py"
    assert_eq "Python $py never (cp313 wheels only)" "no" "$(_cu130_torch213_route "$CU130")"
done
_stub_python 3.13 gil-disabled
assert_eq "free-threaded 3.13 never (no cp313t torch 2.13)" "no" "$(_cu130_torch213_route "$CU130")"
assert_eq "free-threaded 3.13 keeps the preservation window" "yes" "$(_cu130_torch213_platform "$CU130")"
_stub_python 3.13
for minor in 28 31 34; do
    GLIBC_MINOR=$minor
    for arch in x86_64 aarch64; do
        _ARCH=$arch
        assert_eq "glibc 2.$minor $arch never (wheels need 2.35)" "no" "$(_cu130_torch213_route "$CU130")"
        assert_eq "glibc 2.$minor $arch keeps the preservation window" "yes" "$(_cu130_torch213_platform "$CU130")"
    done
done
GLIBC_MINOR=""
assert_eq "musl / unreadable glibc never"  "no" "$(_cu130_torch213_route "$CU130")"
GLIBC_MINOR=39
assert_eq "glibc 2.39 aarch64"             "yes" "$(_cu130_torch213_route "$CU130")"
GLIBC_MINOR=35; _ARCH=x86_64
rm -f "$VENV_DIR/bin/python"
assert_eq "no venv python never"           "no" "$(_cu130_torch213_route "$CU130")"

echo "=== route: only once the PyPI release admits torch 2.14 ==="
_stub_python 3.13
assert_eq "release admits 2.14"            "yes" "$(_cu130_torch213_route "$CU130")"
_pypi_fixture "torch<2.14.0,>=2.4.0"
assert_eq "release still capped below 2.14" "no" "$(_cu130_torch213_route "$CU130")"
_pypi_fixture "torch>=2.4.0"
assert_eq "uncapped release"               "yes" "$(_cu130_torch213_route "$CU130")"
# One range per platform, as in 2026.12.17: the line for this system decides.
_two_ranges() {
    printf '{"info": {"requires_dist": ["torch<%s,>=2.4.0; sys_platform != \\"win32\\" or platform_machine == \\"ARM64\\"", "torch<%s,>=2.4.0; sys_platform == \\"win32\\" and platform_machine != \\"ARM64\\""]}}' "$1" "$2" > "$VENV_DIR/pypi.json"
}
_two_ranges 2.17.0 2.15.0
assert_eq "one range per platform"         "yes" "$(_cu130_torch213_route "$CU130")"
_two_ranges 2.14.0 2.15.0
assert_eq "the Windows range does not count here" "no" "$(_cu130_torch213_route "$CU130")"
_pypi_fixture "torch<2.15.0,>=2.4.0 ; extra == \\\"x\\\""
assert_eq "extra-only torch is no evidence" "no" "$(_cu130_torch213_route "$CU130")"
export UNSLOTH_PYPI_JSON_URL="http://127.0.0.1:9/unreachable"
assert_eq "unreachable index keeps the old window" "no" "$(_cu130_torch213_route "$CU130")"
_pypi_fixture "torch<2.15.0,>=2.4.0"
assert_eq "UV_EXCLUDE_NEWER keeps the old window" "no" "$(UV_EXCLUDE_NEWER=2026-06-01T00:00:00Z _cu130_torch213_route "$CU130")"
assert_eq "UV_EXCLUDE_NEWER_PACKAGE keeps the old window" "no" "$(UV_EXCLUDE_NEWER_PACKAGE=unsloth=2026-06-01T00:00:00Z _cu130_torch213_route "$CU130")"
assert_eq "empty cutoff is no cutoff" "yes" "$(UV_EXCLUDE_NEWER= _cu130_torch213_route "$CU130")"
for off in 1 true TRUE yes on " 1 "; do
    assert_eq "UV_OFFLINE='$off' keeps the old window" "no" "$(UV_OFFLINE="$off" _cu130_torch213_route "$CU130")"
done
for off in 0 false no ""; do
    assert_eq "UV_OFFLINE='$off' is online" "yes" "$(UV_OFFLINE="$off" _cu130_torch213_route "$CU130")"
done
assert_eq "UV_DEFAULT_INDEX keeps the old window" "no" "$(UV_DEFAULT_INDEX=https://mirror.example/simple _cu130_torch213_route "$CU130")"
assert_eq "UV_INDEX_URL keeps the old window" "no" "$(UV_INDEX_URL=https://mirror.example/simple _cu130_torch213_route "$CU130")"
_UVCFG="$VENV_DIR/uv.toml"; printf '[[index]]\nurl = "https://mirror.example/simple"\ndefault = true\n' > "$_UVCFG"
assert_eq "uv.toml index keeps the old window" "no" "$(UV_CONFIG_FILE="$_UVCFG" _cu130_torch213_route "$CU130")"

_MIRROR_PYPI=https://tuna.mirrors.cernet.edu.cn/pypi/web/simple
_MIRROR_CALL=$(sed -n '/^_uv_index_by_user=no$/,/^_mirror_fallback$/p' "$INSTALL_SH")
_route_after_fallback() (
    _mirror_fallback() { [ -n "${UV_DEFAULT_INDEX:-}" ] || export UV_DEFAULT_INDEX=https://tuna.mirrors.cernet.edu.cn/pypi/web/simple; }
    eval "${_MIRROR_CALL:-_mirror_fallback}"
    _cu130_torch213_route "$CU130"
)
assert_eq "a mirror the installer picked keeps the route open" "yes" "$(_route_after_fallback)"
assert_eq "a user's index still keeps the old window after the fallback" "no" "$(UV_DEFAULT_INDEX=https://mirror.example/simple _route_after_fallback)"
assert_eq "a mirror an earlier installer run picked keeps it open too" "yes" "$(_UNSLOTH_MIRROR_PROBED=1 UV_DEFAULT_INDEX=$_MIRROR_PYPI _route_after_fallback)"
assert_eq "... not the same mirror marked as the user's" "no" "$(_UNSLOTH_MIRROR_PROBED=user UV_DEFAULT_INDEX=$_MIRROR_PYPI _route_after_fallback)"
assert_eq "... nor a user's index beside it" "no" "$(_UNSLOTH_MIRROR_PROBED=1 UV_DEFAULT_INDEX=$_MIRROR_PYPI UV_INDEX=https://mirror.example/simple _route_after_fallback)"

echo "=== a mirror the installer picked answers before PyPI ==="
cat > "$VENV_DIR/mirror.py" <<'PY'
import gzip, http.server, json, sys, time
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        pin = {"/open": "torch<2.15.0,>=2.4.0", "/capped": "torch<2.14.0,>=2.4.0", "/old": "numpy", "/slow": "torch<2.15.0,>=2.4.0"}.get(self.path[:-len("/pypi/web/json/unsloth")])
        ok = pin and self.path.endswith("/pypi/web/json/unsloth") and self.headers["User-Agent"] == "unsloth-installer"
        body = json.dumps({"info": {"requires_dist": [pin]}}).encode() if ok else b"no"
        zipped = "gzip" in self.headers.get("Accept-Encoding", "")
        if self.path.startswith("/slow/"):
            time.sleep(10)
        self.send_response(200 if ok else 403)
        if zipped:
            self.send_header("Content-Encoding", "gzip")
            body = gzip.compress(body)
        self.end_headers()
        if self.path.startswith("/slow/"):
            time.sleep(10)
        self.wfile.write(body)
    def log_message(self, *a): pass
s = http.server.HTTPServer(("127.0.0.1", 0), H)
print(s.server_port, flush = True)
s.serve_forever()
PY
python3 "$VENV_DIR/mirror.py" > "$VENV_DIR/port" & _MIRROR_PID=$!
for _ in 1 2 3 4 5 6 7 8 9 10; do [ -s "$VENV_DIR/port" ] && break; sleep 1; done
_MIRROR="http://127.0.0.1:$(cat "$VENV_DIR/port")"
_answer_through() (
    unset UNSLOTH_PYPI_JSON_URL http_proxy HTTP_PROXY all_proxy ALL_PROXY
    export https_proxy=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9
    _mirror_fallback() { [ -n "${UV_DEFAULT_INDEX:-}" ] || export UV_DEFAULT_INDEX="$_MIRROR/$1/pypi/web/simple"; }
    eval "$_MIRROR_CALL"
    [ -z "${2:-}" ] || _run_bounded() { shift 4; echo "$*"; }
    _pypi_unsloth_admits_torch 2.14.1
)
_MIRROR_CALL=$(printf '%s' "$_MIRROR_CALL" | sed 's/^_mirror_fallback$/_mirror_fallback "$1"/')
assert_eq "PyPI blocked: the mirror's release opens the route" "yes" "$(_answer_through open)"
assert_eq "the mirror's no is final" "the newest Unsloth release does not allow it yet" "$(_answer_through capped)"
assert_eq "an old copy without torch is no answer" "neither the PyPI mirror nor PyPI answered" "$(_answer_through old)"
assert_eq "a mirror without the file is no answer" "neither the PyPI mirror nor PyPI answered" "$(_answer_through missing)"
_t0=$(date +%s)
assert_eq "a mirror slow in headers and body gets 15 s in all" "neither the PyPI mirror nor PyPI answered" "$(_answer_through slow)"
assert_eq "... and leaves PyPI its own 15 s" "yes" "$([ $(( $(date +%s) - _t0 )) -lt 19 ] && echo yes)"
_owner() (  # the marker a Studio started by install.sh inherits
    _mirror_fallback() { export _UNSLOTH_MIRROR_PROBED="${_UNSLOTH_MIRROR_PROBED:-1}"; }
    eval "$(sed -n '/^_uv_index_by_user=no$/,/^\[ .*_UNSLOTH_MIRROR_PROBED=/p' "$INSTALL_SH")"
    echo "$_UNSLOTH_MIRROR_PROBED"
)
assert_eq "a picked mirror is marked as picked" "1" "$(_owner)"
assert_eq "... and stays so in a run that inherits it" "1" "$(_UNSLOTH_MIRROR_PROBED=1 UV_DEFAULT_INDEX=$_MIRROR_PYPI _owner)"
assert_eq "the user's own index is marked as the user's" "user" "$(UV_DEFAULT_INDEX=https://tuna.mirrors.cernet.edu.cn/pypi/web/simple _owner)"
_asked() (
    unset UNSLOTH_PYPI_JSON_URL
    _run_bounded() { shift 5; echo "$*" > "$VENV_DIR/asked"; }
    "$@" >/dev/null; cat "$VENV_DIR/asked"
)
_uv_index_by_user=no
assert_eq "the mirror first, then PyPI" "https://m.example/pypi/web/json/unsloth https://pypi.org/pypi/unsloth/json" \
    "$(UV_DEFAULT_INDEX=https://m.example/pypi/web/simple _asked _pypi_unsloth_admits_torch 2.14.1)"
assert_eq "no mirror picked: PyPI alone" "https://pypi.org/pypi/unsloth/json" "$(_asked _pypi_unsloth_admits_torch 2.14.1)"
assert_eq "UNSLOTH_PYPI_JSON_URL is asked alone" "UNSLOTH_PYPI_JSON_URL did not answer" \
    "$(UV_DEFAULT_INDEX="$_MIRROR/open/pypi/web/simple" UNSLOTH_PYPI_JSON_URL=http://127.0.0.1:9/x _pypi_unsloth_admits_torch 2.14.1)"
unset _uv_index_by_user
kill "$_MIRROR_PID" 2>/dev/null || true

echo "=== an asked-for upgrade says why it does not happen ==="
_said() (
    substep() { printf '%s' "$1"; }
    _PREV_TORCH_VER="$1"; UNSLOTH_TORCH_UPGRADE="${3-1}"
    _torch_route_open "$2" && printf open; true
)
assert_eq "an open route says nothing" "open" "$(_said 2.11.0+cu130 yes)"
for why in "UV_OFFLINE=1|offline mode is on (UV_OFFLINE)" "UV_EXCLUDE_NEWER=2026-01-01|an upload cutoff is set (UV_EXCLUDE_NEWER)" \
    "UV_DEFAULT_INDEX=https://mirror.example/simple|uv is set to use your own package index" \
    "_pin=torch<2.14.0,>=2.4.0|the newest Unsloth release does not allow it yet" "UNSLOTH_PYPI_JSON_URL=|PyPI did not answer"; do
    assert_eq "says: ${why#*|}" "[WARN] not upgrading PyTorch to 2.14: ${why#*|}" "$(
        export https_proxy=http://127.0.0.1:9 "${why%%|*}"
        [ -z "${_pin:-}" ] || _pypi_fixture "$_pin"
        _said 2.11.0+cu130 "$(_pypi_unsloth_admits_torch 2.14.1)")"
done
assert_eq "a home already on 2.14 is told nothing" "" "$(_said 2.14.1+cu130 "PyPI did not answer")"
assert_eq "an install nobody asked to upgrade says nothing" "" "$(_said 2.11.0+cu130 "PyPI did not answer" 0)"

echo "=== preservation never waits on PyPI; only a fresh home takes 2.14 ==="
_PRESERVE_BLOCK=$(sed -n '/^_PRESERVE_TORCH_CONSTRAINT="\$TORCH_CONSTRAINT"$/,/^    TORCHVISION_CONSTRAINT="\$_CU130_NEW_INSTALL_VISION"$/p' "$INSTALL_SH"; echo fi)
assert_eq "block found in install.sh" "yes" "$(printf '%s' "$_PRESERVE_BLOCK" | grep -q _CU130_NEW_INSTALL_ROUTE && echo yes)"
substep() { :; }
_CU130_TORCH_CEILING="2.15.0"; _CU130_NEW_INSTALL_TORCH="torch>=2.14.1,<2.15.0"; _CU130_NEW_INSTALL_VISION="torchvision>=0.29.0,<0.30.0"; _CU130_NEW_INSTALL_FLOOR="2.14.1"; SKIP_TORCH=false; TORCH_INDEX_URL="$CU130"; PACKAGE_NAME="unsloth"
_run_block() {  # $1 existing-install flag, $2 previous torch version
    _EXISTING_INSTALL="$1"; _PREV_TORCH_VER="$2"
    TORCH_CONSTRAINT="torch>=2.4,<2.12.0"; TORCHVISION_CONSTRAINT="torchvision>=0.19,<0.27.0"
    eval "$_PRESERVE_BLOCK"
}
for gate in unreachable capped open; do
    case "$gate" in
        unreachable) export UNSLOTH_PYPI_JSON_URL="http://127.0.0.1:9/unreachable" ;;
        capped) _pypi_fixture "torch<2.14.0,>=2.4.0" ;;
        open) _pypi_fixture "torch<2.15.0,>=2.4.0" ;;
    esac
    _run_block true "2.13.0+cu130"
    assert_eq "PyPI $gate: existing 2.13 kept" "torch==2.13.0" "$TORCH_CONSTRAINT"
    assert_eq "PyPI $gate: kept pin falls back to the old default" "torch>=2.4,<2.12.0" "$_PREV_FALLBACK_CONSTRAINT"
    _run_block true "2.11.0+cu130"
    assert_eq "PyPI $gate: existing 2.11 kept" "torch==2.11.0" "$TORCH_CONSTRAINT"
    _run_block true ""
    assert_eq "PyPI $gate: existing home with unreadable torch stays on the old default" "torch>=2.4,<2.12.0" "$TORCH_CONSTRAINT"
    _run_block false ""
    want="torch>=2.4,<2.12.0"; [ "$gate" = open ] && want="torch>=2.14.1,<2.15.0"
    assert_eq "PyPI $gate: fresh home default" "$want" "$TORCH_CONSTRAINT"
done
UNSLOTH_TORCH_UPGRADE=1; _run_block true "2.11.0+cu130"; unset UNSLOTH_TORCH_UPGRADE
assert_eq "UNSLOTH_TORCH_UPGRADE=1 moves an existing home to 2.14" "torch>=2.14.1,<2.15.0" "$TORCH_CONSTRAINT"
PACKAGE_NAME="unsloth-fork"; _run_block false ""; PACKAGE_NAME="unsloth"
assert_eq "--package other than unsloth: fresh home keeps the old default" "torch>=2.4,<2.12.0" "$TORCH_CONSTRAINT"
assert_eq "--package other than unsloth: window still wide" "torch>=2.4,<2.15.0" "$_PRESERVE_TORCH_CONSTRAINT"
PACKAGE_NAME="Unsloth"; _run_block false ""; PACKAGE_NAME="unsloth"
assert_eq "--package Unsloth is unsloth" "torch>=2.14.1,<2.15.0" "$TORCH_CONSTRAINT"
for gate in unreachable capped; do
    case "$gate" in
        unreachable) export UNSLOTH_PYPI_JSON_URL="http://127.0.0.1:9/unreachable" ;;
        capped) _pypi_fixture "torch<2.14.0,>=2.4.0" ;;
    esac
    UNSLOTH_TORCH_UPGRADE=1
    _run_block true "2.13.0+cu130"
    assert_eq "upgrade with PyPI $gate keeps a resident 2.13" "torch==2.13.0" "$TORCH_CONSTRAINT"
    _run_block true "2.10.0+cu128"
    assert_eq "upgrade with PyPI $gate still moves 2.10 to the default" "torch>=2.4,<2.12.0" "$TORCH_CONSTRAINT"
    assert_eq "upgrade with PyPI $gate says so" "[WARN] not upgrading PyTorch to 2.14" "$(substep() { printf '%.36s' "$1"; }; _run_block true "2.11.0+cu130")"
    unset UNSLOTH_TORCH_UPGRADE
done
echo "=== Linux x86_64 and aarch64 new installs take torch 2.14 ==="
_SPEC_BLOCK=$(sed -n '/^_CU130_NEW_INSTALL_TORCH=/,/^_CU130_NEW_INSTALL_FLOOR=/p' "$INSTALL_SH")
assert_eq "spec block found in install.sh" "yes" "$(printf '%s' "$_SPEC_BLOCK" | grep -q '_CU130_NEW_INSTALL_FLOOR=' && echo yes)"
_specs_for() {  # $1 OS, $2 arch -> "torch | torchvision | floor"
    (OS="$1"; _ARCH="$2"; eval "$_SPEC_BLOCK"; echo "$_CU130_NEW_INSTALL_TORCH | $_CU130_NEW_INSTALL_VISION | $_CU130_NEW_INSTALL_FLOOR")
}
for host in "linux x86_64" "wsl x86_64" "linux aarch64" "linux arm64" "wsl aarch64"; do
    # shellcheck disable=SC2086
    assert_eq "$host takes 2.14" "torch>=2.14.1,<2.15.0 | torchvision>=0.29.0,<0.30.0 | 2.14.1" "$(_specs_for $host)"
done
assert_eq "the 2.14 window sits under the keep ceiling" "yes" \
    "$(_torch_release_in_window 2.14.1 "torch>=2.4,<$_CU130_TORCH_CEILING")"
for lock in vllm sglang; do
    assert_eq "$lock has a lock on the new-install torch" "yes" \
        "$(grep -q "^torch==${_CU130_NEW_INSTALL_FLOOR}\([^0-9.]\|\$\)" "$SCRIPT_DIR/../../studio/backend/requirements/engines/$lock-linux-cu130-torch214.in" && echo yes)"
done
for arch in x86_64 aarch64; do
    OS=linux; _ARCH=$arch; eval "$_SPEC_BLOCK"
    _pypi_fixture "torch<2.15.0,>=2.4.0"
    _run_block false ""
    assert_eq "$arch fresh home takes 2.14" "torch>=2.14.1,<2.15.0" "$TORCH_CONSTRAINT"
    assert_eq "$arch fresh home takes torchvision 0.29" "torchvision>=0.29.0,<0.30.0" "$TORCHVISION_CONSTRAINT"
    for prev in 2.14.0 2.13.0 2.14.1 2.11.0 2.10.0; do
        _run_block true "$prev+cu130"
        assert_eq "$arch existing $prev kept" "torch==$prev" "$TORCH_CONSTRAINT"
    done
    _run_block true ""
    assert_eq "$arch existing home with unreadable torch stays on the old default" "torch>=2.4,<2.12.0" "$TORCH_CONSTRAINT"
    UNSLOTH_TORCH_UPGRADE=1; _run_block true "2.13.0+cu130"; unset UNSLOTH_TORCH_UPGRADE
    assert_eq "$arch UNSLOTH_TORCH_UPGRADE=1 moves 2.13 to 2.14" "torch>=2.14.1,<2.15.0" "$TORCH_CONSTRAINT"
    assert_eq "$arch route gate asks PyPI for 2.14" "yes" "$(_cu130_torch213_route "$CU130")"
    _pypi_fixture "torch<2.14.0,>=2.4.0"
    assert_eq "$arch route gate closed by a <2.14 cap" "no" "$(_cu130_torch213_route "$CU130")"
    _run_block false ""
    assert_eq "$arch: PyPI release capped below 2.14 keeps the old default" "torch>=2.4,<2.12.0" "$TORCH_CONSTRAINT"
    UNSLOTH_TORCH_UPGRADE=1; _run_block true "2.13.0+cu130"; unset UNSLOTH_TORCH_UPGRADE
    assert_eq "$arch: capped PyPI upgrade keeps a resident 2.13" "torch==2.13.0" "$TORCH_CONSTRAINT"
done
echo "=== a home on torch 2.15 / 2.16 keeps it, from its own index ==="
OS=linux; _ARCH=x86_64
eval "$(grep -E '^_KEPT_TORCH_CEILING=' "$INSTALL_SH")"
_pypi_fixture "torch<2.16.0,>=2.4.0"
WHL="https://download.pytorch.org/whl"
_kept() {  # $1 previous version, $2 index of this host -> "torch pin, index"
    TORCH_INDEX_URL="$2"; _run_block true "$1"; echo "$TORCH_CONSTRAINT ${TORCH_INDEX_URL##*/}"; TORCH_INDEX_URL="$CU130"
}
for arch in x86_64 aarch64; do for py in 3.12 3.13; do
    _ARCH=$arch; _stub_python $py
    assert_eq "$arch py$py 2.15.0+cu132"  "torch==2.15.0 cu132" "$(_kept 2.15.0+cu132 "$CU130")"
    assert_eq "$arch py$py 2.16.0+cu132"  "torch==2.16.0 cu132" "$(_kept 2.16.0+cu132 "$CU130")"
    assert_eq "$arch py$py 2.16.0+cu134"  "torch==2.16.0 cu134" "$(_kept 2.16.0+cu134 "$CU130")"
    assert_eq "$arch py$py cu135 has no torchaudio, cu134 has the same torch" "torch==2.16.0 cu134" "$(_kept 2.16.0+cu135 "$CU130")"
done; done
_ARCH=x86_64
assert_eq "CPU home"                      "torch==2.16.0 cpu"   "$(_kept 2.16.0+cpu "$WHL/cpu")"
assert_eq "UNSLOTH_TORCH_UPGRADE=1 never moves 2.16 down" "torch==2.16.0 cu132" "$(UNSLOTH_TORCH_UPGRADE=1; _kept 2.16.0+cu132 "$CU130")"
assert_eq "a CUDA 12 driver cannot run it" "torch>=2.4,<2.12.0 cu128" "$(_kept 2.16.0+cu132 "$WHL/cu128")"
assert_eq "nightlies are not kept"        "torch>=2.4,<2.12.0 cu130" "$(_kept 2.16.0.dev20261126+cu132 "$CU130")"
assert_eq "2.17 is not validated"         "torch>=2.4,<2.12.0 cu130" "$(_kept 2.17.0+cu134 "$CU130")"
_torch_index_pinned=true
assert_eq "cu130 named by the user wins"  "torch>=2.4,<2.12.0 cu130" "$(_kept 2.16.0+cu132 "$CU130")"
assert_eq "cu134 named by the user keeps the release" "torch==2.16.0 cu134" "$(_kept 2.16.0+cu132 "$WHL/cu134")"
echo "=== an index with nothing below torch 2.12 names its own specs ==="
_fresh() { TORCH_INDEX_URL="$WHL/$1"; _run_block "${2:-false}" "${3:-}"; echo "$TORCH_CONSTRAINT | $TORCHVISION_CONSTRAINT"; TORCH_INDEX_URL="$CU130"; }
assert_eq "cu132 stays on the new-install torch" "torch>=2.14.1,<2.15.0 | torchvision>=0.29.0,<0.30.0" "$(_fresh cu132)"
assert_eq "cu134 has only 2.15 / 2.16"    "torch>=2.15.0,<2.17.0 | torchvision>=0.29.2,<0.30.0" "$(_fresh cu134)"
assert_eq "cu132 keeps a resident 2.13"   "torch==2.13.0" "$(_fresh cu132 true 2.13.0+cu130 | sed 's/ .*//')"
assert_eq "cu134 cannot keep a resident 2.11" "torch>=2.15.0,<2.17.0 | torchvision>=0.29.2,<0.30.0" "$(_fresh cu134 true 2.11.0+cu130)"
assert_eq "cu128 specs untouched"         "torch>=2.4,<2.12.0 | torchvision>=0.19,<0.27.0" "$(_fresh cu128)"
_torch_index_pinned=false
echo "=== the kept trio, and the fallback when it cannot be installed ==="
_torch_spec_with_extra() { printf '%s' "$1"; }
_strip_index_url_credentials() { printf '%s' "$1"; }
_INSTALL_LOG=$(mktemp); _VENV_PY=py
run_install_cmd_retry() { shift 6; echo "$*" >> "$_INSTALL_LOG"; case "$*" in *"${_UNAVAILABLE:-none}"*) return 1 ;; esac; }
_run_block true 2.16.0+cu134; : > "$_INSTALL_LOG"; _install_torch_default_index
assert_eq "torch 2.16 pairs torchvision 0.29.2 and torchaudio 2.11" "torch==2.16.0 torchvision>=0.29.2,<0.30.0 torchaudio==2.11.* --default-index $WHL/cu134" "$(cat "$_INSTALL_LOG")"
TORCH_INDEX_URL="$CU130"; TORCHAUDIO_CONSTRAINT="torchaudio>=2.4,<2.12.0"; _UNAVAILABLE=cu134; _run_block true 2.16.0+cu134; : > "$_INSTALL_LOG"; _install_torch_default_index; _UNAVAILABLE=""
assert_eq "the fallback goes back to this host's index" "torch>=2.4,<2.12.0 torchvision>=0.19,<0.27.0 torchaudio>=2.4,<2.12.0 --default-index $CU130" "$(tail -n 1 "$_INSTALL_LOG")"
rm -f "$_INSTALL_LOG"

OS=linux; _ARCH=x86_64; TORCH_INDEX_URL="$CU130"
_pypi_fixture "torch<2.15.0,>=2.4.0"
_stub_python 3.12
_run_block false ""
assert_eq "Python 3.12 keeps the old window" "torch>=2.4,<2.12.0" "$_PRESERVE_TORCH_CONSTRAINT"
_stub_python 3.13
assert_eq "legacy layout records its torch before migrating" "yes" \
    "$(grep -q '"\$STUDIO_HOME"/.venv/lib/python\*/site-packages/torch/version.py' "$INSTALL_SH" && echo yes)"

echo "=== a home with any earlier environment is an existing install ==="
_DETECT_BLOCK=$(awk '/^_EXISTING_INSTALL=false$/{p=1} p&&/^if \[ "\$SKIP_TORCH" = true \] && \[ "\$MAC_INTEL" = true \]/{exit} p' "$INSTALL_SH")
assert_eq "detection block found in install.sh" "yes" "$(printf '%s' "$_DETECT_BLOCK" | grep -q _EXISTING_INSTALL=true && echo yes)"
_detect() (  # $1 home; prints existing flag and recorded torch
    STUDIO_HOME="$1"; VENV_DIR="$1/unsloth_studio"; _STUDIO_HOME_REDIRECT=""; SKIP_TORCH=false
    eval "$_DETECT_BLOCK"
    echo "$_EXISTING_INSTALL $_PREV_TORCH_VER"
)
_H=$(mktemp -d)
assert_eq "empty home is new" "false " "$(_detect "$_H/empty")"
mkdir -p "$_H/dangling/.venv/bin" "$_H/dangling/.venv/lib/python3.13/site-packages/torch"
ln -s /nonexistent/python3 "$_H/dangling/.venv/bin/python"
echo "__version__ = '2.11.0+cu130'" > "$_H/dangling/.venv/lib/python3.13/site-packages/torch/version.py"
assert_eq "legacy .venv with a dangling python keeps its torch" "true 2.11.0" "$(_detect "$_H/dangling" | sed 's/+.*//')"
mkdir -p "$_H/nopython/.venv/lib"
assert_eq "legacy .venv without python or torch is still existing" "true " "$(_detect "$_H/nopython")"
rm -rf "${_H:?}"

echo "=== preservation window keeps every existing 2.4-2.14 release ==="
PRESERVE='torch>=2.4,<2.15.0'
for v in 2.4.0+cu121 2.10.0+cu128 2.11.0+cu130 2.12.1+cu130 2.13.0+cu130 2.14.0+cu130 2.11.0; do
    assert_eq "keeps $v" "torch==${v%%+*}" "$(_previous_torch_pin "$v" "$PRESERVE")"
done
assert_eq "2.15 is outside the window"     "" "$(_previous_torch_pin '2.15.0+cu130' "$PRESERVE")"
assert_eq "nightly never pins"             "" "$(_previous_torch_pin '2.14.0.dev20260801+cu130' "$PRESERVE")"
UNSLOTH_TORCH_UPGRADE=1
assert_eq "UNSLOTH_TORCH_UPGRADE=1 opts out" "" "$(_previous_torch_pin '2.11.0+cu130' "$PRESERVE")"
unset UNSLOTH_TORCH_UPGRADE
# The new-install spec must never be the preservation window: that would upgrade 2.11 users.
assert_eq "new-install spec alone would drop a kept 2.11" "" "$(_previous_torch_pin '2.11.0+cu130' 'torch>=2.13.0,<2.14.0')"
assert_eq "kept pin is evaluated against the preservation window" "yes" \
    "$(grep -q '_prev_pin=$(_previous_torch_pin "$_PREV_TORCH_VER" "$_PRESERVE_TORCH_CONSTRAINT")' "$INSTALL_SH" && echo yes)"
assert_eq "new-install spec is torch 2.14" "yes" \
    "$(grep -q '^_CU130_NEW_INSTALL_TORCH="torch>=2.14.1,<2.15.0"$' "$INSTALL_SH" && echo yes)"

echo "=== torchaudio pairing for a kept minor ==="
assert_eq "2.10 -> 2.10"  "torchaudio==2.10.*" "$(_torchaudio_for_torch_minor 10)"
assert_eq "2.11 -> 2.11"  "torchaudio==2.11.*" "$(_torchaudio_for_torch_minor 11)"
assert_eq "2.12 -> 2.11"  "torchaudio==2.11.*" "$(_torchaudio_for_torch_minor 12)"
assert_eq "2.13 -> 2.11"  "torchaudio==2.11.*" "$(_torchaudio_for_torch_minor 13)"
assert_eq "2.14 -> 2.11"  "torchaudio==2.11.*" "$(_torchaudio_for_torch_minor 14)"
assert_eq "2.9 -> 2.9"    "torchaudio==2.9.*"  "$(_torchaudio_for_torch_minor 9)"

rm -rf "${VENV_DIR:?}"
summary
