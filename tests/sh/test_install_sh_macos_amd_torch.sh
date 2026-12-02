#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

set -euo pipefail

install_sh="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)/install.sh"
case_dir="$(mktemp -d "${TMPDIR:-/tmp}/unsloth-macos-amd.XXXXXX")"
trap 'rm -rf -- "$case_dir"' EXIT
mkdir -p "$case_dir/shims" "$case_dir/venv/bin"

cat > "$case_dir/shims/uname" <<'MOCK'
#!/bin/sh
case "$1" in
    -s) printf '%s\n' "${MOCK_OS:-Darwin}" ;;
    -m) printf '%s\n' "${MOCK_ARCH:-x86_64}" ;;
    *) exit 2 ;;
esac
MOCK
cat > "$case_dir/shims/sw_vers" <<'MOCK'
#!/bin/sh
[ "$1" = -productVersion ] || exit 2
printf '%s\n' "${MOCK_MACOS:-15.6}"
MOCK
cat > "$case_dir/shims/system_profiler" <<'MOCK'
#!/bin/sh
[ "$1" = SPDisplaysDataType ] || exit 2
printf '      %s\n' "${MOCK_GPU:-Chipset Model: AMD Radeon Pro 5300M}"
MOCK
cat > "$case_dir/shims/uv" <<'MOCK'
#!/bin/sh
printf '%s\n' "$@" > "$MOCK_CALL_LOG"
while [ "$#" -gt 1 ]; do
    case "$1" in
        -r) cp "$2" "$MOCK_CALL_LOG.toml" ;;
        --excludes) cp "$2" "$MOCK_CALL_LOG.excludes" ;;
    esac
    shift
done
exit "${MOCK_UV_RC:-0}"
MOCK
cat > "$case_dir/venv/bin/python" <<'MOCK'
#!/bin/sh
[ "$1" = -I ] || exit 2
if [ "$2" = - ]; then
    exec "$MOCK_REAL_PYTHON" "$@"
fi
[ "$2" = -c ] || exit 2
case "$3" in *'hasattr(torch.backends.mps, "matmul")'*) ;; *) exit 2 ;; esac
printf '%s\n' "$4" "$5" >> "$MOCK_CALL_LOG"
exit "${MOCK_PYTHON_RC:-0}"
MOCK
chmod +x "$case_dir/shims/"* "$case_dir/venv/bin/python"
MOCK_REAL_PYTHON=$(command -v python3)
export MOCK_REAL_PYTHON
export PATH="$case_dir/shims:/usr/bin:/bin"
export MOCK_CALL_LOG="$case_dir/uv-call"
unset UNSLOTH_TORCH_INDEX_URL UNSLOTH_TORCH_INDEX_FAMILY UNSLOTH_NO_TORCH_MPS_AMD UNSLOTH_NO_TORCH

# Extract only parser and route definitions. Sourcing the whole installer can modify a live venv.
sed -n '/^# ── Parse flags/,/^if \[ "\$_VERBOSE"/{ /^if \[ "\$_VERBOSE"/!p; }' "$install_sh" > "$case_dir/flags"
printf ':\n' >> "$case_dir/flags"
for name in _macos_amd_has_gpu _macos_amd_torch_pair _macos_amd_torch_requested _install_macos_amd_torch \
    _print_macos_amd_gpu_banner _unsloth_torch_package_spec _install_unsloth_core_with_torch; do
    sed -n "/^${name}()/,/^}/p" "$install_sh" >> "$case_dir/functions"
done
sed -n '/^_install_torch_index_pair() (/,/^)/p' "$install_sh" >> "$case_dir/functions"
sed -n '/^_MACOS_AMD_TORCH_INSTALLED=false/,/^_torch_index_pinned=false/{ /^_torch_index_pinned=false/!p; }' "$install_sh" > "$case_dir/install-transition"
source "$case_dir/functions"

expect_failure() {
    if "$@"; then
        printf 'Expected failure: %s\n' "$*" >&2
        exit 1
    fi
}

expect_failure_with_env() (
    export "$1"
    expect_failure "$2"
)

assert_pair() {
    local actual
    actual="$(MOCK_MACOS="$1" _macos_amd_torch_pair)"
    [[ "$actual" == "$2" ]]
}

assert_pair 15.0 '2.15.0 0.29.2'
assert_pair 26.1 '2.15.0 0.29.2'
assert_pair 14.0 '2.14.1 0.28.0'
assert_pair 14.7.1 '2.14.1 0.28.0'
expect_failure_with_env MOCK_MACOS=13.7 _macos_amd_torch_pair
expect_failure_with_env MOCK_MACOS=bad _macos_amd_torch_pair

_macos_amd_has_gpu
MOCK_GPU='Vendor: ATI (0x1002)' _macos_amd_has_gpu
expect_failure_with_env MOCK_ARCH=arm64 _macos_amd_has_gpu
expect_failure_with_env MOCK_OS=Linux _macos_amd_has_gpu
expect_failure_with_env MOCK_GPU='Chipset Model: Intel Iris Plus Graphics' _macos_amd_has_gpu
expect_failure_with_env _MAC_ROSETTA=true _macos_amd_has_gpu

(
    source "$case_dir/flags"
    [[ "$_NO_TORCH_MPS_AMD" == false && -z "${UNSLOTH_TORCH_INDEX_URL:-}" ]]
)
(
    export UNSLOTH_TORCH_INDEX_URL=https://env.example/simple
    source "$case_dir/flags" --torch-index https://flag.example/simple --no-torch-mps-amd
    [[ "$UNSLOTH_TORCH_INDEX_URL" == https://flag.example/simple && "$_NO_TORCH_MPS_AMD" == true ]]
)
(
    export UNSLOTH_NO_TORCH_MPS_AMD=1 UNSLOTH_TORCH_INDEX_URL=https://env.example/simple
    source "$case_dir/flags"
    [[ "$_NO_TORCH_MPS_AMD" == true && "$UNSLOTH_TORCH_INDEX_URL" == https://env.example/simple ]]
)
if (source "$case_dir/flags" --torch-index) >/dev/null 2>&1; then
    echo 'Expected a missing torch-index argument to fail' >&2
    exit 1
fi
if (source "$case_dir/flags" --torch-index --no-torch) >/dev/null 2>&1; then
    echo 'Expected an option in place of the URL to fail' >&2
    exit 1
fi

MAC_INTEL=true _MAC_ROSETTA=false _NO_TORCH_FLAG=false _NO_TORCH_MPS_AMD=false _ti_url_trim=""
_macos_amd_torch_requested
expect_failure_with_env MAC_INTEL=false _macos_amd_torch_requested
expect_failure_with_env _NO_TORCH_FLAG=true _macos_amd_torch_requested
expect_failure_with_env _NO_TORCH_MPS_AMD=true _macos_amd_torch_requested
expect_failure_with_env _ti_url_trim=https://user.example/simple _macos_amd_torch_requested
expect_failure_with_env UNSLOTH_TORCH_INDEX_FAMILY=cpu _macos_amd_torch_requested

substep() { printf '%s\n' "$1"; }
step() { printf '%s %s\n' "$1" "$2"; }
run_install_cmd_retry() { shift; "$@"; }
C_WARN=""
VENV_DIR="$case_dir/venv"
_MACOS_AMD_TORCH_INDEX=https://paperniuk.github.io/torch-mps-amd/whl/
_MACOS_AMD_TORCH_PAIR='2.15.0 0.29.2'
(
    SKIP_TORCH=true
    source "$case_dir/install-transition" > "$case_dir/success"
    [[ "$SKIP_TORCH" == false && "$_MACOS_AMD_TORCH_INSTALLED" == true ]]
    [[ "$(grep -c -- '--no-torch-mps-amd' "$case_dir/success")" == 1 ]]
    grep -Fxq "url = \"$_MACOS_AMD_TORCH_INDEX\"" "$MOCK_CALL_LOG.toml"
    grep -Fxq 'dependencies = ["torch==2.15.0", "torchvision==0.29.2"]' "$MOCK_CALL_LOG.toml"
    grep -Fxq 'torch = { index = "studio-torch-pair" }' "$MOCK_CALL_LOG.toml"
    grep -Fxq 'torchvision = { index = "studio-torch-pair" }' "$MOCK_CALL_LOG.toml"
    grep -Fxq 'explicit = true' "$MOCK_CALL_LOG.toml"
    [[ "$(tail -n 2 "$MOCK_CALL_LOG")" == $'2.15.0\n0.29.2' ]]
)
(
    export MOCK_UV_RC=1
    SKIP_TORCH=true
    source "$case_dir/install-transition" > "$case_dir/failure"
    [[ "$SKIP_TORCH" == true && "$_MACOS_AMD_TORCH_INSTALLED" == false ]]
    grep -Fq 'Continuing in GGUF-only mode.' "$case_dir/failure"
)
(
    export MOCK_PYTHON_RC=1
    SKIP_TORCH=true
    source "$case_dir/install-transition" > "$case_dir/failure"
    [[ "$SKIP_TORCH" == true && "$_MACOS_AMD_TORCH_INSTALLED" == false ]]
    grep -Fq 'Continuing in GGUF-only mode.' "$case_dir/failure"
)

_MACOS_AMD_TORCH_INSTALLED=true
[[ "$(_print_macos_amd_gpu_banner)" == 'gpu AMD Radeon (Metal, torch-mps-amd installed)' ]]
expect_failure_with_env _MACOS_AMD_TORCH_INSTALLED=false _print_macos_amd_gpu_banner
grep -A1 '^# Asked of the resolved index' "$install_sh" | grep -Fxq 'if _print_macos_amd_gpu_banner; then'

PACKAGE_NAME=unsloth
_unsloth_release_install_spec='unsloth>=2026.11.13'
_unsloth_desktop_install_spec=""
[[ "$(_unsloth_torch_package_spec)" == "$_unsloth_release_install_spec" ]]
[[ "$(_MACOS_AMD_TORCH_INSTALLED=false _unsloth_torch_package_spec)" == unsloth ]]
[[ "$(_MACOS_AMD_TORCH_INSTALLED=false _unsloth_desktop_install_spec=unsloth==2026.11.13 _unsloth_torch_package_spec)" == unsloth==2026.11.13 ]]
[[ "$(PACKAGE_NAME=custom _unsloth_torch_package_spec)" == custom ]]

# All three core routes retain the torch override. The AMD route also excludes bitsandbytes.
_VENV_PY="$VENV_DIR/bin/python"
_UNSLOTH_TORCH_OVERRIDES="$case_dir/torch-override.txt"
printf '%s\n' 'torch==2.15.0' 'torchvision==0.29.2' > "$_UNSLOTH_TORCH_OVERRIDES"
_install_unsloth_core_with_torch "install unsloth" --upgrade-package unsloth -- "$(_unsloth_torch_package_spec)"
grep -Fxq "$_UNSLOTH_TORCH_OVERRIDES" "$MOCK_CALL_LOG"
grep -Fxq 'unsloth>=2026.11.13' "$MOCK_CALL_LOG"
grep -Fxq bitsandbytes "$MOCK_CALL_LOG.excludes"
[[ ! -e "$(sed -n '/^--excludes$/{n;p;}' "$MOCK_CALL_LOG")" ]]

_install_unsloth_core_with_torch "install unsloth (local)" --upgrade-package unsloth "$_unsloth_release_install_spec" 'unsloth-zoo>=2026.11.13'
grep -Fxq 'unsloth-zoo>=2026.11.13' "$MOCK_CALL_LOG"
grep -Fxq bitsandbytes "$MOCK_CALL_LOG.excludes"

if MOCK_UV_RC=17 _install_unsloth_core_with_torch "install unsloth (migrated)" --reinstall-package unsloth "$_unsloth_release_install_spec"; then
    echo 'Expected dependency resolution to fail' >&2
    exit 1
else
    [[ "$?" == 17 ]]
fi
grep -Fxq -- --reinstall-package "$MOCK_CALL_LOG"
[[ ! -e "$(sed -n '/^--excludes$/{n;p;}' "$MOCK_CALL_LOG")" ]]

_MACOS_AMD_TORCH_INSTALLED=false _install_unsloth_core_with_torch "install unsloth" --upgrade-package unsloth -- "$(_MACOS_AMD_TORCH_INSTALLED=false _unsloth_torch_package_spec)"
grep -Fxq "$_UNSLOTH_TORCH_OVERRIDES" "$MOCK_CALL_LOG"
expect_failure grep -Fxq -- --excludes "$MOCK_CALL_LOG"

echo "macOS AMD torch installer tests passed"
