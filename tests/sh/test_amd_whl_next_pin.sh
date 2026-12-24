#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Tests the AMD ROCm 10 (whl-next) pin in install.sh: exact torch set and the device extra. Lifted, so drift fails.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
INSTALL_SH="$SCRIPT_DIR/../../install.sh"
. "$SCRIPT_DIR/_harness.sh"
# A mirror set in the caller's shell would change every W= below.
unset UNSLOTH_AMD_WHL_NEXT_MIRROR

lift_fn() {
    awk -v fn="$1" '$0 ~ "^"fn"\\(\\) \\{" {p=1} p {print} p && /^\}/ {exit}' "$INSTALL_SH"
}
# The constraint case that owns the whl-next arm, from its `case` line to its `esac`.
lift_constraint_case() {
    awk '/^case "\$_torch_index_leaf" in$/ {buf=$0; p=1; next}
         p {buf=buf "\n" $0} p && /^esac$/ {if (buf ~ /whl-next\)/) {print buf; exit} p=0}' "$INSTALL_SH"
}

FN_EXTRA=$(lift_fn _amd_whl_next_has_gfx; lift_fn _amd_whl_next_device_extra; lift_fn _amd_whl_next_missing_gfx)
CONSTS=$(grep -E '^_AMD_WHL_NEXT_[A-Z]+=' "$INSTALL_SH" || true)
CASE_BLOCK=$(lift_constraint_case)
[ -n "$FN_EXTRA" ] || { echo "FAIL: _amd_whl_next_device_extra not found in install.sh"; exit 1; }
[ -n "$CASE_BLOCK" ] || { echo "FAIL: no whl-next arm in install.sh's constraint case"; exit 1; }

echo "=== _amd_whl_next_device_extra ==="
run_extra() { bash -c "$FN_EXTRA"'
    _amd_whl_next_device_extra "$1"' _ "$1"; }
assert_eq "RX 9060 XT"                    "device-gfx1200"               "$(run_extra gfx1200)"
assert_eq "rocminfo names each agent twice" "device-gfx1201"             "$(run_extra "$(printf 'gfx1201\ngfx1201\n')")"
assert_eq "ISA suffix stripped"           "device-gfx90a"                "$(run_extra 'gfx90a:sramecc+:xnack-')"
assert_eq "upper case"                    "device-gfx1151"               "$(run_extra GFX1151)"
assert_eq "mixed host keeps both"         "device-gfx1100,device-gfx1201" "$(run_extra "$(printf 'gfx1100\ngfx1201\n')")"
# gfx906 and gfx90c have no whl-next build: dropped, never a reason for device-all.
assert_eq "unbuilt card dropped from a mixed host" "device-gfx1201"     "$(run_extra "$(printf 'gfx1201\ngfx906\n')")"
assert_eq "APU iGPU dropped beside a dGPU" "device-gfx1100"             "$(run_extra "$(printf 'gfx90c\ngfx1100\n')")"
assert_eq "only unbuilt cards -> empty"   ""                             "$(run_extra gfx906)"
assert_eq "nothing read -> device-all"    "device-all"                   "$(run_extra '')"
run_missing() { bash -c "$FN_EXTRA"'
    _amd_whl_next_missing_gfx "$1"' _ "$1"; }
assert_eq "missing lists the unbuilt cards" "gfx906 gfx90c "            "$(run_missing "$(printf 'gfx906\ngfx1100\ngfx90c\n')")"

echo ""
echo "=== constraint arm ==="
run_case() {
    # $1 leaf, $2 preset extra, $3 probe output, $4 KFD output; prints constraints and extra
    bash -c "$CONSTS
        _probe_amd_gfx_arch() { printf '%s' \"\$P\"; }
        _amd_kfd_reachable_gfx() { [ -n \"\$K\" ] && printf '%s' \"\$K\"; }
        $FN_EXTRA
        TORCH_CONSTRAINT=default; TORCHVISION_CONSTRAINT=default; TORCHAUDIO_CONSTRAINT=default
        _torch_index_leaf=\"\$1\"; _TORCH_EXTRA=\"\$2\"
        $CASE_BLOCK
        echo \"\$TORCH_CONSTRAINT|\$TORCHVISION_CONSTRAINT|\$TORCHAUDIO_CONSTRAINT|\$_TORCH_EXTRA\"" _ "$1" "$2" 2>/dev/null
}
SET='torch==2.14.0+rocm10.1.0|torchvision==0.29.0a0+rocm10.1.0|torchaudio==2.11.0.3+rocm10.1.0'
assert_eq "whl-next pins the 10.1 set, extra from rocminfo" "$SET|device-gfx1200" "$(P=gfx1200 K= run_case whl-next '')"
assert_eq "no rocminfo: extra from KFD"                     "$SET|device-gfx1201" "$(P= K=gfx1201 run_case whl-next '')"
assert_eq "a set UNSLOTH_TORCH_EXTRA wins"                  "$SET|device-gfx1100" "$(P=gfx1200 K= run_case whl-next device-gfx1100)"
assert_eq "nothing readable -> device-all"                  "$SET|device-all"     "$(P= K= run_case whl-next '')"
assert_eq "explicit pin on an unbuilt card -> device-all"   "$SET|device-all"     "$(P=gfx906 K= run_case whl-next '')"
assert_eq "mixed host: unbuilt card skipped"                "$SET|device-gfx1100" "$(P="$(printf 'gfx906\ngfx1100')" K= run_case whl-next '')"
assert_eq "rocm7.2 leaf unchanged" \
    'torch>=2.11.0,<2.12.0|torchvision>=0.26.0,<0.27.0|torchaudio>=2.11.0,<2.12.0|' "$(P=gfx1200 K= run_case rocm7.2 '')"
assert_eq "cpu leaf untouched"     'default|default|default|'                        "$(P=gfx1200 K= run_case cpu '')"

echo ""
echo "=== UNSLOTH_ROCM_TORCH switch and the sticky re-run ==="
FN_STRIP=$(lift_fn _strip_index_url_credentials)
[ -n "$FN_STRIP" ] || { echo "FAIL: _strip_index_url_credentials not found in install.sh"; exit 1; }
SWITCH_BLOCK=$(awk '/^# UNSLOTH_ROCM_TORCH=rocm10.1 opts into/ {p=1} /^# A file outlives the command substitution/ {exit} p {print}' "$INSTALL_SH")
[ -n "$SWITCH_BLOCK" ] || { echo "FAIL: UNSLOTH_ROCM_TORCH block not found in install.sh"; exit 1; }
FN_SPOOF=$(for _f in _hsa_spoofed_physical_gfx _hsa_override_gfx_arch; do lift_fn "$_f"; done)
run_switch() {
    # The probe callees are stubbed with _has_amd_rocm_gpu (test_amd_device_node_permissions checks they are named).
    # $1 UNSLOTH_ROCM_TORCH, $2 previous torch, $3 pre-pinned (true/false), $4 amd (0/1), $5 nvidia wins (0/1), $6 probed gfx
    UNSLOTH_ROCM_TORCH="$1" G="${6:-gfx1200}" bash -c "$CONSTS
        uname() { case \"\$1\" in -s) echo Linux ;; -m) echo x86_64 ;; esac; }
        _has_amd_rocm_gpu() { [ \"$4\" = 1 ]; }
        _ensure_rocm_probe_env() { :; }; _has_usable_nvidia_gpu() { return 1; }; _rocm_torch_explicitly_requested() { return 1; }
        _nvidia_gpu_wins_over_amd() { [ \"$5\" = 1 ]; }
        _maybe_bootstrap_rocm_wsl() { :; }
        $FN_STRIP
        _probe_amd_gfx_arch() { printf '%s' \"\$G\"; }
        _amd_kfd_reachable_gfx() { _kfd_gfx_targets; }
        _kfd_gfx_targets() { [ -n \"\$K\" ] && printf '%s\n' \"\$K\"; }
        _infer_linux_amd_gfx_arch() { printf '%s' \"\$I\"; }
        $FN_SPOOF
        $FN_EXTRA
        SKIP_TORCH=false; _PREV_TORCH_VER=\"$2\"; _torch_index_pinned=$3; UNSLOTH_TORCH_INDEX_URL=
        $SWITCH_BLOCK
        echo \"\$_torch_index_pinned|\$UNSLOTH_TORCH_INDEX_URL\"
        echo \"\${HSA_OVERRIDE_GFX_VERSION:-unset}|\$_rtw_gfx\" >\"$_SW_HSA\"
        echo \"\$_TORCH_LEAVING_WHL_NEXT\" >\"$_SW_LEAVE\"" 2>"$_SW_ERR"
}
_SW_ERR=$(mktemp); _SW_LEAVE=$(mktemp); _SW_HSA=$(mktemp); trap 'rm -f "$_SW_ERR" "$_SW_LEAVE" "$_SW_HSA"' EXIT
W='https://stable.repo.amd.com/rocm/whl-next/'
assert_eq "rocm10.1 pins the ROCm 10 index"              "true|$W"  "$(run_switch rocm10.1 '' false 1 0)"
assert_eq "rocm10.1.0 is the same set"                   "true|$W"  "$(run_switch ' ROCm10.1.0 ' '' false 1 0)"
assert_eq "unset keeps an installed +rocm10.1.0"         "true|$W"  "$(run_switch '' 2.14.0+rocm10.1.0 false 1 0)"
assert_eq "default leaves an installed +rocm10.1.0"      "false|"   "$(run_switch default 2.14.0+rocm10.1.0 false 1 0)"
assert_eq "unset on a 7.2 install stays default"         "false|"   "$(run_switch '' 2.11.0+rocm7.2 false 1 0)"
assert_eq "unknown value falls back to default"          "false|"   "$(run_switch rocm10.2 '' false 1 0)"
assert_eq "an explicit index pin wins"                   "true|"    "$(run_switch rocm10.1 '' true 1 0)"
assert_eq "no AMD GPU: ignored"                          "false|"   "$(run_switch rocm10.1 '' false 0 0)"
assert_contains "no AMD GPU: says why"                   "$(cat "$_SW_ERR")" "ignored: no AMD GPU"
assert_eq "NVIDIA wins the host: ignored"                "false|"   "$(run_switch rocm10.1 '' false 1 1)"
assert_eq "gfx906 only: refused"                         "false|"   "$(run_switch rocm10.1 '' false 1 0 gfx906)"
assert_contains "gfx906 only: names the card"            "$(cat "$_SW_ERR")" "no build for gfx906"
assert_eq "gfx906 beside a built card: opts in"          "true|$W"  "$(run_switch rocm10.1 '' false 1 0 "$(printf 'gfx906\ngfx1100')")"
assert_eq "gfx1033 (Van Gogh): refused"                  "false|"   "$(run_switch rocm10.1 '' false 1 0 gfx1033)"
assert_contains "gfx1033: says it miscomputes"           "$(cat "$_SW_ERR")" "gfx1033 (Van Gogh) computes incorrect results"
assert_eq "gfx1033 beside a built card: refused"         "false|"   "$(run_switch rocm10.1 '' false 1 0 "$(printf 'gfx1201\ngfx1033')")"
assert_eq "installed +rocm10.1.0 on gfx1033: not kept"   "false|"   "$(run_switch '' 2.14.0+rocm10.1.0 false 1 0 gfx1033)"
assert_eq "gfx1030 still opts in"                        "true|$W"  "$(run_switch rocm10.1 '' false 1 0 gfx1030)"
assert_eq "nothing probed: opts in (device-all later)"   "true|$W"  "$(run_switch rocm10.1 '' false 1 0 ' ')"
UNSLOTH_AMD_WHL_NEXT_MIRROR='https://u:secret@m.example/next/?token=abc' run_switch rocm10.1 '' false 1 0 >/dev/null
assert_not_contains "mirror credentials stay out of the log" "$(cat "$_SW_ERR")" "secret"
assert_not_contains "mirror query token stays out of the log" "$(cat "$_SW_ERR")" "abc"
run_switch '' 2.14.0+rocm10.1.0 false 1 0 gfx906 >/dev/null
assert_eq "sticky keep that cannot apply stays quiet"    ""         "$(cat "$_SW_ERR")"

_NL='
'
# $1 override, $2 probed gfx, $3 KFD gfx, $4 product-name gfx
spoof() { HSA_OVERRIDE_GFX_VERSION="$1" K="$3" I="$4" run_switch rocm10.1 '' false 1 0 "$2" >/dev/null; cat "$_SW_HSA"; }
assert_eq "Strix Halo spoofed as gfx1100: real arch, override cleared" "unset|gfx1151"   "$(spoof 11.0.0 gfx1100 gfx1151 gfx1151)"
assert_eq "same with only KFD to read"                                 "unset|gfx1151"   "$(spoof 11.0.0 "$_NL" gfx1151 '')"
assert_eq "a real gfx1100 keeps its override"                          "11.0.0|gfx1100"  "$(spoof 11.0.0 gfx1100 gfx1100 gfx1100)"
assert_eq "gfx1031 run as gfx1030 keeps its override"                  "10.3.0|gfx1030"  "$(spoof 10.3.0 gfx1030 gfx1031 gfx1031)"

echo ""
echo "=== leaving the 10.1 set reinstalls torchaudio (2.11.0.3 fits the default window) ==="
leave() { run_switch "$@" >/dev/null; cat "$_SW_LEAVE"; }
assert_eq "default over +rocm10.1.0"               "true"  "$(leave default 2.14.0+rocm10.1.0 false 1 0)"
assert_eq "gfx1033 drops a kept +rocm10.1.0"       "true"  "$(leave '' 2.14.0+rocm10.1.0 false 1 0 gfx1033)"
assert_eq "another pinned index over +rocm10.1.0"  "true"  "$(leave rocm10.1 2.14.0+rocm10.1.0 true 1 0)"
assert_eq "kept +rocm10.1.0"                       "false" "$(leave '' 2.14.0+rocm10.1.0 false 1 0)"
assert_eq "fresh opt-in"                           "false" "$(leave rocm10.1 '' false 1 0)"
assert_eq "7.2 install"                            "false" "$(leave default 2.11.0+rocm7.2 false 1 0)"
FN_ITDI=$(lift_fn _install_torch_default_index)
assert_contains "_install_torch_default_index acts on it" "$FN_ITDI" '_TORCH_LEAVING_WHL_NEXT:-false}" = false ] || set -- "$@" --reinstall-package torchaudio'

echo ""
echo "=== a mirror of the whl-next index keeps the whl-next leaf ==="
LEAF_BLOCK=$(awk '/^_torch_index_leaf="\$\{TORCH_INDEX_URL%%/ {p=1} p && /^if \[ -n "\$\{UNSLOTH_TORCH_BACKEND:-\}" \]; then$/ {exit} p {print}' "$INSTALL_SH")
[ -n "$LEAF_BLOCK" ] || { echo "FAIL: leaf block not found in install.sh"; exit 1; }
run_leaf() { # $1 TORCH_INDEX_URL, $2 UNSLOTH_AMD_WHL_NEXT_MIRROR
    UNSLOTH_AMD_WHL_NEXT_MIRROR="$2" bash -c "$CONSTS
        $(lift_fn _trim_index_path_slashes)
        TORCH_INDEX_URL=\"$1\"
        $LEAF_BLOCK
        echo \"\$_torch_index_leaf\""; }
assert_eq "AMD's own URL"                 "whl-next" "$(run_leaf "$W" '')"
assert_eq "mirror with another leaf"      "whl-next" "$(run_leaf https://m.example/amd-next/ https://m.example/amd-next)"
assert_eq "mirror slash before a query"   "whl-next" "$(run_leaf 'https://m.example/next?token=abc' 'https://m.example/next/?token=abc')"
assert_eq "mirror set, other index used"  "rocm7.2"  "$(run_leaf https://download.pytorch.org/whl/rocm7.2 https://m.example/amd-next/)"
assert_eq "unrelated index untouched"     "cu130"    "$(run_leaf https://download.pytorch.org/whl/cu130/ '')"

summary
