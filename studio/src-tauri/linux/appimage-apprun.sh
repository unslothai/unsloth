#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

set -eu

unsloth_hook_appdir="${APPDIR:-}"

APPDIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
PATH="$APPDIR/usr/bin:$APPDIR/usr/sbin:${PATH:-/usr/local/bin:/usr/bin:/bin}"
export APPDIR PATH

# Host mode uses the host GTK/WebKit stack, so undo the hooks' bundle exports.
unsloth_host_env() {
  unset GTK_DATA_PREFIX GTK_EXE_PREFIX GTK_PATH GTK_IM_MODULE_FILE GDK_PIXBUF_MODULE_FILE \
    GSETTINGS_SCHEMA_DIR GIO_MODULE_DIR GIO_EXTRA_MODULES GST_REGISTRY_REUSE_PLUGIN_SCANNER \
    GST_PLUGIN_SYSTEM_PATH_1_0 GST_PLUGIN_PATH_1_0 GST_PLUGIN_SCANNER_1_0 GST_PTP_HELPER_1_0 \
    GST_REGISTRY_1_0
  # The hook forces GTK_THEME unless APPIMAGE_GTK_THEME is set.
  [ "${APPIMAGE_GTK_THEME+x}" = x ] || unset GTK_THEME
  # A bundled-mode parent's relaunch passes its bundled font config back in.
  case "${FONTCONFIG_FILE:-}" in
    */unsloth-studio/fonts-*.conf | */usr/etc/fonts/unsloth-appimage.conf) unset FONTCONFIG_FILE ;;
  esac
  [ "${XDG_DATA_DIRS+x}" = x ] || return 0
  unsloth_hooked="${unsloth_hook_appdir:-$APPDIR}"
  # Each relaunch through the hooks prepends the same prefix again.
  for unsloth_root in "$unsloth_hooked" "$APPDIR"; do
    while :; do
      case "$XDG_DATA_DIRS" in
        "$unsloth_root/usr/share:/usr/share:"*)
          XDG_DATA_DIRS="${XDG_DATA_DIRS#"$unsloth_root/usr/share:/usr/share:"}" ;;
        *) break ;;
      esac
    done
  done
  unsloth_rest="$XDG_DATA_DIRS"
  unsloth_kept=
  unsloth_first=1
  while :; do
    unsloth_entry="${unsloth_rest%%:*}"
    case "$unsloth_entry" in
      "$APPDIR" | "$APPDIR"/* | "$unsloth_hooked" | "$unsloth_hooked"/*) ;;
      *)
        if [ -n "$unsloth_first" ]; then
          unsloth_kept="$unsloth_entry"
          unsloth_first=
        else
          unsloth_kept="$unsloth_kept:$unsloth_entry"
        fi
        ;;
    esac
    case "$unsloth_rest" in
      *:*) unsloth_rest="${unsloth_rest#*:}" ;;
      *) break ;;
    esac
  done
  if [ -n "$unsloth_kept" ]; then
    XDG_DATA_DIRS="$unsloth_kept"
  else
    unset XDG_DATA_DIRS
  fi
  unset unsloth_hooked unsloth_root unsloth_rest unsloth_kept unsloth_first unsloth_entry
}

# UNSLOTH_APPIMAGE_WEBKIT: auto uses a working host WebKitGTK >= 2.54, host forces it, else bundled.
unsloth_host_exe="$APPDIR/usr/bin/host/unsloth-studio"
unsloth_webkit_request="${UNSLOTH_APPIMAGE_WEBKIT:-auto}"
unsloth_webkit_mode=bundled
unsloth_webkit_detail=
unsloth_webkit_reason=no-host-copy
if [ ! -f "$unsloth_host_exe" ] || [ ! -x "$unsloth_host_exe" ]; then
  unsloth_webkit_detail="reason: no host copy"
else
  case "$unsloth_webkit_request" in
    host)
      unsloth_webkit_mode=host
      unsloth_webkit_detail="override, UNSLOTH_APPIMAGE_WEBKIT=host"
      unsloth_webkit_reason=override
      ;;
    bundled)
      unsloth_webkit_detail="reason: override"
      unsloth_webkit_reason=override
      ;;
    auto)
      if ! command -v timeout >/dev/null 2>&1; then
        unsloth_webkit_detail="reason: no timeout"
        unsloth_webkit_reason=no-timeout
      else
        unsloth_probe_rc=0
        unsloth_probe_out=$(
          unsloth_host_env
          unset LD_LIBRARY_PATH
          cd / && exec timeout -k 1 5 "$unsloth_host_exe" --unsloth-webkit-probe </dev/null 2>/dev/null
        ) || unsloth_probe_rc=$?
        unsloth_probe_version=
        case "$unsloth_probe_out" in
          *'
'*) ;;
          *)
            unsloth_probe_version="$(printf '%s\n' "$unsloth_probe_out" |
              sed -n 's/^webkit=\([0-9]\{1,4\}\)\.\([0-9]\{1,4\}\)\.\([0-9]\{1,4\}\)$/\1.\2.\3/p')"
            ;;
        esac
        if [ "$unsloth_probe_rc" -eq 4 ]; then
          unsloth_webkit_detail="reason: probe exit 4, no GStreamer autoaudiosink (gst-plugins-good)"
          unsloth_webkit_reason=no-audio-sink
        elif [ "$unsloth_probe_rc" -ne 0 ]; then
          unsloth_webkit_detail="reason: probe exit $unsloth_probe_rc"
          unsloth_webkit_reason=probe-failed
        elif [ -z "$unsloth_probe_version" ]; then
          unsloth_webkit_detail="reason: unrecognized probe output"
          unsloth_webkit_reason=probe-output
        else
          unsloth_probe_major="${unsloth_probe_version%%.*}"
          unsloth_probe_minor="${unsloth_probe_version#*.}"
          unsloth_probe_minor="${unsloth_probe_minor%%.*}"
          if [ "$unsloth_probe_major" -gt 2 ] ||
            { [ "$unsloth_probe_major" -eq 2 ] && [ "$unsloth_probe_minor" -ge 54 ]; }; then
            unsloth_webkit_mode=host
            unsloth_webkit_detail="host WebKitGTK $unsloth_probe_version, UNSLOTH_APPIMAGE_WEBKIT=auto"
            unsloth_webkit_reason=auto
          else
            unsloth_webkit_detail="reason: version $unsloth_probe_version < 2.54"
            unsloth_webkit_reason=old-webkit
          fi
          unset unsloth_probe_major unsloth_probe_minor
        fi
        unset unsloth_probe_rc unsloth_probe_out unsloth_probe_version
      fi
      ;;
    *)
      unsloth_webkit_reason=invalid-override
      unsloth_webkit_detail="reason: invalid override '$(printf '%s' "$unsloth_webkit_request" |
        tr -c 'A-Za-z0-9._-' '?' | cut -c 1-32)'"
      ;;
  esac
fi

if [ "$unsloth_webkit_mode" = bundled ]; then
  # Fontconfig 2.13 misresolves relative paths, so write this mount's absolute path.
  unsloth_fonts_template="$APPDIR/usr/etc/fonts/unsloth-appimage.conf"
  unsloth_fonts_state="${XDG_RUNTIME_DIR:-${XDG_CACHE_HOME:-${HOME:-}/.cache}}/unsloth-studio"
  FONTCONFIG_FILE="$unsloth_fonts_template"
  if [ -r "$unsloth_fonts_template" ] &&
    mkdir -p "$unsloth_fonts_state" 2>/dev/null &&
    unsloth_fonts_appdir="$(printf '%s' "$APPDIR" | sed \
      -e 's,&,\&amp;,g' -e 's,<,\&lt;,g' -e 's,>,\&gt;,g' \
      -e 's,\\,\\\\,g' -e 's,&,\\&,g' -e 's,|,\\|,g')" &&
    sed "s|@APPDIR@|$unsloth_fonts_appdir|g" "$unsloth_fonts_template" \
      >"$unsloth_fonts_state/fonts-${APPDIR##*/}.conf" 2>/dev/null; then
    FONTCONFIG_FILE="$unsloth_fonts_state/fonts-${APPDIR##*/}.conf"
    for unsloth_stale in "$unsloth_fonts_state"/fonts-*.conf; do
      [ -f "$unsloth_stale" ] || continue
      [ "$unsloth_stale" != "$FONTCONFIG_FILE" ] || continue
      unsloth_stale_mount="$(sed -n 's|^[[:space:]]*<dir>\(.*\)/usr/share/unsloth/fonts</dir>.*|\1|p' \
        "$unsloth_stale" 2>/dev/null | head -1 |
        sed -e 's,&lt;,<,g' -e 's,&gt;,>,g' -e 's,&amp;,\&,g')"
      [ -n "$unsloth_stale_mount" ] && [ -d "$unsloth_stale_mount" ] || rm -f "$unsloth_stale"
    done
    unset unsloth_stale unsloth_stale_mount
  fi
  export FONTCONFIG_FILE
  unset unsloth_fonts_appdir unsloth_fonts_template unsloth_fonts_state

  # GStreamer keeps its plugin list by path, and the mount path is new at each launch: it would load
  # every plugin again, for 10 to 20 s. The app and WebKit's helpers run in $APPDIR/usr (see below).
  unsloth_gst_state="${XDG_CACHE_HOME:-${HOME:-}/.cache}/unsloth-studio"
  # A plugin that did not load stays off the list, so look again once the system's libraries change.
  unsloth_gst_stamp="$(stat -L -c %Y-%s "$APPDIR/usr/lib/libgstreamer-1.0.so.0" /etc/ld.so.cache 2>/dev/null |
    tr '\n' _)"
  if [ -d "$APPDIR/usr/lib/gstreamer-1.0" ] && [ -n "$unsloth_gst_stamp" ] &&
    mkdir -p "$unsloth_gst_state" 2>/dev/null && [ -w "$unsloth_gst_state" ]; then
    GST_PLUGIN_SYSTEM_PATH_1_0=/proc/self/cwd/lib/gstreamer-1.0
    GST_PLUGIN_PATH_1_0="$GST_PLUGIN_SYSTEM_PATH_1_0"
    GST_REGISTRY_1_0="$unsloth_gst_state/gstreamer-$unsloth_gst_stamp.bin"
    export GST_PLUGIN_SYSTEM_PATH_1_0 GST_PLUGIN_PATH_1_0 GST_REGISTRY_1_0
    for unsloth_stale in "$unsloth_gst_state"/gstreamer-*; do
      [ "$unsloth_stale" = "$GST_REGISTRY_1_0" ] || rm -f "$unsloth_stale"
    done
    unset unsloth_stale
  fi
  unset unsloth_gst_state unsloth_gst_stamp
fi

# An inherited LD_LIBRARY_PATH would override bundle RUNPATHs; saved for managed children.
if [ "${LD_LIBRARY_PATH+x}" = x ]; then
  UNSLOTH_HOST_LD_LIBRARY_PATH="$LD_LIBRARY_PATH"
  export UNSLOTH_HOST_LD_LIBRARY_PATH
  unset LD_LIBRARY_PATH
fi

# Overwrite inherited values so a relaunch re-decides.
UNSLOTH_APPIMAGE_WEBKIT_MODE="$unsloth_webkit_mode"
UNSLOTH_APPIMAGE_WEBKIT_REASON="$unsloth_webkit_reason"
export UNSLOTH_APPIMAGE_WEBKIT_MODE UNSLOTH_APPIMAGE_WEBKIT_REASON
printf 'unsloth-studio: AppImage WebKitGTK runtime=%s (%s)\n' \
  "$unsloth_webkit_mode" "$unsloth_webkit_detail" >&2

# Drop the inherited atk-bridge default so a relaunch re-decides.
if [ -n "${UNSLOTH_APPIMAGE_NO_AT_BRIDGE:-}" ]; then
  unset NO_AT_BRIDGE UNSLOTH_APPIMAGE_NO_AT_BRIDGE
fi
# Bundled WebKit aborts on KDE when AT-SPI clients query it (#15260); NO_AT_BRIDGE=0 keeps atk-bridge.
if [ "$unsloth_webkit_mode" = bundled ]; then
  case ":${XDG_CURRENT_DESKTOP:-}:" in
  *:KDE:*)
    if [ "${NO_AT_BRIDGE+x}" != x ]; then
      NO_AT_BRIDGE=1
      UNSLOTH_APPIMAGE_NO_AT_BRIDGE=1
      export NO_AT_BRIDGE UNSLOTH_APPIMAGE_NO_AT_BRIDGE
      printf 'unsloth-studio: atk-bridge off on KDE (#15260); set NO_AT_BRIDGE=0 to keep it\n' >&2
    fi
    ;;
  esac
fi

# WebKitGTK resolves its helpers relative to its /usr prefix.
cd "$APPDIR/usr"

if [ "$unsloth_webkit_mode" = host ]; then
  unsloth_host_env
  unset unsloth_hook_appdir unsloth_host_exe unsloth_webkit_request unsloth_webkit_mode \
    unsloth_webkit_detail unsloth_webkit_reason
  exec "$APPDIR/usr/bin/host/unsloth-studio" "$@"
fi
unset unsloth_hook_appdir unsloth_host_exe unsloth_webkit_request unsloth_webkit_mode \
  unsloth_webkit_detail unsloth_webkit_reason
exec "$APPDIR/usr/bin/unsloth-studio" "$@"
