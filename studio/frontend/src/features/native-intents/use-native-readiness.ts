// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified 2026-11-27: keep remote hub health separate from local native path-lease readiness.

import { apiUrl, getApiTarget, isTauri } from "@/lib/api-base";
import { useEffect, useState } from "react";

const MAX_READINESS_POLLS = 720;

export function useNativePathLeasesSupported(): boolean {
  const [supported, setSupported] = useState(false);
  const [readyTargetKey, setReadyTargetKey] = useState<string | null>(null);
  const target = getApiTarget();
  const targetKey =
    target.kind === "local"
      ? `local:${target.port}`
      : `remote:${target.profileId}:${target.baseUrl}`;
  const localTargetKey = target.kind === "local" ? targetKey : null;

  useEffect(() => {
    if (!isTauri || !localTargetKey) return;
    let disposed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let controller: AbortController | undefined;
    let polls = 0;

    function check(delay = 0) {
      if (polls >= MAX_READINESS_POLLS) return;
      polls += 1;
      timer = setTimeout(() => {
        controller = new AbortController();
        fetch(apiUrl("/api/health"), { signal: controller.signal })
          .then((response) => response.json())
          .then(async (health) => {
            if (disposed) return;
            if (health?.native_path_leases_supported !== true) {
              check(5000);
              return;
            }
            // Health says the backend holds a key, not ours: an adopted survivor has its own.
            const { invoke } = await import("@tauri-apps/api/core");
            const usable = await invoke<boolean>("native_path_leases_usable");
            if (disposed) return;
            if (usable) setSupported(true);
            if (usable) setReadyTargetKey(localTargetKey);
            else check(5000);
          })
          .catch(() => {
            if (!disposed) check(5000);
          });
      }, delay);
    }

    check();
    return () => {
      disposed = true;
      if (timer) clearTimeout(timer);
      controller?.abort();
    };
  }, [targetKey, localTargetKey]);

  return supported && localTargetKey !== null && readyTargetKey === localTargetKey;
}
