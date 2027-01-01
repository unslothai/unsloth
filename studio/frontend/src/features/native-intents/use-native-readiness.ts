import { apiUrl, getApiPort, isTauri } from "@/lib/api-base";
import { useEffect, useState } from "react";

const MAX_READINESS_POLLS = 720;

/** `byPath`: this app cannot sign grants for the backend, which takes a plain folder path. */
export function useNativePathLeases(): { supported: boolean; byPath: boolean } {
  const [supported, setSupported] = useState(false);
  const [byPath, setByPath] = useState(false);

  useEffect(() => {
    if (!isTauri) return;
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
            const takesPath = health?.project_folder_paths_supported === true;
            if (
              health?.native_path_leases_supported !== true &&
              health?.desktop_path_key_supported !== true
            ) {
              setByPath(takesPath);
              check(5000);
              return;
            }
            // Ask the app: a backend it did not start has a key of its own.
            const { invoke } = await import("@tauri-apps/api/core");
            const usable = await invoke<boolean>("native_path_leases_usable", {
              port: getApiPort(),
            });
            if (disposed) return;
            if (usable) setSupported(true);
            else check(5000);
            setByPath(!usable && takesPath);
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
  }, []);

  return { supported, byPath };
}

export function useNativePathLeasesSupported(): boolean {
  return useNativePathLeases().supported;
}
