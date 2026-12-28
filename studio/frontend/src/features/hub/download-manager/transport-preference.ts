// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  loadDownloadTransportSettings,
  subscribeDownloadTransportSettings,
  updateDownloadTransportSettings,
} from "@/features/settings/api/download-transport";
import { toast } from "@/lib/toast";
import { useCallback, useEffect, useState } from "react";
import {
  type DownloadTransportCapabilities,
  getDownloadTransportCapabilities,
} from "./api";
import {
  type TransportMode,
  isTransportMode,
  pickTransportMode,
} from "./constants";
export type { TransportMode } from "./constants";

/** "Reset all local preferences" must clear this key. */
export const TRANSPORT_MODE_STORAGE_KEY = "unsloth.studio.transportMode";
const STORAGE_KEY = TRANSPORT_MODE_STORAGE_KEY;
const CHANGE_EVENT = "unsloth:transport-preference-change";

type TransportCapabilitiesState = {
  capabilities: DownloadTransportCapabilities | null;
  isLoading: boolean;
};

let installMode: TransportMode | null = null;
let installModeInFlight: Promise<TransportMode | null> | null = null;
let installModeInFlightIsRefresh = false;

function readStored(): TransportMode | null {
  if (typeof window === "undefined") {
    return null;
  }
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    return isTransportMode(raw) ? raw : null;
  } catch {
    return null;
  }
}

function loadInstallMode(refresh: boolean): Promise<TransportMode | null> {
  return loadDownloadTransportSettings({ refresh }).then((settings) => {
    installMode = isTransportMode(settings.mode) ? settings.mode : null;
    return installMode;
  });
}

function hydrateInstallMode(refresh = false): Promise<TransportMode | null> {
  // A refresh must not reuse an ordinary hydration's stale value.
  if (installModeInFlight && (!refresh || installModeInFlightIsRefresh)) {
    return installModeInFlight;
  }
  const superseded = refresh ? installModeInFlight : null;
  const pending = loadInstallMode(refresh)
    // Transient failures must keep the loaded mode.
    .catch(() => (installMode === null && superseded ? superseded : installMode))
    .finally(() => {
      if (installModeInFlight === pending) {
        installModeInFlight = null;
        installModeInFlightIsRefresh = false;
      }
    });
  installModeInFlight = pending;
  installModeInFlightIsRefresh = refresh;
  return pending;
}

export function getTransportMode(): TransportMode {
  return pickTransportMode(readStored(), installMode);
}

export async function resolveTransportMode(): Promise<TransportMode> {
  const stored = readStored();
  if (stored !== null) {
    return stored;
  }
  return pickTransportMode(null, await hydrateInstallMode(true));
}

export function useTransportMode(): [
  TransportMode,
  (next: TransportMode, opts?: { persist?: boolean }) => void,
] {
  const [mode, setMode] = useState<TransportMode>(getTransportMode);

  useEffect(() => {
    const handleLocal = () => setMode(getTransportMode());
    const handleStorage = (event: StorageEvent) => {
      if (event.storageArea !== window.localStorage) {
        return;
      }
      if (event.key !== null && event.key !== STORAGE_KEY) {
        return;
      }
      setMode(getTransportMode());
    };
    window.addEventListener(CHANGE_EVENT, handleLocal);
    window.addEventListener("storage", handleStorage);
    const unsubscribe = subscribeDownloadTransportSettings((settings) => {
      installMode = isTransportMode(settings.mode)
        ? settings.mode
        : installMode;
      setMode(getTransportMode());
    });
    void hydrateInstallMode(true).then(() => setMode(getTransportMode()));
    return () => {
      window.removeEventListener(CHANGE_EVENT, handleLocal);
      window.removeEventListener("storage", handleStorage);
      unsubscribe();
    };
  }, []);

  const set = useCallback((
    next: TransportMode,
    opts: { persist?: boolean } = {},
  ) => {
    // Persisting a forced fallback would outrank the install setting.
    if (opts.persist === false) {
      setMode(next);
      return;
    }
    // Persist first: downloads re-read localStorage.
    let savedLocally = true;
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch {
      savedLocally = false;
    }
    if (savedLocally) {
      setMode(next);
      window.dispatchEvent(new Event(CHANGE_EVENT));
    }
    void updateDownloadTransportSettings(next).catch((error) => {
      console.warn(
        "Couldn't save the download transport for this install.",
        error,
      );
      toast.error(
        savedLocally
          ? "Saved for this browser, but not for this install."
          : "Couldn't save the download transport preference.",
      );
    });
  }, []);

  return [mode, set];
}

export function useHttpPartialsResumable(): boolean {
  const { capabilities } = useDownloadTransportCapabilities();
  return capabilities?.partials_resumable === true;
}

export function useDownloadTransportCapabilities(): TransportCapabilitiesState {
  const [state, setState] = useState<TransportCapabilitiesState>({
    capabilities: null,
    isLoading: true,
  });

  useEffect(() => {
    let cancelled = false;
    let latest = 0;
    const load = () => {
      const request = ++latest;
      const stale = () => cancelled || request !== latest;
      getDownloadTransportCapabilities()
        .then((capabilities) => {
          if (stale()) {
            return;
          }
          setState({ capabilities, isLoading: false });
        })
        .catch(() => {
          if (stale()) {
            return;
          }
          setState({ capabilities: null, isLoading: false });
        });
    };
    load();
    const unsubscribe = subscribeDownloadTransportSettings(load);
    return () => {
      cancelled = true;
      unsubscribe();
    };
  }, []);

  return state;
}
