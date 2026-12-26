// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import {
  CONNECTIONS_ENABLED_KEY,
  DISABLED_EXTERNAL_PROVIDERS_KEY,
  EXTERNAL_PROVIDERS_KEY,
  loadConnectionsEnabled,
  loadExternalProviders,
  saveConnectionsEnabled,
  saveExternalProviders,
  type ExternalProviderConfig,
} from "../external-providers";

interface ExternalProvidersState {
  providers: ExternalProviderConfig[];
  /** Persisted so disabled rows' browser-only options survive. */
  disabledProviders: ExternalProviderConfig[];
  connectionsEnabled: boolean;
  chatModelRequest: { checkpoint: string; newChat: string } | null;
  setChatModelRequest: (request: ExternalProvidersState["chatModelRequest"]) => void;
  setProviders: (providers: ExternalProviderConfig[]) => void;
  setDisabledProviders: (providers: ExternalProviderConfig[]) => void;
  setConnectionsEnabled: (enabled: boolean) => void;
}

/** Auto reload holds writes for ids with a save in flight. */
export const providerSavesInFlight = new Set<string>();

export const useExternalProvidersStore = create<ExternalProvidersState>(
  (set) => ({
    providers: loadExternalProviders(),
    disabledProviders: loadExternalProviders(DISABLED_EXTERNAL_PROVIDERS_KEY),
    connectionsEnabled: loadConnectionsEnabled(),
    chatModelRequest: null,
    setChatModelRequest: (request) => set({ chatModelRequest: request }),
    setProviders: (providers) => {
      set({ providers });
      saveExternalProviders(providers);
    },
    setDisabledProviders: (disabledProviders) => {
      set({ disabledProviders });
      saveExternalProviders(disabledProviders, DISABLED_EXTERNAL_PROVIDERS_KEY);
    },
    setConnectionsEnabled: (enabled) => {
      set({ connectionsEnabled: enabled });
      saveConnectionsEnabled(enabled);
    },
  }),
);

if (typeof window !== "undefined") {
  window.addEventListener("storage", (event) => {
    if (event.key === EXTERNAL_PROVIDERS_KEY || event.key === null) {
      useExternalProvidersStore.setState({ providers: loadExternalProviders() });
    }
    if (event.key === DISABLED_EXTERNAL_PROVIDERS_KEY || event.key === null) {
      useExternalProvidersStore.setState({
        disabledProviders: loadExternalProviders(DISABLED_EXTERNAL_PROVIDERS_KEY),
      });
    }
    if (event.key === CONNECTIONS_ENABLED_KEY || event.key === null) {
      useExternalProvidersStore.setState({
        connectionsEnabled: loadConnectionsEnabled(),
      });
    }
  });
}
