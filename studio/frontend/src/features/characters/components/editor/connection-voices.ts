// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ConnectionVoice, fetchConnectionVoices } from "@/features/audio/api";
import { connectionSpeechModels, isDirectOpenAISpeechProvider } from "@/features/audio/speak-connection-models";
import { type ExternalProviderConfig, isDecisionConnection, useExternalProvidersStore } from "@/features/chat";
import { useEffect, useMemo, useState } from "react";

/** Connections that can read aloud: every saved one except decision-only connections. */
export function useSpeechConnections(): ExternalProviderConfig[] {
  const providers = useExternalProvidersStore((s) => s.providers);
  const enabled = useExternalProvidersStore((s) => s.connectionsEnabled);
  return useMemo(() => (enabled ? providers.filter((c) => !isDecisionConnection(c)) : []), [enabled, providers]);
}

/** Speech models first; the rest stay pickable since the name heuristic misses some (Maya1, Supertonic). */
export function speechModelOptions(connection: ExternalProviderConfig | undefined, current?: string): string[] {
  if (!connection) return current ? [current] : [];
  const speech = connectionSpeechModels(connection).map((model) => model.id);
  const options = isDirectOpenAISpeechProvider(connection) ? speech : [...new Set([...speech, ...connection.models])];
  return current && !options.includes(current) ? [...options, current] : options;
}

/** Voices the connection offers for a model, fetched once per pair; none when it can't tell. */
export function useConnectionVoices(providerId: string, model: string): ConnectionVoice[] {
  // The off switch is browser-only, so the backend would still contact the endpoint.
  const enabled = useExternalProvidersStore((s) => s.connectionsEnabled);
  const key = enabled && providerId ? `${providerId}\n${model}` : "";
  const [voices, setVoices] = useState<{ key: string; list: ConnectionVoice[] }>({ key: "", list: [] });
  useEffect(() => {
    if (!key) return;
    let live = true;
    fetchConnectionVoices(providerId, model)
      .then((list) => live && setVoices({ key, list }))
      .catch(() => live && setVoices({ key, list: [] }));
    return () => {
      live = false;
    };
  }, [key, providerId, model]);
  return key && voices.key === key ? voices.list : [];
}
