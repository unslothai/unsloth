// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ConnectionVoice, fetchConnectionVoices } from "@/features/audio/api";
import { speechCatalog } from "@/features/audio/hooks/use-speak-connection";
import {
  type ConnectionSpeechModel,
  connectionSpeechModels,
  isDirectOpenAISpeechProvider,
} from "@/features/audio/speak-connection-models";
import { type ExternalProviderConfig, isDecisionConnection, useExternalProvidersStore } from "@/features/chat";
import { useEffect, useMemo, useState } from "react";

export function useSpeechConnections(): ExternalProviderConfig[] {
  const providers = useExternalProvidersStore((s) => s.providers);
  const enabled = useExternalProvidersStore((s) => s.connectionsEnabled);
  return useMemo(() => (enabled ? providers.filter((c) => !isDecisionConnection(c)) : []), [enabled, providers]);
}

/** Speech models first; the rest stay pickable (except direct OpenAI), since the name heuristic misses some (Maya1, Supertonic). */
export function speechModelOptions(
  connection: ExternalProviderConfig | undefined,
  current?: string,
  catalog?: readonly ConnectionSpeechModel[],
): string[] {
  if (!connection) return current ? [current] : [];
  const speech = connectionSpeechModels(connection, catalog).map((model) => model.id);
  const options = isDirectOpenAISpeechProvider(connection) ? speech : [...new Set([...speech, ...connection.models])];
  return current && !options.includes(current) ? [...options, current] : options;
}

/** Direct OpenAI's live speech catalog, as the Audio page uses; undefined until it loads. */
export function useSpeechCatalog(connection: ExternalProviderConfig | undefined): readonly ConnectionSpeechModel[] | undefined {
  const direct = connection && isDirectOpenAISpeechProvider(connection) ? connection : undefined;
  const [loaded, setLoaded] = useState<{ id: string; catalog: readonly ConnectionSpeechModel[] }>();
  useEffect(() => {
    if (!direct) return;
    let live = true;
    void speechCatalog(direct).then((catalog) => live && setLoaded({ id: direct.id, catalog }));
    return () => {
      live = false;
    };
  }, [direct]);
  return direct && loaded?.id === direct.id ? loaded.catalog : undefined;
}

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
