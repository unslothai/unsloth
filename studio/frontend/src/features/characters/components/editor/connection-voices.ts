// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ConnectionVoice, fetchConnectionVoices } from "@/features/audio/api";
import { speechCatalog, speechCatalogKey } from "@/features/audio/hooks/use-speak-connection";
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

/** Loads `load()` once per key; undefined until it settles, and when the key is empty. */
function useKeyed<T>(key: string, load: () => Promise<T>): T | undefined {
  const [loaded, setLoaded] = useState<{ key: string; value: T }>();
  useEffect(() => {
    if (!key) return;
    let live = true;
    void load().then((value) => live && setLoaded({ key, value }));
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- the key identifies the load
  }, [key]);
  return key && loaded?.key === key ? loaded.value : undefined;
}

export function useSpeechCatalog(connection: ExternalProviderConfig | undefined): readonly ConnectionSpeechModel[] | undefined {
  const direct = connection && isDirectOpenAISpeechProvider(connection) ? connection : undefined;
  return useKeyed(direct ? speechCatalogKey(direct) : "", () => (direct ? speechCatalog(direct) : Promise.resolve(undefined)));
}

export function useConnectionVoices(providerId: string, model: string): ConnectionVoice[] {
  // The off switch is browser-only, so the backend would still contact the endpoint.
  const enabled = useExternalProvidersStore((s) => s.connectionsEnabled);
  // An edited connection (endpoint, key) offers other voices under the same id.
  const revision = useExternalProvidersStore((s) => {
    const c = s.providers.find((p) => p.id === providerId);
    return c ? `${c.updatedAt}\n${c.baseUrl}\n${c.hasApiKey}` : "";
  });
  const key = enabled && providerId ? `${providerId}\n${model}\n${revision}` : "";
  return useKeyed(key, () => fetchConnectionVoices(providerId, model).catch(() => [])) ?? [];
}
