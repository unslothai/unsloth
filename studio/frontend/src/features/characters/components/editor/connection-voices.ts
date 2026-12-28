// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useKeyed } from "@/features/audio/hooks/use-connection-voices";
import {
  speechCatalog,
  speechCatalogKey,
} from "@/features/audio/hooks/use-speak-connection";
import {
  type ConnectionSpeechModel,
  connectionSpeechModels,
  isDirectOpenAISpeechProvider,
} from "@/features/audio/speak-connection-models";
import {
  type ExternalProviderConfig,
  isDecisionConnection,
  useExternalProvidersStore,
} from "@/features/chat";
import { useMemo } from "react";

export { useConnectionVoices } from "@/features/audio/hooks/use-connection-voices";

export function useSpeechConnections(): ExternalProviderConfig[] {
  const providers = useExternalProvidersStore((s) => s.providers);
  const enabled = useExternalProvidersStore((s) => s.connectionsEnabled);
  return useMemo(
    () => (enabled ? providers.filter((c) => !isDecisionConnection(c)) : []),
    [enabled, providers],
  );
}

export function speechModelOptions(
  connection: ExternalProviderConfig | undefined,
  current?: string,
  catalog?: readonly ConnectionSpeechModel[],
): string[] {
  if (!connection) return current ? [current] : [];
  const speech = connectionSpeechModels(connection, catalog).map(
    (model) => model.id,
  );
  const options = isDirectOpenAISpeechProvider(connection)
    ? speech
    : [...new Set([...speech, ...connection.models])];
  return current && !options.includes(current)
    ? [...options, current]
    : options;
}

export function useSpeechCatalog(
  connection: ExternalProviderConfig | undefined,
): readonly ConnectionSpeechModel[] | undefined {
  const direct =
    connection && isDirectOpenAISpeechProvider(connection)
      ? connection
      : undefined;
  return useKeyed(direct ? speechCatalogKey(direct) : "", () =>
    direct ? speechCatalog(direct) : Promise.resolve(undefined),
  );
}
