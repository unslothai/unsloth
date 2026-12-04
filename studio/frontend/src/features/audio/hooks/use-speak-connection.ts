// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useMemo, useState } from "react";
import {
  buildExternalModelId,
  type ExternalProviderConfig,
  isDecisionConnection,
  useExternalProvidersStore,
} from "@/features/chat";
import type { ExternalModelOption } from "@/features/model-picker/components/model-selector/types";
import { fetchOpenAISpeechModels } from "../api";
import {
  type ConnectionSpeechModel,
  connectionSpeechModels,
  isDirectOpenAISpeechProvider,
  OPENAI_FALLBACK_SPEECH_MODELS,
} from "../speak-connection-models";

export interface SpeakConnection {
  providerId: string;
  model: string;
  providerName: string;
  voice: string;
  speed: number;
  maxSpeed: number;
}

// One fetch per connection revision for the whole tab; a failed fetch is retried on the next effect run.
const speechCatalogs = new Map<string, Promise<readonly ConnectionSpeechModel[]>>();

function speechCatalog(
  connection: ExternalProviderConfig,
): Promise<readonly ConnectionSpeechModel[]> {
  // A shared connection's models are the owner's grant, which can change without updatedAt.
  const key = `${connection.id}:${connection.updatedAt}:${connection.hasApiKey}:${connection.sharedByOwner}:${connection.baseUrl}:${connection.sharedByOwner ? connection.models.join(",") : ""}`;
  let catalog = speechCatalogs.get(key);
  if (!catalog) {
    catalog = fetchOpenAISpeechModels(connection.id).catch(() => {
      speechCatalogs.delete(key);
      return OPENAI_FALLBACK_SPEECH_MODELS;
    });
    speechCatalogs.set(key, catalog);
  }
  return catalog;
}

export function useSpeakConnection(active: boolean) {
  const connections = useExternalProvidersStore((s) => s.providers);
  const connectionsEnabled = useExternalProvidersStore(
    (s) => s.connectionsEnabled,
  );
  const [catalogs, setCatalogs] = useState<
    Record<string, readonly ConnectionSpeechModel[]>
  >({});
  useEffect(() => {
    if (!active || !connectionsEnabled) return;
    let cancelled = false;
    for (const connection of connections) {
      if (isDecisionConnection(connection) || !isDirectOpenAISpeechProvider(connection)) continue;
      void speechCatalog(connection).then((models) => {
        if (cancelled) return;
        setCatalogs((current) =>
          current[connection.id] === models ? current : { ...current, [connection.id]: models },
        );
      });
    }
    return () => {
      cancelled = true;
    };
  }, [active, connectionsEnabled, connections]);

  const day = new Date().toISOString().slice(0, 10);
  const models = useMemo<(ExternalModelOption & { maxSpeed: number })[]>(
    () =>
      connectionsEnabled
        ? connections
            .filter((c) => !isDecisionConnection(c))
            .flatMap((c) =>
              connectionSpeechModels(c, catalogs[c.id], Date.parse(day)).map((model) => ({
                id: buildExternalModelId(c.id, model.id),
                name: model.id,
                providerId: c.id,
                providerName: c.name,
                providerType: c.providerType,
                maxSpeed: model.max_speed,
              })),
            )
        : [],
    [catalogs, connections, connectionsEnabled, day],
  );
  const [modelId, setModelId] = useState<string | null>(null);
  const [voice, setVoice] = useState("");
  const [speed, setSpeed] = useState(1);
  const connection = useMemo<SpeakConnection | null>(() => {
    const option = models.find((model) => model.id === modelId);
    if (!option) return null;
    return {
      providerId: option.providerId,
      model: option.name,
      providerName: option.providerName,
      voice,
      speed: Math.min(speed, option.maxSpeed),
      maxSpeed: option.maxSpeed,
    };
  }, [models, modelId, voice, speed]);
  return { models, modelId, setModelId, connection, setVoice, setSpeed };
}
