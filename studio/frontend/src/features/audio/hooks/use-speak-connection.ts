// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useMemo, useState } from "react";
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
} from "../speak-connection-models";

export interface SpeakConnection {
  providerId: string;
  model: string;
  providerName: string;
  voice: string;
  speed: number;
  maxSpeed: number;
}

function catalogRevision(connection: ExternalProviderConfig): string {
  return `${connection.updatedAt}:${connection.hasApiKey}:${connection.sharedByOwner}:${connection.baseUrl}`;
}

export function useSpeakConnection(active: boolean) {
  const connections = useExternalProvidersStore((s) => s.providers);
  const connectionsEnabled = useExternalProvidersStore(
    (s) => s.connectionsEnabled,
  );
  const openAIConnections = useMemo(
    () => connections.filter((c) => !isDecisionConnection(c) && isDirectOpenAISpeechProvider(c)),
    [connections],
  );
  const [catalogs, setCatalogs] = useState<
    Record<string, { revision: string; models: ConnectionSpeechModel[]; failed?: boolean }>
  >({});
  const [refreshCount, setRefreshCount] = useState(0);
  const refreshModels = useCallback(() => setRefreshCount((count) => count + 1), []);
  useEffect(() => {
    if (!active || !connectionsEnabled) return;
    const controller = new AbortController();
    for (const connection of openAIConnections) {
      const revision = catalogRevision(connection);
      void fetchOpenAISpeechModels(connection.id, controller.signal)
        .then((models) => {
          if (controller.signal.aborted) return;
          setCatalogs((current) => ({
            ...current,
            [connection.id]: { revision, models },
          }));
        })
        .catch(() => {
          if (controller.signal.aborted) return;
          setCatalogs((current) => ({
            ...current,
            [connection.id]: {
              revision,
              models: current[connection.id]?.revision === revision
                ? current[connection.id].models
                : [],
              failed: true,
            },
          }));
        });
    }
    return () => controller.abort();
  }, [active, connectionsEnabled, openAIConnections, refreshCount]);

  const day = new Date().toISOString().slice(0, 10);
  const models = useMemo<(ExternalModelOption & { maxSpeed: number })[]>(
    () =>
      connectionsEnabled
        ? connections
            .filter((c) => !isDecisionConnection(c))
            .flatMap((c) => {
              const catalog = catalogs[c.id];
              const liveModels = catalog?.revision === catalogRevision(c)
                ? catalog.models
                : undefined;
              return connectionSpeechModels(c, liveModels, Date.parse(day)).map((model) => ({
                id: buildExternalModelId(c.id, model.id),
                name: model.id,
                providerId: c.id,
                providerName: c.name,
                providerType: c.providerType,
                maxSpeed: model.max_speed,
              }));
            })
        : [],
    [catalogs, connections, connectionsEnabled, day],
  );
  let modelNotice: string | undefined;
  if (active && connectionsEnabled && openAIConnections.length > 0) {
    if (openAIConnections.some((c) => catalogs[c.id]?.revision !== catalogRevision(c))) {
      modelNotice = "Loading OpenAI speech models…";
    } else if (openAIConnections.some((c) => catalogs[c.id]?.failed)) {
      modelNotice = "Couldn't load OpenAI speech models. Check the connection and reopen the picker to retry.";
    } else if (models.length === 0) {
      modelNotice = "This connection has no available OpenAI speech models.";
    }
  }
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
  return { models, modelNotice, modelId, setModelId, connection, setVoice, setSpeed, refreshModels };
}
