// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  buildExternalModelId,
  servesMediaRequests,
  type ExternalProviderConfig,
  isDecisionConnection,
  useExternalProvidersStore,
} from "@/features/chat";
import { usePersistedChoice } from "@/hooks/use-persisted-choice";
import type { ExternalModelOption } from "@/features/model-picker/components/model-selector/types";
import { fetchOpenAISpeechModels } from "../api";
import {
  type ConnectionSpeechModel,
  connectionSpeechModels,
  isDirectOpenAISpeechProvider,
  OPENAI_FALLBACK_SPEECH_MODELS,
  speechModelAbout,
  speechModelOrder,
} from "../speak-connection-models";

export interface SpeakConnection {
  providerId: string;
  model: string;
  providerName: string;
  voice: string;
  /** Chosen for another model, which may have had other voices. */
  carried: boolean;
  speed: number;
  maxSpeed: number;
}

const CATALOG_TTL_MS = 10 * 60 * 1000;
const speechCatalogs = new Map<
  string,
  { fetchedAt: number; catalog: Promise<readonly ConnectionSpeechModel[]> }
>();

// A shared connection's models are the owner's grant, which can change without updatedAt.
export const speechCatalogKey = (connection: ExternalProviderConfig) =>
  `${connection.id}:${connection.updatedAt}:${connection.hasApiKey}:${connection.sharedByOwner}:${connection.baseUrl}:${connection.sharedByOwner ? connection.models.join(",") : ""}`;

export function speechCatalog(
  connection: ExternalProviderConfig,
): Promise<readonly ConnectionSpeechModel[]> {
  const key = speechCatalogKey(connection);
  const cached = speechCatalogs.get(key);
  if (cached && Date.now() - cached.fetchedAt < CATALOG_TTL_MS) return cached.catalog;
  const catalog = fetchOpenAISpeechModels(connection.id).catch(() => {
    if (speechCatalogs.get(key)?.catalog === catalog) speechCatalogs.delete(key);
    return OPENAI_FALLBACK_SPEECH_MODELS;
  });
  speechCatalogs.set(key, { fetchedAt: Date.now(), catalog });
  return catalog;
}

export function useSpeakConnection(active: boolean) {
  const connections = useExternalProvidersStore((s) => s.providers);
  const [catalogs, setCatalogs] = useState<
    Record<string, readonly ConnectionSpeechModel[]>
  >({});
  useEffect(() => {
    if (!active) return;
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
  }, [active, connections]);

  const day = new Date().toISOString().slice(0, 10);
  const models = useMemo<(ExternalModelOption & { maxSpeed: number })[]>(
    () =>
      connections
        .filter((c) => servesMediaRequests(c))
        .flatMap((c) =>
          connectionSpeechModels(c, catalogs[c.id], Date.parse(day)).map((model) => ({
            id: buildExternalModelId(c.id, model.id),
            name: model.id,
            description: speechModelAbout(model),
            order: speechModelOrder(model.id),
            providerId: c.id,
            providerName: c.name,
            providerType: c.providerType,
            maxSpeed: model.max_speed,
          })),
        ),
    [catalogs, connections, day],
  );
  const [kept, setModel] = usePersistedChoice("unsloth:audio:speak-connection", "");
  const modelId = kept || null;
  const [{ voice, carried }, setChosen] = useState({ voice: "", carried: false });
  const setVoice = useCallback(
    (next: string) => setChosen({ voice: next, carried: false }),
    [],
  );
  const setModelId = useCallback(
    (next: string | null) => {
      const provider = (id: string | null) => models.find((model) => model.id === id)?.providerId;
      if (next && provider(next) !== provider(modelId)) setVoice("");
      else if (next && next !== modelId)
        setChosen((now) => ({ ...now, carried: true }));
      setModel(next ?? "");
    },
    [models, modelId, setModel, setVoice],
  );
  const [speed, setSpeed] = useState(1);
  const connection = useMemo<SpeakConnection | null>(() => {
    const option = models.find((model) => model.id === modelId);
    if (!option) return null;
    return {
      providerId: option.providerId,
      model: option.name,
      providerName: option.providerName,
      voice,
      carried,
      speed: Math.min(speed, option.maxSpeed),
      maxSpeed: option.maxSpeed,
    };
  }, [models, modelId, voice, carried, speed]);
  return { models, modelId, setModelId, connection, setVoice, setSpeed };
}
