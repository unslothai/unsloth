// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";

import { authFetch } from "@/features/auth";
import { useExternalProvidersStore } from "@/features/chat/stores/external-providers-store";
import type { ConnectedImageModel } from "./lib/connected-models";

const NONE: ConnectedImageModel[] = [];
let known: ConnectedImageModel[] = NONE;

export async function listConnectedImageModels(signal?: AbortSignal): Promise<ConnectedImageModel[]> {
  const response = await authFetch("/api/inference/images/connected-models", { signal });
  if (!response.ok) throw new Error(`Could not list connected image models (${response.status})`);
  return ((await response.json()) as { models?: ConnectedImageModel[] }).models ?? [];
}

export function useConnectedImageModels(active = true): ConnectedImageModel[] {
  const enabled = useExternalProvidersStore((s) => s.connectionsEnabled);
  const signature = useExternalProvidersStore((s) =>
    s.providers
      .filter((p) => p.providerType === "openai" || p.providerType === "gemini")
      .map((p) => [p.id, p.name, p.baseUrl, p.hasApiKey, p.updatedAt].join("|"))
      .join("\n"),
  );
  const [models, setModels] = useState(known);
  const wanted = active && enabled && signature !== "";
  useEffect(() => {
    if (!wanted) return;
    const request = new AbortController();
    listConnectedImageModels(request.signal)
      .then((next) => {
        known = next;
        setModels(next);
      })
      .catch(() => undefined);
    return () => request.abort();
  }, [wanted, signature]);
  return enabled && signature !== "" ? models : NONE;
}
