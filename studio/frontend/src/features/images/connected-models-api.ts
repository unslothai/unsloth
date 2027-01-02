// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";

import { authFetch } from "@/features/auth";
import { REMOTE_UNSLOTH_PROVIDER_TYPE } from "@/features/chat/provider-types";
import { useExternalProvidersStore } from "@/features/chat/stores/external-providers-store";
import { type ConnectedImageModel, type ImageConnections, keptWhileChecking } from "./lib/connected-models";

const NONE: ImageConnections = { models: [], unreachable: [], checking: [] };
let known: ImageConnections = { ...NONE, checking: null };

const COMPUTERS_POLL_MS = 15_000;
const CHECKING_POLL_MS = 1_500;

const PROVIDER_TYPES = new Set(["openai", "gemini", REMOTE_UNSLOTH_PROVIDER_TYPE]);

async function listImageConnections(signal: AbortSignal): Promise<ImageConnections & { checking: string[] }> {
  const response = await authFetch("/api/inference/images/connected-models", { signal });
  if (response.status === 404) return { ...NONE, checking: [] };
  if (!response.ok) throw new Error(`Could not list connected image models (${response.status})`);
  const body = (await response.json()) as Partial<ImageConnections> & { checking?: string[] };
  return {
    models: body.models ?? [],
    unreachable: body.unreachable ?? [],
    checking: body.checking ?? [],
  };
}

const listeners = new Set<(connections: ImageConnections) => void>();

function publish(next: ImageConnections & { checking: string[] }): void {
  known = settled(keptWhileChecking(known, next, next.checking));
  for (const listener of listeners) listener(known);
}

/** Asked right after a load there ended, so that the page never waits for the next poll. */
export async function refreshImageConnections(providerId: string): Promise<ImageConnections> {
  for (let attempt = 0; attempt < 12; attempt += 1) {
    try {
      const next = await listImageConnections(AbortSignal.timeout(10_000));
      publish(next);
      if (!next.checking.includes(providerId)) break;
    } catch {
      // The poll below goes on.
    }
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
  return known;
}

function settled(next: ImageConnections): ImageConnections {
  return JSON.stringify(next) === JSON.stringify(known) ? known : next;
}

export function useImageConnections(active = true): ImageConnections {
  const signature = useExternalProvidersStore((s) =>
    s.providers
      .filter((p) => PROVIDER_TYPES.has(p.providerType))
      .map((p) => [p.id, p.name, p.baseUrl, p.hasApiKey, p.updatedAt].join("|"))
      .join("\n"),
  );
  const computers = useExternalProvidersStore((s) =>
    s.providers.some((p) => p.providerType === REMOTE_UNSLOTH_PROVIDER_TYPE),
  );
  const [connections, setConnections] = useState(known);
  const wanted = active && signature !== "";
  useEffect(() => {
    if (!wanted) return;
    listeners.add(setConnections);
    const request = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let reading = false;
    const read = async () => {
      if (reading) return;
      reading = true;
      clearTimeout(timer);
      let checking = known.checking === null;
      try {
        const next = await listImageConnections(request.signal);
        checking = next.checking.length > 0;
        publish(next);
      } catch {
        // Transient: retried by the poll below, when one is scheduled.
      }
      reading = false;
      if ((computers || checking) && !request.signal.aborted)
        timer = setTimeout(readVisible, checking ? CHECKING_POLL_MS : COMPUTERS_POLL_MS);
    };
    const readVisible = () => {
      if (document.visibilityState === "visible") void read();
    };
    void read();
    if (computers) document.addEventListener("visibilitychange", readVisible);
    return () => {
      listeners.delete(setConnections);
      request.abort();
      clearTimeout(timer);
      document.removeEventListener("visibilitychange", readVisible);
    };
  }, [wanted, signature, computers]);
  return signature !== "" ? connections : NONE;
}

export function useConnectedImageModels(active = true): ConnectedImageModel[] {
  return useImageConnections(active).models;
}
