// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";

import { useExternalProvidersStore } from "@/features/chat/stores/external-providers-store";
import { type ConnectedVideoModel, listConnectedVideoModels } from "./api";

const NONE: ConnectedVideoModel[] = [];
let known: ConnectedVideoModel[] = NONE;

export function useConnectedVideoModels(active: boolean): ConnectedVideoModel[] {
  const enabled = useExternalProvidersStore((s) => s.connectionsEnabled);
  const signature = useExternalProvidersStore((s) =>
    s.providers.map((p) => [p.id, p.providerType, p.name, p.baseUrl, p.hasApiKey, p.updatedAt].join("|")).join("\n"),
  );
  const [models, setModels] = useState(known);
  const wanted = active && enabled && signature !== "";
  useEffect(() => {
    if (!wanted) return;
    const request = new AbortController();
    listConnectedVideoModels(request.signal)
      .then((next) => {
        known = next;
        setModels(next);
      })
      .catch(() => undefined);
    return () => request.abort();
  }, [wanted, signature]);
  return enabled && signature !== "" ? models : NONE;
}
