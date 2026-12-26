// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useExternalProvidersStore } from "@/features/chat";
import { useEffect, useState } from "react";
import { type ConnectionVoice, fetchConnectionVoices } from "../api";

export function useKeyed<T>(
  key: string,
  load: () => Promise<T>,
): T | undefined {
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

export function useConnectionVoices(
  providerId: string,
  model: string,
): ConnectionVoice[] {
  // Backend ignores the browser-only off switch.
  const enabled = useExternalProvidersStore((s) => s.connectionsEnabled);
  const revision = useExternalProvidersStore((s) => {
    const c = s.providers.find((p) => p.id === providerId);
    return c ? `${c.updatedAt}\n${c.baseUrl}\n${c.hasApiKey}` : "";
  });
  const key =
    enabled && providerId ? `${providerId}\n${model}\n${revision}` : "";
  return (
    useKeyed(key, () =>
      fetchConnectionVoices(providerId, model).catch(() => []),
    ) ?? []
  );
}
