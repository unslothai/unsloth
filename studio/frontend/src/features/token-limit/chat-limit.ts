// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { parseExternalModelId } from "@/features/chat/external-providers";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { useExternalProvidersStore } from "@/features/chat/stores/external-providers-store";
import { useMemo } from "react";
import {
  type TokenLimitScope,
  isRefusing,
  meterToShow,
  scopeOfConnection,
} from "./limit";
import { useSavedTokenLimit, useTokenLimit } from "./store";

function useScopes(
  enabled: boolean,
  checkpoints?: readonly string[],
): TokenLimitScope[] {
  const current = useChatRuntimeStore((s) =>
    enabled ? s.params.checkpoint : "",
  );
  const providers = useExternalProvidersStore((s) =>
    enabled ? s.providers : null,
  );
  return useMemo(() => {
    if (!providers) return [];
    return (checkpoints?.length ? checkpoints : [current]).map((id) => {
      const connection = parseExternalModelId(id);
      return connection
        ? scopeOfConnection(
            providers.find(({ id }) => id === connection.providerId)?.baseUrl,
          )
        : "local";
    });
  }, [checkpoints, current, providers]);
}

export function useChatTokenLimit(checkpoints?: readonly string[]) {
  const limit = useTokenLimit();
  const scopes = useScopes(limit?.enabled === true, checkpoints);
  return { limit, meter: meterToShow(limit, scopes) };
}

export function useChatIsRefused(): boolean {
  const limit = useSavedTokenLimit();
  return isRefusing(limit, useScopes(limit?.enabled === true));
}
