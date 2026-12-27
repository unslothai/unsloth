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

/** What the picked models count toward when the limits are separate. */
function useScopes(checkpoints?: readonly string[]): TokenLimitScope[] {
  const current = useChatRuntimeStore((s) => s.params.checkpoint);
  const providers = useExternalProvidersStore((s) => s.providers);
  return useMemo(
    () =>
      (checkpoints?.length ? checkpoints : [current]).map((id) => {
        const connection = parseExternalModelId(id);
        return connection
          ? scopeOfConnection(
              providers.find(({ id }) => id === connection.providerId)?.baseUrl,
            )
          : "local";
      }),
    [checkpoints, current, providers],
  );
}

export function useChatTokenLimit(checkpoints?: readonly string[]) {
  const limit = useTokenLimit();
  return { limit, meter: meterToShow(limit, useScopes(checkpoints)) };
}

/** Whether a reply from this chat's model would be refused now. */
export function useChatIsRefused(): boolean {
  return isRefusing(useSavedTokenLimit(), useScopes());
}
