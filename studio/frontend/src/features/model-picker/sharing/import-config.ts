// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "@/lib/toast";
import {
  clearExtraArgsEditForDraft,
  markModelConfigDraftEdited,
  patchModelConfigDraft,
  readModelConfigDraft,
} from "../model-config/model-config-draft";
import {
  SHARED_CONFIG_KEYS,
  mergeSharedRunConfig,
  sharedRunConfigBaseline,
} from "./fields";
import {
  type RunConfigImport,
  type RunConfigRequest,
  runConfigInbox,
} from "./inbox";

export function scheduleRunConfigImport({
  canImport,
  ready,
  pending,
  key,
  hydrated,
  onImport,
}: {
  canImport: boolean;
  ready: boolean;
  pending: RunConfigRequest | null;
  key: string;
  hydrated: boolean;
  onImport: (imported: RunConfigImport) => void;
}): (() => void) | undefined {
  if (
    !(canImport && ready && pending) ||
    pending.draftKey !== key ||
    !readModelConfigDraft(key)
  ) {
    return;
  }
  let cancelled = false;
  queueMicrotask(() => {
    const draft = readModelConfigDraft(key);
    if (cancelled || !draft || runConfigInbox.getSnapshot() !== pending) {
      return;
    }
    const ggufVariant = pending.value.ggufVariant
      ? pending.target?.meta.ggufVariant
      : undefined;
    if (Object.keys(pending.value.config).length === 0) {
      runConfigInbox.take(pending.id, key);
      if (pending.value.model || ggufVariant) {
        const { model, format } = pending.value;
        onImport({ changes: {}, model, ggufVariant, format });
      }
      return;
    }
    if (!hydrated) {
      runConfigInbox.take(pending.id, key);
      toast.error("Could not import run settings", {
        id: pending.id,
        description:
          "Saved model settings are unavailable. Close the editor and reopen this link to retry.",
      });
      return;
    }
    const patch = runConfigInbox.take(pending.id, key);
    if (!patch) {
      return;
    }
    const { format } = pending.value;
    const merged = mergeSharedRunConfig(draft.config, patch, format);
    const before = sharedRunConfigBaseline(draft.config, patch, format);
    const changes = Object.fromEntries(
      SHARED_CONFIG_KEYS.filter(
        (field) =>
          JSON.stringify(before[field]) !== JSON.stringify(merged[field]),
      ).map((field) => [field, merged[field]]),
    );
    if (Object.hasOwn(patch, "llamaExtraArgs")) {
      clearExtraArgsEditForDraft(key);
    }
    markModelConfigDraftEdited(key);
    patchModelConfigDraft(key, (current) =>
      mergeSharedRunConfig(current, patch, format),
    );
    onImport({ changes, model: pending.value.model, ggufVariant, format });
    toast.success("Settings imported from link", {
      id: pending.id,
      description: "Review before loading.",
    });
  });
  return () => {
    cancelled = true;
  };
}
