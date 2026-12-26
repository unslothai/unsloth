// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { authFetch } from "@/features/auth";
import { translate } from "@/i18n";
import { readFastApiError } from "@/lib/format-fastapi-error";
import {
  type SavedSampling,
  fromApiSampling,
  toApiSampling,
} from "../lib/sampling-memory";
import { noteSavedSampling } from "../lib/saved-sampling-models";

const DEFAULTS_URL = "/api/settings/model-sampling-defaults";

export async function readSavedSampling(
  modelId: string,
  signal?: AbortSignal,
): Promise<SavedSampling | null> {
  const query = new URLSearchParams();
  query.set("model_id", modelId);
  const res = await authFetch(`${DEFAULTS_URL}?${query}`, { signal });
  if (!res.ok) {
    throw new Error(
      await readFastApiError(
        res,
        translate("chatExtras.samplingFooter.readFailed"),
      ),
    );
  }
  const body = (await res.json()) as {
    resolved?: Record<string, unknown> | null;
  };
  const saved = fromApiSampling(body.resolved);
  noteSavedSampling(modelId, saved);
  return saved;
}

export async function writeSavedSampling(
  modelId: string,
  sampling: SavedSampling | null,
): Promise<void> {
  const res = await authFetch(DEFAULTS_URL, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      // biome-ignore lint/style/useNamingConvention: API schema
      model_id: modelId,
      sampling: toApiSampling(sampling),
    }),
  });
  if (!res.ok) {
    throw new Error(
      await readFastApiError(
        res,
        translate("chatExtras.samplingFooter.saveFailed"),
      ),
    );
  }
  noteSavedSampling(modelId, sampling);
}
