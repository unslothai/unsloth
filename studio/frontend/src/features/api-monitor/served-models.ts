// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ApiMonitorResponse } from "../chat/types/api.ts";
import { modelIdsMatch, publicModelId } from "../hub/lib/model-identity.ts";
import { splitQuantSuffix } from "../model-picker/model-config/model-identity.ts";
import { monitorModels } from "../monitor/live-history.ts";

interface StatusModel {
  id: string;
  quant?: string | null;
  checkpoint?: string;
}

/** The monitor's models, then any only /status lists (NPU models, older backends). */
export function servedModelNames(
  response: ApiMonitorResponse | null,
  statusModels: readonly StatusModel[],
  residentCheckpoint: string | null | undefined,
): string[] {
  const served = monitorModels(response).map(({ model }) => model);
  const servedIds = served.map((name) => splitQuantSuffix(name)?.[0] ?? name);
  const known = new Set(served.map((name) => name.toLowerCase()));
  const listsEvery = response?.additional_models !== undefined;

  // /status can list a local model by path or file name; the monitor already names it.
  const isServedPath = ({ id, checkpoint }: StatusModel): boolean =>
    publicModelId(id) !== id.trim() &&
    servedIds.some((name) =>
      modelIdsMatch(publicModelId(checkpoint ?? id), name),
    ) &&
    (listsEvery || modelIdsMatch(checkpoint ?? id, residentCheckpoint));

  const extra = statusModels
    .filter((model) => !isServedPath(model))
    .map(({ id, quant }) => (quant && !id.includes(":") ? `${id}:${quant}` : id))
    .filter((name) => !known.has(name.toLowerCase()));
  return [...served, ...extra];
}
