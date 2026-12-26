// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type NpuNamed = {
  id: string;
  model_path?: string;
  hf_repo?: string | null;
  local?: { folder: string } | null;
};

export function npuLocalLabel(folder: string): string | null {
  const parts = folder.split("/").filter(Boolean);
  const last = parts.pop();
  // Q4NX exports go to npu-q4nx, so use the parent.
  return (last === "npu-q4nx" ? parts.pop() : last) || null;
}

export function npuRepoLabel(model: NpuNamed): string {
  return model.hf_repo?.trim() || model.id;
}

export function npuDisplayName(model: NpuNamed): string {
  if (model.local) return npuLocalLabel(model.local.folder) || model.id;
  const repo = model.hf_repo?.trim();
  return (repo && repo.slice(repo.lastIndexOf("/") + 1)) || model.id;
}

export function npuDisplayNameOf(
  models: readonly NpuNamed[] | null | undefined,
  idOrPath: string | null | undefined,
): string | null {
  if (!idOrPath) return null;
  const model = models?.find(
    (row) => row.model_path === idOrPath || row.id === idOrPath,
  );
  return model ? npuDisplayName(model) : null;
}

export function npuSearchText(
  model: NpuNamed & { checkpoint: string },
): string {
  return `${model.id} ${model.checkpoint} ${npuRepoLabel(model)}`;
}
