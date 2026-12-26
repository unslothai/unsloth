// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type {
  DiffusionTrainableFamily,
  DiffusionTrainingRunSummary,
  DiffusionTrainingStatus,
} from "../api";
import type { AdapterDeployRequest } from "../stores/image-workflow-store";

export type DiffusionDeployRun = Pick<
  DiffusionTrainingRunSummary,
  "base_model" | "family" | "catalog_path" | "instance_prompt"
>;

function normalizedRepo(repo: string): string {
  return repo.trim().toLowerCase();
}

export function resolveDiffusionDeployBase(
  family: DiffusionTrainableFamily | undefined,
  trainedBase: string,
): string {
  const key = normalizedRepo(trainedBase);
  const variant = Object.entries(family?.deploy_bases ?? {}).find(
    ([trainingRepo]) => normalizedRepo(trainingRepo) === key,
  );
  if (variant) return variant[1];

  if (
    family?.deploy_base &&
    family.base_repos.some((repo) => normalizedRepo(repo) === key)
  ) {
    return family.deploy_base;
  }
  return trainedBase;
}

export function diffusionDeployRequest(
  families: DiffusionTrainableFamily[] | undefined,
  run: DiffusionDeployRun,
): AdapterDeployRequest | null {
  if (!run.base_model) return null;
  const family = run.family || "";
  const rec = families?.find((f) => f.name === family);
  return {
    baseRepo: resolveDiffusionDeployBase(rec, run.base_model),
    family,
    families: rec?.lora_families ?? [family],
    catalogPath: run.catalog_path || "",
    trigger: run.instance_prompt?.trim() || "",
  };
}

// Prefer the job's trigger: the form may be edited or empty.
export function liveDeployRun(
  status: Pick<DiffusionTrainingStatus, "base_model" | "family" | "catalog_path" | "instance_prompt">,
  record: DiffusionDeployRun | null,
  form: { baseModel: string; family: string; trigger: string },
): DiffusionDeployRun {
  return {
    base_model: status.base_model || form.baseModel,
    family: status.family || form.family,
    catalog_path: status.catalog_path,
    instance_prompt:
      status.instance_prompt !== undefined
        ? status.instance_prompt
        : record ? record.instance_prompt : form.trigger,
  };
}

/** Distilled variants are not trainable. */
export function resolveDiffusionTrainingBase(
  family: DiffusionTrainableFamily | undefined,
  loadedBase: string,
): string | null {
  const key = normalizedRepo(loadedBase);
  if (!family || !key) return null;
  const pair = Object.entries(family.deploy_bases ?? {}).find(
    ([, inferenceRepo]) => normalizedRepo(inferenceRepo) === key,
  );
  const trainingRepo = pair?.[0];
  if (!trainingRepo) return null;
  const exact = family.base_repos.find(
    (repo) => normalizedRepo(repo) === normalizedRepo(trainingRepo),
  );
  if (exact) return exact;
  const name = normalizedRepo(trainingRepo.split("/").pop() ?? "");
  if (!name) return null;
  return (
    family.base_repos.find(
      (repo) => normalizedRepo(repo.split("/").pop() ?? "") === name,
    ) ?? null
  );
}

export function catalogFileName(catalogPath: string): string {
  return catalogPath.split(/[\\/]/).pop() ?? catalogPath;
}

// Match format too: a stale run must not pick a same-stem GGUF.
export function matchCatalogId(
  loras: { id: string; format: string }[],
  fileName: string,
): string | undefined {
  const match = /^(.*)\.(safetensors|gguf)$/i.exec(fileName);
  const ids = loras
    .filter((l) => !match || l.format === match[2].toLowerCase())
    .map((l) => l.id);
  const stem = match ? match[1] : fileName;
  return ids.find((id) => id === stem) ?? ids.find((id) => id === fileName);
}
