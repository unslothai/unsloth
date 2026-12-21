// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isExternalModelId } from "./external-providers.ts";
import type { McpServerConfig } from "./api/mcp-servers-api";
import type {
  CatalogGroup,
  LoadKind,
} from "../model-picker/components/model-selector/model-catalog";
import {
  UNSLOTH_STUDIO_TOOLS_MCP_URL,
  normalizeMcpUrl,
} from "./mcp-server-url.ts";
import { generatorName } from "./stores/create-image-store.ts";

export function findUnslothToolsServer(
  servers: readonly McpServerConfig[],
): McpServerConfig | undefined {
  const rows = servers.filter((s) => normalizeMcpUrl(s.url) === "studio:tools");
  return rows.find((s) => s.is_enabled) ?? rows[0];
}

export type CreateImageMcpApi = {
  list: () => Promise<McpServerConfig[]>;
  create: (payload: {
    displayName: string;
    url: string;
    isEnabled: boolean;
  }) => Promise<McpServerConfig>;
  enable: (serverId: string) => Promise<McpServerConfig>;
};

// Single-flight: two compare panes sending at once would add the row twice.
let inFlight: Promise<string> | null = null;

export function ensureUnslothToolsServer(
  api: CreateImageMcpApi,
): Promise<string> {
  if (!inFlight) {
    inFlight = ensureOnce(api).finally(() => {
      inFlight = null;
    });
  }
  return inFlight;
}

async function ensureOnce(api: CreateImageMcpApi): Promise<string> {
  const existing = findUnslothToolsServer(await api.list());
  if (!existing) {
    const created = await api.create({
      displayName: "Unsloth",
      url: UNSLOTH_STUDIO_TOOLS_MCP_URL,
      isEnabled: true,
    });
    return created.id;
  }
  if (!existing.is_enabled) await api.enable(existing.id);
  return existing.id;
}

/** Fit mode can evict chat too, so it defers as well. A resident image is replaced
 * now: the tool refuses to switch an existing generator. */
export function deferImageLoadToTurn(
  checkpoint: string | null | undefined,
  replacingImage: boolean,
  swapAllowed: boolean,
  swapAvailable: boolean | undefined,
  plan: { plan_failed?: boolean },
): boolean {
  return (
    !!checkpoint &&
    !isExternalModelId(checkpoint) &&
    !replacingImage &&
    swapAllowed &&
    // Only the immediate loader can fetch files missing from the plan.
    !plan.plan_failed &&
    swapAvailable === true
  );
}

/** The MCP path and a turn with no image model drop the built-in generate_image; the swap path adds it. */
export function createImageTurnTools(
  resident: readonly string[],
  turn: { serverId: string | null; modelMissing: boolean; generator: string | null },
): string[] {
  if (turn.serverId || turn.modelMissing) return resident.filter((tool) => tool !== "generate_image");
  if (turn.generator && !resident.includes("generate_image")) return [...resident, "generate_image"];
  return [...resident];
}

/** Names the picked generator for the swap; generate_image is offered, never forced. */
export function withLocalCreateImage<
  T extends {
    enable_tools?: boolean | null;
    enabled_tools?: string[] | null;
    image_generator?: string;
  },
>(payload: T, generator: string): T {
  if (payload.enable_tools !== true || !payload.enabled_tools?.includes("generate_image"))
    return payload;
  return { ...payload, image_generator: generator };
}

export type ImageModelChoice = {
  repoId: string;
  name: string;
  tags: string[];
  description: string;
  totalParams?: number;
  format: "gguf" | "checkpoint";
  kind: LoadKind;
  filename?: string;
  /** On this device but not in the catalog. */
  local?: boolean;
};

/** One folder can hold several checkpoints, so the repo id alone does not name a row. */
export function imageChoiceKey(choice: Pick<ImageModelChoice, "repoId" | "filename">): string {
  return generatorName(choice.repoId, choice.filename);
}

/** Repo ids and Windows paths ignore case; "/models/A" and "/models/a" are two models. */
export function sameModelName(a: string, b: string): boolean {
  const posixPath = /^\/(?!\/)/;
  if (posixPath.test(a) || posixPath.test(b)) return a === b;
  return a.replace(/\\/g, "/").toLowerCase() === b.replace(/\\/g, "/").toLowerCase();
}

export function isLoadedChoice(
  choice: ImageModelChoice,
  loaded: { repoId: string; filename: string | null } | null,
): boolean {
  if (!loaded) return false;
  const byFile = choice.local && choice.filename && loaded.filename;
  return byFile
    ? sameModelName(imageChoiceKey(choice), generatorName(loaded.repoId, loaded.filename))
    : sameModelName(choice.repoId, loaded.repoId);
}

export function imageModelChoices(
  catalog: readonly CatalogGroup[],
  offerable: ReadonlySet<string>,
  label: (repoId: string) => { name: string; tags: string[] } | null,
): ImageModelChoice[] {
  const groups = [
    ...catalog.filter((g) => g.pinToTop),
    ...catalog.filter((g) => !g.pinToTop),
  ];
  const choices: ImageModelChoice[] = [];
  for (const group of groups) {
    // Edit-only models need an input image a chat prompt never carries.
    if (
      group.scope !== "image" ||
      !group.description.startsWith("Text-to-image")
    )
      continue;
    for (const artifact of group.artifacts) {
      if (!offerable.has(artifact.repoId)) continue;
      const row = label(artifact.repoId);
      choices.push({
        repoId: artifact.repoId,
        name: row?.name ?? group.displayName,
        tags: row?.tags ?? [],
        description: group.description,
        // The artifact's own: a GGUF's quantized transformer is not its group's full pipeline.
        totalParams: artifact.totalParams,
        format: artifact.format === "gguf" ? "gguf" : "checkpoint",
        kind: artifact.loadKind,
        filename: artifact.filename,
      });
    }
  }
  return choices;
}

type DeviceRepo = {
  repo_id: string;
  task?: string | null;
  partial?: boolean;
  single_file?: boolean;
  edit_only?: boolean;
};

export type DeviceImageModels = {
  cachedGguf: readonly DeviceRepo[];
  cachedModels: readonly DeviceRepo[];
  localModels: readonly {
    id: string;
    display_name: string;
    source: string;
    model_id?: string | null;
    model_format?: string | null;
    task?: string | null;
    partial?: boolean;
    edit_only?: boolean;
  }[];
};

/** The Images page's on-device models that the catalog does not list. */
export function localImageChoices(
  device: DeviceImageModels,
  catalogIds: ReadonlySet<string>,
): ImageModelChoice[] {
  const choices = new Map<string, ImageModelChoice>();
  const add = (choice: Omit<ImageModelChoice, "tags" | "description" | "format" | "local">) => {
    const key = imageChoiceKey(choice);
    if (choices.has(key)) return;
    choices.set(key, {
      ...choice,
      tags: [],
      description: choice.filename ? `${choice.repoId}/${choice.filename}` : choice.repoId,
      format: choice.kind === "gguf" ? "gguf" : "checkpoint",
      local: true,
    });
  };
  // An edit model is tagged text-to-image too, but needs an input image a chat prompt never carries.
  const usable = (m: { task?: string | null; partial?: boolean; edit_only?: boolean }) =>
    m.task === "text-to-image" && !m.partial && !m.edit_only;
  const repos = new Set<string>();
  const addRepo = (repo: DeviceRepo, kind: LoadKind) => {
    const id = repo.repo_id.toLowerCase();
    if (!usable(repo) || catalogIds.has(id)) return;
    repos.add(id);
    add({ repoId: repo.repo_id, name: repo.repo_id.split("/").pop() || repo.repo_id, kind });
  };
  for (const repo of device.cachedGguf) addRepo(repo, "gguf");
  // As on the Images page: a hosted pipeline loads from the unsloth org only, and never as a lone file.
  for (const repo of device.cachedModels)
    if (/^unsloth\//i.test(repo.repo_id) && !repo.single_file) addRepo(repo, "pipeline");
  for (const model of device.localModels) {
    if (!usable(model)) continue;
    const modelId = model.model_id?.toLowerCase();
    if (model.source === "hf_cache" && modelId && (repos.has(modelId) || catalogIds.has(modelId))) continue;
    const file = /^(.*)[\\/]([^\\/]+\.(gguf|safetensors))$/i.exec(model.id);
    if (file)
      add({
        repoId: file[1],
        name: model.display_name,
        kind: file[3].toLowerCase() === "gguf" ? "gguf" : "single_file",
        filename: file[2],
      });
    else add({ repoId: model.id, name: model.display_name, kind: model.model_format === "gguf" ? "gguf" : "pipeline" });
  }
  return [...choices.values()].sort((a, b) => a.name.localeCompare(b.name));
}

export function splitDownloaded(
  choices: readonly ImageModelChoice[],
  downloaded: ReadonlySet<string>,
): { onDevice: ImageModelChoice[]; recommended: ImageModelChoice[] } {
  const has = (c: ImageModelChoice) => c.local === true || downloaded.has(c.repoId.toLowerCase());
  return {
    onDevice: choices.filter(has),
    recommended: choices.filter((c) => !has(c)),
  };
}

export type ImageQuantRow = {
  filename: string;
  quant: string;
  sizeBytes: number;
  downloaded: boolean;
  isDefault: boolean;
};

export function imageQuantRows(
  variants: readonly {
    filename?: string | null;
    quant?: string | null;
    size_bytes?: number;
    downloaded?: boolean;
  }[],
  defaultVariant: string | null | undefined,
): ImageQuantRow[] {
  return variants.flatMap((v) =>
    typeof v.filename === "string" && v.filename.toLowerCase().endsWith(".gguf")
      ? [
          {
            filename: v.filename,
            quant: v.quant || v.filename,
            sizeBytes: v.size_bytes ?? 0,
            downloaded: v.downloaded === true,
            isDefault: !!defaultVariant && v.quant === defaultVariant,
          },
        ]
      : [],
  );
}
