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
import type { ChatImageModel } from "../images/api";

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
  displayRepoId?: string;
  /** Set for an on-device model outside the catalog: whether it is the loaded one. */
  localLoaded?: boolean;
};

/** Rows for what the server says chat can load, less the repos the catalog rows already cover. */
export function deviceModelChoices(
  models: readonly ChatImageModel[],
  catalog: readonly CatalogGroup[],
): ImageModelChoice[] {
  const catalogIds = new Set(
    catalog.flatMap((group) => group.artifacts.map((artifact) => artifact.repoId.toLowerCase())),
  );
  return models
    .filter((model) => !model.repo_id || !catalogIds.has(model.repo_id.toLowerCase()))
    .map((model) => ({
      repoId: model.model_path,
      name: model.name.split("/").pop() || model.name,
      tags: model.quant ? [model.quant] : [],
      description: generatorName(model.repo_id ?? model.model_path, model.gguf_filename),
      format: model.model_kind === "gguf" ? "gguf" : "checkpoint",
      kind: model.model_kind,
      filename: model.gguf_filename ?? undefined,
      displayRepoId: model.repo_id ?? undefined,
      localLoaded: model.loaded,
    }));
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

export function splitDownloaded(
  choices: readonly ImageModelChoice[],
  downloaded: ReadonlySet<string>,
): { onDevice: ImageModelChoice[]; recommended: ImageModelChoice[] } {
  const has = (c: ImageModelChoice) =>
    c.localLoaded !== undefined || downloaded.has(c.repoId.toLowerCase());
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
