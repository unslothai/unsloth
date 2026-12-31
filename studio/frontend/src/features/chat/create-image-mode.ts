// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isExternalModelId } from "./external-providers.ts";
import type { McpServerConfig } from "./api/mcp-servers-api";
import {
  type CatalogGroup,
  type LoadKind,
  ggufFirst,
  inOfferOrder,
  pinnedGroupsFor,
} from "../model-picker/components/model-selector/model-catalog.ts";
import type { MediaOffers } from "../../lib/media-offers.ts";
import type { HostClass } from "../model-picker/components/model-selector/host-artifact-policy.ts";
import {
  UNSLOTH_STUDIO_TOOLS_MCP_URL,
  normalizeMcpUrl,
} from "./mcp-server-url.ts";
import { type GeneratorBuild, generatorName } from "./stores/create-image-store.ts";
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

// Single-flight: two compare panes would add the row twice.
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

/** A resident image model is replaced now: the tool refuses to switch generators. */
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

export function createImageTurnTools(
  resident: readonly string[],
  turn: { serverId: string | null; modelMissing: boolean; generator: string | null },
): string[] {
  if (turn.serverId || turn.modelMissing) return resident.filter((tool) => tool !== "generate_image");
  if (turn.generator && !resident.includes("generate_image")) return [...resident, "generate_image"];
  return [...resident];
}

export function withLocalCreateImage<
  T extends {
    enable_tools?: boolean | null;
    enabled_tools?: string[] | null;
    image_generator?: string;
    image_generator_build?: GeneratorBuild;
    confirm_paid_images?: boolean;
  },
>(payload: T, generator: string, askBeforePaid = true, build?: GeneratorBuild | null): T {
  if (payload.enable_tools !== true || !payload.enabled_tools?.includes("generate_image"))
    return payload;
  const paidWithoutAsking = !askBeforePaid && isExternalModelId(generator);
  return { ...payload, image_generator: generator, ...(build && { image_generator_build: build }), ...(paidWithoutAsking && { confirm_paid_images: false }) };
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
  /** The repo its files are downloaded from, when that is not repoId. */
  fetchedFrom?: string;
  localLoaded?: boolean;
};

export function deviceModelChoices(
  models: readonly ChatImageModel[],
  catalog: readonly CatalogGroup[],
): ImageModelChoice[] {
  const artifacts = catalog.flatMap((group) => group.artifacts);
  const catalogIds = new Set(artifacts.map((a) => a.repoId.toLowerCase()));
  const sourceIds = new Set(artifacts.map((a) => a.fetchedFrom?.toLowerCase()));
  // A single file from a source repo is another build than the catalog's row.
  const listed = ({ repo_id, model_kind }: ChatImageModel) =>
    !!repo_id &&
    (catalogIds.has(repo_id.toLowerCase()) ||
      (model_kind === "pipeline" && sourceIds.has(repo_id.toLowerCase())));
  return models
    .filter((model) => !listed(model))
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
  host: HostClass = "unknown",
  smallSharedGpu = false,
  mediaOffers: MediaOffers | null = null,
): ImageModelChoice[] {
  const pinned = pinnedGroupsFor(catalog, host, smallSharedGpu);
  const groups = [...pinned, ...catalog.filter((g) => !pinned.includes(g))];
  const choices: ImageModelChoice[] = [];
  for (const group of groups) {
    if (
      group.scope !== "image" ||
      !group.description.startsWith("Text-to-image")
    )
      continue;
    const artifacts = smallSharedGpu
      ? ggufFirst(group.artifacts, (a) => a.format === "gguf")
      : inOfferOrder(group.artifacts, group, mediaOffers);
    for (const artifact of artifacts) {
      if (!offerable.has(artifact.repoId)) continue;
      const row = label(artifact.repoId);
      choices.push({
        repoId: artifact.repoId,
        name: row?.name ?? group.displayName,
        tags: row?.tags ?? [],
        description: group.description,
        // The artifact's own count: a GGUF's quantized transformer is not its group's full pipeline.
        totalParams: artifact.totalParams,
        format: artifact.format === "gguf" ? "gguf" : "checkpoint",
        kind: artifact.loadKind,
        filename: artifact.filename,
        fetchedFrom: artifact.fetchedFrom,
      });
    }
  }
  return choices;
}

/** A whole model is loaded by either of its names; one file of the source repo is another build. */
export function namesModel(
  choice: ImageModelChoice,
  loaded: { repoId: string; filename: string | null },
): boolean {
  const id = loaded.repoId.toLowerCase();
  return (
    choice.repoId.toLowerCase() === id || (!loaded.filename && choice.fetchedFrom?.toLowerCase() === id)
  );
}

export function splitDownloaded(
  choices: readonly ImageModelChoice[],
  downloaded: ReadonlySet<string>,
  models: readonly ChatImageModel[],
): { onDevice: ImageModelChoice[]; recommended: ImageModelChoice[] } {
  // Only a whole pipeline counts for the vendor's name: one file of its source repo is another build.
  const pipelines = new Set(
    models.filter((m) => m.model_kind === "pipeline").map((m) => m.repo_id?.toLowerCase()),
  );
  const has = (c: ImageModelChoice) =>
    c.localLoaded !== undefined ||
    downloaded.has(c.repoId.toLowerCase()) ||
    (c.fetchedFrom !== undefined && pipelines.has(c.fetchedFrom.toLowerCase()));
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
  dependencyKey?: string | null;
};

export function quantPartsKey(row: ImageQuantRow): string {
  return row.dependencyKey ?? `file:${row.filename}`;
}

export function quantsToPlan(rows: readonly ImageQuantRow[]): ImageQuantRow[] {
  const byKey = new Map<string, ImageQuantRow>();
  for (const row of rows) {
    if (row.dependencyKey == null && !row.isDefault) continue;
    if (!byKey.has(quantPartsKey(row))) byKey.set(quantPartsKey(row), row);
  }
  return [...byKey.values()];
}

export function imageQuantRows(
  variants: readonly {
    filename?: string | null;
    quant?: string | null;
    size_bytes?: number;
    downloaded?: boolean;
    dependency_key?: string | null;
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
            dependencyKey: v.dependency_key,
          },
        ]
      : [],
  );
}
