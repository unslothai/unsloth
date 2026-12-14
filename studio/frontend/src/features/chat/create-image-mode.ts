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

export const CREATE_IMAGE_MCP_TOOL = "generate_image";

// Matches tools.py _mcp_tool_prefix: an unmanaged row is keyed by its id.
export function createImageToolName(serverId: string): string {
  return `mcp__${serverId}__${CREATE_IMAGE_MCP_TOOL}`;
}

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

// Both tool loops free a forced choice after its first call, so the reply after the image is prose.
export function withCreateImageToolChoice<
  T extends {
    enable_tools?: boolean | null;
    mcp_enabled?: boolean;
    tool_choice?: unknown;
  },
>(payload: T, serverId: string): T {
  if (payload.enable_tools !== true || payload.mcp_enabled !== true)
    return payload;
  return {
    ...payload,
    tool_choice: {
      type: "function",
      function: { name: createImageToolName(serverId) },
    },
  };
}

/** Fit mode can evict chat too. Let the tool decide whether both models fit
 * and restore chat afterwards. A different resident image must be replaced
 * first because the tool refuses to silently switch an existing generator. */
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

export function withLocalCreateImage<
  T extends {
    enable_tools?: boolean | null;
    enabled_tools?: string[] | null;
    image_generator?: string;
    tool_choice?: unknown;
  },
>(payload: T, generator: string): T {
  if (payload.enable_tools !== true || !payload.enabled_tools?.includes("generate_image"))
    return payload;
  return {
    ...payload,
    image_generator: generator,
    tool_choice: { type: "function", function: { name: "generate_image" } },
  };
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
};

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
    const groupParams = group.artifacts.find((a) => a.totalParams)?.totalParams;
    for (const artifact of group.artifacts) {
      if (!offerable.has(artifact.repoId)) continue;
      const row = label(artifact.repoId);
      choices.push({
        repoId: artifact.repoId,
        name: row?.name ?? group.displayName,
        tags: row?.tags ?? [],
        description: group.description,
        totalParams: artifact.totalParams ?? groupParams,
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
  const has = (c: ImageModelChoice) => downloaded.has(c.repoId.toLowerCase());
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

export function stagingBytes(entries: readonly { bytes: number }[]): number {
  return entries.reduce((sum, entry) => sum + Math.max(0, entry.bytes), 0);
}
