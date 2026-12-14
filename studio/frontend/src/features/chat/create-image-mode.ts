// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { McpServerConfig } from "./api/mcp-servers-api";
import type {
  CatalogGroup,
  LoadKind,
} from "../model-picker/components/model-selector/model-catalog";
import {
  UNSLOTH_STUDIO_TOOLS_MCP_URL,
  normalizeMcpUrl,
} from "./mcp-server-url.ts";

/** The built-in MCP server's image tool (studio_mcp/tools/images.py). */
export const CREATE_IMAGE_MCP_TOOL = "generate_image";

/** As the backend composes it (tools.py `_mcp_tool_prefix`): the row is not a managed editor, so its id. */
export function createImageToolName(serverId: string): string {
  return `mcp__${serverId}__${CREATE_IMAGE_MCP_TOOL}`;
}

export function findUnslothToolsServer(
  servers: readonly McpServerConfig[],
): McpServerConfig | undefined {
  // Rows saved under older ports normalize alike; an enabled one wins over a stale duplicate.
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

let inFlight: Promise<string> | null = null;

/** The built-in MCP row's id, adding or switching it on first, as picking it in the MCP menu does.
 *  Single-flight: two compare panes sending at once would otherwise add the row twice. */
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

/** Forces the first tool call of the turn onto the image tool; both tool loops free the choice after
 *  that call, so the reply after the image is prose. A payload without the tool loop is left alone. */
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

export type ImageModelChoice = {
  repoId: string;
  /** The Images picker's row name and chips (precision, resolution, a needed package). */
  name: string;
  tags: string[];
  description: string;
  /** Parameter count, from this artifact or, for a GGUF the catalog leaves blank, its group. */
  totalParams?: number;
  /** The format dot: GGUF, or a full checkpoint. */
  format: "gguf" | "checkpoint";
  kind: LoadKind;
  filename?: string;
};

/** Every artifact this host can run of the text-to-image models, as the Images picker lists them,
 *  pinned groups first. `label` is that picker's row labeller (curatedRowLabelFor). */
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
    // Edit-only models need an input image the chat's prompt never carries.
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

/** Downloaded rows first, as the picker's On device list, then the rest in catalog order. */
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

/** A GGUF repo's quantizations as its expanded picker row lists them, in the listing's order, with the
 *  repo's default marked. */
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

/** Bytes a staged plan downloads; a negative (unknown) entry counts as nothing. */
export function stagingBytes(entries: readonly { bytes: number }[]): number {
  return entries.reduce((sum, entry) => sum + Math.max(0, entry.bytes), 0);
}
