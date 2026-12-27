// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { McpImageInputMapping, McpServerConfig } from "./mcp-servers-api";

export type ImageDisclosure = {
  server: string;
  tool: string;
  size_bytes: number;
  destination: string;
};

type Part = { type: string; image?: unknown };
type Message = {
  content: readonly Part[];
  attachments?: readonly { content?: readonly Part[] }[];
};

export function isMcpToolOnly(value: unknown): boolean {
  return (
    typeof value === "object" &&
    value !== null &&
    (value as { mcpToolOnly?: unknown }).mcpToolOnly === true
  );
}

export function projectMcpServers<T extends { id: string }>(
  servers: readonly T[],
  selected: readonly string[] | null | undefined,
): readonly T[] {
  return selected == null ? servers : servers.filter((server) => selected.includes(server.id));
}

export function mcpImageMappingsEnabled(
  servers: readonly McpServerConfig[],
): boolean {
  return servers.some(
    (server) =>
      server.is_enabled &&
      (server.image_input_mappings?.length ?? 0) > 0 &&
      server.image_mappings_active !== false,
  );
}

export function modelVisibleMessage<T extends Message>(message: T): T {
  if (
    !message.attachments?.some(isMcpToolOnly) &&
    !message.content.some(isMcpToolOnly)
  ) {
    return message;
  }
  return {
    ...message,
    content: message.content.filter((part) => !isMcpToolOnly(part)),
    attachments: message.attachments?.filter((a) => !isMcpToolOnly(a)),
  };
}

export function toolOnlyImages(message: Message | undefined): string[] {
  const parts = [
    ...(message?.attachments ?? [])
      .filter(isMcpToolOnly)
      .flatMap((attachment) => attachment.content ?? []),
    ...(message?.content ?? []).filter(isMcpToolOnly),
  ];
  const images = parts
    .filter((p) => p.type === "image" && typeof p.image === "string")
    .map((p) => p.image as string);
  return [...new Set(images)];
}

/** Must match the backend's rule for which fields a mapping can target. */
export function imageFieldCandidates(schema: unknown): string[] {
  const properties = (schema as { properties?: unknown } | null)?.properties;
  if (!properties || typeof properties !== "object") return [];
  return Object.entries(properties)
    .filter(
      ([, field]) => (field as { type?: unknown } | null)?.type === "string",
    )
    .map(([name]) => name);
}

type ImageField = { tool: string; field: string };

export function unmappedImageFields<T extends ImageField>(
  options: readonly T[],
  mappings: readonly McpImageInputMapping[],
): T[] {
  return options.filter(
    (option) =>
      !mappings.some((m) => m.tool === option.tool && m.field === option.field),
  );
}

export function withImageField(
  mappings: readonly McpImageInputMapping[],
  option: ImageField,
  encoding: McpImageInputMapping["encoding"] = "base64",
): McpImageInputMapping[] {
  const next: McpImageInputMapping = {
    tool: option.tool,
    field: option.field,
    encoding,
  };
  const index = mappings.findIndex((m) => m.tool === option.tool);
  if (index < 0) return [...mappings, next];
  return mappings.flatMap((m, i) =>
    i === index ? [next] : m.tool === option.tool ? [] : [m],
  );
}

export function changedImageMappings(
  saved: readonly McpImageInputMapping[],
  current: McpImageInputMapping[],
): McpImageInputMapping[] | undefined {
  // The backend rejects two rows per tool, but legacy servers can hold them.
  if (JSON.stringify(saved) === JSON.stringify(current)) return undefined;
  const tools = new Set<string>();
  return current.filter((m) => !tools.has(m.tool) && tools.add(m.tool));
}
