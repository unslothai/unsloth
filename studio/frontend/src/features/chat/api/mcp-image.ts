// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { McpImageInputMapping, McpServerConfig } from "./mcp-servers-api";
import { applyHeardCut, heardNote, laterCut, savedHeardCut, type HeardCut } from "../voice/heard-cut.ts";
import { pendingHeardCut } from "../voice/voice-loop-bridge.ts";

export type ImageDisclosure = {
  server: string;
  tool: string;
  size_bytes: number;
  destination: string;
};

type Part = { type: string; image?: unknown; text?: string };
type Message = {
  id?: string;
  metadata?: unknown;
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

function heardCutOf(message: Message): HeardCut | null {
  return laterCut(savedHeardCut(message.metadata), message.id ? pendingHeardCut(message.id) : null);
}

export function withHeardCut<T extends Message>(message: T): T {
  const cut = heardCutOf(message);
  return cut ? applyHeardCut(message, cut) : message;
}

/** Each user turn right after a cut reply opens with the heard note. */
export function withHeardNotes<T extends Message & { role: string }>(messages: readonly T[]): T[] {
  return messages.map((message, index) => {
    const before = messages[index - 1];
    if (message.role !== "user" || before?.role !== "assistant") return message;
    const cut = heardCutOf(before);
    if (!cut) return message;
    return { ...message, content: [{ type: "text", text: heardNote(before.content, cut) }, ...message.content] };
  });
}

export function modelVisibleMessage<T extends Message>(message: T): T {
  message = withHeardCut(message);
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
