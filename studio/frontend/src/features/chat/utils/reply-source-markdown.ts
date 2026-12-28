// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type Citation,
  citationLabel,
  parseCitations,
} from "@/components/assistant-ui/citation-utils";
import {
  contentBlocksToMarkdownBlocks,
  renderConversationBlocks,
} from "./conversation-markdown";

// A copy of a project's own file would keep answering after the file is replaced or removed.
export function withoutProjectPassages(
  content: unknown,
  outsideProject: ReadonlySet<string>,
): unknown {
  if (!Array.isArray(content)) return content;
  return content.map((part) => {
    if (part?.type !== "tool-call" || part.toolName !== "search_knowledge_base") return part;
    const isOutside = ({ documentId }: Citation) =>
      Boolean(documentId && outsideProject.has(documentId));
    const citations = parseCitations(part.result);
    if (citations.every(isOutside)) return part;
    const files = citations.map((citation, i) => {
      const name = `[${citation.number ?? i + 1}] ${citationLabel(citation)}`;
      return isOutside(citation) ? `${name}\n${citation.text}` : name;
    });
    return { ...part, result: files.join("\n") };
  });
}

export function replySourceMarkdown(
  content: unknown,
  normalizeToolResult?: (result: unknown, toolName?: string) => unknown,
  outsideProject: ReadonlySet<string> = new Set(),
): string {
  return renderConversationBlocks(
    contentBlocksToMarkdownBlocks(
      withoutProjectPassages(content, outsideProject),
      normalizeToolResult,
    ),
  );
}
