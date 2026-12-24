// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type AgentsMdRecord = { text: string };

export const EMPTY_AGENTS_MD: AgentsMdRecord = { text: "" };

let agentsMdEdits = 0;

/** Bumped when Settings saves memory, so a cached read from before the save is not sent. */
export function forgetAgentsMd(): void {
  agentsMdEdits += 1;
}

export function agentsMdEditCount(): number {
  return agentsMdEdits;
}

/** The chat's typed system prompt goes last so it has the last word; empty extras keep the old bytes. */
export function composeChatInstructions(parts: {
  agentsMd?: AgentsMdRecord;
  projectInstructions: string;
  globalSystemPrompt?: string;
  systemPrompt: string;
}): string {
  const agentsMd = parts.agentsMd?.text.trim() ?? "";
  return [
    agentsMd ? `<agents_md>\n${agentsMd}\n</agents_md>` : "",
    parts.projectInstructions
      ? `<project_instructions>\n${parts.projectInstructions}\n</project_instructions>`
      : "",
    parts.globalSystemPrompt?.trim() ?? "",
    parts.systemPrompt.trim(),
  ]
    .filter(Boolean)
    .join("\n\n");
}
