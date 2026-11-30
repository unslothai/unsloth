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

/** System prompt for one request. AGENTS.md first, then project instructions and the global system
 *  prompt, so the chat's typed system prompt has the last word; with no AGENTS.md and no global prompt
 *  this is byte-identical to the prompt before either existed. */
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
