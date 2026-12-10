// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type AgentsMdRecord = {
  text: string;
  /** The project's instructions as the server resolves them: its file or the typed text, with project variables filled. */
  projectInstructions?: string | null;
};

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

/** The server's resolved project instructions (its file or the typed text, project variables filled), then `fill` for
 *  {{$date}} and the rest. A failed read, or a server without the field, sends the typed text. */
export function projectInstructionsForModel(
  typed: string,
  agentsMd: AgentsMdRecord,
  fill: (text: string) => string,
): string {
  const resolved =
    typeof agentsMd.projectInstructions === "string"
      ? agentsMd.projectInstructions.trim()
      : typed.trim();
  return resolved ? fill(resolved).trim() : "";
}
