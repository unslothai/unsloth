// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type AgentsMdRecord = {
  text: string;
  projectInstructions?: string | null;
};

export const EMPTY_AGENTS_MD: AgentsMdRecord = { text: "" };

const pendingInstructions = new Map<string, Promise<unknown>>();

export function trackProjectInstructions(projectId: string, save: Promise<unknown>): void {
  const pending = Promise.allSettled([pendingInstructions.get(projectId), save]);
  pendingInstructions.set(projectId, pending);
  void pending.then(() => {
    if (pendingInstructions.get(projectId) === pending) pendingInstructions.delete(projectId);
  });
}

export function waitForProjectInstructions(projectId: string) {
  return pendingInstructions.get(projectId);
}

let agentsMdEdits = 0;

export function forgetAgentsMd(): void {
  agentsMdEdits += 1;
}

export function agentsMdEditCount(): number {
  return agentsMdEdits;
}

/** Typed prompt goes last so it wins. */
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
