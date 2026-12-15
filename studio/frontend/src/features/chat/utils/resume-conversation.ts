// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const CONTINUE_RESPONSE_EVENT = "unsloth:continue-response";
export const WORK_RESUME_KEY = "unslothWorkResume";

/** Matches the adapter's audio-output branch, which synthesizes rather than chats. */
export function resumeAllowsModel(
  model: { isAudio?: boolean; hasAudioInput?: boolean } | undefined,
): boolean {
  return !(model?.isAudio && !model.hasAudioInput);
}

export function resumeSupportsCompaction(capabilities: {
  external: boolean;
  supportsTools: boolean;
  resumableBackend: boolean;
  npu: boolean;
}): boolean {
  return (
    capabilities.external ||
    (capabilities.supportsTools &&
      (capabilities.resumableBackend || capabilities.npu))
  );
}

export const RESUME_INSTRUCTION =
  "The user stopped your reply and has now resumed it. Resume your current work. Preserve completed work and tool results. " +
  "Do not repeat completed actions. If an interrupted tool's outcome is unknown, check its state " +
  "before retrying. Use the user's question answers, and ask if more information is needed.";

export function resumePrompt() {
  return {
    role: "user" as const,
    content: [{ type: "text" as const, text: RESUME_INSTRUCTION }],
    metadata: { custom: { resumeConversation: true } },
  };
}

export function resumeNeedsCompaction(
  input: number,
  window: number,
  output: number,
): boolean {
  return (
    window > 0 &&
    input + Math.min(Math.max(1, output), Math.ceil(window / 4)) >= window
  );
}

/** Supply a receipt for calls whose outcome was never recorded, without changing saved history. */
export function withResumeToolReceipts<
  T extends { role: string; content: readonly unknown[] },
>(messages: readonly T[], force = false): T[] {
  const newestUser = [...messages].reverse().find((m) => m.role === "user");
  const resuming = newestUser?.content.some(
    (p) =>
      (p as { type?: string; text?: string })?.type === "text" &&
      (p as { text?: string }).text === RESUME_INSTRUCTION,
  );
  if (!resuming && !force) return [...messages];
  return messages.map((message) => {
    if (message.role !== "assistant") return message;
    const content = message.content.map((part) => {
      const tool = part as { type?: string; result?: unknown };
      return tool?.type === "tool-call" && tool.result === undefined
        ? {
            ...tool,
            result:
              "Execution interrupted; outcome unknown. Check external state before repeating.",
          }
        : part;
    });
    const hasAnswer = content.some((part) => {
      const value = part as { type?: string; text?: string };
      return (
        value.type !== "reasoning" &&
        (value.type !== "text" || Boolean(value.text?.trim()))
      );
    });
    return {
      ...message,
      content: hasAnswer
        ? content
        : [
            ...content,
            {
              type: "text",
              text: "The previous generation stopped before producing an answer.",
            },
          ],
    } as T;
  });
}
