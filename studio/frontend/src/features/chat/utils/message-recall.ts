// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type RecalledMessage = { at: number; text: string };

export function sentMessageTexts(messages: readonly { role: string; content: readonly unknown[] }[]): string[] {
  const texts: string[] = [];
  for (let index = messages.length - 1; index >= 0; index--) {
    const { role, content } = messages[index];
    if (role !== "user") continue;
    const text = content
      .flatMap((part) => {
        const { type, text: value } = (part ?? {}) as { type?: string; text?: unknown };
        return type === "text" && typeof value === "string" ? [value] : [];
      })
      .join("\n\n")
      .trim();
    if (text && text !== texts[texts.length - 1]) texts.push(text);
  }
  return texts;
}

export function recallMessage(
  key: string,
  draft: string,
  shown: RecalledMessage | null,
  texts: readonly string[],
): RecalledMessage | null {
  const recalled = shown !== null && draft !== "" && draft === shown.text ? shown.at : -1;
  if (draft !== "" && recalled < 0) return null;
  if (key === "ArrowUp") {
    const at = recalled + 1;
    return at < texts.length ? { at, text: texts[at] } : null;
  }
  if (key !== "ArrowDown" || recalled < 0) return null;
  const at = recalled - 1;
  return at < 0 ? { at, text: "" } : { at, text: texts[at] ?? "" };
}
