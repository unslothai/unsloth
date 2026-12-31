// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createAnnotationsFile, parseAnnotationsContent } from "./document-annotations.ts";
import { createPastedTextFile, pastedTextContentBody } from "./pasted-text.ts";
import { type ProjectPlace, withProjectPlace } from "./project-files.ts";

type SentMessage = {
  role: string;
  content: readonly unknown[];
  attachments?: readonly { content?: readonly { type: string; text?: string }[]; projectPlace?: ProjectPlace }[];
};

export type RecalledMessage = {
  at: number;
  text: string;
  cards: string[];
  files: File[];
};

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


// Keep the original cards for comparison. Only the selected turn needs new composer files.
function recallCards(message: SentMessage) {
  const cards: { body: string; file: () => File }[] = [];
  for (const attachment of message.attachments ?? []) {
    for (const part of attachment.content ?? []) {
      if (part.type !== "text" || !part.text) continue;
      const paste = pastedTextContentBody(part.text);
      if (paste) {
        cards.push({ body: paste, file: () => createPastedTextFile(paste) });
      } else {
        const notes = parseAnnotationsContent(part.text);
        if (!notes?.items.length) continue;
        // The pictures do not come back, so the card must not say they are attached.
        const items = notes.items.map((item) => (item.picture ? { ...item, picture: undefined } : item));
        cards.push({
          body: JSON.stringify([part.text, attachment.projectPlace?.file]),
          file: () => withProjectPlace(createAnnotationsFile({ ...notes, items }), attachment.projectPlace),
        });
      }
    }
  }
  return cards;
}

export function recallMessage(
  key: string,
  draft: string,
  shown: RecalledMessage | null,
  messages: readonly SentMessage[],
  files: readonly (File | undefined)[] = [],
): RecalledMessage | null {
  const current = draft || files.length ? shown : null;
  if (draft || files.length) {
    if (!current || current.text !== draft || current.files.length !== files.length) return null;
    if (files.some((file, i) => file !== current.files[i])) return null;
  }

  const up = key === "ArrowUp";
  if (!up && (key !== "ArrowDown" || !current)) return null;
  const step = up ? -1 : 1;
  for (let at = (current?.at ?? messages.length) + step; at >= 0 && at < messages.length; at += step) {
    const message = messages[at];
    if (message.role !== "user") continue;
    const text = sentMessageTexts([message])[0] ?? "";
    const cards = recallCards(message);
    if (!text && !cards.length) continue;
    if (
      current?.text === text && current.cards.length === cards.length &&
      cards.every(({ body }, i) => body === current.cards[i])
    ) continue;
    return { at, text, cards: cards.map(({ body }) => body), files: cards.map(({ file }) => file()) };
  }
  return up ? null : { at: -1, text: "", cards: [], files: [] };
}
