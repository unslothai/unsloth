// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Language-safe Title Case and short fallback titles for auto-generated chats.

const TITLE_MINOR_WORDS = new Set([
  "a", "an", "the", "and", "or", "nor", "but", "of", "on", "in", "at", "to",
  "for", "with", "by", "from", "as", "is", "are", "be", "it", "vs", "via",
  "per", "this", "that", "these", "those", "my", "our", "your",
]);

const TITLE_FILLER_PREFIX =
  /^(?:hey|hi|hello|please|quickly|shortly|briefly|can you|could you|would you|tell me|give me|show me|help me|i want to|i need to)\b[\s,]*/i;

function cutToUnits(text: string, maxUnits: number): string {
  let out = "";
  for (const character of text) {
    if (out.length + character.length > maxUnits) break;
    out += character;
  }
  return out;
}

function firstLineOf(text: string): string {
  return text.replace(/\s+/g, " ").trim();
}

// English-only Title Case that keeps brand casing (LoRA, iPhone) and acronyms (GPU) intact.
export function toTitleCaseTitle(title: string): string {
  const trimmed = title.trim();
  if (!trimmed || /[^\x20-\x7E]/.test(trimmed)) return trimmed;
  const parts = trimmed.split(/(\s+)/);
  let lastWord = -1;
  for (let i = parts.length - 1; i >= 0; i -= 1) {
    if (!/^\s+$/.test(parts[i])) {
      lastWord = i;
      break;
    }
  }
  return parts
    .map((part, index) => {
      if (/^\s+$/.test(part)) return part;
      const lower = part.toLowerCase();
      // Mixed-case names and multi-letter caps are intentional; do not flatten them.
      if (/[a-z][A-Z]/.test(part) || /[A-Z]{2}/.test(part.replace(/[^A-Za-z]/g, ""))) {
        return part;
      }
      if (index > 0 && index < lastWord && TITLE_MINOR_WORDS.has(lower)) {
        return lower;
      }
      return part.charAt(0).toUpperCase() + part.slice(1).toLowerCase();
    })
    .join("");
}

// Short, topic-like fallback when the title model is unavailable; keeps user wording concise.
export function shortTitleFromUserText(userText: string): string {
  const firstLine = firstLineOf(userText).replace(/^[\s"'`]+/, "");
  if (!firstLine) return "New Chat";
  let stripped = firstLine;
  for (let i = 0; i < 3; i += 1) {
    const next = stripped.replace(TITLE_FILLER_PREFIX, "");
    if (next === stripped) break;
    stripped = next || stripped;
  }
  const words = stripped.trim().split(/\s+/).filter(Boolean);
  while (words.length > 1 && TITLE_MINOR_WORDS.has(words[words.length - 1].toLowerCase())) {
    words.pop();
  }
  const short = cutToUnits(words.slice(0, 6).join(" "), 60)
    .trimEnd()
    .replace(/[\s,.!?;:]+$/, "");
  return short || "New Chat";
}
