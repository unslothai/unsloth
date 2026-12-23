// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { SkillDraft } from "../api/skills-api";

export interface DraftedSkill extends SkillDraft {
  example: string;
}

export const DRAFT_SYSTEM = `You write skills for an AI assistant. A skill is a short set of instructions the assistant follows when a request matches it.
Reply in exactly this form, with nothing before or after it:
name: two or three lowercase English words joined by hyphens
description: one sentence saying what the skill does and when to use it
example: one short message a user could send to use it
---
the instructions, as short numbered steps in Markdown

Write everything except the name in the language of the request. Keep every step concrete. Do not carry out the request.`;

export const draftPrompt = (request: string) => `Write a skill for this request:\n${request.trim()}`;

export const revisePrompt = (draft: DraftedSkill, change: string) =>
  `Here is a skill:\nname: ${draft.name}\ndescription: ${draft.description}\nexample: ${draft.example}\n---\n${draft.instructions}\n\nRewrite the whole skill with this change: ${change.trim()}`;

export function skillSlug(text: string): string {
  return text.normalize("NFKD").replace(/[\u0300-\u036f]/g, "").toLowerCase()
    .replace(/[^a-z0-9]+/g, "-").slice(0, 64).replace(/^-+|-+$/g, "");
}

export function freeSkillName(name: string, taken: ReadonlySet<string>): string {
  if (!taken.has(name)) return name;
  let next = 2;
  while (taken.has(`${name}-${next}`)) next += 1;
  return `${name}-${next}`;
}

/** Read as it streams, and forgiving: small models drop fields, bold the labels or add a code fence. */
export function parseSkillDraft(text: string, request: string): DraftedSkill {
  const found = { name: "", description: "", example: "" };
  const lines = text.replace(/^\s*```\w*\n/, "").replace(/\n```\s*$/, "").trim().split("\n");
  let at = 0;
  for (; at < lines.length; at += 1) {
    const line = lines[at].trim();
    const field = /^[*_#\s]*(name|description|example)[*_\s]*:[*_]*\s*(.*)$/i.exec(line);
    if (field) found[field[1].toLowerCase() as keyof typeof found] = field[2].replace(/^["'`*]+|["'`*]+$/g, "").trim();
    else if (line && !/^-{3,}$/.test(line)) break;
  }
  const words = request.trim().split(/\s+/).slice(0, 4).join(" ");
  return {
    name: skillSlug(found.name) || skillSlug(words) || "my-skill",
    description: (found.description || request.trim()).slice(0, 1024),
    example: found.example,
    instructions: lines.slice(at).join("\n").replace(/^[*_#\s]*instructions[*_\s]*:[*_]*\s*\n/i, "").trim(),
  };
}
