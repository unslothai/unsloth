// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Calendar03Icon, CodeIcon, MeetingRoomIcon, PencilEdit02Icon, TranslateIcon, CheckListIcon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import type { DraftedSkill } from "./utils/skill-draft";

/** What only the user can supply; it takes the place of a line in the instructions. */
export interface TemplateAsk {
  label: string;
  placeholder: string;
  replaces: string;
}

export interface SkillTemplate extends DraftedSkill {
  title: string;
  about: string;
  icon: IconSvgElement;
  ask?: TemplateAsk;
}

export const SKILL_TEMPLATES: readonly SkillTemplate[] = [
  {
    title: "Meeting notes",
    about: "Decisions, owners and dates.",
    icon: MeetingRoomIcon,
    name: "meeting-notes",
    description: "Turn a meeting transcript or rough notes into short notes. Use when the user shares a transcript or asks for meeting notes.",
    example: "Make notes from this transcript: ",
    instructions: `1. Start with the decisions, one line each.
2. List every action with its owner and due date. Write "no owner" or "no date" when the text does not say.
3. List questions that are still open.
4. Leave out small talk and anything said twice.
5. Never guess a name, a number or a date.

Keep the whole thing under 200 words.`,
  },
  {
    title: "Code review",
    about: "Your checklist, every time.",
    icon: CodeIcon,
    name: "code-review",
    description: "Review a code change for bugs and risks. Use when the user shares a diff or asks for a code review.",
    example: "Review this change: ",
    instructions: `1. Say in one sentence what the change does.
2. Look for bugs first: wrong conditions, missing error handling, unsafe input, race conditions.
3. For each problem, quote the line, say what goes wrong and show the fix.
4. Then list missing tests.
5. Mention style only when it hides a bug.

Order problems by how much harm they do. If there are none, say so.`,
  },
  {
    title: "My writing style",
    about: "Sounds like you, from samples.",
    icon: PencilEdit02Icon,
    name: "my-writing-style",
    description: "Write in the user's own voice. Use when the user asks for an email, a post or a message in their style.",
    example: "Write this in my style: ",
    ask: {
      label: "Paste two or three things you wrote",
      placeholder: "An email, a post, a message to a friend",
      replaces: "Replace this line with two or three things you wrote.",
    },
    instructions: `Match the samples below: sentence length, greetings, how direct they are, and the words they use or avoid.

1. Write the text with no comment before or after it.
2. Do not add facts the user did not give.
3. When a sample and a general writing rule disagree, follow the sample.

## Samples

Replace this line with two or three things you wrote.`,
  },
  {
    title: "Weekly report",
    about: "The same layout each week.",
    icon: Calendar03Icon,
    name: "weekly-report",
    description: "Turn a week's notes into a status report. Use when the user asks for a weekly report or a status update.",
    example: "Write my weekly report from these notes: ",
    instructions: `Use these headings, in this order:

## Done
## In progress
## Blocked
## Next week

1. One line per item, starting with a verb.
2. Under Blocked, say who or what is needed.
3. Keep numbers exactly as given.
4. Leave a heading out when it has nothing under it.`,
  },
  {
    title: "Fact check",
    about: "Separates known from guessed.",
    icon: CheckListIcon,
    name: "fact-check",
    description: "Check the claims in a text. Use when the user asks whether something is true or wants a text checked.",
    example: "Check the claims in this text: ",
    instructions: `1. List each claim that can be checked, one per line.
2. Mark it supported, wrong or not sure.
3. Search the web when that tool is on, and link the source.
4. Without a source, say that the answer comes from memory.
5. End with the corrected text.`,
  },
  {
    title: "Translation",
    about: "Natural, not word for word.",
    icon: TranslateIcon,
    name: "natural-translation",
    description: "Translate text so that it reads as if written in the target language. Use when the user asks for a translation.",
    example: "Translate this into Spanish: ",
    instructions: `1. Keep the meaning and the tone. Rephrase idioms.
2. Leave names, code, links and placeholders such as {name} unchanged.
3. Use local formats for dates, numbers and money.
4. When a word has two good translations, pick one and mention the other below the text.`,
  },
];
