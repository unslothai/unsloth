// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** How a reply names a passage it used; small models also write [source:3]. A bare [3] is part of the text. */
export const SOURCE_REF = /[【[]source:(\d{1,6})[】\]]/gi;

export const sourceMark = (number: number): string => `【source:${number}】`;

/** For files read outside the chat, where a mark cannot become a button. */
export const readableSourceMarks = (text: string): string =>
  text.replace(SOURCE_REF, "[$1]");

/** A mark still being written would flash as text. */
export const holdBackSourceMark = (text: string): string =>
  text.replace(/[ \t]*【(?:s|so|sou|sour|sourc|source(?::\d{0,6})?)?$/i, "");
