// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { extractDocumentText } from "@/features/rag/api/rag-api";
import { tidyDocument } from "./story-blocks";

export const STORY_FILES = ".txt,.md,.markdown,.docx,.epub,.pdf";
const MOST_BYTES = 50 * 1024 * 1024;
const MOST_LETTERS = 1_000_000;

export async function readStoryFile(file: File): Promise<{ text: string; note: string | null }> {
  if (!STORY_FILES.split(",").some((ending) => file.name.toLowerCase().endsWith(ending)))
    throw new Error("Open a text, Markdown, Word, EPUB or PDF file.");
  if (file.size > MOST_BYTES) throw new Error("This file is too big. It can be up to 50 MB.");
  const read = await extractDocumentText(file, undefined, MOST_LETTERS);
  const text = tidyDocument(file.name, read.text);
  if (!text) throw new Error("There is no text in this file.");
  return {
    text,
    note: read.truncated ? "Only the first million letters fit." : (read.warning ?? null),
  };
}
