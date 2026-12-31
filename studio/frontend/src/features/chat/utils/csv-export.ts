// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function csvEscape(val: string): string {
  return `"${val.replace(/"/g, '""')}"`;
}

export const CSV_MIME = "text/csv;charset=utf-8";

// Excel needs BOM.
export function csvDocument(lines: string[]): string {
  return "\ufeff" + lines.join("\n");
}

export const COMBINED_CSV_HEADER = "chat,title,role,content";

export const PROMPTS_CSV_HEADER = "name,text";

export const PROMPT_LIST_CSV_HEADER = "list_name,order,prompt_text";

export const PROMPT_LISTS_CSV_HEADER = "list,list_name,order,prompt_text";
