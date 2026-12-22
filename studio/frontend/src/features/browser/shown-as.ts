// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { documentKind } from "@/components/file-viewer";
import type { ShownKind } from "./annotate-place";
import { textFileKind } from "./file-kind";
import { type BrowserTab, DEFAULT_FILE_VIEW, type FileViewMode, currentEntry } from "./store";

export type Shown = {
  kind: ShownKind;
  /** The view of the file: marks and places in one mean nothing in another. */
  view: FileViewMode;
  /** Stays light in the dark theme. */
  paper?: boolean;
  /** Has text in Unsloth's own markup, for find. */
  searchable?: boolean;
};

/** Which of the viewers shows the tab, and how. */
export function shownAs(tab: BrowserTab, mode: FileViewMode = DEFAULT_FILE_VIEW.mode): Shown {
  const entry = currentEntry(tab);
  if (entry.kind !== "file" && !tab.documentType) return { kind: "other", view: "preview" };
  if (entry.kind === "file" && entry.diff && mode === "changes") return { kind: "code", view: "changes", searchable: true };
  const [name, type, plain] =
    entry.kind === "file" ? [entry.name, entry.contentType, entry.plainText] : [tab.title, tab.documentType ?? "", false];
  const document = plain ? null : documentKind(name, type);
  if (document) {
    return { kind: document === "docx" || document === "notebook" ? "other" : document, view: "preview", paper: document !== "sheet" && document !== "notebook", searchable: true };
  }
  const text = textFileKind(name, type, plain);
  if (text === "code" || text === "text" || (text !== null && mode === "source")) {
    return { kind: "code", view: "source", searchable: true };
  }
  // HTML runs in a frame of its own, and a picture is light whatever the theme.
  return { kind: "other", view: "preview", paper: text === null, searchable: text === "markdown" };
}
