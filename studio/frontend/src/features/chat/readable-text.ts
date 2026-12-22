// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { notebookText } from "../../components/file-viewer/notebook.ts";

/** A notebook's cells and what they printed, instead of the file they are saved in. */
export function readableText(name: string, text: string): string {
  if (!/\.ipynb$/i.test(name)) return text;
  try {
    return notebookText(text);
  } catch {
    // Not a notebook after all: its own text says more than an error.
    return text;
  }
}
