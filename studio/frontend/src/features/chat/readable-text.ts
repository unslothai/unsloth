// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { notebookText } from "../../components/file-viewer/notebook.ts";
import { extractHtmlAttachmentText } from "./attachment-content";

export function readableText(name: string, text: string): string {
  if (!/\.ipynb$/i.test(name)) return text;
  try {
    return notebookText(text, extractHtmlAttachmentText);
  } catch {
    return text;
  }
}
