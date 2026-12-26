// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { readPdfText } from "./pdf-text";

Object.assign(self, { document: { baseURI: self.location.href, fonts: new Set() } });

self.onmessage = async ({ data: { file, password } }: MessageEvent<{ file: Blob; password?: string }>) => {
  try {
    self.postMessage({ read: await readPdfText(file, password) });
  } catch (cause) {
    // Cloning drops an error's name and code.
    const { name, message, code } = cause as Error & { code?: number };
    self.postMessage({ error: { name, message, code } });
  }
};
void import("unpdf")
  .then(({ getResolvedPDFJS }) => getResolvedPDFJS())
  .then(() => true, () => false)
  .then((ready) => self.postMessage({ ready }));
