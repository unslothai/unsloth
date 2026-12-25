// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { readPdfText } from "./pdf-text";

// PDF.js looks for these on the page it expects to run in. Fonts are only collected: nothing is drawn.
Object.assign(self, { document: { baseURI: self.location.href, fonts: new Set() } });

self.onmessage = async ({ data: { file, password } }: MessageEvent<{ file: Blob; password?: string }>) => {
  try {
    self.postMessage({ read: await readPdfText(file, password) });
  } catch (cause) {
    // A cloned error loses its own name and code, which tell that a password is needed.
    const { name, message, code } = cause as Error & { code?: number };
    self.postMessage({ error: { name, message, code } });
  }
};
void import("unpdf")
  .then(({ getResolvedPDFJS }) => getResolvedPDFJS())
  .then(() => true, () => false)
  .then((ready) => self.postMessage({ ready }));
