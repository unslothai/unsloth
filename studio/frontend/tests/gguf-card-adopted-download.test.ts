// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

test("an adopted download yields to on-device quants but never to a requested file", () => {
  const card = readSrc("features/hub/catalog/gguf-download-card.tsx");
  assert.match(
    card,
    /const selectedQuantOverride = overrideFromState\s*\? selectedQuantState\.quant\s*: preferredQuant;/,
  );
  assert.match(
    card,
    /const adoptedOverOnDevice =\s*overrideFromState &&\s*selectedQuantState\.adopted === true &&/,
  );
  assert.match(card, /<ActiveGgufDownloadStrip repoId=\{repoId\}/);
});
