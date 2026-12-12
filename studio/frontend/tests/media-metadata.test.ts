// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  buildMediaMetadataLine,
  buildMediaViewerMeta,
  formatMediaModelName,
  formatMediaTimestamp,
  getShowMediaMetadata,
  MEDIA_METADATA_STORAGE_KEY,
  setShowMediaMetadata,
  subscribeMediaMetadata,
} from "../src/lib/media-metadata.ts";

function readSource(relativePath: string): string {
  return readFileSync(
    fileURLToPath(new URL(relativePath, import.meta.url)),
    "utf8",
  ).replace(/\r\n/g, "\n");
}

function createStorageStub(initial: Record<string, string> = {}) {
  const data = new Map<string, string>(Object.entries(initial));
  return {
    getItem(key: string) {
      return data.has(key) ? (data.get(key) ?? null) : null;
    },
    setItem(key: string, value: string) {
      data.set(key, String(value));
    },
    removeItem(key: string) {
      data.delete(key);
    },
    clear() {
      data.clear();
    },
  };
}

test("formatMediaModelName extracts basename and avoids duplicate quant suffixes", () => {
  assert.equal(formatMediaModelName(null), "");
  assert.equal(formatMediaModelName("   "), "");
  assert.equal(
    formatMediaModelName("black-forest-labs/FLUX.1-dev"),
    "FLUX.1-dev",
  );
  assert.equal(
    formatMediaModelName("/models/custom/Wan2.2-T2V-14B", "Q4_K_M"),
    "Wan2.2-T2V-14B (Q4_K_M)",
  );
  assert.equal(
    formatMediaModelName("unsloth/flux-q4_k_m-GGUF", "Q4_K_M"),
    "flux-q4_k_m-GGUF",
  );
});

test("formatMediaTimestamp formats epoch seconds, milliseconds, and ISO dates", () => {
  assert.equal(formatMediaTimestamp(null), "");
  assert.equal(formatMediaTimestamp(0), "");
  assert.equal(formatMediaTimestamp(""), "");
  assert.equal(formatMediaTimestamp("not-a-date"), "");

  const expectedSeconds = new Intl.DateTimeFormat("en-US", {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(new Date(1_700_000_000 * 1000));
  assert.equal(formatMediaTimestamp(1_700_000_000, "en-US"), expectedSeconds);
  assert.equal(
    formatMediaTimestamp(1_700_000_000_000, "en-US"),
    expectedSeconds,
  );

  const iso = "2026-05-01T14:30:00.000Z";
  const expectedIso = new Intl.DateTimeFormat("en-US", {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(new Date(iso));
  assert.equal(formatMediaTimestamp(iso, "en-US"), expectedIso);
});

test("buildMediaMetadataLine and buildMediaViewerMeta omit empty pieces cleanly", () => {
  assert.equal(buildMediaMetadataLine(null, null), "");
  assert.equal(
    buildMediaMetadataLine("org/FLUX.2-klein", 1_700_000_000, "fp8", "en-US"),
    `FLUX.2-klein (fp8) · ${formatMediaTimestamp(1_700_000_000, "en-US")}`,
  );
  assert.equal(
    buildMediaViewerMeta(
      ["Generated", "1024 × 1024", null],
      "org/FLUX.2-klein",
      1_700_000_000,
      null,
      "en-US",
    ),
    `Generated · 1024 × 1024 · FLUX.2-klein · ${formatMediaTimestamp(1_700_000_000, "en-US")}`,
  );
});

test("media metadata visibility preference defaults to true, persists, and notifies subscribers", () => {
  const originalDescriptor = Object.getOwnPropertyDescriptor(
    globalThis,
    "localStorage",
  );
  const storage = createStorageStub();
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: storage,
  });

  try {
    assert.equal(getShowMediaMetadata(), true);
    let calls = 0;
    const unsubscribe = subscribeMediaMetadata(() => {
      calls += 1;
    });

    setShowMediaMetadata(false);
    assert.equal(storage.getItem(MEDIA_METADATA_STORAGE_KEY), "0");
    assert.equal(getShowMediaMetadata(), false);
    assert.equal(calls, 1);

    setShowMediaMetadata(true);
    assert.equal(storage.getItem(MEDIA_METADATA_STORAGE_KEY), "1");
    assert.equal(getShowMediaMetadata(), true);
    assert.equal(calls, 2);

    unsubscribe();
    setShowMediaMetadata(false);
    assert.equal(calls, 2);
  } finally {
    if (originalDescriptor) {
      Object.defineProperty(globalThis, "localStorage", originalDescriptor);
    } else {
      Reflect.deleteProperty(globalThis, "localStorage");
    }
  }
});

test("images, video, and audio surfaces wire media metadata display and toggle", () => {
  const imagesPage = readSource("../src/features/images/images-page.tsx");
  const videoPage = readSource("../src/features/video/video-page.tsx");
  const clipCard = readSource("../src/features/audio/components/clip-card.tsx");

  assert.match(imagesPage, /<MediaMetadataOverlay\b/);
  assert.match(imagesPage, /<MediaMetadataToggleButton\b/);
  assert.match(imagesPage, /buildMediaViewerMeta\(/);
  assert.match(imagesPage, /buildMediaMetadataLine\(\s*image\.model,\s*image\.created_at/);

  assert.match(videoPage, /<MediaMetadataOverlay\b/);
  assert.match(videoPage, /<MediaMetadataToggleButton\b/);
  assert.match(videoPage, /buildMediaViewerMeta\(/);
  assert.match(videoPage, /buildMediaMetadataLine\(\s*video\.model,\s*video\.created_at/);

  assert.match(clipCard, /formatMediaTimestamp\(createdAt\)/);
});
