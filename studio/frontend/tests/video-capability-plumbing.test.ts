// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFile, readdir } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { loadWithStubs } from "./helpers/module-stubs.ts";

// Only llama-server knows if a GGUF takes video, so every hop carrying the audio flag must
// carry this one too; a dropped hop refuses video silently.

const SRC = new URL("../src/", import.meta.url);

async function sourceFiles(dir: URL): Promise<URL[]> {
  const entries = await readdir(dir, { withFileTypes: true });
  const found: URL[] = [];
  for (const entry of entries) {
    if (entry.name === "node_modules") continue;
    if (entry.isDirectory()) {
      found.push(...(await sourceFiles(new URL(`${entry.name}/`, dir))));
    } else if (/\.tsx?$/.test(entry.name)) {
      found.push(new URL(entry.name, dir));
    }
  }
  return found;
}

const rel = (file: URL) =>
  path.relative(new URL(".", SRC).pathname, file.pathname);

test("every mapper that writes hasAudioInput writes hasVideoInput too", async () => {
  const files = await sourceFiles(SRC);
  const dropped: string[] = [];
  for (const file of files) {
    const source = await readFile(file, "utf8");
    if (!/\bhasAudioInput\s*:/.test(source)) continue;
    if (rel(file) === "features/chat/types/runtime.ts") continue;
    if (!/\bhasVideoInput\s*:/.test(source)) dropped.push(rel(file));
  }
  assert.deepEqual(dropped, []);
});

test("the direct status adoption carries the video capability", async () => {
  const source = await readFile(
    new URL("features/chat/lib/apply-inference-status-to-store.ts", SRC),
    "utf8",
  );
  // This path never calls syncModelCapabilities.
  const caps = source.slice(
    source.indexOf("function ensureActiveModelInStoreList"),
    source.indexOf("const existing = store.models.find"),
  );
  assert.match(caps, /hasAudioInput:\s*status\.has_audio_input/);
  assert.match(caps, /hasVideoInput:\s*status\.has_video_input/);
});

test("the video drain names video when a clip cannot be read", async () => {
  const source = await readFile(
    new URL("components/assistant-ui/use-native-attachment-drain.ts", SRC),
    "utf8",
  );
  const title = source.match(/Video: \{[^}]*"chatComposer\.toast\.dropped(\w+)Failed"/)?.[1];
  assert.equal(title, "Video");
});

function videoAdapter(characterAnswers: boolean) {
  const ids: unknown[] = [];
  const { VideoAttachmentAdapter } = loadWithStubs<
    typeof import("../src/features/chat/video-attachment-adapter.ts")
  >(new URL("features/chat/video-attachment-adapter.ts", SRC), {
    "@/features/characters/answering-model": { characterModelAnswers: () => characterAnswers },
    "@/lib/audio-utils": {},
    "@/lib/video-utils": {
      VIDEO_ACCEPT: ".mp4",
      getVideoSizeError: () => null,
      videoMimeForFile: () => "video/mp4",
    },
    sonner: {
      toast: {
        error: (_: string, options?: { id: string }) => ids.push(options?.id),
      },
    },
    "./external-providers": { externalModelTakesVideo: () => false },
    "./lib/external-model-label": { externalModelLabel: () => null },
    "./stores/chat-runtime-store": {
      useChatRuntimeStore: {
        getState: () => ({ params: { checkpoint: "text-only" }, models: [] }),
      },
    },
  });
  return { adapter: new VideoAttachmentAdapter(), ids };
}

test("a model without video refuses every dropped clip with one toast", async () => {
  const { adapter, ids } = videoAdapter(false);
  for (const name of ["a.mp4", "b.mp4"]) {
    await assert.rejects(adapter.add({ file: new File(["clip"], name) }), /text-only cannot accept video/);
  }
  assert.equal(ids.length, 2);
  assert.ok(ids[0]);
  assert.equal(ids[0], ids[1]);
});

test("a character with its own model takes a clip the loaded model would refuse", async () => {
  const { adapter, ids } = videoAdapter(true);
  const attached = await adapter.add({ file: new File(["clip"], "a.mp4") });
  assert.equal(attached.contentType, "video/mp4");
  assert.deepEqual(ids, []);
});
