// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

test("the Add slot takes the same file twice, for a second cut or after Remove", async () => {
  const { ReferenceMediaPicker } = loadWithStubs<{ ReferenceMediaPicker: Parameters<typeof open>[0] }>(
    new URL("../src/features/video/reference-picker.tsx", import.meta.url),
    loose({
      react,
      "react/jsx-runtime": jsxRuntime,
      "@/features/native-intents": { useNativeFileDrop: () => ({}) },
      "@/lib/video-utils": { classifiedAttachmentFile: async (file: File) => file },
      "./reference-budget": {
        REFERENCE_PICKER_ACCEPT: {},
        REFERENCE_DROP_ACCEPT: {},
        createReferenceSelectionGate: () => ({ mount() {}, invalidate() {}, begin: () => ({ isCurrent: () => true }) }),
        readReferenceFile: (_kind: string, file: File, { onLoaded }: { onLoaded: (url: string) => void }) => onLoaded(`data:${file.name}`),
      },
    }),
  );
  const added: string[] = [];
  const view = open(ReferenceMediaPicker, () => ({
    kind: "audio",
    value: null,
    label: "Add audio 1",
    onChange: (media: { name: string }) => added.push(media.name),
  }));
  await view.settle();
  const { onChange } = view.find("input", { type: "file" })[0].props;
  const input = { value: "", files: [] as File[] };
  // Like a browser: no change event while the input still holds the same path.
  const pick = async (name: string) => {
    if (input.value === name) return;
    Object.assign(input, { value: name, files: [new File(["x"], name)] });
    onChange({ target: input, currentTarget: input });
    await view.settle();
  };
  await pick("take.wav");
  await pick("take.wav");
  assert.deepEqual(added, ["take.wav", "take.wav"]);
  view.close();
});
