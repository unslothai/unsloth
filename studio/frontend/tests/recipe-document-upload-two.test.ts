// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

type Entry = {
  id: string;
  name: string;
  status: string;
  error?: string;
  abortController?: AbortController;
};
type Drop = { onFiles: (files: File[]) => Promise<void> };

const tick = () => new Promise((resolve) => setImmediate(resolve));

function openZone() {
  let files: Entry[] = [];
  let drop: Drop | undefined;
  const started: string[] = [];
  const waiting = new Map<string, (fail?: string) => void>();
  const { UnstructuredDropZone } = loadWithStubs<{
    UnstructuredDropZone: (props: Record<string, unknown>) => unknown;
  }>(
    new URL(
      "../src/features/recipe-studio/dialogs/seed/unstructured-drop-zone.tsx",
      import.meta.url,
    ),
    {
      react: {
        useCallback: (fn: unknown) => fn,
        useEffect: () => undefined,
        useRef: (current: unknown) => ({ current }),
      },
      "react/jsx-runtime": stubJsxRuntime(),
      "@/features/native-intents": {
        consumeNativePathToken: () => Promise.reject(new Error("unused")),
        useNativeFileDrop: (options: Drop) => {
          drop = options;
          return { ref: null, dragging: false, dragHandlers: {} };
        },
      },
      "@hugeicons/core-free-icons": {},
      "@hugeicons/react": {},
      "@/components/ui/spinner": {},
      "../../api": {
        removeUnstructuredFile: () => Promise.resolve(),
        uploadUnstructuredFile: (file: File, _: string, signal: AbortSignal) =>
          new Promise((resolve, reject) => {
            const abort = () => reject(new DOMException("", "AbortError"));
            if (signal.aborted) return abort();
            signal.addEventListener("abort", abort);
            started.push(file.name);
            waiting.set(file.name, (fail) =>
              fail
                ? reject(new Error(fail))
                : resolve({ file_id: `id-${file.name}`, status: "ok" }),
            );
          }),
      },
    },
    { relativePassthrough: true },
  );
  UnstructuredDropZone({
    blockId: "block",
    files,
    onFilesChange: (next: (prev: Entry[]) => Entry[]) => {
      files = next(files);
    },
  });
  return {
    started,
    files: () => files,
    drop: (...names: string[]) =>
      drop?.onFiles(names.map((name) => new File(["x"], name))),
    finish: async (name: string, fail?: string) => {
      waiting.get(name)?.(fail);
      await tick();
    },
  };
}

test("two documents upload at once and rows keep the dropped order", async () => {
  const zone = openZone();
  const done = zone.drop("a.pdf", "b.pdf", "c.pdf", "d.pdf");
  await tick();
  assert.deepEqual(zone.started, ["a.pdf", "b.pdf"]);
  await zone.finish("b.pdf");
  assert.deepEqual(zone.started, ["a.pdf", "b.pdf", "c.pdf"]);
  await zone.finish("c.pdf", "Broken file");
  await zone.finish("d.pdf");
  await zone.finish("a.pdf");
  await done;
  assert.deepEqual(
    zone.files().map(({ id, status, error }) => [id, status, error]),
    [
      ["id-a.pdf", "ok", undefined],
      ["id-b.pdf", "ok", undefined],
      ["", "error", "Broken file"],
      ["id-d.pdf", "ok", undefined],
    ],
  );
});

test("a cancelled document is never sent and does not stop the others", async () => {
  const zone = openZone();
  const done = zone.drop("a.pdf", "b.pdf", "c.pdf", "d.pdf");
  await tick();
  zone.files()[2].abortController?.abort();
  zone.files()[0].abortController?.abort();
  await tick();
  assert.deepEqual(zone.started, ["a.pdf", "b.pdf", "d.pdf"]);
  await zone.finish("b.pdf");
  await zone.finish("d.pdf");
  await done;
  assert.deepEqual(
    zone.files().map((file) => file.error ?? file.status),
    ["Cancelled", "ok", "Cancelled", "ok"],
  );
});

test("each of several drops uploads one document at a time", async () => {
  const zone = openZone();
  void zone.drop("a.pdf", "b.pdf", "c.pdf");
  void zone.drop("x.pdf", "y.pdf", "z.pdf");
  await tick();
  assert.deepEqual(zone.started, ["a.pdf", "b.pdf", "x.pdf"]);
  await zone.finish("b.pdf");
  assert.deepEqual(zone.started, ["a.pdf", "b.pdf", "x.pdf"]);
  await zone.finish("a.pdf");
  await zone.finish("x.pdf");
  assert.deepEqual(zone.started, ["a.pdf", "b.pdf", "x.pdf", "c.pdf", "y.pdf"]);
});
