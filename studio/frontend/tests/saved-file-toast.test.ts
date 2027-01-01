// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { SavedFile } from "../src/lib/saved-file-toast.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Button = { label: string; onClick: () => void };
type Shown = {
  title: string;
  id: string;
  duration: number;
  cancel?: Button;
  action: Button;
  onDismiss: () => void;
  onAutoClose: () => void;
};

function setup({ isTauri = true, fail = "" } = {}) {
  const up: Shown[] = [];
  const errors: unknown[][] = [];
  const calls: [string, unknown][] = [];
  let send: ((event: { payload: SavedFile }) => void) | undefined;
  const api = loadWithStubs<typeof import("../src/lib/saved-file-toast.ts")>(
    new URL("../src/lib/saved-file-toast.ts", import.meta.url),
    {
      "@/i18n": {
        getLocale: () => "en",
        translate: (key: string, values: object) =>
          [key, ...Object.values(values)].join(" "),
      },
      "@/lib/api-base": { isTauri },
      "@/lib/toast": {
        toast: Object.assign(
          (title: string, options: Omit<Shown, "title">) => up.push({ title, ...options }), {
          error: (...args: unknown[]) => errors.push(args),
          dismiss: (id: string) => {
            const at = up.findIndex((toast) => toast.id === id);
            if (at >= 0) up.splice(at, 1)[0]?.onDismiss();
          },
        }),
      },
      "@tauri-apps/api/core": {
        invoke: async (command: string, args: unknown) => {
          calls.push([command, args]);
          if (fail) throw fail;
        },
      },
      "@tauri-apps/api/event": {
        listen: async (_name: string, handler: typeof send) => {
          send = handler;
          return () => { send = undefined; };
        },
      },
    },
  );
  return { api, up, errors, calls, listening: () => send !== undefined };
}

const file = (id: string, extra: Partial<SavedFile> = {}): SavedFile => ({
  id, name: `${id}.png`, folder: "Downloads", count: 1, openable: true, ...extra,
});
const settle = () => new Promise((resolve) => setImmediate(resolve));

test("a saved file is offered for five seconds, with its folder and itself", async () => {
  const { api, up, calls } = setup();
  api.showSavedFile(file("a"));
  assert.equal(up[0]?.title, "savedFile.copy Downloads");
  assert.equal(up[0]?.duration, 5000);
  up[0]?.cancel?.onClick();
  up[0]?.action.onClick();
  await settle();
  assert.deepEqual(calls, [["saved_file_reveal", { id: "a" }], ["saved_file_open", { id: "a" }]]);
});

test("a second file has its own popup, named so the two can be told apart", () => {
  const { api, up } = setup();
  api.showSavedFile(file("a"));
  api.showSavedFile(file("b"));
  assert.deepEqual(up.map((toast) => toast.title), [
    "savedFile.copy Downloads",
    "savedFile.named b.png Downloads",
  ]);
  api.showSavedFile(file("c", { name: "a-very-long-recording-name-from-tuesday.wav" }));
  assert.equal(up[2]?.title, "savedFile.named a-very-long-…uesday.wav Downloads");
  for (const toast of up.splice(0)) toast.onAutoClose();
  api.showSavedFile(file("c"));
  assert.equal(up[0]?.title, "savedFile.copy Downloads");
});

test("saving the same file again replaces its popup", () => {
  const { api, up } = setup();
  api.showSavedFile(file("a"));
  const first = up[0]?.id;
  api.showSavedFile(file("a"));
  assert.equal(up.length, 1);
  assert.notEqual(up[0]?.id, first);
  assert.equal(up[0]?.title, "savedFile.copy Downloads");
});

test("several files saved together share one popup that only shows their folder", () => {
  const { api, up } = setup();
  api.showSavedFile(file("z", { count: 12, openable: false }));
  assert.equal(up[0]?.title, "savedFile.many 12 Downloads");
  assert.equal(up[0]?.action.label, "linkMenu.revealFolder");
  assert.equal(up[0]?.cancel, undefined);
});

test("a file moved since then says so", async () => {
  const { api, up, errors } = setup({ fail: "The file was moved or deleted." });
  api.showSavedFile(file("a"));
  up[0]?.action.onClick();
  await settle();
  assert.deepEqual(errors, [["browser.downloads.missing", { description: "a.png" }]]);
});

test("only the desktop app listens, and it stops when asked", async () => {
  const web = setup({ isTauri: false });
  web.api.listenForSavedFiles();
  await settle();
  assert.equal(web.listening(), false);

  const desktop = setup();
  const stop = desktop.api.listenForSavedFiles();
  await settle();
  assert.equal(desktop.listening(), true);
  stop();
  assert.equal(desktop.listening(), false);
});
