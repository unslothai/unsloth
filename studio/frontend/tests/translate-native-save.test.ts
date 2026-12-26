// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import test from "node:test";
import ts from "./helpers/typescript.mjs";

import type * as NativeFilesModule from "../src/lib/native-files.ts";
import { readSrc } from "./helpers/kit.ts";
import {
  type StubElement,
  loadWithStubs,
  stubJsxRuntime,
} from "./helpers/module-stubs.ts";

type Invoke = { command: string; args: unknown };

function desktopWorld(savedFileName: string | null = "saved", isTauri = true) {
  const invokes: Invoke[] = [];
  const clicks: string[] = [];
  const toasts: string[] = [];
  globalThis.document = {
    createElement: () => ({
      click() {
        clicks.push(String((this as { download?: string }).download));
      },
      remove: () => undefined,
    }),
    body: { appendChild: () => undefined },
  } as unknown as Document;
  const files = loadWithStubs<typeof NativeFilesModule>(
    new URL("../src/lib/native-files.ts", import.meta.url),
    {
      "@/lib/api-base": { isTauri },
      "@/lib/data-uri": {},
      "@tauri-apps/api/core": {
        invoke: async (command: string, args: unknown) => {
          invokes.push({ command, args });
          if (command === "begin_native_file_save")
            return savedFileName && "token";
          return savedFileName;
        },
      },
    },
  );
  const toast = { error: (message: string) => toasts.push(message) };
  return { files, toast, invokes, clicks, toasts };
}

async function flush(): Promise<void> {
  for (let index = 0; index < 5; index += 1) {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

function downloadSubtitlesFrom(
  world: ReturnType<typeof desktopWorld>,
  output: string,
  format: "srt" | "vtt",
): () => Promise<void> {
  const page = readSrc("features/translate/translate-page.tsx");
  const handler = page.slice(
    page.indexOf("const downloadSubtitles"),
    page.indexOf("const modelKey"),
  );
  return new Function(
    "result",
    "subtitleFormat",
    "output",
    "sourceFile",
    "subtitleFileName",
    "downloadFile",
    "isDownloadCancelled",
    "toast",
    "t",
    `${
      ts.transpileModule(handler, {
        compilerOptions: { target: ts.ScriptTarget.ES2022 },
      }).outputText
    }; return downloadSubtitles;`,
  )(
    { target: "fr" },
    format,
    output,
    "movie.srt",
    (_source: string, target: string, ext: string) => `movie.${target}.${ext}`,
    world.files.downloadFile,
    world.files.isDownloadCancelled,
    world.toast,
    (key: string) => key,
  ) as () => Promise<void>;
}

test("Download subtitles in the desktop app opens the native save dialog", async () => {
  const world = desktopWorld();
  const output = "1\n00:00:01,000 --> 00:00:02,000\nBonjour\n";
  await downloadSubtitlesFrom(world, output, "srt")();

  assert.deepEqual(world.clicks, []);
  assert.equal(world.invokes.length, 1);
  assert.equal(world.invokes[0].command, "save_native_file");
  assert.equal(
    new TextDecoder().decode(world.invokes[0].args as Uint8Array),
    output,
  );
  assert.deepEqual(world.toasts, []);
});

test("cancelling the subtitle save dialog shows no error", async () => {
  const world = desktopWorld(null);
  await downloadSubtitlesFrom(world, "WEBVTT\n", "vtt")();
  assert.equal(world.invokes[0].command, "save_native_file");
  assert.deepEqual(world.toasts, []);
});

function overlayDownloadButton(
  world: ReturnType<typeof desktopWorld>,
  canvas: { toBlob: (done: (blob: Blob | null) => void) => void },
): () => void {
  const dialog = loadWithStubs<{
    ImageOverlayDialog: (props: Record<string, unknown>) => StubElement;
  }>(
    new URL(
      "../src/features/translate/image-overlay-dialog.tsx",
      import.meta.url,
    ),
    {
      "react/jsx-runtime": stubJsxRuntime(),
      react: {
        useEffect: () => undefined,
        useRef: () => ({ current: canvas }),
        useState: (initial: unknown) => [
          typeof initial === "function" ? { target: "fr" } : { kind: "done" },
          () => undefined,
        ],
      },
      "@/components/ui/button": { Button: "Button" },
      "@/components/ui/dialog": {
        Dialog: "Dialog",
        DialogContent: "DialogContent",
        DialogDescription: "DialogDescription",
        DialogFooter: "DialogFooter",
        DialogHeader: "DialogHeader",
        DialogTitle: "DialogTitle",
      },
      "@/components/ui/spinner": { Spinner: "Spinner" },
      "@/i18n": { useT: () => (key: string) => key },
      "@/lib/native-files": world.files,
      "@/lib/toast": { toast: world.toast },
      "@hugeicons/core-free-icons": { Download01Icon: "Download01Icon" },
      "@hugeicons/react": { HugeiconsIcon: "HugeiconsIcon" },
      "./translate-image-overlay": {
        drawTranslatedBlocks: () => undefined,
        overlayFileName: (name: string, target: string) =>
          `${name.replace(/\.[^.]+$/, "")}.${target}.png`,
      },
      "./translate-runner": {
        TranslateRunError: class extends Error {},
        runTextListTranslation: async () => [],
      },
      "./translate-store": { translatePromptOptions: () => ({}) },
    },
  );
  const outer = dialog.ImageOverlayDialog({
    source: { file: { name: "menu.jpg" }, blocks: [] },
    prefs: {},
    onOpenChange: () => undefined,
  });
  const content = outer.props.children as StubElement;
  const overlay = content.props.children as StubElement;
  const tree = (overlay.type as (props: unknown) => StubElement)(overlay.props);
  const buttons: Record<string, unknown>[] = [];
  const walk = (node: unknown) => {
    if (Array.isArray(node)) return node.forEach(walk);
    if (!node || typeof node !== "object" || !("props" in node)) return;
    const element = node as StubElement;
    if (element.type === "Button") buttons.push(element.props);
    walk(element.props.children);
  };
  walk(tree);
  assert.equal(buttons.length, 1);
  return buttons[0].onClick as () => void;
}

test("Download in the image overlay opens the native save dialog", async () => {
  const world = desktopWorld("menu.fr.png");
  const png = new Blob([Uint8Array.of(137, 80, 78, 71)], { type: "image/png" });
  overlayDownloadButton(world, { toBlob: (done) => done(png) })();
  await flush();

  assert.deepEqual(world.clicks, []);
  assert.deepEqual(
    world.invokes.map((call) => call.command),
    [
      "begin_native_file_save",
      "append_native_file_save_chunk",
      "finish_native_file_save",
    ],
  );
  assert.deepEqual(world.invokes[0].args, { fileName: "menu.fr.png" });
  assert.deepEqual(world.toasts, []);
});

test("cancelling the overlay save dialog shows no error", async () => {
  const world = desktopWorld(null);
  const png = new Blob([Uint8Array.of(1)], { type: "image/png" });
  overlayDownloadButton(world, { toBlob: (done) => done(png) })();
  await flush();
  assert.deepEqual(
    world.invokes.map((call) => call.command),
    ["begin_native_file_save"],
  );
  assert.deepEqual(world.toasts, []);
});

function downloadPreviewAdapter(
  world: ReturnType<typeof desktopWorld>,
  errors: string[],
  zip: Blob,
): () => Promise<void> {
  const panel = readSrc(
    "features/chat/editor-preview/editor-preview-panel.tsx",
  );
  const handler = panel.slice(
    panel.indexOf("async function download()"),
    panel.indexOf("const pairedSession"),
  );
  return new Function(
    "editor",
    "request",
    "setError",
    "downloadBlobStreaming",
    "isDownloadCancelled",
    `${
      ts.transpileModule(handler, {
        compilerOptions: { target: ts.ScriptTarget.ES2022 },
      }).outputText
    }; return download;`,
  )(
    "blender",
    async () => new Response(zip),
    (message: string) => {
      if (message) errors.push(message);
    },
    world.files.downloadBlobStreaming,
    world.files.isDownloadCancelled,
  ) as () => Promise<void>;
}

const ZIP = new Blob([Uint8Array.of(80, 75, 3, 4)], {
  type: "application/zip",
});

test("the editor preview adapter .zip in the desktop app opens the native save dialog", async () => {
  const world = desktopWorld("unsloth-preview-blender.zip");
  const errors: string[] = [];
  await downloadPreviewAdapter(world, errors, ZIP)();

  assert.deepEqual(world.clicks, []);
  assert.deepEqual(
    world.invokes.map((call) => call.command),
    [
      "begin_native_file_save",
      "append_native_file_save_chunk",
      "finish_native_file_save",
    ],
  );
  assert.deepEqual(world.invokes[0].args, {
    fileName: "unsloth-preview-blender.zip",
  });
  assert.deepEqual(errors, []);
});

test("cancelling the adapter save dialog shows no error", async () => {
  const world = desktopWorld(null);
  const errors: string[] = [];
  await downloadPreviewAdapter(world, errors, ZIP)();
  assert.deepEqual(
    world.invokes.map((call) => call.command),
    ["begin_native_file_save"],
  );
  assert.deepEqual(errors, []);
});

test("in the browser the adapter .zip stays a plain download", async () => {
  const world = desktopWorld("unused", false);
  globalThis.window ??= globalThis as unknown as Window & typeof globalThis;
  const types: string[] = [];
  const createObjectURL = URL.createObjectURL;
  URL.createObjectURL = (blob: Blob) => {
    types.push(blob.type);
    return "blob:zip";
  };
  const errors: string[] = [];
  try {
    await downloadPreviewAdapter(world, errors, ZIP)();
  } finally {
    URL.createObjectURL = createObjectURL;
  }
  assert.deepEqual(types, ["application/zip"]);
  assert.deepEqual(world.clicks, ["unsloth-preview-blender.zip"]);
  assert.deepEqual(world.invokes, []);
  assert.deepEqual(errors, []);
});

test("only native-files clicks a download anchor", () => {
  const offenders: string[] = [];
  const visit = (dir: string) => {
    for (const entry of readdirSync(new URL(`../src/${dir}`, import.meta.url), {
      withFileTypes: true,
    })) {
      const path = `${dir}${entry.name}`;
      if (entry.isDirectory()) visit(`${path}/`);
      else if (/\.tsx?$/.test(entry.name) && path !== "lib/native-files.ts") {
        if (/\.download\s*=[^=]/.test(readSrc(path))) offenders.push(path);
      }
    }
  };
  visit("");
  assert.deepEqual(offenders, []);
});
