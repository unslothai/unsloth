// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { enText } from "./helpers/en-text.ts";
import ts from "./helpers/typescript.mjs";

import {
  getChatImageSizeError,
  isChatImageFile,
} from "../src/features/chat/image-normalize.ts";
import { getAudioAddError, isAudioAttachmentFile } from "../src/lib/audio-utils.ts";
import { classifiedAttachmentFiles, isVideoFile } from "../src/lib/video-utils.ts";
import { readSrc } from "./helpers/kit.ts";

const source = ts.createSourceFile(
  "shared-composer.tsx",
  readSrc("features/chat/shared-composer.tsx"),
  ts.ScriptTarget.Latest,
  true,
  ts.ScriptKind.TSX,
);

function addFilesUntrackedBody(): string {
  let found: ts.VariableDeclaration | undefined;
  const visit = (node: ts.Node) => {
    if (
      ts.isVariableDeclaration(node) &&
      node.name.getText(source) === "addFilesUntracked"
    ) {
      found = node;
    }
    ts.forEachChild(node, visit);
  };
  visit(source);
  const call = found?.initializer as ts.CallExpression;
  return call.arguments[0]!.getText(source);
}

async function dropOnCompare(
  files: File[],
  readChatImageDataURL = async (file: File) => `data:${file.type};base64,AA==`,
) {
  const toasts: string[] = [];
  let images: unknown[] = [];
  const deps = {
    classifiedAttachmentFiles,
    isAudioAttachmentFile,
    getAudioAddError,
    isVideoFile,
    isChatImageFile,
    getChatImageSizeError,
    pendingAudioRef: { current: [] },
    readingAudioRef: { current: new Map() },
    newAttachmentId: () => "id",
    fileToBase64: async () => "",
    attachUnavailableReason: null,
    setConvertingImages: () => {},
    normalizeChatImage: async (file: File) => file,
    readChatImageDataURL,
    setPendingAudio: () => {},
    setPendingImages: (update: (prev: unknown[]) => unknown[]) => {
      images = update(images);
    },
    translate: enText,
    toast: {
      error: (title: string, options?: { description?: string }) =>
        toasts.push([title, options?.description].filter(Boolean).join(" ")),
    },
  };
  const { outputText } = ts.transpileModule(
    `return (${addFilesUntrackedBody()});`,
    { compilerOptions: { target: ts.ScriptTarget.ES2022 } },
  );
  const addFiles = new Function(...Object.keys(deps), outputText)(
    ...Object.values(deps),
  );
  await addFiles(files);
  return { toasts, images };
}

test("dropping a PDF or text file on the compare composer says it was not attached", async () => {
  const { toasts, images } = await dropOnCompare([
    new File(["%PDF-1.7"], "report.pdf", { type: "application/pdf" }),
    new File(["hello"], "notes.txt", { type: "text/plain" }),
    new File(["print(1)"], "main.py", { type: "text/x-python" }),
  ]);
  assert.equal(images.length, 0);
  assert.equal(toasts.length, 1);
  assert.match(toasts[0]!, /compare/i);
});

test("an image dropped next to a PDF still attaches", async () => {
  const { toasts, images } = await dropOnCompare([
    new File(["%PDF-1.7"], "report.pdf", { type: "application/pdf" }),
    new File([new Uint8Array([137, 80, 78, 71])], "shot.png", { type: "image/png" }),
  ]);
  assert.equal(images.length, 1);
  assert.equal(toasts.length, 1);
});

test("dropping only an image shows no error", async () => {
  const { toasts, images } = await dropOnCompare([
    new File([new Uint8Array([137, 80, 78, 71])], "shot.png", { type: "image/png" }),
  ]);
  assert.equal(images.length, 1);
  assert.deepEqual(toasts, []);
});

test("compare reports an unreadable camera file and keeps the other image", async () => {
  const { toasts, images } = await dropOnCompare(
    ["camera.jpg", "other.jpg"].map((name) => new File(["a"], name, { type: "image/jpeg" })),
    async (file: File) => {
      if (file.name === "camera.jpg") throw new Error("Could not read camera.jpg");
      return "data:image/jpeg;base64,YQ==";
    },
  );
  assert.deepEqual(toasts, ["Could not read camera.jpg"]);
  assert.deepEqual(images, [{ id: "id", name: "other.jpg", image: "data:image/jpeg;base64,YQ==" }]);
});
