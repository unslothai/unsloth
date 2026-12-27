// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import test from "node:test";
import { promisify } from "node:util";

const RENDER = String.raw`
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { AssistantRuntimeProvider, MessagePrimitive, ThreadPrimitive, useExternalStoreRuntime } from "@assistant-ui/react";
import { createSsrServer } from "./tests/helpers/vite-ssr.ts";
const vite = await createSsrServer();
const load = (name) => vite.ssrLoadModule("/src/" + name);
const { ImageGenerationToolUI } = await load("components/assistant-ui/tool-ui-image-generation.tsx");
const { GeneratedImageOverlayProvider } = await load("components/assistant-ui/generated-image-overlay-context.tsx");
const { useChatRuntimeStore } = await load("features/chat/stores/chat-runtime-store.ts");
let status = { type: "running" };
let part = { type: "tool-call", toolCallId: "c1", toolName: "generate_image", args: { prompt: "a fox" }, argsText: "{}" };
const Assistant = () =>
  createElement(MessagePrimitive.Parts, { components: { tools: { by_name: { generate_image: ImageGenerationToolUI, edit_picture: ImageGenerationToolUI } } } });
function Chat() {
  const runtime = useExternalStoreRuntime({
    messages: [{ id: "m1", role: "assistant", content: [part], status }],
    convertMessage: (message) => message,
    isRunning: true,
    onNew: async () => {},
  });
  const messages = createElement(ThreadPrimitive.Messages, { components: { AssistantMessage: Assistant } });
  return createElement(AssistantRuntimeProvider, { runtime }, createElement(GeneratedImageOverlayProvider, null, messages));
}
const card = () => renderToStaticMarkup(createElement(Chat));
const drawing = card();
// Rendered on a server, the store answers with its first state.
useChatRuntimeStore.getInitialState().toolConfirmations = { c1: {} };
const asking = card();
useChatRuntimeStore.getInitialState().toolConfirmations = {};
status = { type: "complete", reason: "stop" };
part = { ...part, result: { image_b64: "eA==" } };
const made = card();
part = { ...part, toolName: "edit_picture" };
const edited = card();
await vite.close();
console.log(JSON.stringify({ drawing, asking, made, edited }));
process.exit(0);
`;

test("a picture that still needs an answer shows what is asked for, and nothing that moves", async () => {
  const { stdout } = await promisify(execFile)(
    process.execPath,
    ["--experimental-strip-types", "--input-type=module", "--eval", RENDER],
    { maxBuffer: 10_000_000, timeout: 240_000 },
  );
  const { drawing, asking, made, edited } = JSON.parse(stdout.trim().split("\n").at(-1) ?? "");
  assert.match(drawing, /generated-image-loading-card/);
  assert.doesNotMatch(asking, /generated-image-loading|aria-busy/);
  assert.match(asking, /a fox/);
  assert.match(made, /Generated image: a fox/);
  assert.match(edited, /Edited picture: a fox/);
});
