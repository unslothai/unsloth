// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import test from "node:test";
import { stripTypeScriptTypes } from "node:module";
import { promisify } from "node:util";

import * as sandboxFiles from "../src/components/assistant-ui/sandbox-files.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { sandboxFilePath, sandboxSessionInSrc } = sandboxFiles;

const RENDER_PANES = String.raw`
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import {
  AssistantRuntimeProvider,
  MessagePrimitive,
  ThreadPrimitive,
  useExternalStoreRuntime,
} from "@assistant-ui/react";
import { createSsrServer } from "./tests/helpers/vite-ssr.ts";

const vite = await createSsrServer();
const load = (name) => vite.ssrLoadModule("/src/" + name);
const { ChatRuntimeProvider } = await load("features/chat/runtime-provider.tsx");
const { MarkdownText } = await load("components/assistant-ui/markdown-text.tsx");
const { PythonToolUI } = await load("components/assistant-ui/tool-ui-python.tsx");
const { TerminalToolUI } = await load("components/assistant-ui/tool-ui-terminal.tsx");
const { ImageGenerationToolUI, VideoGenerationToolUI } = await load(
  "components/assistant-ui/tool-ui-image-generation.tsx",
);
const { GeneratedImageOverlayProvider } = await load("components/assistant-ui/generated-image-overlay-context.tsx");
const { ToolFallback } = await load("components/assistant-ui/tool-fallback.tsx");
const Assistant = () =>
  createElement(MessagePrimitive.Parts, {
    components: {
      Text: MarkdownText,
      tools: {
        by_name: {
          python: PythonToolUI,
          terminal: TerminalToolUI,
          generate_image: ImageGenerationToolUI,
          generate_video: VideoGenerationToolUI,
        },
        Fallback: ToolFallback,
      },
    },
  });
function Messages({ chat, content }) {
  const runtime = useExternalStoreRuntime({
    messages: [{ id: "m1", role: "assistant", content, status: { type: "complete", reason: "stop" } }],
    convertMessage: (m) => m,
    isRunning: false,
    onNew: async () => {},
    adapters: { threadList: { threadId: chat, threads: [{ status: "regular", id: chat, remoteId: chat }] } },
  });
  return createElement(
    AssistantRuntimeProvider,
    { runtime },
    createElement(
      GeneratedImageOverlayProvider,
      null,
      createElement(ThreadPrimitive.Messages, { components: { AssistantMessage: Assistant } }),
    ),
  );
}
const files = {};
for (const [name, { content, chat, ...pane }] of Object.entries(JSON.parse(process.env.PANES))) {
  const html = renderToStaticMarkup(
    createElement(ChatRuntimeProvider, pane, createElement(Messages, { chat, content })),
  );
  files[name] = [...html.matchAll(/data-chat-sandbox-path="([^"]*)"/g)].map(([, path]) => path.replaceAll("&amp;", "&"));
}
process.stdout.write(JSON.stringify(files), () => process.exit(0));
`;

const EARLIER = "/api/inference/sandbox/project-p1@0/";
const reply = (sessionId: string, folder?: number) => [
  ...[
    ["python", "chart.png"],
    ["terminal", "index.html"],
    ["edit_file", "notes.md"],
    ["generate_image", "drawn.png"],
    ["generate_video", "clip.mp4"],
  ].map(([toolName, name]) => ({
    type: "tool-call",
    toolCallId: toolName,
    toolName,
    args: {},
    result: { text: "", sessionId, folder, images: name.endsWith("png") ? [name] : [], files: [{ name, size: 1 }] },
  })),
  { type: "text", text: "![Old](old.png) and [the page](index.html)" },
  { type: "text", text: `![First](${EARLIER}first.png) ![First](${EARLIER}first.mp4) [first](${EARLIER}first.csv)` },
];
const compare = { pairId: "pair", projectId: "p1", content: reply("project-p1") };
const PANES = {
  left: { ...compare, modelType: "model1", chat: "left" },
  right: { ...compare, modelType: "model2", chat: "right" },
  moved: { ...compare, modelType: "model1", chat: "left", content: reply("project-p1", 1) },
  noProject: { ...compare, projectId: null, modelType: "model1", chat: "left", content: reply("left") },
  ordinary: { projectId: "p1", chat: "left", content: reply("project-p1") },
  sideChat: { projectId: "p1", detached: true, chat: "left", content: reply("project-p1") },
};

const rendered: Promise<Record<keyof typeof PANES, string[]>> = promisify(execFile)(
  process.execPath,
  ["--experimental-strip-types", "--input-type=module", "--eval", RENDER_PANES],
  { env: { ...process.env, PANES: JSON.stringify(PANES) }, maxBuffer: 10_000_000, timeout: 240_000 },
).then(({ stdout }) => JSON.parse(stdout));
rendered.catch(() => undefined);

const paths = (session: string, query = "") => [
  ...["chart.png", "chart.png", "index.html", "notes.md", "drawn.png", "clip.mp4", "old.png", "index.html"].map(
    (name) => `/api/inference/sandbox/${session}/${name}${query}`,
  ),
  ...["first.png", "first.mp4", "first.csv"].map((name) => `/api/inference/sandbox/project-p1%400/${name}${query}`),
];

test("each side of a Compare in a project opens the files it wrote", async () => {
  const { left, right, moved } = await rendered;
  assert.deepEqual(left, paths("project-p1%400", "?chat=left"));
  assert.deepEqual(right, paths("project-p1%400", "?chat=right"));
  assert.deepEqual(moved, paths("project-p1%401", "?chat=left"));
});

test("files outside such a Compare open from their folder", async () => {
  const { noProject, ordinary, sideChat } = await rendered;
  assert.deepEqual(noProject, paths("left"));
  assert.deepEqual(ordinary, paths("project-p1%400"));
  assert.deepEqual(sideChat, paths("project-p1%400"));
});

test("a side's file is downloaded as that side wrote it", async () => {
  const asked: string[] = [];
  const saved: string[] = [];
  const noted: string[] = [];
  const { saveSandboxFile } = loadWithStubs<{
    saveSandboxFile: (session: string, name: string) => Promise<void>;
  }>(new URL("../src/components/assistant-ui/sandbox-download.ts", import.meta.url), {
    "@/features/auth": {
      authFetch: async (url: string) => {
        asked.push(url);
        return Response.json({ token: "t", changed: url.includes("big") });
      },
    },
    "@/i18n": { translate: (_key: string, { name }: { name: string }) => name },
    "@/lib/api-base": { apiUrl: (path: string) => path },
    "@/lib/native-files": {
      downloadShortLivedUrl: async (_name: string, url: () => Promise<string>) => saved.push(await url()),
    },
    "@/lib/toast": { toast: { info: (text: string) => noted.push(text) } },
    "./sandbox-files": sandboxFiles,
  });
  const src = "/api/inference/sandbox/project-p1%400/index.html?chat=left";
  const side = sandboxSessionInSrc(src) ?? "";
  assert.equal(sandboxFilePath(side, "index.html"), src);
  await saveSandboxFile(side, "index.html");
  await saveSandboxFile(side, "big.csv");
  await saveSandboxFile("project-p1@0", "index.html");
  const link = "/api/inference/sandbox-download-link?session_id=project-p1%400&filename=";
  assert.deepEqual(asked, [`${link}index.html&chat=left`, `${link}big.csv&chat=left`, `${link}index.html`]);
  assert.equal(saved[0], `${src}&download_token=t`);
  assert.equal(saved[2], "/api/inference/sandbox/project-p1%400/index.html?download_token=t");
  assert.deepEqual(noted, ["big.csv"]);
});

test("an exported side keeps the pictures it drew", async () => {
  const dialog = readSrc("features/chat/prompt-storage/prompt-storage-dialog.tsx");
  const start = dialog.indexOf("async function withSandboxImages(");
  const pictures = stripTypeScriptTypes(dialog.slice(start, dialog.indexOf("\n}\n", start) + 3));
  const scope = { ...sandboxFiles, sandboxImageMarkdown: async (session: string, name: string) => sandboxFilePath(session, name) };
  const withPictures = new Function(...Object.keys(scope), `${pictures}\nreturn withSandboxImages;`)(...Object.values(scope));
  const exported = async (session: string, side?: string) => (await withPictures(reply(session).slice(0, 1), side))[1].text;
  const chart = "/api/inference/sandbox/project-p1%400/chart.png";
  assert.equal(await exported("project-p1", "left"), `${chart}?chat=left`);
  assert.equal(await exported("project-p1"), chart);
  assert.equal(await exported("left", "left"), "/api/inference/sandbox/left/chart.png");
  assert.match(dialog, /const side = thread\?\.pairId \? threadId : undefined;/);
  assert.match(dialog, /withSandboxImages\(await withLiveDrawings\(msg\), side\)/);
});
