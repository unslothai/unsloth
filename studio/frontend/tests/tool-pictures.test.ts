// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import test from "node:test";
import { promisify } from "node:util";
import { runInNewContext } from "node:vm";

import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { readSrc } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";
import { viewedCopy } from "../src/components/assistant-ui/tool-pictures.ts";

const execFileAsync = promisify(execFile);

const RENDER_MESSAGES = String.raw`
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
const load = (name) => vite.ssrLoadModule("/src/components/assistant-ui/" + name + ".tsx");
const { MarkdownText } = await load("markdown-text");
const { PythonToolUI } = await load("tool-ui-python");
const { TerminalToolUI } = await load("tool-ui-terminal");
const { ToolFallback } = await load("tool-fallback");
const Assistant = () =>
  createElement(MessagePrimitive.Parts, {
    components: {
      Text: MarkdownText,
      tools: { by_name: { python: PythonToolUI, terminal: TerminalToolUI }, Fallback: ToolFallback },
    },
  });
function Harness({ content }) {
  const runtime = useExternalStoreRuntime({
    messages: [{ id: "m1", role: "assistant", content, status: { type: "complete", reason: "stop" } }],
    convertMessage: (m) => m,
    isRunning: false,
    onNew: async () => {},
  });
  return createElement(
    AssistantRuntimeProvider,
    { runtime },
    createElement(ThreadPrimitive.Messages, { components: { AssistantMessage: Assistant } }),
  );
}
const html = {};
for (const [name, content] of Object.entries(JSON.parse(process.env.REPLIES))) {
  html[name] = renderToStaticMarkup(createElement(Harness, { content }));
}
process.stdout.write(JSON.stringify(html), () => process.exit(0));
`;

let calls = 0;
const run = (toolName: string, images: string[]) => ({
  type: "tool-call",
  toolCallId: `call-${++calls}`,
  toolName,
  args: toolName === "terminal" ? { command: "python plot.py" } : { code: "plot()" },
  result: { text: "", sessionId: "s1", images, files: images.map((name) => ({ name, size: 1 })) },
});
const view = (path: string) => ({
  type: "tool-call",
  toolCallId: `call-${++calls}`,
  toolName: "view_image",
  args: { path },
  result: { text: "", images: [{ data: "QQ==", mimeType: "image/png" }] },
});
const text = (value: string) => ({ type: "text", text: value });
const frames = Array.from({ length: 5 }, (_, i) => `frame-${i}.png`);
const chart = run("python", ["chart.png"]);

const REPLIES = {
  python: [chart, text("Here is the chart.")],
  terminal: [run("terminal", ["chart.png"]), text("Done.")],
  linked: [chart, text("See [chart.png](chart.png), saved as `chart.png`.")],
  code: [chart, text("Use this in the README:\n\n```md\n![Chart](chart.png)\n```\n\nor `![Chart](chart.png)`.")],
  otherFolder: [chart, text("![Old](old/chart.png)")],
  shown: [chart, text("![Chart](chart.png)")],
  shownByRoute: [chart, text("![Chart [2024]](/api/inference/sandbox/s1/chart.png)")],
  shownWithSpaces: [run("python", ["my chart (1).png"]), text("![Chart](<my chart (1).png>)")],
  shownEncoded: [run("python", ["my chart.png"]), text("![Chart](./my%20chart.png)")],
  shownAsHtml: [chart, text('<img src="chart.png" width="400">')],
  viewed: [chart, view("./chart.png"), text("The chart shows a rise.")],
  viewedByFullPath: [chart, view("/home/me/sandbox/s1/chart.png")],
  viewedOther: [chart, view("old/chart.png")],
  viewedThenShown: [chart, view("chart.png"), text("![Chart](chart.png)")],
  viewedThenRedrawn: [chart, view("chart.png"), run("python", ["chart.png"])],
  viewedInBatch: [chart, view("chart.png"), run("python", ["chart.png", ...frames]), view("chart.png")],
  viewedFrame: [run("python", frames), view("frame-0.png")],
  redrawn: [chart, run("terminal", ["chart.png"])],
  frames: [run("python", frames), run("terminal", frames)],
  onlyMany: [chart, run("python", ["chart.png", ...frames])],
};

const rendered: Promise<Record<string, string>> = execFileAsync(
  process.execPath,
  ["--experimental-strip-types", "--input-type=module", "--eval", RENDER_MESSAGES],
  {
    env: { ...process.env, REPLIES: JSON.stringify(REPLIES) },
    maxBuffer: 10_000_000,
    timeout: 120_000,
  },
).then(({ stdout }) => JSON.parse(stdout));
rendered.catch(() => undefined);

async function pictures(name: keyof typeof REPLIES) {
  const html = (await rendered)[name] ?? "";
  const count = (re: RegExp) => [...html.matchAll(re)].length;
  return {
    card: count(/<img[^>]*data-chat-sandbox-path=/g),
    reply: count(/data-streamdown="image-wrapper"/g),
    view: count(/<img src="data:/g),
  };
}

test("a chart from a finished Python or Terminal run shows while its card is closed", async () => {
  assert.deepEqual(await pictures("python"), { card: 1, reply: 0, view: 0 });
  assert.deepEqual(await pictures("terminal"), { card: 1, reply: 0, view: 0 });
});

test("naming the file, linking it or quoting it as code does not hide the chart", async () => {
  assert.deepEqual(await pictures("linked"), { card: 1, reply: 0, view: 0 });
  assert.deepEqual(await pictures("code"), { card: 1, reply: 0, view: 0 });
  assert.deepEqual(await pictures("otherFolder"), { card: 1, reply: 1, view: 0 });
});

test("a chart the reply shows itself appears once", async () => {
  for (const name of ["shown", "shownByRoute", "shownWithSpaces", "shownEncoded", "shownAsHtml"] as const) {
    assert.deepEqual(await pictures(name), { card: 0, reply: 1, view: 0 }, name);
  }
});

test("a chart the model opened afterwards appears once, as the original", async () => {
  assert.deepEqual(await pictures("viewed"), { card: 1, reply: 0, view: 0 });
  assert.deepEqual(await pictures("viewedByFullPath"), { card: 1, reply: 0, view: 0 });
  assert.deepEqual(await pictures("viewedOther"), { card: 1, reply: 0, view: 1 });
});

test("the model's copy stays when no run shows that chart below its card", async () => {
  assert.deepEqual(await pictures("viewedThenShown"), { card: 0, reply: 1, view: 1 });
  assert.deepEqual(await pictures("viewedThenRedrawn"), { card: 1, reply: 0, view: 1 });
  assert.deepEqual(await pictures("viewedInBatch"), { card: 1, reply: 0, view: 1 });
  assert.deepEqual(await pictures("viewedFrame"), { card: 0, reply: 0, view: 1 });
});

test("a chart drawn again under the same name shows with the later run", async () => {
  assert.deepEqual(await pictures("redrawn"), { card: 1, reply: 0, view: 0 });
});

test("a run of many pictures stays in its closed card", async () => {
  assert.deepEqual(await pictures("frames"), { card: 0, reply: 0, view: 0 });
  assert.deepEqual(await pictures("onlyMany"), { card: 1, reply: 0, view: 0 });
});

function picturesOnPage(onPage: Record<string, Blob | "deleted">) {
  const source = readSrc("components/assistant-ui/tool-ui-python.tsx");
  const code = source.slice(source.indexOf("type RecordedPicture"), source.indexOf("const sameItems"));
  let viewer: { key: string; load: () => Promise<Blob> }[] = [];
  const context = {
    exports: {} as { ToolPictures: Parameters<typeof open>[0] },
    require: () => jsxRuntime,
    ...react,
    useT: () => (key: string) => key,
    cn: () => "",
    pythonToolImagePath: (_session: string, name: string) => name,
    useSandboxImage: (name: string) => {
      const blob = onPage[name];
      if (blob === "deleted") return { ref: null, state: { status: "failed" } };
      return { ref: null, state: blob ? { status: "loaded", url: name, blob } : { status: "idle" } };
    },
    VersionNote: () => null,
    loadSandboxFile: async (_session: string, name: string) => {
      if (name.startsWith("deleted")) throw new Error("HTTP 404");
      return new Blob(["now"]);
    },
    urlToBlob: async (url: string) => new Blob([url]),
    temporaryChatOf: () => null,
    openImageViewer: (images: typeof viewer) => {
      viewer = images;
    },
  };
  runInNewContext(
    ts.transpileModule(code, {
      compilerOptions: {
        module: ts.ModuleKind.CommonJS,
        target: ts.ScriptTarget.ES2022,
        jsx: ts.JsxEmit.ReactJSX,
      },
    }).outputText,
    context,
  );
  return async (props: Record<string, unknown>) => {
    const view = open(context.exports.ToolPictures, () => ({ sessionId: "s1", ...props }));
    await view.settle();
    const shown = view.find("img").map((img) => img.props.src);
    view.find("button")[0]?.props.onClick();
    view.close();
    return { shown, opened: await Promise.all(viewer.map(async (image) => (await image.load()).text())) };
  };
}

test("a clicked chart opens as shown on the page after a later run overwrote the file", async () => {
  const show = picturesOnPage({ "a.png": new Blob(["a1"]), "b.png": new Blob(["b1"]) });
  const { opened } = await show({ images: ["a.png", "b.png", "not-loaded.png"] });
  assert.deepEqual(opened, ["a1", "b1", "now"]);
});

test("the copy the model viewed stands in once the file was overwritten or deleted", async () => {
  const show = picturesOnPage({
    "same.png": new Blob(["12345"]),
    "redrawn.png": new Blob(["1234567"]),
    "gone.png": "deleted",
    "unseen.png": "deleted",
  });
  const copy = { data: "QQ==", mimeType: "image/png" };
  const kept = "data:image/png;base64,QQ==";
  const images = ["same.png", "redrawn.png", "gone.png", "unseen.png"];
  assert.deepEqual(
    await show({
      images,
      files: images.map((name) => ({ name, size: 5 })),
      copies: [copy, copy, copy, undefined],
    }),
    { shown: ["same.png", kept, kept], opened: ["12345", kept, kept, "now"] },
  );
});

test("a picture not loaded yet opens as its copy once its file was overwritten or deleted", async () => {
  const show = picturesOnPage({ "a.png": new Blob(["a1"]) });
  const copy = { data: "QQ==", mimeType: "image/png" };
  const kept = "data:image/png;base64,QQ==";
  const { opened } = await show({
    images: ["a.png", "redrawn.png", "deleted.png", "same.png"],
    files: [
      { name: "redrawn.png", size: 5 },
      { name: "same.png", size: 3 },
    ],
    copies: [undefined, copy, copy, copy],
  });
  assert.deepEqual(opened, ["a1", kept, kept, "now"]);
});

test("the copy comes from the view_image call that opened this chart", () => {
  const seen = view("chart.png");
  const parts = [chart, view("old/chart.png"), seen];
  assert.equal(viewedCopy(parts, chart.toolCallId, "chart.png"), seen.result.images[0]);
  assert.equal(viewedCopy([seen, chart], chart.toolCallId, "chart.png"), undefined);
});
