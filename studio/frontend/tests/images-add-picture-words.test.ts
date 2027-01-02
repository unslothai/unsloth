// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { conditionedRequestFields } from "../src/features/images/edit-conditioning.ts";
import { describePrompt } from "../src/features/images/edit-bar/edit-geometry.ts";
import { type ToolSource, ToolSources } from "../src/features/images/lib/tool-source.ts";
import { PICTURE_TOOLS, toolForModel, toolForPicture } from "../src/features/images/workflows.ts";
import { effect, handler, passed } from "./helpers/page-code.ts";

const OLD = "turn it into a pencil drawing";
const TYPED = "make the sky purple";

type Words = Record<string, string>;
type Run = (...args: unknown[]) => unknown;

const now = {
  tool: "create",
  opens: "edit",
  words: {} as Words,
  whileRead: () => {},
  undo: [] as (() => void)[],
};
const loaded = new Map<string, Run>();
const code = (name: string): Run => {
  const run = loaded.get(name) ?? handler<Run>("features/images/images-page.tsx", name, scope);
  loaded.set(name, run);
  return run;
};
const scope: Record<string, unknown> = {
  get workflow() {
    return now.tool;
  },
  initImage: null,
  editRequest: { current: 0 },
  addedLast: { current: 0 },
  addedLanding: { current: Promise.resolve() },
  sourceLanding: { current: Promise.resolve() },
  flushSync: (draw: () => void) => draw(),
  usedPrompts: { current: { create: "a red fox", edit: OLD, reference: "", transform: "" } },
  get latestPrompts() {
    return { current: now.words };
  },
  latestIdeas: { current: {} },
  get withTypedWords() {
    return code("withTypedWords");
  },
  get latestAddSource() {
    return { current: code("addSource") };
  },
  get addPicture() {
    return code("addPicture");
  },
  useImageWorkflowStore: { getState: () => ({ workflow: now.tool }) },
  setWorkflow: (tool: string) => {
    now.tool = tool;
  },
  applyEditSource: () => {
    now.tool = now.opens;
  },
  setPrompts: (next: (words: Words) => Words) => {
    now.words = next(now.words);
  },
  toast: (_said: string, { action }: { action: { onClick: () => void } }) => now.undo.push(action.onClick),
  arriving: {
    pick: (_slot: null, _file: unknown, take: Run) => {
      now.whileRead();
      take("data:,x");
    },
  },
};

function add({
  create = TYPED,
  edit = OLD,
  zone = null as string | null,
  opens = "edit",
  whileRead = () => {},
} = {}) {
  const words: Words = { create, edit, reference: "", transform: "" };
  Object.assign(now, { tool: "create", opens, words, whileRead, undo: [] });
  if (zone) code("dropPicture")(zone, { file: {} });
  else code("addPicture")({});
  return now.words[now.tool];
}

test("words typed before a picture is added are the instruction for it", () => {
  for (const how of [{}, { opens: "transform" }, { zone: "edit" }, { zone: "reference" }]) {
    assert.equal(add(how), TYPED, JSON.stringify(how));
    assert.equal(now.words.create, "");
    assert.equal(now.undo.length, 0, "an instruction that already ran is no loss");
  }
});

test("words typed while the picture is read come along", () => {
  const whileRead = () => {
    now.words.create = TYPED;
  };
  assert.equal(add({ create: "make the", whileRead }), TYPED);
});

test("leaving a running rewrite transfers the original words only once", async () => {
  const path = "features/create/ideas.tsx";
  const leave = { current: null as (() => void) | null };
  const setPrompt = (text: string) => { now.words.create = text; };
  const writer = {
    leave, prompt: TYPED, setPrompt, put: setPrompt,
    run: { current: null as AbortController | null },
    mine: { current: new Set<string>() },
    writers: [], choose: () => ({ id: "writer" }),
    written: null as unknown,
    setWritten: (value: unknown) => { writer.written = value; },
    writePrompt: () => new Promise((_, reject) =>
      writer.run.current!.signal.addEventListener("abort", () => reject(new Error("cancelled"))),
    ),
  };
  const pending = handler<Run>(path, "write", writer)({ words: TYPED });
  scope.latestIdeas = { current: { written: writer.written, undo: handler<Run>(path, "undo", writer) } };
  try {
    assert.equal(add({ create: "A vast purple" }), TYPED);
    leave.current?.();
    assert.equal(writer.run.current?.signal.aborted, true);
    await pending;
    assert.equal(now.words.create, "");
  } finally {
    scope.latestIdeas = { current: {} };
  }
});

test("the prompt of a finished picture stays where it is", () => {
  for (const create of ["a red fox", "a red fox ", "  "]) {
    assert.equal(add({ create }), OLD);
    assert.equal(now.words.create, create);
  }
});

test("a tool opened by hand keeps its own prompt", () => {
  const whileRead = () => {
    now.tool = "edit";
    now.words.edit = "remove the lamp";
  };
  assert.equal(add({ whileRead }), "remove the lamp");
  assert.equal(now.words.create, TYPED);
});

test("an instruction that was not sent yet comes back with Undo", () => {
  assert.equal(add({ edit: "remove the lamp" }), TYPED);
  now.undo[0]?.();
  assert.deepEqual([now.words.create, now.words.edit], [TYPED, "remove the lamp"]);
});

test("Undo keeps a newer Create draft", () => {
  add({ edit: "remove the lamp" });
  now.words.create = "a moonlit forest";
  now.undo[0]();
  assert.deepEqual([now.words.create, now.words.edit], ["a moonlit forest", "remove the lamp"]);
});

test("Undo keeps edits made after the picture arrived", () => {
  add({ edit: "remove the lamp" });
  now.words.edit = "make the sky purple and add stars";
  now.undo[0]();
  assert.equal(now.words.edit, "make the sky purple and add stars");
});

test("a viewer edit follows the picture into the supported workflow and offers guarded Undo", () => {
  for (const tool of ["edit", "transform", "reference"]) {
    const draft = "Keep the colours.\nDarken the edges.";
    let text = OLD;
    const undo: (() => void)[] = [];
    const apply = handler<Run>("features/images/images-page.tsx", "applyEditSource", {
      isWorkflowEnabled: (id: string) => id === tool,
      PICTURE_TOOLS,
      latestPrompts: { current: { [tool]: OLD } },
      latestReferences: { current: [] },
      setPromptFor: (id: string, value: string | ((before: string) => string)) => {
        assert.equal(id, tool);
        text = typeof value === "function" ? value(text) : value;
      },
      toast: Object.assign(
        (_said: string, { action }: { action: { onClick: () => void } }) => undo.push(action.onClick),
        { success: () => {} },
      ),
    });
    apply("data:,x", undefined, undefined, "  ");
    assert.equal(text, OLD);
    assert.equal(undo.length, 0);
    apply("data:,x", undefined, undefined, draft);
    assert.equal(text, draft);
    undo.pop()?.();
    assert.equal(text, OLD);
    apply("data:,x", undefined, undefined, draft);
    text = "New typing";
    undo.pop()?.();
    assert.equal(text, "New typing");
    const select = passed<Run>("features/create/wall-viewer.tsx", "DropdownMenuItem", "onClick", {
      id: tool,
      editDraft: { current: { prompt: draft, references: ["blue"] } },
      editLibraryImage: (_navigate: unknown, _item: unknown, requested: unknown, { prompt, references }: { prompt: string; references?: string[] }) => {
        assert.deepEqual(references, tool === "transform" ? undefined : ["blue"]);
        apply("data:,x", undefined, requested, prompt);
      },
    });
    select();
    assert.equal(text, draft);
  }
});

test("a picture and its words follow to a tool that the loaded model has", () => {
  const run = (workflow: string, initImage: string | null, supported: string[], autoPicked = false, viewerEdit?: { instruction: string; title: string }) => {
    let tool = workflow;
    let words: Words = { create: "", edit: viewerEdit?.instruction ?? "wear a hat", reference: OLD };
    effect("features/images/images-page.tsx", "if (supported.includes(workflow)) return;", {
      workflow,
      initImage,
      supported,
      pageMode: "create",
      autoPicked,
      pickInFlight: false,
      useImageWorkflowStore: { getState: () => ({ supported }) },
      viewerEdit,
      toolForModel,
      toolForPicture,
      autoPickWorkflow: (next: string) => (tool = next),
      setPrompts: (next: (now: Words) => Words) => (words = next(words)),
    })();
    return [tool, words.edit, tool === "transform" ? words.transform : words.reference];
  };
  const notes = { instruction: "Here. The marks show where.", title: "Here." };
  assert.deepEqual(run("edit", "photo", ["transform"], false, notes), ["transform", "", notes.title]);
  assert.deepEqual(run("edit", "photo", ["reference"], false, notes), ["reference", "", notes.instruction]);
  assert.deepEqual(run("edit", "photo", ["create", "inpaint", "reference"]), ["reference", "", "wear a hat"]);
  assert.deepEqual(run("edit", null, ["create", "reference"]), ["edit", "wear a hat", OLD]);
  assert.deepEqual(run("upscale", "photo", ["create", "reference"]), ["upscale", "wear a hat", OLD]);
  assert.deepEqual(run("edit", null, ["create", "reference"], true), ["create", "wear a hat", OLD]);
  assert.deepEqual(run("create", null, ["edit"]), ["edit", "wear a hat", OLD]);
  assert.deepEqual(run("edit", "photo", ["create", "edit"]), ["edit", "wear a hat", OLD]);
});

test("the full editor takes ordered references, clears stale ones and guards Undo", () => {
  let pictures = ["green"];
  const undo: (() => void)[] = [];
  const apply = handler<Run>("features/images/images-page.tsx", "applyEditSource", {
    isWorkflowEnabled: (id: string) => id === "edit" || id === "transform",
    PICTURE_TOOLS,
    latestPrompts: { current: { edit: "", transform: "" } },
    latestReferences: { get current() { return pictures; } },
    setPromptFor: () => {},
    setReferenceImages: (next: string[] | ((before: string[]) => string[])) => {
      pictures = typeof next === "function" ? next(pictures) : next;
    },
    toast: (_said: string, { action }: { action: { onClick: () => void } }) => undo.push(action.onClick),
  });
  const draft = { prompt: "Match picture two", references: ["blue", "yellow"] };
  apply("red", undefined, undefined, draft.prompt, draft.references);
  assert.deepEqual(pictures, ["blue", "yellow"]);
  undo.pop()?.();
  assert.deepEqual(pictures, ["green"]);
  const waiting = undo.length;
  apply("red", undefined, undefined, "", []);
  assert.deepEqual(pictures, ["green"]);
  assert.equal(undo.length, waiting);
  apply("red", undefined, undefined, "Make it darker", []);
  assert.deepEqual(pictures, []);
  pictures = ["added later"];
  undo.pop()?.();
  assert.deepEqual(pictures, ["added later"]);
  apply("red");
  apply("red", undefined, "transform", draft.prompt, draft.references);
  assert.deepEqual(pictures, ["added later"]);
  assert.equal(undo.length, 0);
});

test("the full editor keeps the annotated input and its instructions together only on tools that can use them", () => {
  const notes = { marked: "circled left", instruction: "Make this green\n\nThe marks show where.", title: "Make this green" };
  for (const tool of ["edit", "reference", "transform"]) {
    let words = OLD;
    let source: unknown;
    const apply = handler<Run>("features/images/images-page.tsx", "applyEditSource", {
      isWorkflowEnabled: (id: string) => id === tool,
      PICTURE_TOOLS,
      latestPrompts: { current: { [tool]: OLD } },
      latestReferences: { current: [] },
      setPromptFor: (_id: string, value: string) => { words = value; },
      changeInit: (image: string, galleryId: string, picked: boolean, viewerEdit: unknown) => {
        source = { image, galleryId, picked, viewerEdit };
      },
    });
    apply("clean", "abc", undefined, "", [], notes);
    assert.equal(words, tool === "transform" ? notes.title : notes.instruction);
    assert.deepEqual(source, { image: "clean", galleryId: "abc", picked: true, viewerEdit: tool === "transform" ? undefined : notes });
    if (tool === "transform") continue;
    const page = "features/images/images-page.tsx";
    const initImage = handler<string>(page, "initImage", { input: source, viewerEdit: notes });
    const condFields = conditionedRequestFields({
      workflow: tool === "edit" ? "edit" : "reference", initImage, extras: ["first", "second"],
      conditioning: { unified_edit: true } as Parameters<typeof conditionedRequestFields>[0]["conditioning"],
      localized: null, referenceResolution: null,
    });
    const request = handler<(i: number) => Record<string, unknown>>(page, "requestFor", {
      prompt: words, viewerEdit: notes, input: source, condFields, usesInit: true,
      compareRequest: (_compare: unknown, _i: number, _seed: number, fields: unknown) => fields,
      exact: null, loraCapable: false, external: null,
    })(0);
    assert.equal(request.init_image, notes.marked);
    assert.equal(request.init_has_marks, true);
    assert.equal(request.source_image_id, "abc");
    assert.equal(request.saved_prompt, notes.title);
    assert.deepEqual(request.reference_images, ["first", "second"]);
  }
});

test("marks sent to a model that cannot edit are there once an edit model is loaded", () => {
  const notes = { marked: "circled left", instruction: "At pin 1: Red\n\nThe marks show where.", title: "Red" };
  const words: Words = { create: "", edit: "" };
  const sources = new ToolSources();
  const style = { image: "style", galleryId: "s" };
  sources.put("reference", style, true);
  sources.put("edit", { image: "older", galleryId: "old" }, true);
  sources.open("create");
  handler<Run>("features/images/images-page.tsx", "applyEditSource", {
    isWorkflowEnabled: (id: string) => id === "create",
    PICTURE_TOOLS,
    latestPrompts: { current: words },
    latestReferences: { current: [] },
    setPromptFor: (id: string, value: string) => { words[id] = value; },
    changeInit: (image: string, galleryId: string, picked: boolean, viewerEdit: ToolSource["viewerEdit"]) => {
      sources.put("create", { image, galleryId, viewerEdit }, picked);
    },
  })("clean", "abc", undefined, "", [], notes);
  assert.equal(sources.open("edit"), null);
  assert.deepEqual(sources.own("edit"), { image: "clean", galleryId: "abc", viewerEdit: notes });
  assert.deepEqual(sources.own("reference"), style);
  assert.equal(words.edit, notes.instruction);
});

test("the viewer prepares only marks with an instruction and skips empty pins", async () => {
  const bar = "features/images/edit-bar/image-edit-bar.tsx";
  const prepare = (text: string, marks: string[], labels: string[]) => {
    const pins = labels.map((text, i) => ({ id: i + 1, text }));
    const written = handler<Run>(bar, "written", { pins })();
    const ready = handler<boolean>(bar, "ready", { text, written });
    const editTitle = handler<Run>(bar, "editTitle", { text, written })();
    return handler<Run>(bar, "prepareMarks", {
      text, marks, written, ready, editTitle, describePrompt,
      withMarks: (source: string, strokes: string[], notes: typeof pins) =>
        [source, ...strokes, ...notes.map((pin) => pin.id)].join(" "),
      toDataUrl: (image: string) => image,
    })() as ((image: string) => Promise<{ marked: string; instruction: string; title: string }>) | undefined;
  };
  assert.equal(prepare("", ["left"], [" "]), undefined);
  assert.equal(prepare("Lighten", [], []), undefined);
  const pin = await prepare("", [], [" Red ", " ", "Blue"])?.("original");
  assert.equal(pin?.marked, "original 1 3");
  assert.match(pin!.instruction, /^At pin 1: Red\nAt pin 3: Blue/);
  assert.equal(pin?.title, "Red, Blue");
  const mixed = await prepare("Green", ["right"], ["Blue"])?.("original");
  assert.equal(mixed?.marked, "original right 1");
  assert.match(mixed!.instruction, /hand-drawn marks.*numbered pin/);
  assert.equal(mixed?.title, "Green, Blue");
});
