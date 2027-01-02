// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { EditedFile } from "../src/features/chat/lib/chat-edits.ts";
import type { ChatFile } from "../src/features/chat/lib/chat-files.ts";
import {
  SUMMARY_SECTIONS,
  moveSection,
  summaryOrder,
  threadSources,
  withNetEdits,
} from "../src/features/chat/lib/chat-summary.ts";
import { readSrc } from "./helpers/kit.ts";

test("sources are the user's attachments and cited pages, newest first, each once", () => {
  const source = (url: string) => ({ type: "source", sourceType: "url", url });
  const attachments = [
    { id: "a1", name: "shot.png", content: [{ type: "image", image: "data:x" }] },
    { id: "a2", name: "notes.pdf", content: [{ type: "text", text: "..." }] },
  ];
  const sources = threadSources([
    { id: "u1", role: "user", content: [], attachments },
    { id: "m1", role: "assistant", content: [source("https://a.test/"), source("https://a.test/")] },
    { id: "m2", role: "assistant", content: [source("https://b.test/")] },
  ]);
  assert.deepEqual(sources.map(({ id }) => id), ["link:https://b.test/", "link:https://a.test/", "attachment:a2", "attachment:a1"]);
  assert.deepEqual(sources.slice(2).map((entry) => entry.kind === "attachment" && entry.image), [null, "data:x"]);
});

test("a saved section order survives junk, and a key steps over a hidden section", () => {
  for (const saved of [null, "x", ["gone", 3]]) assert.deepEqual(summaryOrder(saved), SUMMARY_SECTIONS);
  const order = summaryOrder(["tasks", "gone", "environment", "tasks", "changes"]);
  assert.deepEqual(order, ["tasks", "outputs", "sources", "connectors", "environment", "changes", "activity"]);
  const shown = ["tasks", "environment", "changes"];
  assert.deepEqual(moveSection(order, shown, "environment", "ArrowUp").filter((id) => shown.includes(id)), ["environment", "tasks", "changes"]);
  assert.equal(moveSection(order, shown, "tasks", "ArrowUp"), order);
});

test("a chat file takes its net diff, no edits when it is back, and its own list when that is not known", () => {
  const file = (name: string, sessionId = "s", edits: string[] | undefined = ["one", "two"]): ChatFile => ({
    id: name, name, kind: "file", messageId: null, prompt: null, sandbox: { sessionId, name }, edits,
  });
  const edited = (path: string, diff?: string, madeIn?: number) =>
    ({ path, madeIn, ...(diff === undefined ? {} : { net: { diff, status: diff === "" ? "unchanged" : "modified" } }) }) as EditedFile;
  const files = [file("changed"), file("back"), file("unknown"), file("changed", "side chat"), { ...file("changed"), edits: undefined }, file("back", "s@1")];
  const nets = [edited("changed", "net"), edited("back", ""), edited("unknown"), edited("back", "earlier folder", 1)];
  assert.deepEqual(
    withNetEdits(files, nets, (madeIn) => (madeIn === undefined ? "s" : `s@${madeIn}`)).map(({ edits }) => edits),
    [["net"], [], ["one", "two"], ["one", "two"], undefined, ["earlier folder"]],
  );
  const unclear = { path: "changed", net: { diff: null, status: "modified" } } as EditedFile;
  assert.deepEqual(withNetEdits([file("changed")], [unclear], () => "s")[0]?.edits, [""], "still marked as edited");
});

test("a creation without a receipt diff shows the command's addition in Files", () => {
  const named = (name: string, sessionId = "s"): ChatFile => ({
    id: name, name, kind: "file", messageId: "reply", prompt: null, sandbox: { sessionId, name },
  });
  const diff = "@@ -0,0 +1,2 @@\n+First\n+Tail";
  const files = [named("listed"), named("notes", "other"), named("notes"), named("back")];
  const edits = [
    { path: "notes", net: { status: "added", diff } },
    { path: "back", net: { status: "unchanged", diff: "" } },
  ] as EditedFile[];
  assert.deepEqual(withNetEdits(files, edits, () => "s").map((file) => file.edits), [undefined, undefined, [diff], []]);
});

test("the summary's chat changes leave out files that are back where they started", () => {
  assert.match(readSrc("features/chat/components/chat-summary.tsx"), /const edits = stillChanged\(useChatEdits\(\)\);/);
});

test("Activity sections move only when their order changes, never by a transform that can stay (#29547)", async () => {
  const { createStore } = await import("zustand/vanilla");
  const { loadWithStubs } = await import("./helpers/module-stubs.ts");
  const store = createStore(() => ({ order: ["changes", "tasks"] }));
  const refs: { current: unknown }[] = [];
  let slot = 0;
  let reduced = false;
  let subscribed = false;
  let layoutEffect = () => undefined as unknown;
  const { holdGlides, useSectionGlide } = loadWithStubs<{ holdGlides: () => void; useSectionGlide: (group: object, order: string[]) => void }>(
    new URL("../src/features/chat/hooks/use-section-glide.ts", import.meta.url),
    {
      react: {
        useEffect: (run: () => unknown) => !subscribed && ((subscribed = true), run()),
        useLayoutEffect: (run: () => unknown) => (layoutEffect = run),
        useRef: (initial: unknown) => (refs[slot++] ??= { current: initial }),
      },
      "motion/react": { useReducedMotionConfig: () => reduced },
      "../stores/summary-order-store": { useSummaryOrder: store },
    },
  );
  const glides: [string, string][] = [];
  const running = new Map<string, { startTime: number | null; playState: string }>();
  const section = (id: string, top: number) => ({
    id, top, lifted: false,
    hasAttribute() { return this.lifted; },
    getBoundingClientRect() { return { top: this.top }; },
    animate([from]: [{ transform: string }]) {
      glides.push([id, from.transform]);
      const glide = { startTime: 5 as number | null, get playState() { return this.startTime === null ? "idle" : "running"; }, cancel() { this.startTime = null; } };
      running.set(id, glide);
      return glide;
    },
  });
  const [changes, tasks] = [section("changes", 0), section("tasks", 84)];
  const group = { current: { querySelectorAll: () => [changes, tasks] } };
  const draw = async () => {
    slot = 0;
    useSectionGlide(group, store.getState().order);
    layoutEffect();
    await Promise.resolve();
  };
  await draw();
  tasks.top = 148;
  await draw();
  assert.deepEqual(glides, [], "a new row moves the sections below at once");

  const swap = async () => {
    store.setState({ order: [...store.getState().order].reverse() });
    [changes.top, tasks.top] = [tasks.top, changes.top];
    await draw();
  };
  await swap();
  assert.deepEqual(glides.splice(0), [["changes", "translateY(-148px)"], ["tasks", "translateY(148px)"]]);
  await draw();
  assert.deepEqual(glides, [], "drawing again repeats nothing");
  const states = () => ["changes", "tasks"].map((id) => running.get(id)?.playState);
  holdGlides();
  holdGlides();
  assert.deepEqual(states(), ["idle", "idle"], "Motion measures the places without a glide");
  await Promise.resolve();
  assert.deepEqual([...running.values()].map((glide) => glide.startTime), [5, 5], "and the glides go on where they were");
  changes.lifted = true;
  holdGlides();
  await Promise.resolve();
  assert.deepEqual(states(), ["idle", "running"], "a card picked up in its glide follows the pointer");
  await swap();
  assert.deepEqual(glides.splice(0), [["tasks", "translateY(-148px)"]], "the held card follows the pointer");
  reduced = true;
  await draw();
  await swap();
  assert.deepEqual(glides, []);
  assert.match(readSrc("features/chat/components/chat-summary.tsx"), /layout="position"\s+layoutRoot=\{true\}\s+onBeforeLayoutMeasure=\{holdGlides\}/);
});
