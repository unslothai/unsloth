// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as Replace from "../src/features/audio/replace-text.ts";
import { DESIGN_LINE } from "../src/features/audio/simple/jobs.ts";
import { readLastPrompt, saveLastPrompt } from "../src/lib/last-prompt.ts";
import { audioPage, model } from "./helpers/audio-page.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const undo: (() => void)[] = [];
const { replaceText } = loadWithStubs<typeof Replace>(
  new URL("../src/features/audio/replace-text.ts", import.meta.url),
  {
    "@/lib/toast": {
      toast: (_said: string, { action }: { action: { onClick: () => void } }) =>
        undo.push(action.onClick),
    },
  },
);

const fields = (...now: string[]) => ({
  now,
  put: (...next: string[]) =>
    replaceText(
      ...next.map((text, i) => ({
        before: now[i],
        text,
        put: (words: string) => {
          now[i] = words;
        },
      })),
    ),
});

test("text that is replaced comes back with Undo", () => {
  const music = fields("[Verse]\nMine", "");
  music.put("[Verse]\nTheirs", "Slow cumbia");
  assert.deepEqual(music.now, ["[Verse]\nTheirs", "Slow cumbia"]);
  undo.pop()?.();
  assert.deepEqual(music.now, ["[Verse]\nMine", ""]);
});

test("using a Speech example lets Undo restore the stored script", async () => {
  const page = await audioPage();
  const useExample = () => page.act(() => page.find("SimplePage")[0].props.onUse("Try this."));
  const script = () => [page.find("SpeechBox")[0].props.text, readLastPrompt("audio")];
  await useExample();
  await useExample();
  assert.equal(page.world.actions.length, 0);
  const draft = "First line.\nSecond line.";
  await page.type(draft);
  saveLastPrompt("audio", "Draft from another tab");
  await useExample();
  assert.deepEqual(script(), ["Try this.", "Try this."]);
  const action = page.world.actions.at(-1);
  assert.equal(action?.label, "Undo");
  await page.act(() => action?.onClick());
  assert.deepEqual(script(), [draft, draft]);
});

test("reusing a clip or an example over a draft lets Undo bring the draft back", async () => {
  const page = await audioPage();
  const { world, simple, clones, songs } = page;
  const undo = () => page.act(() => world.actions.pop()?.onClick());
  const step = (id: string, clip: object) =>
    page.act(() => page.find("SimplePage")[0].props.page.steps({}, clip).find((one: { id: string }) => one.id === id).run());
  const use = (text: string) => page.act(() => page.find("SimplePage")[0].props.onUse(text));
  const draft = "Please take your seats.\nWe leave in ten minutes.";

  const cloned = { id: "c", prompt: "Closing time", model: "m", workflow: "clone", duration_s: 4 };
  clones.getState().setText(draft);
  await step("more", cloned);
  assert.deepEqual([clones.getState().text, clones.getState().reference?.id], ["", "c"]);
  await undo();
  assert.deepEqual([clones.getState().text, clones.getState().reference?.id], [draft, "c"]);
  clones.getState().setText("");
  await step("more", cloned);
  assert.equal(world.actions.length, 0);

  simple.getState().setVoice(draft);
  await step("again", { id: "d", prompt: DESIGN_LINE, model: "m", workflow: "speak", settings: { instructions: "An old sailor" } });
  assert.deepEqual([simple.getState().job, simple.getState().voice], ["design", "An old sailor"]);
  await undo();
  assert.equal(simple.getState().voice, draft);
  await use("A young pilot");
  assert.equal(simple.getState().voice, "A young pilot");
  await undo();
  assert.equal(simple.getState().voice, draft);

  songs.getState().patchDraft("sfx", { prompt: draft });
  await step("again", { id: "s", prompt: "Rain", model: "m", workflow: "music", duration_s: 5, settings: { mode: "sfx" } });
  assert.deepEqual([songs.getState().mode, songs.getState().sfx.prompt], ["sfx", "Rain"]);
  await undo();
  assert.equal(songs.getState().sfx.prompt, draft);
});


for (const sameScript of [false, true]) {
  test(`Speech Undo restores a replaced style with ${sameScript ? "the same" : "another"} script`, async () => {
    const id = model("VoxCPM2");
    const page = await audioPage({ here: [id], opened: id });
    const text = "Welcome to the workshop.";
    const style = "Read this in a cheerful, brisk voice.";
    await page.type(text);
    await page.act(() => page.find("ToolOptions")[0].props.onPanel("voice-design", { instructions: style }));
    const saved = () => [readLastPrompt("audio"), readLastPrompt("audio:instructions")];
    assert.deepEqual(saved(), [text, style]);

    const clip = {
      id: "c", workflow: "speak", model: id, prompt: sameScript ? text : "Doors open at eight.",
      settings: { instructions: "Speak slowly." },
    };
    const again = () => page.find("SimplePage")[0].props.page.steps(null, clip)
      .find((one: { id: string }) => one.id === "again").run();
    await page.act(again);
    assert.deepEqual(saved(), [clip.prompt, clip.settings.instructions]);
    assert.deepEqual(page.world.actions.map((action) => action.label), ["Undo"]);
    await page.act(() => page.world.actions.pop()?.onClick());
    assert.deepEqual(saved(), [text, style]);
    await page.press();
    await page.settle();
    const made = page.world.made.at(-1)!;
    assert.deepEqual([made.text, made.style], [text, style]);
  });
}

test("Speech Undo brings back the script and voice, also after more typing", async () => {
  const id = model("Supertonic-3");
  const page = await audioPage({ here: [id], opened: id });
  await page.type("Original script.");
  const key = `${id}:speak:speak-voice`;
  const prior = { source: "builtin", voiceId: null, builtin: "M1" };
  await page.act(() => page.clones.getState().setToolValue(key, prior));
  const voice = () => page.clones.getState().toolValues[key];
  const clip = {
    id: "c", workflow: "speak", model: id, prompt: "Doors open at eight.",
    settings: { options: { voice: "F1" } },
  };
  const again = () => page.act(() => page.find("SimplePage")[0].props.page.steps(null, clip)
    .find((one: { id: string }) => one.id === "again").run());
  await again();
  assert.equal(voice().builtin, "F1");
  await page.act(() => page.world.actions.pop()?.onClick());
  assert.deepEqual(voice(), prior);
  await again();
  await page.type("Newer words.");
  await page.act(() => page.clones.getState().setToolValue(key, prior));
  await page.act(() => page.world.actions.pop()?.onClick());
  assert.deepEqual([readLastPrompt("audio"), voice()], ["Original script.", prior]);
});

test("Speech Undo is offered when only the voice was replaced, and brings the language back", async () => {
  const id = model("Supertonic-3");
  const page = await audioPage({ here: [id], opened: id });
  await page.type("Doors open at eight.");
  const values = () => page.clones.getState().toolValues;
  const [voice, language] = [`${id}:speak:speak-voice`, `${id}:speak:supertonic-language`];
  const prior = { source: "builtin", voiceId: null, builtin: "M1" };
  await page.act(() => page.clones.getState().setToolValue(voice, prior));
  await page.act(() => page.clones.getState().setToolValue(language, "de"));
  const again = (builtin: string) => page.act(() => page.find("SimplePage")[0].props.page.steps(null, {
    id: "c", workflow: "speak", model: id, prompt: "Doors open at eight.", settings: { language: "en", options: { voice: builtin } },
  }).find((one: { id: string }) => one.id === "again").run());
  await again("M1");
  assert.equal(page.world.actions.length, 0);
  await page.act(() => page.clones.getState().setToolValue(language, "de"));
  await again("F1");
  assert.deepEqual([(values()[voice] as typeof prior).builtin, values()[language]], ["F1", "en"]);
  await page.act(() => page.world.actions.pop()?.onClick());
  assert.deepEqual([values()[voice], values()[language]], [prior, "de"]);
});

test("Use again from Create a voice speaks with the open model and lets Undo bring the style back", async () => {
  const [open, other] = [model("VoxCPM2"), model("PocketTTS")];
  const page = await audioPage({ here: [open, other], opened: open });
  await page.type("Original script.");
  await page.act(() => page.find("ToolOptions")[0].props.onPanel("voice-design", { instructions: "Read warmly." }));
  page.simple.getState().setModel("speak", { id: other, file: "Q8_0" });
  await page.tool("design");
  assert.equal(page.toolNow(), "design");
  const clip = {
    id: "c", workflow: "speak", model: open, prompt: "Doors open at eight.", settings: { instructions: "Speak slowly." },
  };
  await page.act(() => page.find("SimplePage")[0].props.page.steps(null, clip)
    .find((one: { id: string }) => one.id === "again").run());
  assert.equal(page.toolNow(), "speak");
  assert.equal(page.simple.getState().models.design, undefined);
  await page.press();
  await page.settle();
  assert.deepEqual(page.world.loads.map(({ id }) => id), []);
  const made = page.world.made.at(-1)!;
  assert.deepEqual([made.model, made.text, made.style], [open, clip.prompt, "Speak slowly."]);
  await page.act(() => page.world.actions.pop()?.onClick());
  assert.deepEqual([readLastPrompt("audio"), readLastPrompt("audio:instructions")], ["Original script.", "Read warmly."]);
});

test("Speech Undo brings back the language typed beside the style", async () => {
  const id = model("VoxCPM2");
  const page = await audioPage({ here: [id], opened: id });
  const options = () => page.find("ToolOptions")[0].props;
  const mine = { instructions: "Read warmly.", language: "German" };
  await page.type("Guten Morgen.");
  await page.act(() => options().onPanel("voice-design", mine));
  const again = () => page.act(() => page.find("SimplePage")[0].props.page.steps(null, {
    id: "c", workflow: "speak", model: id, prompt: "Doors open at eight.", settings: { instructions: "Speak slowly.", language: "English" },
  }).find((one: { id: string }) => one.id === "again").run());
  const undoIt = () => page.act(() => page.world.actions.pop()?.onClick());
  await again();
  assert.equal(options().panelValues["voice-design"].language, "English");
  await undoIt();
  assert.deepEqual(options().panelValues["voice-design"], mine);
  await again();
  await page.act(() => options().onPanel("voice-design", { language: "French" }));
  await undoIt();
  assert.equal(options().panelValues["voice-design"].language, "French");
});

test("reusing a clip of the open model drops an earlier clip that waits for its model", async () => {
  const [open, other] = [model("VoxCPM2"), model("PocketTTS")];
  const page = await audioPage({ here: [open, other], opened: open, curated: true });
  const again = (id: string, prompt: string, instructions: string) => page.act(() =>
    page.find("SimplePage")[0].props.page.steps(null, { id: prompt, workflow: "speak", model: id, prompt, settings: { instructions } })
      .find((one: { id: string }) => one.id === "again").run());
  let found = () => {};
  page.world.lookup = new Promise<void>((done) => (found = done));
  await again(other, "Earlier clip.", "Shout.");
  await page.act(() => page.world.actions.find(({ label }) => label === "Load it")!.onClick());
  await again(open, "Doors open at eight.", "Speak slowly.");
  await page.pick(other);
  found();
  await page.settle();
  await page.act(() => page.world.loads.at(-1)!.finish());
  assert.equal(page.world.open, other);
  assert.deepEqual([readLastPrompt("audio"), readLastPrompt("audio:instructions")], ["Doors open at eight.", "Speak slowly."]);
});

for (const from of ["clone", "music"] as const) {
  test(`Use again on a Speech clip from ${from} brings back style and script on Undo`, async () => {
    const id = model("VoxCPM2");
    const page = await audioPage({ here: [id], opened: id });
    await page.type("Original script.");
    await page.act(() => page.find("ToolOptions")[0].props.onPanel("voice-design", { instructions: "Read warmly." }));
    await page.tool(from);
    if (from === "music") await page.describe("Keep this song idea.");
    const clip = {
      id: "c", workflow: "speak", model: id, prompt: "Doors open at eight.",
      settings: { instructions: "Speak slowly." },
    };
    await page.act(() => page.find("SimplePage")[0].props.page.steps(null, clip)
      .find((one: { id: string }) => one.id === "again").run());
    assert.equal(page.toolNow(), "speak");
    assert.deepEqual([readLastPrompt("audio"), readLastPrompt("audio:instructions")], [clip.prompt, "Speak slowly."]);
    await page.act(() => page.world.actions.pop()?.onClick());
    assert.deepEqual([readLastPrompt("audio"), readLastPrompt("audio:instructions")], ["Original script.", "Read warmly."]);
    if (from === "music") assert.equal(readLastPrompt("audio:music:instructions"), "Keep this song idea.");
  });
}

test("voice-only Undo restores the voice without overwriting later edits to an unchanged script", async () => {
  const id = model("Supertonic-3");
  const page = await audioPage({ here: [id], opened: id });
  await page.type("Doors open at eight.");
  const key = `${id}:speak:speak-voice`;
  const prior = { source: "builtin", voiceId: null, builtin: "M1" };
  await page.act(() => page.clones.getState().setToolValue(key, prior));
  await page.act(() => page.find("SimplePage")[0].props.page.steps(null, {
    id: "c", workflow: "speak", model: id, prompt: "Doors open at eight.",
    settings: { options: { voice: "F1" } },
  }).find((one: { id: string }) => one.id === "again").run());
  assert.equal(page.world.notes.at(-1), "The voice was replaced");
  await page.type("Doors open at nine.");
  await page.act(() => page.world.actions.pop()?.onClick());
  assert.deepEqual([readLastPrompt("audio"), page.clones.getState().toolValues[key]], ["Doors open at nine.", prior]);
});

test("reusing a Create a voice clip drops an earlier clip waiting for its model, and seed-only Load it keeps the style", async () => {
  const [open, other] = [model("VoxCPM2"), model("PocketTTS")];
  const page = await audioPage({ here: [open, other], opened: open, curated: true });
  const again = (clip: object) => page.act(() =>
    page.find("SimplePage")[0].props.page.steps(null, clip)
      .find((one: { id: string }) => one.id === "again").run());
  await page.act(() => page.find("ToolOptions")[0].props.onPanel("voice-design", { instructions: "Read warmly." }));
  await again({ id: "seed-only", workflow: "speak", model: other, prompt: "Seed only.", settings: { seed: 42 } });
  await page.act(() => page.world.actions.find(({ label }) => label === "Load it")!.onClick());
  await page.act(() => page.world.loads.at(-1)!.finish());
  assert.equal(readLastPrompt("audio:instructions"), "Read warmly.");

  let found = () => {};
  page.world.lookup = new Promise<void>((done) => (found = done));
  await again({ id: "wait", workflow: "speak", model: open, prompt: "Earlier clip.", settings: { instructions: "Shout." } });
  await page.act(() => page.world.actions.find(({ label }) => label === "Load it")!.onClick());
  await again({ id: "design", workflow: "speak", model: other, prompt: DESIGN_LINE, settings: { instructions: "Warm sailor." } });
  await page.pick(open);
  found();
  await page.settle();
  await page.act(() => page.world.loads.at(-1)!.finish());
  assert.equal(readLastPrompt("audio:instructions"), "Read warmly.");
});
