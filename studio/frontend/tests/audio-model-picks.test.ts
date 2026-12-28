// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { audioPage, model } from "./helpers/audio-page.ts";
import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();

const POCKET = model("PocketTTS");
const KOKORO = model("Kokoro-82M");
const VOX = model("VoxCPM2");
const ACE = model("ACE-Step1.5");
const STABLE = model("Stable-Audio-3-Small-Music");
const SFX = model("Stable-Audio-3-Small-SFX");
const HEART = model("HeartMuLa");

type Page = Awaited<ReturnType<typeof audioPage>>;
const opened = async (page: Page, id: string) => {
  const load = page.world.loads.at(-1);
  assert.equal(load?.id, id);
  await page.act(() => load?.finish());
};
const useAgain = (page: Page, clip: object) => {
  const { steps } = page.find("SimplePage")[0].props.page;
  return page.act(() => steps(null, { id: "c", workflow: "speak", model: POCKET, settings: {}, ...clip }).find(({ id }: { id: string }) => id === "again").run());
};
const made = (page: Page) => page.world.made.map((one) => [one.tool, one.model, one.text]);
const song = (durationS: number) => ({ kind: "clip", id: "c", name: "Song", durationS, transcript: null, language: null });

test("pressing with a model that is here opens it and then makes the clip", async () => {
  const page = await audioPage({ here: [POCKET] });
  await page.type("Hello");
  await page.press();
  assert.equal(page.waits(), true);
  await opened(page, POCKET);
  assert.deepEqual(made(page), [["speak", POCKET, "Hello"]]);
});

test("pressing while the picked model downloads waits for it", async () => {
  const page = await audioPage({ here: [POCKET], opened: POCKET });
  await page.type("Hello");
  await page.pick(VOX);
  assert.equal(page.picker(), VOX);
  await page.press();
  assert.deepEqual(made(page), []);
  assert.equal(page.waits(), true);
  await page.act(() => page.world.download?.finish());
  await opened(page, VOX);
  assert.deepEqual(made(page), [["speak", VOX, "Hello"]]);
});

test("picking the open model again gives up that wait and uses it at once", async () => {
  const page = await audioPage({ here: [POCKET], opened: POCKET });
  await page.type("Hello");
  await page.pick(VOX);
  await page.press();
  await page.pick(POCKET);
  assert.deepEqual(made(page), [["speak", POCKET, "Hello"]]);
  assert.equal(page.world.loads.length, 0);
  assert.equal(page.picker(), POCKET);
  assert.equal(page.getting(), null);
});

test("another tool can be looked at while a model opens, and the clip waits for the way back", async () => {
  const page = await audioPage({ here: [POCKET] });
  await page.type("Hello");
  await page.press();
  await page.tool("music");
  assert.equal(page.toolNow(), "music");
  assert.equal(page.getting(), null);
  await opened(page, POCKET);
  assert.equal(page.toolNow(), "music");
  assert.deepEqual(made(page), []);
  await page.tool("speak");
  assert.deepEqual(made(page), [["speak", POCKET, "Hello"]]);
  assert.equal(page.world.loads.length, 1);
});

test("Transcribe still waits for a model that is being opened", async () => {
  const page = await audioPage({ here: [POCKET] });
  await page.type("Hello");
  await page.press();
  await page.tool("transcribe");
  assert.equal(page.toolNow(), "speak");
  await opened(page, POCKET);
  assert.deepEqual(made(page), [["speak", POCKET, "Hello"]]);
});

test("each tool gets its own model and its own words when both were pressed", async () => {
  const page = await audioPage({ here: [POCKET, STABLE] });
  await page.type("Hello");
  await page.press();
  await page.tool("music");
  await page.describe("Slow piano");
  await page.press();
  assert.match(page.getting()?.line ?? "", /other model/);
  await opened(page, POCKET);
  assert.deepEqual(made(page), []);
  await opened(page, STABLE);
  assert.deepEqual(made(page), [["music", STABLE, "Slow piano"]]);
  await page.tool("speak");
  await opened(page, POCKET);
  assert.deepEqual(made(page).at(-1), ["speak", POCKET, "Hello"]);
});

test("a picked model is still the choice after a look at another tool while it downloads", async () => {
  const page = await audioPage({ here: [POCKET] });
  await page.type("Hello");
  await page.pick(VOX);
  await page.press();
  await page.tool("music");
  await page.act(() => page.world.download?.finish());
  assert.equal(page.world.loads.length, 0, "it does not take the slot from the tool on screen");
  await page.tool("speak");
  await opened(page, VOX);
  assert.deepEqual(made(page), [["speak", VOX, "Hello"]]);
});

test("back before the download ends it still opens and runs", async () => {
  const page = await audioPage({ here: [POCKET] });
  await page.type("Hello");
  await page.pick(VOX);
  await page.press();
  await page.tool("music");
  await page.tool("speak");
  assert.equal(page.getting()?.id, VOX);
  await page.act(() => page.world.download?.finish());
  await opened(page, VOX);
  assert.deepEqual(made(page), [["speak", VOX, "Hello"]]);
});

test("a stopped download gives the tool back its last model", async () => {
  const page = await audioPage({ here: [POCKET], opened: POCKET });
  await page.type("Hello");
  await page.pick(VOX);
  await page.stop();
  assert.equal(page.picker(), POCKET);
  await page.press();
  assert.deepEqual(made(page), [["speak", POCKET, "Hello"]]);
});

test("a model that does not open is said in the tool that asked for it", async () => {
  const page = await audioPage({ here: [POCKET] });
  await page.type("Hello");
  await page.press();
  await page.tool("music");
  await page.act(() => page.world.loads[0].fail("Out of memory"));
  assert.equal(page.asked(), null);
  await page.tool("speak");
  assert.equal(page.asked().why, "Out of memory");
  await page.get();
  await opened(page, POCKET);
  assert.deepEqual(made(page), [["speak", POCKET, "Hello"]]);
});

test("a pick in one tool leaves the other tool's opening for later", async () => {
  const page = await audioPage({ here: [POCKET, STABLE] });
  await page.type("Hello");
  await page.press();
  await page.tool("music");
  await page.pick(STABLE);
  await opened(page, STABLE);
  assert.equal(page.simple.getState().models.music.id, STABLE);
  assert.equal(page.simple.getState().models.speak, undefined);
  await page.tool("speak");
  await opened(page, POCKET);
  assert.deepEqual(made(page), [["speak", POCKET, "Hello"]]);
});

test("a look at the chat while a model opens is no failure", async () => {
  const page = await audioPage({ here: [POCKET] });
  await page.type("Hello");
  await page.press();
  await page.go(false);
  await page.go(true);
  assert.equal(page.asked(), null);
  assert.equal(page.world.loads.length, 2);
  await opened(page, POCKET);
  assert.deepEqual(made(page), [["speak", POCKET, "Hello"]]);
});

test("a ready-made voice speaks with the model that has it", async () => {
  const page = await audioPage({ here: [POCKET, KOKORO], opened: POCKET });
  page.simple.getState().setModel("speak", { id: KOKORO, file: null, as: KOKORO });
  await page.type("Hello");
  assert.equal(page.picker(), KOKORO);
  await page.tool("voices");
  await page.act(() => page.voices().onUse({ option: "anna", name: "Anna", tags: [] }));
  assert.equal(page.picker(), POCKET);
  await page.press();
  assert.equal(page.world.made[0].model, POCKET);
  assert.equal(page.world.made[0].options.voice, "anna");
});

test("a clip used again speaks with the open model it was made with", async () => {
  const page = await audioPage({ here: [POCKET, KOKORO], opened: POCKET });
  page.simple.getState().setModel("speak", { id: KOKORO, file: null, as: KOKORO });
  await page.settle();
  assert.equal(page.picker(), KOKORO);
  await useAgain(page, { prompt: "Hello" });
  assert.equal(page.picker(), POCKET);
  await page.press();
  assert.deepEqual(made(page), [["speak", POCKET, "Hello"]]);
});

test("a voice chosen while its model downloads is the one it speaks in", async () => {
  const page = await audioPage({ here: [POCKET], opened: POCKET });
  await page.type("Hello");
  await page.pick(VOX);
  await page.act(() => page.voice().list.props.children[0].props.onPick({ saved: { id: "mine" } }));
  assert.equal(page.voice().name, "Anna");
  await page.press();
  await page.act(() => page.world.download?.finish());
  await opened(page, VOX);
  assert.deepEqual([page.world.made[0].model, page.world.made[0].voice], [VOX, "mine"]);
});

test("a model that is not open can go back to its own voice", async () => {
  const page = await audioPage({ here: [VOX] });
  page.simple.getState().setModel("speak", { id: VOX, file: null });
  page.clones.getState().setToolValue(`${VOX}:speak:speak-voice`, { source: "saved", voiceId: "mine", builtin: null });
  await page.settle();
  assert.equal(page.voice().name, "Anna");
  await page.act(() => page.voice().list.props.children[0].props.onPick(null));
  assert.equal(page.voice().name, null);
});

test("the settings before a model opens are those of the picked one", async () => {
  const page = await audioPage();
  await page.pick(VOX);
  assert.equal(page.settings(), VOX);
});

test("a song is changed by a model that can, whatever is open", async () => {
  for (const id of [HEART, SFX]) {
    const page = await audioPage({ here: [id], opened: id });
    page.songs.getState().pushClipToEdit(song(60), "extend");
    page.songs.getState().patchDraft("edit", { prompt: "Go on" });
    await page.tool("music");
    page.songs.getState().setMode("edit");
    await page.settle();
    await page.press();
    assert.deepEqual(made(page), []);
    assert.equal(page.asked()?.name, "ACE-Step1.5");
  }
});

test("a longer song asks for the model that makes songs longer or takes one that long", async () => {
  for (const [action, seconds] of [["extend", 60], ["cover", 200]] as const) {
    const page = await audioPage({ here: [STABLE, ACE], opened: STABLE });
    await page.tool("music");
    page.songs.getState().pushClipToEdit(song(seconds), action);
    page.songs.getState().patchDraft("edit", { prompt: "Go on" });
    await page.settle();
    assert.equal(page.songs.getState().edit.action, action);
    await page.press();
    await opened(page, ACE);
    assert.equal(page.world.made[0].model, ACE);
    assert.equal(page.world.made[0].options.edit.action, action);
  }
});

test("a song keeps its change under the name the open model has for it", async () => {
  const page = await audioPage({ here: [STABLE], opened: STABLE });
  await page.tool("music");
  page.songs.getState().pushClipToEdit(song(60), "cover");
  page.songs.getState().patchDraft("edit", { prompt: "As a waltz" });
  await page.settle();
  const { music } = page.find("MusicBox")[0].props;
  assert.deepEqual(music.rule.actions, ["inpaint", "restyle"]);
  const changes: unknown[] = [];
  const { SongChange } = loadWithStubs<{ SongChange: (props: object) => unknown }>(
    new URL("../src/features/audio/simple/song-change.tsx", import.meta.url),
    {
      react,
      "react/jsx-runtime": jsxRuntime,
      "@/features/create": { PanelSlider: "PanelSlider" },
      "../music/music-edit-rules": await import("../src/features/audio/music/music-edit-rules.ts"),
      "./box": { WriteField: "WriteField" },
      "./look": { Pick: "Pick" },
      "./parts-pick": { PartsPick: "PartsPick" },
      "./source-box": { SourceBox: "SourceBox" },
    },
  );
  await open(SongChange, () => ({ rule: music.rule, draft: music.edit, onChange: (change: unknown) => changes.push(change) })).settle();
  assert.deepEqual(changes[0], { action: "restyle" });
});

const FAST = model("Qwen3-ASR-0.6B");
const BEST = model("Cohere-Transcribe-2");
const WHO = model("MOSS-Transcribe-Diarize");
/** Transcribe with a recording in it, a model that is here, and another one being fetched. */
async function fetching(ask: boolean) {
  const page = await audioPage();
  const { listening } = page.world;
  listening.here.add(FAST);
  page.heard.setState({ source: { kind: "input", id: "talk", name: "Talk", durationS: 5 } });
  await page.tool("transcribe");
  await page.pick(BEST);
  assert.equal(page.getting()?.id, BEST);
  if (ask) await page.press();
  const arrive = () => page.act(() => {
    listening.here.add(BEST);
    listening.fetching = null;
  });
  return { page, listening, arrive };
}

test("a listening model picked before a look at another tool is the one that writes it down", async () => {
  for (const during of [true, false]) {
    const { page, arrive } = await fetching(true);
    await page.tool("music");
    if (during) await page.tool("transcribe");
    assert.deepEqual(made(page), []);
    await arrive();
    await page.tool("transcribe");
    assert.deepEqual(made(page), [["transcribe", BEST, "Talk"]]);
    assert.equal(page.picker(), BEST);
  }
});

test("a look at the chat keeps the listening model that was picked", async () => {
  const { page, arrive } = await fetching(true);
  await page.go(false);
  await arrive();
  await page.go(true);
  await page.settle();
  assert.deepEqual(made(page), [["transcribe", BEST, "Talk"]]);
});

test("the listening model that is open does not take the place of the one being fetched", async () => {
  const { page, listening, arrive } = await fetching(true);
  listening.open = FAST;
  await page.go(false);
  await page.go(true);
  assert.deepEqual(made(page), []);
  await arrive();
  await page.settle();
  assert.deepEqual(made(page), [["transcribe", BEST, "Talk"]]);
});

test("the last listening model picked is the one that comes", async () => {
  const { page, listening } = await fetching(false);
  await page.pick(WHO);
  await page.settle();
  assert.equal(listening.fetching, WHO);
  assert.equal(page.getting()?.id, WHO);
  await page.pick(FAST);
  await page.press();
  assert.deepEqual(made(page), [["transcribe", FAST, "Talk"]]);
});

test("a stopped download gives Transcribe back its last model", async () => {
  const { page } = await fetching(false);
  await page.stop();
  await page.settle();
  await page.press();
  assert.deepEqual(made(page), [["transcribe", FAST, "Talk"]]);
});

test("a download outlives a few reads that fail, and one that is lost can be tried again", async () => {
  const { page, listening, arrive } = await fetching(true);
  listening.broken = 3;
  await page.settle();
  assert.equal(page.getting()?.id, BEST);
  listening.fetching = null;
  listening.error = "The disk is full";
  await page.settle();
  assert.equal(page.asked()?.why, "The disk is full");
  await page.get();
  assert.equal(page.getting()?.id, BEST);
  await arrive();
  assert.deepEqual(made(page), [["transcribe", BEST, "Talk"]]);
});

test("a provider picked last is not undone by a model picked before it", async () => {
  const page = await audioPage();
  page.world.listening.here.add(FAST).add(BEST);
  page.heard.setState({ source: { kind: "input", id: "talk", name: "Talk", durationS: 5 } });
  await page.tool("transcribe");
  page.world.hold = true;
  await page.press();
  await page.pick(BEST);
  await page.pick("external::p::whisper-1", { source: "external" });
  await page.act(() => page.world.release());
  assert.equal(page.picker(), "external::p::whisper-1");
  assert.equal(page.heard.getState().connectionModel, "external::p::whisper-1");
});

test("a provider picked while a model downloads speaks at once", async () => {
  const page = await audioPage({ here: [POCKET], opened: POCKET });
  await page.type("Hello");
  await page.pick(VOX);
  await page.pick("external::p::tts-1", { source: "external" });
  assert.equal(page.getting(), null);
  assert.equal(page.waits(), false);
  await page.act(() => page.world.download?.finish());
  assert.equal(page.world.loads.length, 0);
  assert.equal(page.picker(), "external::p::tts-1");
});

test("a provider's voice is left behind where the next model has no such voice", async () => {
  const page = await audioPage();
  await page.pick("external::p::gpt-4o-mini-tts", { source: "external" });
  await page.act(() => page.voice().list.props.setVoice("verse"));
  assert.equal(page.voice().name, "verse");
  await page.pick("external::p::tts-1", { source: "external" });
  assert.equal(page.voice().name, "alloy");
});

test("a model picked while a clip is made is still the choice after a look at another tool", async () => {
  const page = await audioPage({ here: [POCKET, KOKORO], opened: POCKET });
  await page.type("Hello");
  page.world.hold = true;
  await page.press();
  await page.pick(KOKORO);
  await page.tool("music");
  await page.act(() => { page.world.hold = false; page.world.release(); });
  assert.equal(page.world.loads.length, 0);
  await page.tool("speak");
  assert.equal(page.picker(), KOKORO);
  await page.type("Hello again");
  await page.press();
  await opened(page, KOKORO);
  assert.deepEqual(made(page).map(([, by]) => by), [POCKET, KOKORO]);
});

test("the style set before a model opens is the one it speaks in", async () => {
  const page = await audioPage({ here: [VOX], ahead: true });
  await page.type("Hello");
  const options = () => page.find("ToolOptions")[0].props;
  assert.ok("voice-design" in options().panelValues);
  await page.act(() => options().onPanel("voice-design", { instructions: "Calm" }));
  assert.equal(options().panelValues["voice-design"].instructions, "Calm");
  await page.press();
  await opened(page, VOX);
  assert.equal(page.world.made[0].style, "Calm");
});

test("a model opened from a link belongs to the tool it opens in", async () => {
  const page = await audioPage({ here: [POCKET, STABLE] });
  await page.tool("music");
  await page.pick(ACE);
  await page.stop();
  const follow = () => page.act(() => { page.world.address = { workflow: "speak", model: POCKET, quant: "PocketTTS-GGUF/q8_0.gguf", loadId: POCKET }; });
  await follow();
  assert.equal(page.toolNow(), "speak");
  await page.act(() => page.world.loads[0].fail("Out of memory"));
  assert.equal(page.asked()?.why, "Out of memory");
  await page.get();
  await opened(page, POCKET);
  const { models } = page.simple.getState();
  assert.equal(models.speak.id, POCKET);
  assert.equal(models.music, undefined);
  await page.tool("music");
  assert.equal(page.picker(), STABLE);
});

test("nothing is made with the old model when the download of the picked one stops", async () => {
  const page = await audioPage({ here: [POCKET], opened: POCKET });
  await page.type("Hello");
  await page.pick(VOX);
  await page.press();
  await page.act(() => page.world.download?.cancel());
  assert.deepEqual(made(page), []);
  assert.equal(page.waits(), false);

  const { page: listener, listening } = await fetching(true);
  await listener.act(() => Object.assign(listening, { fetching: null, cancelled: BEST }));
  await listener.settle();
  assert.deepEqual(made(listener), []);
  assert.equal(listener.waits(), false);
});

test("a listening model that is lost after a look at the chat says so", async () => {
  const { page, listening } = await fetching(true);
  await page.go(false);
  await page.go(true);
  await page.act(() => Object.assign(listening, { fetching: null, error: "The disk is full" }));
  await page.settle();
  assert.deepEqual(made(page), []);
  assert.equal(page.asked()?.why, "The disk is full");
});

test("a model being fetched is still the choice once another tool picked one", async () => {
  const page = await audioPage({ here: [POCKET, STABLE], opened: POCKET });
  await page.type("Hello");
  await page.pick(VOX);
  await page.press();
  await page.tool("music");
  await page.pick(STABLE);
  await opened(page, STABLE);
  await page.tool("speak");
  assert.ok(!page.world.loads.some(({ id }) => id === POCKET));
  assert.equal(page.asked()?.name, "VoxCPM2");
  assert.deepEqual(made(page), []);
});

test("a clip used again speaks with its own model, not with a provider", async () => {
  const page = await audioPage({ here: [POCKET], opened: POCKET });
  await page.pick("external::p::tts-1", { source: "external" });
  await useAgain(page, { prompt: "Hello", settings: { options: { voice: "anna" } } });
  await page.press();
  assert.deepEqual(made(page), [["speak", POCKET, "Hello"]]);
  assert.equal(page.world.made[0].options.voice, "anna");
});

test("a slow look at a model's files does not undo a newer choice", async () => {
  for (const next of [KOKORO, "external::p::tts-1"]) {
    const page = await audioPage({ here: [POCKET, KOKORO] });
    await page.type("Hello");
    let answer = () => {};
    page.world.lookup = new Promise((done) => (answer = done));
    await page.press();
    assert.equal(page.getting()?.id, POCKET);
    await page.pick(next, next === KOKORO ? {} : { source: "external" });
    await page.act(() => answer());
    assert.ok(!page.world.loads.some(({ id }) => id === POCKET), next);
    assert.equal(page.picker(), next);
  }
});

test("a press is over once a clip is used again, and the old model does not stand in for one that failed", async () => {
  const page = await audioPage({ here: [POCKET, KOKORO], opened: POCKET });
  await page.type("Hello");
  await page.pick(VOX);
  await page.press();
  await useAgain(page, { prompt: "Old words" });
  assert.deepEqual(made(page), []);

  await page.pick(KOKORO);
  await page.act(() => page.world.loads.at(-1)?.fail("Out of memory"));
  assert.equal(page.asked()?.why, "Out of memory");
  await page.press();
  assert.deepEqual(made(page), []);
});

test("a story opens in Create with its own words, and a late Undo there leaves the lyrics alone", async () => {
  const page = await audioPage({ here: [POCKET], opened: POCKET });
  await page.type("Once upon a time.");
  await page.tool("music");
  await page.act(() => page.world.openStory("story"));
  assert.equal(page.toolNow(), "speak");
  const stage = () => page.find("StoryStage")[0]?.props;
  assert.equal(stage().text, "Once upon a time.");
  const undo = stage().onText;
  await page.act(() => stage().onClose());
  await page.tool("music");
  await page.act(() => undo("The story before."));
  await page.act(() => page.world.openStory("story"));
  assert.equal(stage().text, "The story before.");
});

test("the open model does not stand in for a picked one once another tool downloads its own", async () => {
  const page = await audioPage({ here: [POCKET], opened: POCKET });
  await page.type("Hello");
  await page.pick(VOX);
  await page.press();
  await page.tool("music");
  await page.pick(ACE);
  await page.tool("speak");
  assert.deepEqual(made(page), []);
  assert.equal(page.picker(), VOX);
  await page.act(() => page.world.download?.finish());
  assert.equal(page.asked()?.name, "VoxCPM2");
  await page.get();
  await page.act(() => page.world.download?.finish());
  await page.act(() => page.world.loads.at(-1)?.finish());
  assert.deepEqual(made(page), [["speak", VOX, "Hello"]]);
});

test("a press waits on when another listening model is picked while one opens", async () => {
  const page = await audioPage();
  const { listening } = page.world;
  listening.here.add(FAST).add(BEST).add(WHO);
  page.heard.setState({ source: { kind: "input", id: "talk", name: "Talk", durationS: 5 } });
  await page.tool("transcribe");
  Object.assign(listening, { opening: new Promise(() => {}) });
  await page.pick(BEST);
  await page.press();
  assert.equal(page.waits(), true);
  Object.assign(listening, { opening: null });
  await page.pick(WHO);
  await page.settle();
  assert.deepEqual(made(page), [["transcribe", WHO, "Talk"]]);
});

test("a model that was asked for is fetched although the page was left at once", async () => {
  for (const leave of [(page: Page) => page.go(false), (page: Page) => page.tool("music")]) {
    const page = await audioPage();
    await page.type("Hello");
    await page.press();
    let answer = () => {};
    page.world.lookup = new Promise((done) => (answer = done));
    await page.get();
    await leave(page);
    await page.act(() => answer());
    assert.deepEqual(page.world.download?.ids, [POCKET]);
    await page.go(true);
    await page.tool("speak");
    await page.act(() => page.world.download?.finish());
    await page.act(() => page.world.loads.at(-1)?.finish());
    assert.deepEqual(made(page), [["speak", POCKET, "Hello"]]);
  }
});

test("a press is over once a clip of another model is used again", async () => {
  const page = await audioPage({ here: [POCKET, KOKORO], opened: POCKET });
  await page.type("Hello");
  await page.pick(VOX);
  await page.press();
  const { steps } = page.find("SimplePage")[0].props.page;
  await page.act(() => steps(null, { id: "c", workflow: "speak", model: KOKORO, settings: {}, prompt: "Old words" }).find(({ id }: { id: string }) => id === "again").run());
  assert.equal(page.waits(), false);
  await page.act(() => page.world.download?.finish());
  await page.act(() => page.world.loads.at(-1)?.finish());
  assert.deepEqual(made(page), []);
});

test("another model waits for the line a story is reading, and the story keeps it", async () => {
  const page = await audioPage({ here: [POCKET, KOKORO], opened: POCKET });
  const voice = { id: "made:alba", name: "Alba", option: "alba", saved: null };
  const line = (id: string) => ({ id, spans: [id], text: id, spoken: id, speaker: "Iris", voice, gap: 0 });
  page.world.hold = true;
  page.story.readTheStory({ text: "t", kind: "story", model: POCKET, voiceOption: "voice", sayings: [], parts: [{ title: "One", prompt: "p", lines: [line("One."), line("Two.")] }] });
  await page.settle();
  await page.pick(KOKORO);
  assert.equal(page.world.loads.length, 0);
  await page.act(() => page.world.release());
  assert.deepEqual(page.world.loads.map(({ id }) => id), [KOKORO]);
  assert.equal(page.story.useStoryRun.getState().phase, "stopped");
  assert.deepEqual(page.world.made.map(({ text }) => text), ["One."]);
});
