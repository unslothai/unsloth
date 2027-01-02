// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { audioPage, model } from "./helpers/audio-page.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";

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
  await page.type("Next draft");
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

test("switching speech models after Music took over keeps the accepted script", async () => {
  const page = await audioPage({ here: [POCKET, STABLE, KOKORO] });
  await page.type("Submitted");
  await page.press();
  await page.type("Next draft");
  await page.tool("music");
  await page.describe("Piano");
  await page.press();
  await opened(page, POCKET);
  page.world.hold = true;
  await opened(page, STABLE);
  await page.tool("speak");
  await page.pick(KOKORO);
  page.world.hold = false;
  await page.act(page.world.release);
  await opened(page, KOKORO);
  assert.deepEqual(made(page), [["music", STABLE, "Piano"], ["speak", KOKORO, "Submitted"]]);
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

const FAST = model("Qwen3-ASR-0.6B");
const BEST = model("Cohere-Transcribe-2");
const WHO = model("MOSS-Transcribe-Diarize");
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

test("the box under an open story takes its text when the story closes", async () => {
  const page = await audioPage({ here: [POCKET], opened: POCKET });
  const box = () => page.find("SpeechBox")[0].props.text;
  const stage = () => page.find("StoryStage")[0].props;
  await page.type("Once upon");
  await page.act(() => page.world.openStory("story"));
  assert.equal(stage().text, "Once upon");
  for (const text of ["Once upon a", "Once upon a time"]) {
    await page.act(() => stage().onText(text));
    assert.equal(stage().text, text);
    assert.equal(box(), "Once upon");
  }
  await page.act(() => stage().onClose());
  assert.equal(box(), "Once upon a time");
  await page.press();
  assert.deepEqual(made(page), [["speak", POCKET, "Once upon a time"]]);
});

test("Speech reopens on the side used last, also after Voices, a reload on another tool, and the first look at Speak", async () => {
  const page = await audioPage();
  const switchTo = (id: string) => page.act(() => page.find("IntentStrip")[0].props.onPick(id));
  await switchTo("clone");
  for (const away of ["music", "voices"]) {
    await page.tool(away);
    await page.tool("speak");
    assert.equal(page.toolNow(), "clone", away);
  }
  for (const workflow of ["music", "transcribe"]) {
    const reloaded = await audioPage({ address: { workflow }, sides: { speak: "clone" } });
    assert.equal(reloaded.toolNow(), workflow);
    await reloaded.tool("speak");
    assert.equal(reloaded.toolNow(), "clone", workflow);
  }
  const started = await audioPage({ sides: { speak: "clone" } });
  assert.equal(started.simple.getState().sides.speak, "clone");
  await started.tool("speak");
  assert.equal(started.toolNow(), "speak");

  const page2 = await audioPage();
  await page2.act(() => page2.find("IntentStrip")[0].props.onPick("clone"));
  assert.equal(page2.toolNow(), "clone");
  await page2.act(() => page2.find("IntentStrip")[0].props.onPick("story"));
  await page2.act(() => page2.find("StoryStage")[0].props.onClose());
  assert.equal(page2.toolNow(), "clone");
  assert.equal(page2.simple.getState().sides.speak, "clone");
  await page2.tool("music");
  await page2.act(() => page2.find("CreateHeader")[0].props.onHome());
  assert.equal(page2.toolNow(), "music");
  await page2.tool("speak");
  assert.equal(page2.toolNow(), "clone");

  const page3 = await audioPage({ sides: { speak: "clone" } });
  assert.equal(page3.toolNow(), "speak");
  await page3.act(() => page3.find("IntentStrip")[0].props.onPick("story"));
  await page3.act(() => page3.find("StoryStage")[0].props.onClose());
  assert.equal(page3.toolNow(), "speak");
});

test("Speak keeps the submitted script while a model downloads and leaves the next draft intact", async () => {
  const page = await audioPage();
  const first = "Our train leaves at three.";
  const next = "Welcome to the museum.";
  await page.type(first);
  await page.press();
  await page.get();
  await page.type(next);
  await page.act(() => page.world.download?.finish());
  await opened(page, POCKET);
  assert.deepEqual(made(page), [["speak", POCKET, first]]);
  assert.equal(page.find("SpeechBox")[0].props.text, next);
  assert.equal(localStorage.getItem("unsloth_last_prompt:audio"), next);
  await page.press();
  assert.deepEqual(made(page).at(-1), ["speak", POCKET, next]);
});

test("clearing Speech cancels the submitted script even when another draft follows", async () => {
  const page = await audioPage({ here: [POCKET] });
  await page.type("Original");
  await page.press();
  await page.type("");
  assert.equal(page.waits(), false);
  await page.type("Next");
  await opened(page, POCKET);
  assert.deepEqual(made(page), []);
  await page.press();
  assert.deepEqual(made(page), [["speak", POCKET, "Next"]]);
});

test("retrying a failed Speech load uses the script at retry", async () => {
  const page = await audioPage({ here: [POCKET] });
  await page.type("First");
  await page.press();
  await page.act(() => page.world.loads[0].fail("Out of memory"));
  await page.type("Retry");
  await page.get();
  await page.type("Next");
  await opened(page, POCKET);
  assert.deepEqual(made(page), [["speak", POCKET, "Retry"]]);
});

test("pressing Speak again replaces the pending script", async () => {
  const page = await audioPage({ here: [POCKET] });
  await page.type("First");
  await page.press();
  await page.type("Second");
  await page.press();
  await page.type("Third");
  await opened(page, POCKET);
  assert.deepEqual(made(page), [["speak", POCKET, "Second"]]);
});

test("Speech corrected before a model is accepted or chosen is what gets spoken", async () => {
  for (const accept of [(page: Page) => page.get(), (page: Page) => page.pick(KOKORO)]) {
    const page = await audioPage();
    await page.type("The train leeves at three.");
    await page.press();
    await page.type("The train leaves at three.");
    await accept(page);
    await page.type("Next");
    await page.act(() => page.world.download?.finish());
    await page.act(() => page.world.loads.at(-1)?.finish());
    assert.deepEqual(made(page).map(([, , text]) => text), ["The train leaves at three."]);
    assert.equal(page.find("SpeechBox")[0].props.text, "Next");
  }
});

test("another model picked during the download still speaks the submitted script", async () => {
  const page = await audioPage();
  await page.type("Submitted");
  await page.press();
  await page.get();
  await page.type("Next");
  await page.pick(KOKORO);
  await page.act(() => page.world.download?.finish());
  await page.act(() => page.world.loads.at(-1)?.finish());
  assert.deepEqual(made(page), [["speak", KOKORO, "Submitted"]]);
});

test("going back to the open model during a clip queues the submitted script before the next one", async () => {
  const page = await audioPage({ here: [POCKET, KOKORO], opened: POCKET });
  page.world.hold = true;
  await page.type("First");
  await page.press();
  await page.pick(KOKORO);
  await page.type("Second");
  await page.press();
  await page.type("Third");
  await page.pick(POCKET);
  await page.press();
  page.world.hold = false;
  await page.act(() => page.world.release());
  assert.deepEqual(made(page), ["First", "Second", "Third"].map((text) => ["speak", POCKET, text]));
});

test("a model downloaded during a clip still speaks the script that waits for it", async () => {
  const page = await audioPage({ here: [POCKET], opened: POCKET });
  page.world.hold = true;
  await page.type("First");
  await page.press();
  await page.pick(KOKORO);
  await page.type("Second");
  await page.press();
  await page.type("Third");
  await page.act(() => page.world.download?.finish());
  page.world.hold = false;
  await page.act(() => page.world.release());
  await opened(page, KOKORO);
  assert.deepEqual(made(page), [["speak", POCKET, "First"], ["speak", KOKORO, "Second"]]);
});

test("Speech corrected before its model is fetched from the voices is what gets spoken", async () => {
  type Node = { type?: string; props?: { children?: unknown; onClick?: () => void } } | null | undefined;
  const link = (node: unknown): (() => void) | undefined => {
    if (Array.isArray(node)) return node.map(link).find(Boolean);
    const { type, props } = (node as Node) ?? {};
    return type === "button" ? props?.onClick : props && link(props.children);
  };
  const fromPopover = (page: Page) => {
    return page.act(link(page.find("VoiceChip")[0].props.voice.list)!);
  };
  for (const accept of [fromPopover, (page: Page) => page.act(() => page.voices().onGetReadyMade())]) {
    const page = await audioPage();
    await page.type("Our trane leaves.");
    await page.press();
    await page.type("Our train leaves.");
    if (accept !== fromPopover) await page.act(() => page.find("ToolBar")[0].props.onPick("voices"));
    await accept(page);
    await page.tool("speak");
    await page.type("Next");
    await page.act(() => page.world.download?.finish());
    await page.act(() => page.world.loads.at(-1)?.finish());
    assert.deepEqual(made(page).map(([, , text]) => text), ["Our train leaves."]);
  }
});

test("Speech corrected before a ready-made voice brings back the open model is what gets spoken", async () => {
  const readyMade = async (page: Page) => {
    await page.tool("voices");
    await page.act(() => page.voices().onUse({ option: "anna", name: "Anna", tags: [] }));
  };
  const itsOwn = (page: Page) => page.act(() => page.voice().list.props.children[0].props.onPick(null));
  for (const accept of [readyMade, itsOwn]) {
    const page = await audioPage({ here: [KOKORO], opened: KOKORO });
    page.world.hold = true;
    await page.type("First");
    await page.press();
    await page.tool("voices");
    await page.act(() => page.voices().onUse({ option: null, name: "Mine", tags: [], saved: { id: "mine" } }));
    await page.type("Our trane leaves.");
    await page.press();
    await page.type("Our train leaves.");
    await accept(page);
    page.world.hold = false;
    await page.act(() => page.world.release());
    assert.deepEqual(made(page).map(([, , text]) => text), ["First", "Our train leaves."]);
  }
});

test("Speech corrected while a model is looked for is what the chosen one speaks", async () => {
  const page = await audioPage({ here: [POCKET, KOKORO], opened: ACE });
  page.world.hold = true;
  await page.tool("music");
  await page.describe("Calm piano");
  await page.press();
  await page.tool("speak");
  await page.type("Our trane leaves.");
  await page.press();
  assert.equal(page.getting()?.id, null);
  await page.type("Our train leaves.");
  await page.pick(KOKORO);
  await page.type("Next");
  page.world.hold = false;
  await page.act(() => page.world.release());
  await opened(page, KOKORO);
  assert.deepEqual(made(page).at(-1), ["speak", KOKORO, "Our train leaves."]);
});

test("History casts the opened episode, also after Speak, and Undo restores the previous draft", async () => {
  const page = await audioPage({ here: [POCKET], opened: POCKET });
  await page.type("Draft");
  const stage = () => page.find("StoryStage")[0].props;
  const cast = () => page.story.useStoryDesk.getState().episode;
  const lines = [{ speaker: "Iris", voice: "Anna", voice_id: "made:anna" }];
  const episode = { role: "talk", prompt: "Iris: Hello.\nLily: Hi.", settings: { lines: [...lines, ...lines] } };
  const opened = { model: POCKET, lines, swaps: {} };
  await useAgain(page, episode);
  assert.deepEqual(cast(), opened);
  await page.act(() => page.world.actions.find(({ label }) => label === "Undo")?.onClick());
  assert.equal(stage().text, "Draft");
  await useAgain(page, episode);
  await page.act(() => stage().onClose());
  await page.act(() => page.world.openStory("podcast"));
  assert.deepEqual([stage().text, cast()], [episode.prompt, opened]);
  page.world.detail = { ...episode, id: "c", workflow: "speak", model: POCKET };
  await useAgain(page, { ...episode, settings: { lines: null } });
  await page.settle();
  assert.deepEqual(cast(), opened);
  await useAgain(page, { ...episode, role: "long" });
  assert.equal(cast(), null);
});

test("Undo after opening another version of an episode brings back the first one's voices", async () => {
  const page = await audioPage({ here: [POCKET], opened: POCKET });
  const desk = page.story.useStoryDesk;
  const undo = () => page.act(() => page.world.actions.filter(({ label }) => label === "Undo").at(-1)?.onClick());
  const first = "Iris: Hello and welcome back.\nLily: Hi.";
  const second = "Iris: Hello and welcome back.\nLily: Hey.";
  await page.type(first);
  await useAgain(page, { id: "b", role: "talk", prompt: second });
  await undo();
  assert.equal(desk.getState().episode, null);
  await useAgain(page, { id: "a", role: "talk", prompt: first });
  const swapped = { model: POCKET, lines: [], swaps: { iris: "anna" } };
  desk.setState({ episode: swapped });
  await useAgain(page, { id: "b", role: "talk", prompt: second });
  assert.deepEqual(desk.getState().episode?.swaps, {});
  await undo();
  assert.equal(page.find("StoryStage")[0].props.text, first);
  assert.deepEqual(desk.getState().episode, swapped);
});

test("a long episode that arrives late leaves alone what was opened, typed or switched to since", async () => {
  const lines = [{ speaker: "Iris", voice: "Anna", voice_id: "made:anna" }];
  const late = { id: "a", role: "talk", prompt: "Iris: An old and long episode." };
  const newer = { id: "b", role: "talk", prompt: "Draft", settings: { lines } };
  const since: Record<string, (page: Page) => Promise<unknown>> = {
    nothing: async () => {},
    opened: (page) => useAgain(page, newer),
    typed: (page) => page.type("Typed since"),
    music: (page) => page.tool("music"),
    voices: (page) => page.tool("voices"),
  };
  for (const [what, next] of Object.entries(since)) {
    const page = await audioPage({ here: [POCKET], opened: POCKET });
    await page.type("Draft");
    let arrive!: (clip: object) => void;
    page.world.detail = new Promise<object>((resolve) => (arrive = resolve));
    await useAgain(page, { ...late, settings: { lines: null } });
    await next(page);
    await page.act(() => arrive({ ...late, workflow: "speak", model: POCKET, settings: { lines } }));
    await page.settle();
    const [stage] = page.find("StoryStage");
    const cast = page.story.useStoryDesk.getState();
    if (what === "nothing") assert.equal(stage.props.text, late.prompt);
    else assert.notEqual(cast.text, late.prompt, what);
    if (what === "opened") assert.deepEqual([stage.props.text, cast.episode?.lines], ["Draft", lines]);
    if (what === "typed") assert.equal(page.find("SpeechBox")[0].props.text, "Typed since");
    if (what === "music" || what === "voices") assert.equal(stage, undefined, what);
  }
});
