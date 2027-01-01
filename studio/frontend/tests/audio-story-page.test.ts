// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
/* eslint-disable @typescript-eslint/no-explicit-any */

import assert from "node:assert/strict";
import test, { beforeEach } from "node:test";

import type { VoiceCard } from "../src/features/audio/records/voice-cards.ts";
import * as storyAdd from "../src/features/audio/story/story-add.ts";
import * as storyLines from "../src/features/audio/story/story-lines.ts";
import * as storyLook from "../src/features/audio/story/story-look.ts";
import * as storyText from "../src/features/audio/story/story-text.ts";
import * as storyVoices from "../src/features/audio/story/story-voices.ts";
import * as storyWords from "../src/features/audio/story/story-words.ts";
import { languageOf } from "../src/features/audio/text-language.ts";
import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import { settleEach } from "../src/lib/settle-each.ts";

const make = (init: (set: any, get: any) => any) => {
  const heard = new Set<(now: any, was: any) => void>();
  let state: any;
  const set = (patch: any) => {
    const was = state;
    state = { ...state, ...(typeof patch === "function" ? patch(state) : patch) };
    for (const listener of heard) listener(state, was);
  };
  state = init(set, () => state);
  return Object.assign((select = (all: any) => all) => select(state), {
    getState: () => state,
    setState: set,
    subscribe: (listener: (now: any, was: any) => void) => {
      heard.add(listener);
      return () => heard.delete(listener);
    },
  });
};

let detail: object | null = null;
let clips: object[] = [];
const uploaded = { id: "local", name: "Local voice", tags: [] };
let saved: (typeof uploaded)[] = [];
let loaded = true;
let requests: { options: { voice?: string }; text: string }[] = [];
let failing: (text: string) => string | null = () => null;
let toasts: { title: string; description?: string; action?: { label: string; onClick: () => void } }[] = [];
const say = (title: string, more = {}) => void toasts.push({ title, ...more });
const toast = Object.assign(say, { error: say, success: say });
const run = loadWithStubs<typeof import("../src/features/audio/story/story-run.ts")>(
  new URL("../src/features/audio/story/story-run.ts", import.meta.url),
  {
    zustand: { create: (init: any) => (init ? make(init) : make) },
    "zustand/middleware": { persist: (create: unknown) => create, createJSONStorage: () => undefined },
    "@/features/characters/guarded-storage": {},
    "@/features/auth": { getAuthSessionEpoch: () => 0 },
    "@/lib/settle-each": { settleEach },
    "./story-lines": storyLines,
    "./story-voices": storyVoices,
    "../audio-run-request": { sourceFileUrl: () => "" },
    "../api": {
      audioFileAlive: async () => true,
      runAudio: async (request: (typeof requests)[number]) => {
        requests.push(request);
        const { text } = request;
        const problem = failing(text);
        if (problem) throw new Error(problem);
        return { clips: [{ id: text, url: text }] };
      },
      deleteAudioClip: async () => undefined,
    },
    "../records/sound-tools-api": { joinClips: async () => ({ id: "story", duration_s: 9 }) },
    "../records/when-ready": { greetNewClip: async () => undefined },
  },
);

const { useStoryNews } = loadWithStubs<typeof import("../src/features/audio/story/story-news.ts")>(
  new URL("../src/features/audio/story/story-news.ts", import.meta.url),
  {
    react,
    "@tanstack/react-router": { useNavigate: () => ({ to }: { to: string }) => void went.push(to) },
    "@/lib/native-notifications": { notifyNative: async () => undefined },
    "@/lib/toast": { toast },
    "./story-run": run,
  },
);
let went: string[] = [];

let readStories: string[] = [];
const looks = new Proxy({}, { get: (_all, name) => String(name) });
const { StoryStage } = loadWithStubs<{ StoryStage: (props: any) => unknown }>(
  new URL("../src/features/audio/story/story-stage.tsx", import.meta.url),
  {
    react: {
      ...react,
      useDeferredValue: (value: unknown) => {
        const [late, setLate] = react.useState(value);
        react.useEffect(() => void setLate(value), [value]);
        return late;
      },
      useContext: () => null,
    },
    "react/jsx-runtime": jsxRuntime,
    "@hugeicons/core-free-icons": looks,
    "@hugeicons/react": { HugeiconsIcon: "Icon" },
    "@/components/ui/popover": { Popover: "Popover", PopoverContent: "PopoverContent", PopoverTrigger: "PopoverTrigger" },
    "@/features/library/audio-playback": { usePlayback: () => ({ playing: false, track: null }), usePlaybackOf: () => "off" },
    "@/features/native-intents/use-native-file-drop": { useNativeFileDrop: () => ({ ref: () => undefined, dragging: false, dragHandlers: {} }) },
    "@/lib/toast": { toast },
    "@/lib/utils": { cn: () => "" },
    "../api": { uploadAudioInput: async () => ({ id: "file" }) },
    "../components/with-clip": loadWithStubs(
      new URL("../src/features/audio/components/with-clip.tsx", import.meta.url),
      { react, "../api": { getAudioClip: async () => detail } },
    ),
    "../simple/source-context": { useAudioClips: () => clips },
    "../components/waveform-peaks": { formatSeconds: String },
    "../records/record-name": { clipTitle: (text: string) => text.split("\n")[0] },
    "../records/sound-tools-api": { readPronunciations: async () => [] },
    "../records/clock": { useElapsed: () => 0 },
    "../text-language": { languageOf },
    "../stores/audio-voices-store": {
      useAudioVoicesStore: Object.assign((select: (state: object) => unknown) => select({ voices: saved, loaded, error: null }), {
        getState: () => ({
          refresh: async () => undefined,
          save: async () => {
            saved = [uploaded];
            return uploaded;
          },
        }),
      }),
    },
    "@/features/create": { RunArrow: "RunArrow", useCreateView: { getState: () => ({ dictating: false }) } },
    "../simple/box": { Getting: "Getting" },
    "../simple/look": { ...looks, colourAt: () => "", SmallButton: "SmallButton" },
    "./story-add": storyAdd,
    "./story-cast": { AddVoice: "AddVoice", CastMember: "CastMember" },
    "./story-document": { STORY_FILES: ".txt" },
    "./story-hear": { StoryPane: { Provider: "Pane" }, useHear: () => ({}) },
    "./story-lines": storyLines,
    "./story-look": storyLook,
    "../simple/popup-list": { PICK: {}, PopupList: "PopupList", popupKeys: () => undefined },
    "../simple/use-edge-fade": { useEdgeFade: () => undefined },
    "./story-run": run,
    "./story-sheet": { SpeakerMenu: "SpeakerMenu", StorySheet: "StorySheet" },
    "./story-text": {
      ...storyText,
      readStory: (...args: Parameters<typeof storyText.readStory>) => {
        readStories.push(args[0]);
        return storyText.readStory(...args);
      },
    },
    "./story-voices": storyVoices,
    "./story-words": storyWords,
    "../simple/row-buttons": { AddButton: "AddButton" },
    "../simple/tool-boxes": { BARE: {} },
    "../simple/simple.css": {},
    "./story.css": {},
  },
);

const voice = (name: string, ...tags: string[]): VoiceCard => ({ id: `made:${name}`, name, line: "", tags, saved: null, option: name });
const ready = [voice("Heart", "Female"), voice("Bella", "Female"), voice("Adam", "Male"), voice("Leo", "Male")];

async function page(text: string, episode?: { id: string } & Record<string, unknown>, clones = false) {
  readStories = [];
  if (episode) {
    clips = [episode];
    run.openEpisode(text, episode.id);
  }
  Object.assign(globalThis, {
    document: { activeElement: null },
    ResizeObserver: class {
      observe() {}
      disconnect() {}
    },
    requestAnimationFrame: () => 0,
  });
  const shown = { text };
  const view = open(StoryStage, () => ({
    host: { model: "kokoro", voiceOption: "voice", clones, ready, busy: false, onGetVoices: () => undefined, picker: null, getting: null, get: "" },
    way: "podcast",
    text: shown.text,
    onText: (next: string) => {
      shown.text = next;
    },
    onClose: () => undefined,
    onMade: () => undefined,
  }));
  await view.settle();
  view.find("section")[0].props.ref({ clientWidth: 1200, clientHeight: 900, querySelector: () => null, focus: () => undefined, contains: () => false });
  await view.settle();
  const buttons = (label: string) => view.find("button").filter(({ props }) => [props.children].flat().join("") === label);
  const press = async (label: string) => {
    const [button] = buttons(label);
    assert.ok(button, `no button "${label}"`);
    button.props.onClick();
    await view.settle();
  };
  return {
    shown,
    view,
    press,
    has: (label: string) => buttons(label).length > 0,
    write: async (next: string) => {
      shown.text = next;
      await view.settle();
    },
    voices: () => Object.fromEntries(view.find("CastMember").map(({ props }) => [props.one.name, props.voice?.name])),
  };
}

const SHOW = "Host 1: Welcome.\nHost 2: Hello.\nHost 1: Today, cats.\nHost 2: Good.";

test("Enter lets the speaker form submit but picks the first search result", (t) => {
  class Input {
    value = "Zoe";
    form: object | null = null;
  }
  const previous = Object.getOwnPropertyDescriptor(globalThis, "HTMLInputElement");
  t.after(() => {
    if (previous) Object.defineProperty(globalThis, "HTMLInputElement", previous);
    else Reflect.deleteProperty(globalThis, "HTMLInputElement");
  });
  Object.assign(globalThis, { HTMLInputElement: Input });
  const { popupKeys } = loadWithStubs<typeof import("../src/features/audio/simple/popup-list.tsx")>(
    new URL("../src/features/audio/simple/popup-list.tsx", import.meta.url),
    { react: { ...react, createContext: () => ({}) }, "react/jsx-runtime": jsxRuntime, "radix-ui": {}, "@/lib/utils": {} },
  );
  const press = (form: object | null) => {
    const did: string[] = [];
    popupKeys({
      key: "Enter",
      target: Object.assign(new Input(), { form }),
      currentTarget: { querySelectorAll: () => [{ click: () => did.push("first row") }] },
      nativeEvent: { isComposing: false },
      preventDefault: () => did.push("form held back"),
    } as any);
    return did;
  };
  assert.deepEqual(press({}), []);
  assert.deepEqual(press(null), ["form held back", "first row"]);
});

test("adding a speaker does not also submit the draft line", async () => {
  const { SpeakerMenu } = loadWithStubs<typeof import("../src/features/audio/story/story-sheet.tsx")>(
    new URL("../src/features/audio/story/story-sheet.tsx", import.meta.url),
    {
      react, "react/jsx-runtime": jsxRuntime, "@/lib/utils": {},
      "@/components/ui/popover": { Popover: "Popover", PopoverAnchor: "Anchor", PopoverContent: "Content" },
      "../simple/look": { colourAt: () => "" }, "../simple/popup-list": { PopupList: "List" },
      "./story-hear": {}, "./story-text": storyText, "./story-words": storyWords,
    },
  );
  const chosen: string[] = [];
  const view = open(() => SpeakerMenu({
    open: true, anchor: { current: null }, cast: [], colours: new Map(), speaker: storyText.NARRATOR,
    onClose: () => {}, onChoose: (name: string) => chosen.push(name),
  }));
  await view.settle();
  view.find("input")[0].props.onChange({ target: { value: "  zoe " } });
  await view.settle();
  let bubbled = true;
  view.find("form")[0].props.onSubmit({ preventDefault() {}, stopPropagation() { bubbled = false; } });
  assert.deepEqual(chosen, ["Zoe"]);
  assert.equal(bubbled, false);
});

beforeEach(() => {
  run.startOver();
  run.useStoryDesk.setState({ text: "", choices: {}, picks: {}, skipped: [], added: [], voices: {}, episode: null });
  requests = [];
  detail = null;
  clips = [];
  saved = [];
  loaded = true;
  failing = () => null;
  toasts = [];
  went = [];
});

const until = async (phase: string) => {
  for (let i = 0; i < 400 && run.useStoryRun.getState().phase !== phase; i += 1) await new Promise((go) => setTimeout(go, 1));
  assert.equal(run.useStoryRun.getState().phase, phase);
};

function shortcut(view: ReturnType<typeof open>, modifier: "ctrlKey" | "metaKey") {
  const button = view.find("RunArrow")[0].props;
  assert.equal(button.disabled, false);
  if (button.ref) button.ref.current = { click: button.onClick };
  const editor = field(view).props;
  let prevented = false;
  const { value } = editor;
  const currentTarget = { value, selectionStart: value.length, selectionEnd: value.length };
  const event = { key: "Enter", [modifier]: true, currentTarget, preventDefault: () => { prevented = true; } };
  document.execCommand = () => assert.fail("A shortcut must not insert a speaker");
  editor.onKeyDown({ ...event, nativeEvent: { isComposing: true } });
  assert.equal(prevented, false);
  editor.onKeyDown({ ...event, nativeEvent: { isComposing: false } });
  assert.equal(prevented, true);
}

test("modified Enter in the podcast script runs the Read action without adding a speaker", async () => {
  const { shown, view } = await page("");
  await write(view, SHOW);
  shortcut(view, "ctrlKey");
  await until("done");
  assert.equal(shown.text, SHOW);
  assert.equal(run.useStoryRun.getState().job?.kind, "talk");
});

test("a story that stopped is still there after something else was written", async () => {
  const { shown, voices, press, has, write, view } = await page(SHOW);
  view.find("CastMember")[1].props.onPick(ready[3]);
  await view.settle();
  failing = (text) => (text === "Hello." ? "No sound." : null);
  view.find("RunArrow")[0].props.onClick();
  await until("trouble");
  await view.settle();
  assert.ok(has("Finish without it"));
  await write("Anna: Buy milk and eggs tomorrow.\nBen: And some bread as well.");
  assert.ok(!has("Finish without it"));
  await press("Go back to it");
  assert.equal(shown.text, SHOW);
  assert.ok(has("Finish without it"));
  assert.deepEqual(voices(), { "Host 1": "Heart", "Host 2": "Leo" });
  assert.equal(toasts.at(-1)?.action?.label, "Undo");
  toasts.at(-1)?.action?.onClick();
  await view.settle();
  assert.match(shown.text, /milk/);
  assert.ok(has("Go back to it"));
  await write("");
  assert.ok(has("Go back to it"));
  await press("Go back to it");
  await write(`${SHOW}\nHost 1: Bye.`);
  assert.ok(!has("Go back to it"));
});

test("a story gone back to keeps the voices it had, whoever came later", async () => {
  const { shown, voices, press, write, view } = await page(SHOW);
  await write(`Ben: First of all, hello.\n${SHOW}\nAnna: I am the guest.`);
  const before = voices();
  assert.deepEqual(before, { Ben: "Adam", "Host 1": "Heart", "Host 2": "Bella", Anna: "Leo" });
  failing = (text) => (text === "Hello." ? "No sound." : null);
  view.find("RunArrow")[0].props.onClick();
  await until("trouble");
  await view.settle();
  await write("Zoe: Buy milk and eggs tomorrow.\nKim: And some bread as well.\nHost 9: Fine.");
  await press("Go back to it");
  assert.match(shown.text, /I am the guest/);
  assert.deepEqual(voices(), before);
});

test("a story that stops while its page is closed says so, and opens from there", async () => {
  let opened = "";
  const closed = { onPage: false };
  const news = open(() => {
    useStoryNews(closed.onPage, (way) => {
      opened = way;
    });
    return null;
  });
  await news.settle();
  const { view } = await page(SHOW);
  failing = (text) => (text === "Hello." ? "No sound." : null);
  view.find("RunArrow")[0].props.onClick();
  await until("trouble");
  assert.deepEqual(toasts.map(({ title, description }) => [title, description]), [["Your podcast stopped", "One line could not be read."]]);
  toasts[0].action?.onClick();
  assert.deepEqual([opened, went], ["podcast", ["/audio"]]);
  closed.onPage = true;
  await news.settle();
  run.startOver();
  view.find("RunArrow")[0].props.onClick();
  await until("trouble");
  assert.equal(toasts.length, 1);
  news.close();
});

const LONG = `${SHOW}\n`.repeat(400);
const field = (view: ReturnType<typeof open>) => view.find("textarea")[0];
const write = async (view: ReturnType<typeof open>, value: string, how = "insertText") => {
  field(view).props.onChange({ target: { value }, nativeEvent: { inputType: how } });
  await view.settle();
};
const pen = async (view: ReturnType<typeof open>, label: "Edit text" | "Done editing") => {
  view.find("button", { "aria-label": label })[0].props.onClick();
  await view.settle();
};

test("a long story is read again at a pause in the typing, not at every letter", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { shown, view } = await page(LONG);
  await pen(view, "Edit text");
  const letters = async (typed: string) => {
    for (const letter of typed) await write(view, shown.text + letter);
  };
  readStories = [];
  await letters("Zoe: Hi.");
  assert.deepEqual(readStories, []);
  assert.equal(field(view).props.value, `${LONG}Zoe: Hi.`);
  assert.equal(shown.text, `${LONG}Zoe: Hi.`);
  t.mock.timers.tick(299);
  await view.settle();
  assert.deepEqual(readStories, []);
  t.mock.timers.tick(1);
  await view.settle();
  assert.deepEqual(new Set(readStories), new Set([`${LONG}Zoe: Hi.`]));
  assert.ok(view.find("CastMember").some(({ props }) => props.one.name === "Zoe"));

  readStories = [];
  await letters("\nKim: Me too.");
  assert.deepEqual(readStories, []);
  await pen(view, "Done editing");
  assert.deepEqual(new Set(readStories), new Set([shown.text]));
  view.close();
});

test("a pasted long story and a short one are read at once", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { shown, view } = await page("");
  await write(view, LONG, "insertFromPaste");
  assert.equal(readStories.at(-1), LONG);
  await pen(view, "Edit text");
  await write(view, SHOW);
  await write(view, `${SHOW}!`);
  assert.equal(shown.text, `${SHOW}!`);
  assert.equal(readStories.at(-1), `${SHOW}!`);
  view.close();
});

for (const action of ["Read", "Cmd+Enter"]) test(`${action} takes the last letters of a long story along`, async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { shown, view } = await page(LONG);
  await pen(view, "Edit text");
  await write(view, `${LONG}Zoe: The very last line.`);
  if (action === "Read") view.find("RunArrow")[0].props.onClick();
  else shortcut(view, "metaKey");
  await view.settle();
  await view.settle();
  assert.ok(run.useStoryRun.getState().job);
  assert.equal(run.useStoryRun.getState().job?.text, shown.text);
  assert.match(shown.text, /The very last line/);
  view.close();
});

async function assign(view: ReturnType<typeof open>, at: number, name: string) {
  const { story, onChoose } = view.find("StorySheet")[0].props;
  const lines = (story as storyText.Story).chapters.flatMap(({ paragraphs }) =>
    paragraphs.flatMap(({ spans }) => spans.filter(({ said }) => said)),
  );
  onChoose(lines.at(at)!.key, name);
  await view.settle();
}

for (const typed of [false, true]) test(`a podcast speaker follows ${typed ? "a typed label" : "the corrected cue after a word edit"}`, async () => {
  const { shown, view, voices } = await page("Sam: Hello.\nMina: Hi.\nSam: I do that at the dentist.");
  await assign(view, -1, "Mina");
  await pen(view, "Edit text");
  const text = field(view).props.value;
  assert.equal(text, "Sam: Hello.\nMina: Hi.\nMina: I do that at the dentist.");
  await write(view, typed ? text.replace("Mina: I", "Alice: I") : text.replace("dentist", "doctor"));
  if (!typed) await pen(view, "Done editing");
  const expected = typed ? "Alice" : "Mina";
  const voice = voices()[expected];
  assert.ok(voice);
  view.find("RunArrow")[0].props.onClick();
  await until("done");
  const part = run.useStoryRun.getState().job!.parts[0];
  const last = part.lines.at(-1)!;
  assert.equal(last.speaker, expected);
  assert.equal(last.voice.name, voice);
  assert.ok(part.prompt.endsWith(shown.text.split("\n").at(-1)!));
});

test("a podcast correction changes only the chosen repeated cue and preserves layout and directions", async () => {
  const source = "Sam: Hi.\r\n\r\nMina: Hello.\r\n  **Sam:**  (quietly) Hi.\r\n[Beat]\r\n  More words.\r\nSam: Hi.";
  const { shown, view } = await page(source);
  await assign(view, 2, "Mina");
  assert.equal(shown.text, source.replace("**Sam:**", "**Mina:**").replace("More words.", "Sam: More words."));
  assert.deepEqual(run.useStoryDesk.getState().choices, {});
});

test("reassigning a continuation survives edits without changing the next speaker", async () => {
  const source = "Sam: Hello.\n[Beat]\n  More words.\n[Pause]\nNext line.\nMina: Hi.\nSam: Bye.";
  const { shown, view, write } = await page(source);
  await assign(view, 1, "Mina");
  await write(shown.text.replace("More", "Other"));
  const story: storyText.Story = view.find("StorySheet")[0].props.story;
  assert.equal(story.chapters[0].paragraphs[2].spans.at(-1)?.speaker, "mina");
  assert.equal(shown.text, source.replace("More", "Mina: Other").replace("Next", "Sam: Next"));
});

test("the selected label survives a change elsewhere in a multilingual script", async () => {
  const { shown, view, write } = await page("小明：你好。\n小红：很好。\n小明：再见。");
  await assign(view, -1, "小红");
  assert.equal(shown.text, "小明：你好。\n小红：很好。\n小红：再见。");
  await write(shown.text.replace("你好", "早上好"));
  assert.equal(view.find("StorySheet")[0].props.story.chapters[0].paragraphs.at(-1).spans.at(-1).speaker, "小红");
});

test("a cue on its own line keeps the following words on their own lines", async () => {
  const text = "SAM\nOne.\n\nMINA\nTwo.\n\nSAM (quietly)\nThree.\nFour.\n\nMINA\nFive.";
  const { shown, view } = await page(text);
  await assign(view, 2, "Mina");
  assert.equal(shown.text, text.replace("SAM (quietly)", "Mina (quietly):"));
  assert.deepEqual(run.useStoryDesk.getState().choices, {});
});

test("prose keeps speaker choices separate from the author's text", async () => {
  const text = "“Hello,” said Sam. “Goodbye,” said Mina.";
  const { shown, view } = await page(text);
  await assign(view, 0, "Mina");
  assert.equal(shown.text, text);
  assert.deepEqual(Object.values(run.useStoryDesk.getState().choices), ["Mina"]);
});

test("switching to a Latin name keeps an unspaced Chinese cue readable", async () => {
  const { shown, view } = await page("小明:你好。\n小红:很好。\n小明:再见。");
  await assign(view, -1, "Alice");
  assert.equal(shown.text, "小明:你好。\n小红:很好。\nAlice: 再见。");
});

test("a speaker left with one label keeps it, among directions added later and in wrapped lines", async () => {
  const directed = "Sam: One.\n[Beat]\nMina: Two.\n[Beat]\n[Laughs]\nSam: Three.\n[Beat]\n[Music]\nMina: Four.\n[Beat]\n[Music]\nMina: Five.";
  const more = "\nand then we went on\nabout it for a while";
  const wrapped = ["Sam: One.", "Mina: Two.", "Sam: Three.", "Mina: Four."].map((line) => line + more).join("\n");
  for (const text of [directed, wrapped]) {
    run.useStoryDesk.setState({ choices: {}, added: [] });
    const { shown, view, write } = await page(text);
    await assign(view, 2, "Mina");
    assert.equal(shown.text, text.replace("Sam: Three", "Mina: Three"));
    await write(`${shown.text}\n[Beat]`);
    const { story } = view.find("StorySheet")[0].props;
    assert.deepEqual(story.cast.map(({ id, lines }: any) => [id, lines]), [["sam", 1], ["mina", text === directed ? 4 : 3]]);
    view.close();
  }
});

test("editing a podcast uses its voices until swapped, without replacing the next script's picks", async () => {
  const lines = [
    { speaker: "Host 1", voice: "Bella" },
    { speaker: "Host 2", voice: "Heart" },
  ];
  const episode = { id: "original", role: "talk", model: "kokoro", prompt: SHOW, settings: { lines } };
  const { view, voices, write } = await page(SHOW, episode);
  assert.deepEqual(voices(), { "Host 1": "Bella", "Host 2": "Heart" });
  const [first, second] = view.find("CastMember").map(({ props }) => props.one.id);
  const picks = { [first]: ready[0].id, [second]: ready[3].id };
  run.useStoryDesk.setState({ picks });
  await write(SHOW.replace("cats", "dogs"));
  view.find("RunArrow")[0].props.onClick();
  await until("done");
  assert.deepEqual(requests.map((request) => request.options.voice), ["Bella", "Heart", "Bella", "Heart"]);
  assert.deepEqual(run.useStoryDesk.getState().picks, picks);
  await view.settle();
  view.find("CastMember")[0].props.onPick(ready[2]);
  await view.settle();
  assert.deepEqual(voices(), { "Host 1": "Adam", "Host 2": "Heart" });
  await write("Host 1: Apples grow in orchards.\nHost 2: I bought a bag.\nHost 1: Shall we make a pie?");
  assert.deepEqual(voices(), { "Host 1": "Adam", "Host 2": "Leo" });
});

test("a voice swapped in a saved podcast stays after a look at another page", async () => {
  const lines = [{ speaker: "Host 1", voice: "Bella" }, { speaker: "Host 2", voice: "Heart" }];
  const episode = { id: "original", role: "talk", model: "kokoro", prompt: SHOW, settings: { lines } };
  const { view } = await page(SHOW, episode);
  view.find("CastMember")[0].props.onPick(ready[2]);
  await view.settle();
  view.close();
  const back = await page(SHOW);
  assert.deepEqual(back.voices(), { "Host 1": "Adam", "Host 2": "Heart" });
});

test("only the original model can restore a narrator from History", async () => {
  const prompt = "It was dark at Porthcawl.\n\n“Morning, Walter,” said Iris. “Any news?”";
  const lines = [{ speaker: "Narrator", voice_id: ready[3].id }, { speaker: "Iris", voice: "Bella" }];
  const episode = { id: "s", role: "story", prompt, model: "kokoro", settings: { lines } };
  assert.equal((await page(prompt, episode)).voices().Narrator, "Leo");
  assert.equal((await page(prompt, { ...episode, model: "other" })).voices().Narrator, "Heart");
});

test("an uploaded voice replaces one restored from a long episode's details", async () => {
  const episode = { id: "old", role: "talk", model: "kokoro", prompt: SHOW, settings: { lines: null } };
  const lines = [{ speaker: "Host 1", voice: "Bella" }, { speaker: "Host 2", voice: "Leo" }];
  detail = { ...episode, settings: { lines } };
  const { view, voices } = await page(SHOW, episode, true);
  assert.deepEqual(voices(), { "Host 1": "Bella", "Host 2": "Leo" });
  const { one, list } = view.find("CastMember")[0].props;
  list.onAdd(one);
  view.find("input", { type: "file" })[1].props.onChange({ target: { files: [{ name: "sample.wav" }] } });
  await view.settle();
  assert.deepEqual(voices(), { "Host 1": "Local voice", "Host 2": "Leo" });
});

test("returning to a stopped reading leaves the History cast behind until Undo", async () => {
  const prior = await page(SHOW);
  failing = (text) => text === "Hello." ? "No sound." : null;
  prior.view.find("RunArrow")[0].props.onClick();
  await until("trouble");
  const prompt = "Host 1: Apples grow in orchards.\nHost 2: I bought a bag.\nHost 1: Shall we make a pie?";
  const lines = [{ speaker: "Host 1", voice: "Bella" }, { speaker: "Host 2", voice: "Leo" }];
  const { view, voices, press } = await page(prompt, { id: "s", role: "talk", model: "kokoro", prompt, settings: { lines } });
  assert.deepEqual(voices(), { "Host 1": "Bella", "Host 2": "Leo" });
  await press("Go back to it");
  assert.deepEqual(voices(), { "Host 1": "Heart", "Host 2": "Bella" });
  toasts.at(-1)?.action?.onClick();
  await view.settle();
  assert.deepEqual(voices(), { "Host 1": "Bella", "Host 2": "Leo" });
});

const CAST = [{ speaker: "Host 1", voice: "Bella" }, { speaker: "Host 2", voice: "Heart" }];
const EPISODE = { id: "original", role: "talk", model: "kokoro", prompt: SHOW, settings: { lines: CAST } };

test("a voice swapped before a saved podcast has loaded stays", async () => {
  for (const waiting of ["clip", "lines", "voices"]) {
    let arrive!: (clip: object) => void;
    detail = new Promise<object>((resolve) => (arrive = resolve));
    loaded = waiting !== "voices";
    const { view, voices } = await page(SHOW, waiting === "lines" ? { ...EPISODE, settings: { lines: null } } : EPISODE, true);
    if (waiting === "clip") clips = [];
    await view.settle();
    view.find("CastMember")[0].props.onPick(ready[2]);
    await view.settle();
    arrive(EPISODE);
    loaded = true;
    await view.settle();
    assert.deepEqual(voices(), { "Host 1": "Adam", "Host 2": "Heart" }, waiting);
    view.close();
  }
});

test("a speaker added to a saved podcast keeps their voice when another joins before them", async () => {
  const { view, voices, write } = await page(SHOW, EPISODE);
  await write(`${SHOW}\nTom: Hi.`);
  assert.equal(voices().Tom, "Adam");
  await write(`${SHOW.replace("\n", "\nJohn: Hey.\n")}\nTom: Hi.`);
  assert.deepEqual(voices(), { "Host 1": "Bella", "Host 2": "Heart", John: "Leo", Tom: "Adam" });
  view.close();
});

test("voices shown while a saved podcast loads are not kept for it", async () => {
  let arrive!: (clip: object) => void;
  detail = new Promise<object>((resolve) => (arrive = resolve));
  const { view, voices } = await page(SHOW, { ...EPISODE, settings: { lines: null } });
  assert.deepEqual(voices(), { "Host 1": "Heart", "Host 2": "Bella" });
  arrive({ ...EPISODE, settings: { lines: [CAST[0], { speaker: "Host 2", voice: "Gone" }] } });
  await view.settle();
  assert.deepEqual(voices(), { "Host 1": "Bella", "Host 2": "Heart" });
  view.close();
});
