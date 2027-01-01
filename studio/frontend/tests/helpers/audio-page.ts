// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
/* eslint-disable @typescript-eslint/no-explicit-any */

import { existsSync, readFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { type Element, jsxRuntime, open, react, zustandCreate } from "./component-view.ts";
import { keepUnchanged } from "../../src/lib/keep-unchanged.ts";
import * as lastPrompt from "../../src/lib/last-prompt.ts";
import ts from "./typescript.mjs";

const SRC = fileURLToPath(new URL("../../src/", import.meta.url));
const AUDIO = join(SRC, "features/audio");
const REPO = "audio-cpp/audio.cpp-gguf";
export const model = (name: string) => `${REPO}/${name}-GGUF`;

const voice = (values: string[]) => [{ name: "voice", type: "enum", values, default: values[0] }];
const song = (lyrics: string) => ({ id: "song", lyrics, description: "required", instrumental: lyrics === "unused" ? "always" : "toggle", duration: { min: 5, max: 240, default: 30 } });
const sfx = { id: "sfx", duration: { min: 1, max: 120, default: 8 } };
const ABOUT: Record<string, object> = {
  PocketTTS: { audio_family: "pocket_tts", audio_workflows: ["speak", "clone"], audio_options: voice(["alba", "anna"]) },
  "Kokoro-82M": { audio_request_inputs: [], audio_family: "kokoro_tts", audio_workflows: ["speak"], audio_options: voice(["af_heart", "ff_siwis"]) },
  "OmniVoice": { audio_family: "omnivoice", audio_workflows: ["speak", "clone"], audio_options: [], audio_reference_text: "required" },
  "Supertonic-3": { audio_family: "supertonic", audio_workflows: ["speak"], audio_options: voice(["M1", "F1"]) },
  VoxCPM2: { audio_family: "voxcpm2", audio_workflows: ["speak", "clone"], audio_options: [] },
  "ACE-Step1.5": { audio_family: "ace_step", audio_workflows: ["music"], audio_music: { modes: [song("optional"), { id: "edit", actions: ["repaint", "extend", "cover"], max_ranges: 1, max_source_s: 600 }] } },
  "Stable-Audio-3-Small-Music": { audio_family: "stable_audio", audio_workflows: ["music"], audio_music: { modes: [song("unused"), { id: "edit", actions: ["inpaint", "restyle"], max_ranges: 8, max_source_s: 120 }] } },
  "Stable-Audio-3-Small-SFX": { audio_family: "stable_audio", audio_workflows: ["music"], audio_music: { modes: [sfx] } },
  "HeartMuLa": { audio_family: "heartmula", audio_workflows: ["music"], audio_music: { modes: [song("required")] } },
};
const about = (id: string) => {
  const info = ABOUT[id.replace(`${REPO}/`, "").replace(/-GGUF$/, "")] as any;
  const audio_type = info.audio_music ? "audiocpp_music" : "audiocpp_tts";
  return { is_audio: true, is_gguf: true, audio_type, gguf_variant: "Q8_0", ...info };
};

const STORES = new Set(["useAudioWorkspaceStore"]);
const plain = () => {
  const made = new Map<string, unknown>();
  return new Proxy({}, {
    has: () => true,
    get: (_, name) => {
      if (typeof name !== "string" || name === "__esModule") return undefined;
      if (!made.has(name))
        made.set(name, /^[A-Z]/.test(name) ? name : name.endsWith("Store") && !STORES.has(name) ? zustandCreate(() => ({})) : () => undefined);
      return made.get(name);
    },
  });
};
const withPlain = (given: object) => {
  const rest = plain() as any;
  return new Proxy(given as any, { has: () => true, get: (own, name) => (name in own ? own[name] : rest[name]) });
};

interface Load { id: string; finish: () => void; fail: (message: string) => void }

const translated = new Map<string, string>();
const compiled = (file: string): string => {
  let code = translated.get(file);
  if (code === undefined) {
    code = ts.transpileModule(readFileSync(file, "utf8").replaceAll("import.meta.env", "({})"), {
      fileName: file,
      compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: false },
    }).outputText;
    translated.set(file, code);
  }
  return code;
};

export async function audioPage({ here = [], opened = null, ahead = false, address = {}, sides = {} }: {
  here?: string[];
  opened?: string | null;
  ahead?: boolean;
  address?: Record<string, unknown>;
  sides?: Record<string, string>;
} = {}) {
  const world = {
    here: new Set(here),
    open: opened,
    loads: [] as Load[],
    download: null as null | { ids: string[]; finish: () => void; cancel: () => void },
    made: [] as { language?: string; model: string | null; text: string; options?: any; voice?: string | null; style?: string; tool: string }[],
    detail: null as object | Promise<object> | null,
    hold: false,
    release: () => {},
    lookup: null as Promise<void> | null,
    openStory: (_way: string) => {},
    notes: [] as string[],
    actions: [] as { label: string; onClick: () => void }[],
    listening: { here: new Set<string>(), fetching: null as string | null, cancelled: null as string | null, error: null as string | null, open: null as string | null, opening: null as Promise<void> | null, reads: 0, broken: 0 },
    active: true,
    address,
  };
  const kept = new Map<string, string>();
  const storage = { getItem: (key: string) => kept.get(key) ?? null, setItem: (key: string, value: string) => void kept.set(key, value), removeItem: (key: string) => void kept.delete(key) };
  Object.assign(globalThis, { localStorage: storage });
  const status = () => world.open
    ? { active_model: world.open, serving: [world.open], ...about(world.open) }
    : { active_model: null, serving: [], is_audio: false };
  const create = (init?: any) => (init ? store(init) : store);
  const store = (init: any) => {
    const { getState, setState } = zustandCreate(init);
    return Object.assign((select = (state: any) => state) => select(getState()), { getState, setState, subscribe: () => () => {} });
  };
  const aborted = (signal?: AbortSignal) => new Promise<never>((_, reject) =>
    signal?.addEventListener("abort", () => reject(Object.assign(new Error("aborted"), { name: "AbortError" }))));
  const make = async (made: (typeof world.made)[number]) => {
    if (world.hold) await new Promise<void>((done) => (world.release = done));
    world.made.push(made);
  };
  const note = (text: unknown, options?: { action?: (typeof world.actions)[number] }) => {
    world.notes.push(String(text));
    if (options?.action) world.actions.push(options.action);
  };
  const toast = Object.assign(note, { info: note, error: note, success: note, warning: note, loading: note, dismiss: () => {} });
  const chat = withPlain({
    useChatRuntimeStore: create(() => ({ beginModelLoading: () => 1, endModelLoading: () => {}, keepModelsLoaded: false, setCheckpoint: () => {} })),
    useExternalProvidersStore: create(() => ({ providers: [{ id: "p", name: "Provider", models: ["tts-1", "gpt-4o-mini-tts", "whisper-1"], hasApiKey: true, providerType: "custom" }], connectionsEnabled: true })),
    servesMediaRequests: () => true,
    isDecisionConnection: () => false,
    buildExternalModelId: (provider: string, name: string) => `external::${provider}::${name}`,
    confirmStopRunningChatsIfNeeded: async () => ({ proceed: true, promptQueueThreadIds: [], preStreamRunTokens: [], forceCancelActive: false }),
    listLoras: async () => ({ loras: [] }),
    getInferenceStatus: async () => status(),
    listGgufVariants: async (id: string) => (await world.lookup, {
      default_variant: "Q8_0",
      variants: [{ quant: "Q8_0", filename: `${id.split("/").at(-1)}/q8_0.gguf`, size_bytes: 1e9, downloaded: world.here.has(id), partial: false }],
    }),
    unloadModel: async () => { world.open = null; },
    loadModel: (request: any, { signal, onRequestStart }: any) => {
      onRequestStart?.();
      return Promise.race([aborted(signal), new Promise((resolve, reject) => world.loads.push({
        id: request.model_path,
        finish: () => { world.open = request.model_path; resolve({ ...status(), model: world.open }); },
        fail: (message) => reject(new Error(message)),
      }))]);
    },
  });
  const useStagedDownload = ({ scopeId, onReady, onCancelled }: any) => {
    const [queue, setQueue] = react.useState(null);
    const now = react.useRef({} as any);
    now.current = { queue, onReady, onCancelled };
    const stage = react.useCallback((entries: any[]) => { setQueue(entries.length ? entries : null); return 0; }, []);
    const end = (done: boolean) => {
      const { queue: ids } = now.current;
      setQueue(null);
      if (done) for (const { repoId } of ids) world.here.add(repoId);
      done ? now.current.onReady() : now.current.onCancelled?.();
    };
    const cancel = react.useCallback(() => end(false), []);
    if (scopeId === "audio")
      world.download = queue && { ids: queue.map(({ repoId }: any) => repoId), finish: () => end(true), cancel };
    return { stage, cancel, remaining: queue, progress: null, staging: queue !== null };
  };
  class NotDownloaded extends Error {}
  const { listening } = world;
  const listener = withPlain({
    SttModelNotDownloadedError: NotDownloaded,
    sttEngineStatusFor: (all: any) => all.audiocpp,
    fetchSttStatusLight: async () => {
      listening.reads += 1;
      await new Promise((done) => setTimeout(done, 4));
      if (listening.broken > 0) { listening.broken -= 1; throw new Error("Failed to fetch"); }
      return {
        audiocpp: {
          downloaded_models: [...listening.here],
          loaded_model: listening.open,
          download: { downloading: listening.fetching !== null, model: listening.fetching, cancelled: listening.cancelled !== null, cancelled_model: listening.cancelled, error: listening.error, bytes_done: 1, bytes_total: 2 },
        },
      };
    },
    loadSttModel: async (id: string, _engine: string, signal?: AbortSignal) => {
      if (!listening.here.has(id)) throw new NotDownloaded(id);
      if (listening.opening) await Promise.race([listening.opening, aborted(signal)]);
      listening.open = id;
    },
    unloadSttModel: async () => { listening.open = null; return { released: true }; },
    startSttDownload: async (id: string) => {
      if (listening.fetching && listening.fetching !== id) throw new Error("Another dictation model is still downloading.");
      Object.assign(listening, { fetching: id, cancelled: null, error: null });
      return { download_id: id };
    },
    cancelSttDownload: async (id: string) => { Object.assign(listening, { fetching: null, cancelled: id }); },
  });
  const stubs: Record<string, unknown> = {
    react: new Proxy({ ...react, createContext: () => ({ Provider: "Provider" }), useContext: () => null, useImperativeHandle: () => {} } as any, {
      get: (own, name) => (name in own ? own[name] : () => undefined),
    }),
    "react/jsx-runtime": jsxRuntime,
    zustand: { create },
    "zustand/middleware": { persist: (init: unknown) => init, createJSONStorage: () => undefined },
    "zustand/react/shallow": { useShallow: (select: unknown) => select },
    "@/features/chat": chat,
    "@/features/chat/api/chat-api": chat,
    "@/features/chat/adapters/studio-model-dictation-adapter": listener,
    "@/features/chat/voice/speech-model-loader": { useSpeechModelLoadsStore: create(() => ({ record: () => {} })) },
    "@/features/hub/download-manager": { useStagedDownload },
    "@/features/hub": withPlain({
      useHubInventory: () => ({ availableSet: new Set([...world.here].map((id) => id.toLowerCase())), inventorySettled: true, inventoryError: false }),
    }),
    "@/features/hub/download-manager/download-manager-state": withPlain({ useDownloadManagerStore: create(() => ({ jobs: {} })) }),
    "@/config/env": withPlain({ usePlatformStore: create(() => ({ deviceType: "linux" })) }),
    "@/hooks/use-persisted-choice": { usePersistedChoice: (_key: string, usual: string) => { const [value, set] = react.useState(usual); return [value, react.useCallback(set, [])]; } },
    "@/hooks/use-steady-actions": { useSteadyActions: (actions: unknown) => actions },
    "@/hooks/use-media-rail-width": withPlain({ useMediaRailWidth: () => ({ rootStyle: {} }) }),
    "@/hooks/use-llama-update-check": { useLlamaUpdateCheck: () => ({ status: null, apply: async () => ({ ok: true }) }) },
    "@/features/tour": withPlain({ useGuidedTourController: () => ({ tourProps: {} }) }),
    "@/features/create": withPlain({ useCreateView: create(() => ({ setPanelOpen: () => {}, setViewing: () => {}, setFavorites: () => {}, viewing: null, favorites: false })), usePictures: () => [], useOnlyFavorites: () => false }),
    "@/features/create/library-examples": { useExampleElsewhere: () => () => {} },
    "@/features/library/store": withPlain({ useLibraryStore: create(() => ({ items: [], refresh: async () => {} })) }),
    "@/lib/gallery-flags": { subscribeGalleryChanged: () => () => {} },
    "@/lib/model-lifecycle-events": withPlain({ subscribeModelLifecycle: () => () => {}, subscribeModelDeleted: () => () => {} }),
    "@/lib/keep-unchanged": { keepUnchanged },
    "@/lib/last-prompt": lastPrompt,
    "@/lib/toast": { toast },
    "@/lib/model-error-message": { modelErrorParts: (summary: string) => ({ summary }) },
    "@/lib/evicted-toast": withPlain({ evictedSlotsFrom: () => [], evictedToastOptions: () => ({}) }),
    "@/lib/utils": { cn: () => "" },
    "@/features/settings": withPlain({ useVoiceSettingsStore: create(() => ({ sttProviderId: "", sttProviderModel: "" })) }),
    "@tanstack/react-router": {
      useNavigate: () => async ({ search }: any) => { world.address = typeof search === "function" ? search(world.address) : search; },
      useSearch: () => world.address,
    },
  };
  const audioStubs: Record<string, unknown> = {
    "api.ts": withPlain({
      getAudioDownloadPlan: async () => ({ entries: [] }),
      listAudioGallery: async () => ({ audio: [], has_more: false, next: null }),
      getAudioClip: async () => world.detail,
      listVoices: async () => [{ id: "mine", name: "Anna", tags: [], transcript: "Hi" }],
      fetchAudioCatalog: async () => ({ models: [] }),
      fetchConnectionVoices: async (_id: string, name: string) => ["alloy", ...(name === "tts-1" ? [] : ["verse"])].map((id) => ({ id, name: id })),
      audioSlotRoutingId: () => null,
      transcribeAudioInput: async () => {
        await new Promise((done) => setTimeout(done, 5));
        return { text: "the words", language: null, model: "x" };
      },
      generateAudio: async (text: string, { audio_options, audio_instructions, audio_language }: any) => {
        const made = {
          model: world.open, text, options: audio_options, style: audio_instructions, tool: "speak",
          ...(audio_language && { language: audio_language }),
        };
        await make(made);
        return { clip_id: null, model: made.model, audio: { data: "" }, choices: [{}] };
      },
      runAudio: async (request: any) => {
        const made = { model: world.open, text: request.text, voice: request.inputs?.reference?.voice_id, options: request.music ?? request.options, tool: request.workflow };
        await make(made);
        return { clips: [], model: made.model };
      },
    }),
    "records/sound-tools-api.ts": withPlain({
      readModelOptions: async (id: string) => ({ ...about(id), active_model: id }),
    }),
    "transcribe-api.ts": withPlain({
      fetchSttCapabilities: async () => ({}),
      transcribeSourceWithProgress: async (_ref: unknown, name: string, { model: id }: any) => {
        await make({ model: id, text: name, tool: "transcribe" });
        return { text: "words", model: id, record: null, segments: [], words: [] };
      },
    }),
    "story/story-news.ts": { useStoryNews: (_onPage: boolean, open: (way: string) => void) => void (world.openStory = open) },
    "components/settings-slot.tsx": { SettingsSlot: { Provider: "Provider" } },
    "components/mark-menu.tsx": { useMarkMenu: () => ({ toggle: null, menu: null, field: {} }) },
    "simple/tool-boxes.tsx": withPlain({
      BARE: {},
      useLyrics: ({ lyrics, onLyrics }: any) => ({ text: lyrics, shown: lyrics !== "", needed: false, write: onLyrics, toggle: () => onLyrics("") }),
    }),
  };
  const modules = new Map<string, any>();
  const quick = (run: () => void, ms = 0) => setTimeout(run, ms / 100);
  const load = (file: string): any => {
    const known = modules.get(file);
    if (known) return known.exports;
    const module = { exports: {} };
    modules.set(file, module);
    new Function("require", "module", "exports", "setTimeout", "setInterval", "window", "document", compiled(file))(
      (name: string) => need(name, file), module, module.exports, quick, () => 0,
      { setTimeout: quick, setInterval: () => 0, clearInterval: () => {}, addEventListener: () => {}, removeEventListener: () => {}, dispatchEvent: () => {} },
      { getElementById: () => null, addEventListener: () => {}, removeEventListener: () => {}, hidden: false },
    );
    return module.exports;
  };
  const DRAWN = /\.tsx$/;
  const REAL_TSX = ahead
    ? /audio-page\.tsx$|audio\/hooks\/|audio\/tools\/|settings-ahead\.tsx$/
    : /audio-page\.tsx$|audio\/hooks\/|audio\/tools\//;
  const others = new Map<string, unknown>();
  const need = (name: string, from: string): unknown => {
    if (name in stubs) return stubs[name];
    const base = name.startsWith("@/") ? join(SRC, name.slice(2)) : name.startsWith(".") ? join(dirname(from), name) : null;
    const file = base && [base, `${base}.ts`, `${base}.tsx`, join(base, "index.ts"), join(base, "index.tsx")].find((path) => existsSync(path) && statSync(path).isFile());
    const at = file ? file.replaceAll("\\", "/") : "";
    const own = file && audioStubs[at.slice(AUDIO.length + 1)];
    if (own) return own;
    if (file && (file.startsWith(AUDIO) ? !DRAWN.test(at) || REAL_TSX.test(at) : /model-catalog\.ts$|dictation-models\.ts$/.test(at)))
      return load(file);
    const key = file ?? name;
    if (!others.has(key)) others.set(key, plain());
    return others.get(key);
  };
  const { AudioPage } = load(join(AUDIO, "audio-page.tsx"));
  const audio = (path: string) => load(join(AUDIO, path));
  const simple = audio("stores/simple-mode.ts").useSimpleMode;
  const clones = audio("stores/audio-clone-store.ts").useAudioCloneStore;
  const edits = audio("stores/audio-edit-store.ts").useAudioEditStore;
  const songs = audio("stores/audio-music-store.ts").useAudioMusicStore;
  const heard = audio("stores/audio-transcribe-store.ts").useAudioTranscribeStore;

  simple.setState({ sides });
  const view = open(AudioPage, () => ({ active: world.active }));
  const settle = async () => {
    for (let i = 0; i < 3; i++) {
      await view.settle();
      await new Promise((done) => setTimeout(done, 12));
    }
    await view.settle();
  };
  await settle();
  const one = (type: string): Element => view.find(type)[0];
  const box = () => (one("Box") ?? one("TranscribePage")).props;
  const selector = () => (one("ModelSelector") ?? box().frame.picker.props.children).props;
  const act = async (run: () => unknown) => { run(); await settle(); };
  return {
    world, simple, clones, edits, songs, heard, settle, audio, story: audio("story/story-run.ts"), find: view.find,
    picker: () => selector().value as string,
    getting: () => { const now = (box().frame ?? box()).getting; return now && { id: now.id, line: now.line, opening: now.opening, stop: now.onStop }; },
    asked: () => { const now = box().frame ?? box(); return now.getting ? null : now.asked; },
    waits: () => (box().frame ?? box()).waits as boolean,
    voice: () => one("VoiceChip")?.props.voice,
    settings: () => one("SettingsAhead")?.props.model ?? one("RunSettings")?.props.status?.active_model,
    type: (text: string) => act(() => one("SpeechBox").props.onText(text)),
    describe: (text: string) => act(() => one("MusicBox").props.onText(text)),
    press: () => act(() => (box().run?.onRun ?? box().onRun)()),
    get: () => act(() => (box().frame ?? box()).onGet()),
    stop: () => act(() => (box().frame ?? box()).getting.onStop()),
    pick: (id: string, meta: object = {}) => act(() => selector().onValueChange(id, {
      source: "hub", isLora: false, isGguf: true, ggufFilename: `${id.split("/").at(-1)}/q8_0.gguf`, ggufVariant: "Q8_0",
      isDownloaded: world.here.has(id) || listening.here.has(id), ...meta,
    })),
    tool: (id: string) => act(() => one("ToolBar").props.onPick(id)),
    toolNow: () => one("SimplePage").props.tool as string,
    voices: () => one("SimpleVoices").props,
    go: (active: boolean) => act(() => { world.active = active; }),
    act,
  };
}
