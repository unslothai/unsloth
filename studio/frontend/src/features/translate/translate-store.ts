// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import {
  BROWSER_ACCOUNT_FENCE_KEY,
  BROWSER_ACCOUNT_KEY,
  accountTransitionPending,
  sameBrowserAccount,
} from "@/lib/account-transition";
import { isTauri } from "@/lib/api-base";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { keepUnchanged } from "@/lib/keep-unchanged";
import type { ImageOverlaySource } from "./image-overlay-dialog";
import {
  DEFAULT_TARGET_LANGUAGE,
  findTranslateLanguage,
  suggestedTargetLanguage,
  translatesLanguage,
} from "./languages";
import {
  CHAT_TRANSLATE_MODEL,
  CUSTOM_TRANSLATE_MODEL,
  type CustomTranslateModel,
  DEFAULT_TRANSLATE_MODEL,
  type TranslateModelId,
  type TranslatePromptKind,
  isTranslateModelId,
  migrateTranslateModelId,
  parseCustomTranslateModel,
  translateModelKey,
  translatePromptKind,
  translatePromptModel,
} from "./models";
import {
  addTranslateHistory,
  clearTranslateHistory,
  importTranslateHistory,
  loadTranslateHistory,
  loadTranslateModel,
  removeTranslateHistory,
  saveTranslateModel,
} from "./history-api";
import {
  type TranslateHistoryEntry,
  addHistoryEntryUncapped,
  parseHistory,
} from "./translate-history";
import {
  type TranslatePhase,
  TranslateRunError,
  type TranslateRunErrorCode,
  runTranslation,
} from "./translate-runner";
import {
  TRANSLATE_MODES,
  TRANSLATE_TONES,
  type TranslateMode,
  type TranslatePromptOptions,
  type TranslateTone,
  clipText,
} from "./translate-text";
import { type LanguagePair, parseSampling } from "./translate-settings";

const PREFS_KEY = "unsloth_translate_prefs";
const LEGACY_HISTORY_KEY = "unsloth_translate_history";
const RECENT_LANGUAGES = 3;
export const AUTO_SOURCE = "auto";
export const TRANSLATE_SOURCE_MAX_CHARS = 50_000;

export type TranslatePrefs = {
  from: string;
  target: string;
  recentSources: string[];
  recentTargets: string[];
  modelId: TranslateModelId;
  customModel: CustomTranslateModel | null;
  mode: TranslateMode;
  tone: TranslateTone;
  showPrompt: boolean;
  customPrompts: Partial<Record<TranslatePromptKind, string>>;
  autoTranslate: boolean;
  saveHistory: boolean;
  keepNames: boolean;
  autoCopy: boolean;
  markdown: boolean;
  scrollSync: boolean;
  bidirectional: boolean;
  languagePair: LanguagePair;
  /** null = model default. */
  temperature: number | null;
  topP: number | null;
};

export type TranslateError =
  | { code: TranslateRunErrorCode; message?: undefined }
  | { code: "other"; message: string };

type Result = {
  clipped: boolean;
  sourceFile: string | null;
  source: string;
  from: string;
  target: string;
  mode: TranslateMode;
  tone: TranslateTone;
  keepNames: boolean;
  modelKey: string;
  custom: string | null;
  customName: string | null;
  sampling: string;
};

type TranslateState = {
  prefs: TranslatePrefs;
  history: TranslateHistoryEntry[];
  source: string;
  output: string;
  phase: TranslatePhase | null;
  error: TranslateError | null;
  result: Result | null;
  attempt: Result | null;
  historyUnsaved: boolean;
  clipped: boolean;
  sourceFile: string | null;
  imageSource: (ImageOverlaySource & { text: string }) | null;
  /** Models that served a translation this session: translating as you type never starts a download. */
  readyModels: string[];
  autoCopies: number;
  setSource: (
    source: string,
    opened?: boolean,
    inputType?: string,
    overflow?: boolean,
    whole?: boolean,
  ) => void;
  setPrefs: (patch: Partial<TranslatePrefs>) => void;
  setFrom: (from: string) => void;
  setTarget: (target: string) => void;
  swap: (detected?: string | null) => void;
  outputToSource: () => void;
  /** `auto` runs come from typing: each replaces the draft's previous auto entry in the history. */
  translate: (options?: { auto?: boolean }) => Promise<void>;
  setModelReady: (modelKey: string, ready: boolean) => void;
  stop: () => void;
  clear: () => void;
  restore: (entry: TranslateHistoryEntry) => void;
  syncHistory: () => Promise<void>;
  syncModel: () => Promise<void>;
  removeHistory: (id: string) => void;
  clearHistory: (ids: string[]) => void;
};

function readJson(key: string): unknown {
  try {
    const raw = window.localStorage.getItem(key);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

function writeJson(key: string, value: unknown): boolean {
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
    return true;
  } catch {
    return false;
  }
}

export function languageTabs(
  current: string,
  recent: readonly string[],
): string[] {
  if (current === AUTO_SOURCE || recent.includes(current)) return [...recent];
  return [current, ...recent].slice(0, RECENT_LANGUAGES);
}

function withLanguage(tabs: string[], code: string): string[] {
  return tabs.includes(code)
    ? tabs
    : [code, ...tabs].slice(0, RECENT_LANGUAGES);
}

export function translatesWithDedicated(
  prefs: Pick<TranslatePrefs, "modelId" | "customModel">,
): boolean {
  return (
    translatePromptKind(
      translatePromptModel(prefs.modelId, prefs.customModel),
    ) === "dedicated"
  );
}

const suggestedTarget = () =>
  typeof navigator === "undefined"
    ? DEFAULT_TARGET_LANGUAGE
    : suggestedTargetLanguage(navigator.languages ?? []);

/** Hy-MT drops a chat-only pick; recent tabs keep it for the next chat model. */
function fitLanguages(prefs: TranslatePrefs): TranslatePrefs {
  if (!translatesWithDedicated(prefs)) return prefs;
  const fits = (code: string) => translatesLanguage(code, true);
  const from =
    prefs.from === AUTO_SOURCE || fits(prefs.from) ? prefs.from : AUTO_SOURCE;
  const target = fits(prefs.target)
    ? prefs.target
    : (prefs.recentTargets.find(fits) ?? suggestedTarget());
  return from === prefs.from && target === prefs.target
    ? prefs
    : { ...prefs, from, target };
}

function defaultLanguagePair(): LanguagePair {
  const first = suggestedTarget();
  return [first, first === "en" ? "zh" : "en"];
}

function usableModelId(
  value: unknown,
  customModel: CustomTranslateModel | null,
): TranslateModelId | null {
  const id = migrateTranslateModelId(value);
  return isTranslateModelId(id) &&
    id !== CHAT_TRANSLATE_MODEL &&
    (id !== CUSTOM_TRANSLATE_MODEL || customModel)
    ? id
    : null;
}

type SharedModel = Pick<TranslatePrefs, "modelId" | "customModel">;
const sharedModel = ({ modelId, customModel }: SharedModel): SharedModel => ({
  modelId,
  customModel,
});
const sameModel = (a: SharedModel, b: SharedModel) =>
  JSON.stringify(sharedModel(a)) === JSON.stringify(sharedModel(b));
let modelPicks = 0;
let unsentPick = false;
// What this device publishes and last saw on the account, apart from an opened History entry's model.
let picked: SharedModel | null = null;
let knownShared: string | null = null;
const saveShared = async (prefs: SharedModel) => {
  const model = picked ?? sharedModel(prefs);
  await saveTranslateModel(model);
  knownShared = JSON.stringify(model);
};

function loadPrefs(): TranslatePrefs {
  const saved = (readJson(PREFS_KEY) ?? {}) as Partial<TranslatePrefs>;
  const known = (code: unknown): code is string =>
    typeof code === "string" && findTranslateLanguage(code) !== undefined;
  const customModel = parseCustomTranslateModel(saved.customModel);
  return fitLanguages({
    from: known(saved.from) ? saved.from : AUTO_SOURCE,
    target: known(saved.target) ? saved.target : suggestedTarget(),
    recentSources: Array.isArray(saved.recentSources)
      ? saved.recentSources.filter(known).slice(0, RECENT_LANGUAGES)
      : [],
    recentTargets: Array.isArray(saved.recentTargets)
      ? saved.recentTargets.filter(known).slice(0, RECENT_LANGUAGES)
      : [],
    modelId:
      usableModelId(saved.modelId, customModel) ?? DEFAULT_TRANSLATE_MODEL,
    customModel,
    mode: TRANSLATE_MODES.includes(saved.mode as TranslateMode)
      ? (saved.mode as TranslateMode)
      : "automatic",
    tone: TRANSLATE_TONES.includes(saved.tone as TranslateTone)
      ? (saved.tone as TranslateTone)
      : "default",
    showPrompt: saved.showPrompt === true,
    customPrompts: Object.fromEntries(
      (["dedicated", "chat"] as const)
        .map((kind) => [kind, saved.customPrompts?.[kind]] as const)
        .filter(
          (entry): entry is [TranslatePromptKind, string] =>
            typeof entry[1] === "string" && entry[1].trim() !== "",
        ),
    ),
    autoTranslate: saved.autoTranslate === true,
    saveHistory: saved.saveHistory !== false,
    keepNames: saved.keepNames === true,
    autoCopy: saved.autoCopy === true,
    markdown: saved.markdown === true,
    scrollSync: saved.scrollSync === true,
    bidirectional: saved.bidirectional === true,
    languagePair:
      Array.isArray(saved.languagePair) &&
      saved.languagePair.length === 2 &&
      saved.languagePair.every(known) &&
      saved.languagePair[0] !== saved.languagePair[1]
        ? [saved.languagePair[0], saved.languagePair[1]]
        : defaultLanguagePair(),
    temperature: parseSampling(saved.temperature, "temperature"),
    topP: parseSampling(saved.topP, "topP"),
  });
}

function readStorage(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function removeStorage(key: string): void {
  try {
    window.localStorage.removeItem(key);
  } catch {
    return;
  }
}

const accountStorage = { getItem: readStorage };
let historyAccount = readStorage(BROWSER_ACCOUNT_KEY);
function historyAllowed(): boolean {
  if (
    accountTransitionPending() ||
    readStorage(BROWSER_ACCOUNT_FENCE_KEY) ||
    !sameBrowserAccount(historyAccount, accountStorage)
  ) {
    return false;
  }
  historyAccount = readStorage(BROWSER_ACCOUNT_KEY);
  return true;
}

let historyQueue: Promise<unknown> = Promise.resolve();
function queueHistory(task: () => Promise<void>): Promise<void> {
  const run = async () => {
    if (!historyAllowed()) return;
    await task();
  };
  const next = historyQueue.then(run, run);
  historyQueue = next.catch(() => undefined);
  return next;
}

function mutateHistory(
  change: (history: TranslateHistoryEntry[]) => TranslateHistoryEntry[],
  request: () => Promise<unknown>,
): void {
  if (!historyAllowed()) return;
  const show = (history: TranslateHistoryEntry[]) =>
    useTranslateStore.setState({ history });
  const before = useTranslateStore.getState().history;
  const after = change(before);
  show(after);
  void queueHistory(async () => {
    try {
      const saved = await request();
      if (historyAllowed()) show(parseHistory(saved));
    } catch {
      if (!historyAllowed()) return;
      try {
        const saved = await loadTranslateHistory();
        if (historyAllowed()) show(parseHistory(saved));
      } catch {
        if (historyAllowed() && useTranslateStore.getState().history === after)
          show(before);
      }
    }
  });
}

function savedSettings(
  raw: string | undefined,
):
  | (Pick<Result, "modelKey" | "mode" | "tone" | "keepNames"> &
      Pick<TranslatePrefs, "temperature" | "topP">)
  | null {
  try {
    const [modelKey, mode, tone, keepNames, , sampling] = JSON.parse(raw ?? "");
    if (
      typeof modelKey === "string" &&
      TRANSLATE_MODES.includes(mode) &&
      TRANSLATE_TONES.includes(tone) &&
      typeof keepNames === "boolean"
    )
      return {
        modelKey,
        mode,
        tone,
        keepNames,
        temperature: parseSampling(sampling?.temperature, "temperature"),
        topP: parseSampling(sampling?.top_p, "topP"),
      };
  } catch {
    return null;
  }
  return null;
}

function resultOf(
  source: string,
  prefs: TranslatePrefs,
  clipped: boolean,
  sourceFile: string | null,
): Result {
  return {
    source,
    clipped,
    sourceFile,
    from: prefs.from,
    target: prefs.target,
    mode: prefs.mode,
    tone: prefs.tone,
    keepNames: prefs.keepNames,
    modelKey: translateModelKey(prefs.modelId, prefs.customModel),
    custom: customPromptOf(prefs),
    customName:
      prefs.modelId === CUSTOM_TRANSLATE_MODEL
        ? (prefs.customModel?.name ?? null)
        : null,
    sampling: samplingKey(prefs),
  };
}

export function samplingKey(
  prefs: Pick<TranslatePrefs, "temperature" | "topP">,
): string {
  return JSON.stringify(samplingOverrides(prefs));
}

export function customPromptOf(
  prefs: Pick<TranslatePrefs, "modelId" | "customModel" | "customPrompts">,
): string | null {
  const model = translatePromptModel(prefs.modelId, prefs.customModel);
  return prefs.customPrompts[translatePromptKind(model)] ?? null;
}

export function translatePromptOptions(
  prefs: Pick<
    TranslatePrefs,
    | "from"
    | "target"
    | "mode"
    | "tone"
    | "modelId"
    | "customModel"
    | "customPrompts"
    | "keepNames"
  >,
): TranslatePromptOptions | null {
  const target = findTranslateLanguage(prefs.target);
  if (!target) return null;
  return {
    sourceName: findTranslateLanguage(prefs.from)?.name ?? null,
    targetName: target.name,
    mode: prefs.mode,
    tone: prefs.tone,
    custom: customPromptOf(prefs),
    keepNames: prefs.keepNames,
    sourceCode: prefs.from === AUTO_SOURCE ? null : prefs.from,
  };
}

// No execCommand fallback: it steals focus mid-typing.
async function copyWithoutFocus(text: string): Promise<boolean> {
  if (isTauri) return copyToClipboard(text);
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

export function samplingOverrides(
  prefs: Pick<TranslatePrefs, "temperature" | "topP">,
): { temperature?: number; top_p?: number } {
  return {
    ...(prefs.temperature !== null && { temperature: prefs.temperature }),
    ...(prefs.topP !== null && { top_p: prefs.topP }),
  };
}

let controller: AbortController | null = null;
// Queued history writes can finish after the next draft has started.
let draft: { autoEntryId: string | null } = { autoEntryId: null };
let flushStreamed: (() => void) | null = null;

// One render per frame: a render per streamed token overruns React's nested update limit.
const nextFrame = (callback: () => void): (() => void) => {
  if (typeof requestAnimationFrame === "function") {
    const id = requestAnimationFrame(callback);
    return () => cancelAnimationFrame(id);
  }
  const id = setTimeout(callback, 16);
  return () => clearTimeout(id);
};

function sameDraft(a: string, b: string): boolean {
  let common = 0;
  while (common < a.length && common < b.length && a[common] === b[common])
    common++;
  return common > 0 && common >= Math.min(a.length, b.length) / 2;
}

const normalizeEol = (text: string) => text.replace(/\r\n?/g, "\n");
const sameSource = (a: string, b: string) =>
  a === b || normalizeEol(a) === normalizeEol(b);

function changedRange(before: string, after: string) {
  let start = 0;
  while (
    start < before.length &&
    start < after.length &&
    before[start] === after[start]
  )
    start++;
  let end = 0;
  while (
    end < before.length - start &&
    end < after.length - start &&
    before[before.length - 1 - end] === after[after.length - 1 - end]
  )
    end++;
  return { start, end };
}

type DraftMetadata = Pick<TranslateState, "clipped" | "sourceFile">;
type DraftEdit = {
  start: number;
  removed: string;
  added: string;
  before: DraftMetadata;
  after: DraftMetadata;
};
const undo: DraftEdit[] = [];
const redo: DraftEdit[] = [];
function resetEdits() {
  undo.length = redo.length = 0;
}

function restoreEdit(
  before: string,
  next: string,
  backwards: boolean,
): DraftMetadata | undefined {
  const from = backwards ? undo : redo;
  const to = backwards ? redo : undo;
  let text = before;
  for (let i = from.length - 1; i >= 0; i--) {
    const edit = from[i];
    const [remove, insert] = backwards
      ? [edit.added, edit.removed]
      : [edit.removed, edit.added];
    text =
      text.slice(0, edit.start) +
      insert +
      text.slice(edit.start + remove.length);
    if (text === next) {
      while (from.length > i) to.push(from.pop()!);
      return backwards ? edit.before : edit.after;
    }
  }
  resetEdits();
  return undefined;
}

let shownQuarter = 0;

export const useTranslateStore = create<TranslateState>((set, get) => ({
  prefs: loadPrefs(),
  history: [],
  source: "",
  output: "",
  phase: null,
  error: null,
  result: null,
  attempt: null,
  historyUnsaved: false,
  clipped: false,
  sourceFile: null,
  imageSource: null,
  readyModels: [],
  autoCopies: 0,

  setSource: (source, opened = false, inputType, overflow = false, whole) => {
    const { source: previous, clipped, sourceFile } = get();
    // The textarea normalizes line endings on its first edit of an opened file.
    const before = normalizeEol(previous);
    const next = clipText(source, TRANSLATE_SOURCE_MAX_CHARS);
    const { start, end } = changedRange(before, next);
    const replaces =
      !inputType?.startsWith("delete") &&
      (whole ?? before.length - start - end > before.length / 2);
    const empty = next.trim() === "";
    // Subtitles share timestamps, so only a whole selection drops sourceFile.
    let metadata: DraftMetadata = {
      clipped: !empty && (overflow || next !== source || (clipped && !opened && !replaces)),
      sourceFile: empty || opened || (whole && replaces) ? null : sourceFile,
    };
    if (inputType === undefined || opened) {
      resetEdits();
    } else if (inputType === "historyUndo" || inputType === "historyRedo") {
      metadata = restoreEdit(before, next, inputType === "historyUndo") ?? metadata;
    } else {
      redo.length = 0;
      undo.push({
        start,
        removed: before.slice(start, before.length - end),
        added: next.slice(start, next.length - end),
        before: { clipped, sourceFile },
        after: metadata,
      });
    }
    if (empty) {
      draft = { autoEntryId: null };
      get().stop();
      set({
        source: next,
        output: "",
        error: null,
        result: null,
        attempt: null,
        ...metadata,
      });
      return;
    }
    set({ source: next, ...metadata });
  },

  setPrefs: (patch) => {
    const before = get().prefs;
    const prefs = fitLanguages({ ...before, ...patch });
    set({ prefs });
    writeJson(PREFS_KEY, prefs);
    if (sameModel(prefs, before)) return;
    modelPicks += 1;
    picked = sharedModel(prefs);
    void queueHistory(async () => {
      try {
        await saveShared(get().prefs);
        unsentPick = false;
      } catch {
        unsentPick = true;
      }
    });
  },

  setFrom: (from) => {
    const { prefs } = get();
    if (from === prefs.from) return;
    // The shown tabs: Detect must not drop one saved before recentSources.
    const shown = languageTabs(prefs.from, prefs.recentSources);
    get().setPrefs({
      from,
      recentSources: from === AUTO_SOURCE ? shown : withLanguage(shown, from),
    });
  },

  setTarget: (target) => {
    const { prefs } = get();
    if (target === prefs.target) return;
    get().setPrefs({
      target,
      recentTargets: withLanguage(
        languageTabs(prefs.target, prefs.recentTargets),
        target,
      ),
    });
  },

  swap: (detected) => {
    const state = get();
    const { prefs, output, phase, result } = state;
    const from = prefs.from === AUTO_SOURCE ? detected : prefs.from;
    if (!from || !findTranslateLanguage(from) || phase) return;
    // Text already in the target: a swap would leave auto-detection nothing to do.
    if (prefs.from === AUTO_SOURCE && from === prefs.target) return;
    // Only a finished translation of the current draft replaces it; an edit is never lost.
    const current = output && result !== null && !translationIsStale(state);
    get().setFrom(prefs.target);
    get().setTarget(from);
    if (current) {
      resetEdits();
      set({
        source: clipText(output, TRANSLATE_SOURCE_MAX_CHARS),
        output: "",
        error: null,
        result: null,
        attempt: null,
        clipped: result.clipped || output.length > TRANSLATE_SOURCE_MAX_CHARS,
      });
    }
  },

  outputToSource: () => {
    const { output, result, attempt, prefs, phase } = get();
    if (!output || phase) return;
    resetEdits();
    const run = result ?? attempt;
    const next = clipText(output, TRANSLATE_SOURCE_MAX_CHARS);
    get().setFrom(run?.target ?? prefs.target);
    set({
      source: next,
      sourceFile: next.trim() === "" ? null : (run?.sourceFile ?? null),
      output: "",
      error: null,
      result: null,
      attempt: null,
      clipped:
        (run?.clipped ?? false) ||
        output.length > TRANSLATE_SOURCE_MAX_CHARS,
    });
  },

  setModelReady: (modelKey, ready) => {
    const { readyModels } = get();
    if (readyModels.includes(modelKey) === ready) return;
    set({
      readyModels: ready
        ? [...readyModels, modelKey]
        : readyModels.filter((key) => key !== modelKey),
    });
  },

  translate: async (options) => {
    const auto = options?.auto === true;
    const runDraft = draft;
    const { source, prefs, clipped, sourceFile } = get();
    const prompt = translatePromptOptions(prefs);
    if (!prompt || source.trim() === "") return;
    controller?.abort();
    const run = new AbortController();
    controller = run;
    const current = () => controller === run;
    const request = resultOf(source, prefs, clipped, sourceFile);
    set({
      phase: { kind: "preparing" },
      error: null,
      output: "",
      result: null,
      attempt: request,
    });
    let streamed: string | null = null;
    let cancelFrame: (() => void) | null = null;
    const dropFrame = () => {
      cancelFrame?.();
      cancelFrame = null;
      streamed = null;
    };
    const flushOutput = () => {
      cancelFrame?.();
      cancelFrame = null;
      if (streamed !== null && current()) set({ output: streamed });
      streamed = null;
    };
    flushStreamed = flushOutput;
    const release = () => {
      if (flushStreamed === flushOutput) flushStreamed = null;
    };
    try {
      const { output, model } = await runTranslation({
        text: source,
        prompt,
        modelId: prefs.modelId,
        custom: prefs.customModel,
        sampling: samplingOverrides(prefs),
        signal: run.signal,
        onPhase: (phase) => current() && set({ phase }),
        onOutput: (text) => {
          if (!current()) return;
          streamed = text;
          cancelFrame ??= nextFrame(flushOutput);
        },
      });
      dropFrame();
      release();
      if (!current()) return;
      controller = null;
      const state = get();
      set({
        phase: null,
        output,
        result: request,
        historyUnsaved: false,
        readyModels: state.readyModels.includes(request.modelKey)
          ? state.readyModels
          : [...state.readyModels, request.modelKey],
      });
      if (state.prefs.autoCopy && output.trim()) {
        void copyWithoutFocus(output).then((copied) => {
          if (copied && get().result === request)
            set({ autoCopies: get().autoCopies + 1 });
        });
      }
      if (!state.prefs.saveHistory) return;
      const from = prefs.from === AUTO_SOURCE ? null : prefs.from;
      const settings = JSON.stringify([
        request.modelKey,
        request.mode,
        request.tone,
        request.keepNames,
        request.custom,
        // Omitted at defaults so settings match older entries.
        ...(request.sampling === "{}" ? [] : [JSON.parse(request.sampling)]),
      ]);
      await queueHistory(async () => {
        if (!get().prefs.saveHistory) return;
        const stored = get().history;
        const { autoEntryId } = runDraft;
        const previous =
          auto && autoEntryId
            ? stored.find((entry) => entry.id === autoEntryId)
            : undefined;
        const replaces =
          previous !== undefined &&
          previous.target === prefs.target &&
          previous.from === from &&
          previous.settings === settings &&
          sameDraft(previous.source, source);
        const rest = replaces
          ? stored.filter((entry) => entry.id !== previous.id)
          : stored;
        const added = addHistoryEntryUncapped(rest, {
          source,
          output,
          target: prefs.target,
          from,
          model,
          settings,
          clipped,
        });
        if (added[0] === rest[0]) return;
        const kept = new Set(added.map((entry) => entry.id));
        try {
          const saved = await addTranslateHistory(
            added[0],
            stored
              .filter((entry) => !kept.has(entry.id))
              .map((entry) => entry.id),
          );
          if (!historyAllowed()) return;
          const history = parseHistory(saved);
          const stays = history.some((entry) => entry.id === added[0].id);
          if (stays) runDraft.autoEntryId = auto ? added[0].id : null;
          set({
            history,
            ...(!stays && get().result === request && { historyUnsaved: true }),
          });
        } catch {
          if (historyAllowed() && get().result === request)
            set({ historyUnsaved: true });
        }
      });
    } catch (error) {
      flushOutput();
      release();
      if (!current()) return;
      controller = null;
      if (
        run.signal.aborted ||
        (error instanceof DOMException && error.name === "AbortError")
      ) {
        set({ phase: null });
        return;
      }
      set({
        phase: null,
        error:
          error instanceof TranslateRunError
            ? { code: error.code }
            : {
                code: "other",
                message: error instanceof Error ? error.message : String(error),
              },
      });
    }
  },

  stop: () => {
    if (!controller) return;
    flushStreamed?.();
    flushStreamed = null;
    controller.abort();
    controller = null;
    set({ phase: null });
  },

  clear: () => {
    draft = { autoEntryId: null };
    resetEdits();
    get().stop();
    set({
      source: "",
      sourceFile: null,
      output: "",
      error: null,
      result: null,
      attempt: null,
      clipped: false,
    });
  },

  restore: (entry) => {
    resetEdits();
    get().stop();
    const saved = savedSettings(entry.settings);
    if (saved) {
      const { prefs } = get();
      const modelId =
        saved.modelKey ===
        translateModelKey(CUSTOM_TRANSLATE_MODEL, prefs.customModel)
          ? CUSTOM_TRANSLATE_MODEL
          : usableModelId(saved.modelKey, null);
      // The restored model pick stays on this device, and a model read already in flight must not undo it.
      if (modelId && modelId !== prefs.modelId) modelPicks += 1;
      picked ??= sharedModel(prefs);
      const next = fitLanguages({
        ...prefs,
        mode: saved.mode,
        tone: saved.tone,
        keepNames: saved.keepNames,
        temperature: saved.temperature,
        topP: saved.topP,
        ...(modelId && { modelId }),
      });
      set({ prefs: next });
      writeJson(PREFS_KEY, next);
    }
    const target = findTranslateLanguage(entry.target) ? entry.target : null;
    const from =
      entry.from && findTranslateLanguage(entry.from)
        ? entry.from
        : AUTO_SOURCE;
    if (target) get().setTarget(target);
    get().setFrom(from);
    const sourceFile = sameSource(entry.source, get().source)
      ? get().sourceFile
      : null;
    const clipped =
      entry.clipped ?? entry.source.length >= TRANSLATE_SOURCE_MAX_CHARS - 1;
    const attempt = resultOf(entry.source, get().prefs, clipped, sourceFile);
    // Hy-MT2 may refuse saved languages: output reads stale, and `attempt` blocks an as-you-type rerun.
    set({
      source: entry.source,
      sourceFile,
      output: entry.output,
      error: null,
      result: { ...attempt, from, ...(target ? { target } : {}) },
      attempt,
      historyUnsaved: false,
      clipped,
    });
  },

  syncHistory: () =>
    queueHistory(async () => {
      const legacy = parseHistory(readJson(LEGACY_HISTORY_KEY));
      let saved: unknown;
      if (legacy.length) {
        try {
          saved = await importTranslateHistory(legacy);
          if (!historyAllowed()) return;
          removeStorage(LEGACY_HISTORY_KEY);
        } catch {
          if (!historyAllowed()) return;
          saved = await loadTranslateHistory();
          if (!historyAllowed()) return;
          // Re-importing after a lost reply would undo deletes; one kept id proves it committed.
          const ids = new Set(parseHistory(saved).map((entry) => entry.id));
          if (legacy.some((entry) => ids.has(entry.id)))
            removeStorage(LEGACY_HISTORY_KEY);
        }
      } else {
        saved = await loadTranslateHistory();
        if (!historyAllowed()) return;
      }
      const history = parseHistory(saved);
      // A new list now and then: the rows of an unchanged one would still say "Today" after midnight.
      const quarter = Math.floor(Date.now() / 900_000);
      set({
        history:
          quarter === shownQuarter
            ? keepUnchanged(history, get().history)
            : history,
      });
      shownQuarter = quarter;
    }).catch(() => undefined),

  syncModel: () => {
    const picks = modelPicks;
    return queueHistory(async () => {
      const remote =
        (await loadTranslateModel()) as Partial<SharedModel> | null;
      if (!historyAllowed() || picks !== modelPicks) return;
      const { prefs } = get();
      if (unsentPick || remote == null) {
        if (unsentPick || (picked ?? prefs).modelId !== DEFAULT_TRANSLATE_MODEL)
          await saveShared(prefs);
        unsentPick = false;
        return;
      }
      const customModel =
        parseCustomTranslateModel(remote.customModel) ?? prefs.customModel;
      const modelId = usableModelId(remote.modelId, customModel);
      if (!modelId) return;
      const seen = JSON.stringify(sharedModel({ modelId, customModel }));
      if (seen === knownShared) return;
      knownShared = seen;
      picked = sharedModel({ modelId, customModel });
      const next = fitLanguages({ ...prefs, modelId, customModel });
      if (sameModel(next, prefs)) return;
      set({ prefs: next });
      writeJson(PREFS_KEY, next);
    }).catch(() => undefined);
  },

  removeHistory: (id) =>
    mutateHistory(
      (history) => history.filter((entry) => entry.id !== id),
      () => removeTranslateHistory(id),
    ),

  clearHistory: (ids) => {
    // Unsent entries in this browser go too, or the next sync re-adds them.
    if (historyAllowed()) removeStorage(LEGACY_HISTORY_KEY);
    const listed = new Set(ids);
    mutateHistory(
      (history) => history.filter(({ id }) => !listed.has(id)),
      () => clearTranslateHistory(ids),
    );
  },
}));

export type Undo = () => Undo | null;

const ENTRY_PREFS = [
  "from",
  "target",
  "recentSources",
  "recentTargets",
  "modelId",
  "customModel",
  "mode",
  "tone",
  "keepNames",
  "temperature",
  "topP",
] as const satisfies readonly (keyof TranslatePrefs)[];

let putBack: Pick<TranslateState, "source" | "prefs"> | null = null;
// A target picked by hand stays with this text, although its language is detected anew.
export function textWasPutBack(): boolean {
  const { source, prefs } = useTranslateStore.getState();
  return putBack?.source === source && putBack.prefs === prefs;
}

function bringBack(before: TranslateState): void {
  const { attempt, prefs: current, stop } = useTranslateStore.getState();
  const { source, clipped, output, result, error, historyUnsaved, sourceFile, imageSource } = before;
  const prefs: TranslatePrefs = {
    ...current,
    ...Object.fromEntries(ENTRY_PREFS.map((key) => [key, before.prefs[key]])),
  };
  if (!sameModel(prefs, current)) modelPicks += 1;
  writeJson(PREFS_KEY, prefs);
  resetEdits();
  putBack = { source, prefs };
  // The same attempt is this text's own run, which may have finished since.
  if (!attempt || attempt !== before.attempt) {
    stop();
    // Not stopped by the user, only cut off: translating as you type starts it again.
    const redo = before.phase !== null && prefs.autoTranslate;
    useTranslateStore.setState({
      output,
      result,
      error,
      historyUnsaved,
      attempt: redo ? null : before.attempt,
    });
  }
  useTranslateStore.setState({ source, clipped, prefs, sourceFile, imageSource });
}

export function replaceText(replace: () => void): Undo | null {
  flushStreamed?.();
  const before = useTranslateStore.getState();
  replace();
  const { source } = useTranslateStore.getState();
  if (
    before.source.trim() === "" ||
    before.source === source ||
    before.history.some((entry) => entry.source === before.source)
  )
    return null;
  return () => {
    const edited = useTranslateStore.getState().source !== source;
    const again = replaceText(() => bringBack(before));
    return edited ? again : null;
  };
}

export function translationIsStale(
  state: Pick<TranslateState, "result" | "source" | "prefs">,
): boolean {
  const { result, source, prefs } = state;
  return (
    result !== null &&
    (result.source !== source ||
      result.from !== prefs.from ||
      result.target !== prefs.target ||
      result.mode !== prefs.mode ||
      result.tone !== prefs.tone ||
      result.keepNames !== prefs.keepNames ||
      result.custom !== customPromptOf(prefs) ||
      result.sampling !== samplingKey(prefs) ||
      result.modelKey !== translateModelKey(prefs.modelId, prefs.customModel))
  );
}

if (typeof window !== "undefined") {
  window.addEventListener("storage", (event) => {
    // Another window's settings, so its next write does not undo this one's.
    if (event.key === PREFS_KEY || event.key === null) {
      const prefs = loadPrefs();
      if (!sameModel(prefs, useTranslateStore.getState().prefs)) {
        modelPicks += 1;
        picked = sharedModel(prefs);
      }
      useTranslateStore.setState({ prefs });
    }
  });
}
