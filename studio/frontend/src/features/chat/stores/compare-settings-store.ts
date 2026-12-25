// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { shallow } from "zustand/shallow";
import { forgetThreadReads } from "../api/thread-read-cache";
import { isExternalModelId } from "../external-providers";
import { normalizeSavedMinP } from "../lib/min-p-policy";
import { REMEMBERED_MAX_TOKENS_MAX } from "../lib/per-model-params";
import {
  BUILTIN_PRESETS,
  type Preset,
  type PresetOwnedParams,
  RECOMMENDED_SAMPLING_KEYS,
  type RecommendedSamplingKey,
  applyPresetForProvider,
  getPresetOwnedParams,
  getPresetSource,
  isSamePresetConfig,
} from "../presets/preset-policy";
import { DEFAULT_INFERENCE_PARAMS, type InferenceParams } from "../types/runtime";
import { resolveQwenThinkingParams } from "../utils/qwen-sampling-table";
import {
  THREAD_SAMPLING_EDIT_MARKERS,
  THREAD_SCOPED_PARAM_KEYS,
  type ThreadScopedSettings,
  normalizeSavedThreadScopedSettings,
} from "../utils/thread-scoped-settings";
import {
  awaitThreadScopedSettingsWrite,
  capParamsToLoadedContext,
  chatOwnedSamplingKeys as heldSamplingKeys,
  inheritedSystemPrompt as newChatInheritedSystemPrompt,
  mergeThreadScopedSettingsIntoRow,
  sendThreadScopedSettingsBeacon,
  settleThreadScopedSettingsForCopy as settleChatSettingsForCopy,
  threadScopedDefault,
  useChatRuntimeStore,
} from "./chat-runtime-store";
import { type ComparePaneKey, useCompareReasoningStore, withComparePaneReasoning } from "./compare-reasoning-store";

type ChatRuntime = ReturnType<typeof useChatRuntimeStore.getState>;
type Values = Partial<PresetOwnedParams>;

interface Settings {
  values: Values;
  recommended: readonly RecommendedSamplingKey[];
}

/** New chat when the Compare was first changed: what is changed there later stays there. */
interface NewChat extends Settings {
  preset: string;
  byModel: Record<string, Values>;
}

interface CompareSettings extends Settings {
  preset: string;
  models: Record<string, Settings>;
  newChat?: NewChat;
  /** An import leaves its instructions out, so a preset of the same name here does not bring its own. */
  imported?: boolean;
}

interface Change {
  preset?: string;
  set?: Values;
  recommend?: readonly RecommendedSamplingKey[];
  undo?: readonly RecommendedSamplingKey[];
  pick?: boolean;
}

interface Waiting {
  newChat?: NewChat;
  changes: readonly Change[];
}

interface CompareRow extends ThreadScopedSettings {
  maxTokens?: number | null;
  compare?: { preset: string; changed?: string[]; recommended?: string[]; model?: string } | null;
}

interface CompareSettingsState {
  openId: string | null;
  pane?: ComparePaneKey;
  byPair: Record<string, CompareSettings | undefined>;
  waiting: Record<string, Waiting | undefined>;
  maxTokensByChat: Record<string, number | undefined>;
}

const useCompareSettingsStore = create<CompareSettingsState>(() => ({
  openId: null,
  byPair: {},
  waiting: {},
  maxTokensByChat: {},
}));

const OWNED_KEYS = Object.keys(getPresetOwnedParams(DEFAULT_INFERENCE_PARAMS)) as (keyof PresetOwnedParams)[];

const INSTRUCTION_KEYS = ["systemPrompt", "systemVariables"] as const;

function pick<T extends object, K extends keyof T>(from: T, keys: readonly K[]): Pick<T, K> {
  return Object.fromEntries(keys.filter((key) => key in from).map((key) => [key, from[key]])) as Pick<T, K>;
}

function without(values: Values, keys: readonly RecommendedSamplingKey[]): Values {
  return Object.fromEntries(Object.entries(values).filter(([key]) => !(keys as readonly string[]).includes(key)));
}

function recommendation(state: ChatRuntime): InferenceParams {
  const { checkpoint } = state.params;
  if (isExternalModelId(checkpoint)) return DEFAULT_INFERENCE_PARAMS;
  return {
    ...DEFAULT_INFERENCE_PARAMS,
    ...state.loadedSampling,
    maxTokens: REMEMBERED_MAX_TOKENS_MAX,
    ...thinkingSampling(state),
  };
}

function thinkingSampling(state: ChatRuntime) {
  if (!state.supportsReasoning) return null;
  const thinking = state.reasoningAlwaysOn || state.reasoningEnabled;
  return resolveQwenThinkingParams(state.params.checkpoint, thinking, state.activeGgufVariant);
}

function newChatParams(state: ChatRuntime): InferenceParams {
  const defaults = THREAD_SCOPED_PARAM_KEYS.map((key) => [key, threadScopedDefault(key)]);
  return { ...state.params, ...Object.fromEntries(defaults.filter(([, value]) => value !== undefined)) };
}

function newChatNow(state: ChatRuntime): NewChat {
  const held =
    getPresetSource(state.activePreset) === "custom" ? RECOMMENDED_SAMPLING_KEYS : state.presetEditedKeys;
  const params = newChatParams(state);
  const preset = state.customPresets.find(({ name }) => name === state.activePreset);
  const isPresetLimit = preset && capParamsToLoadedContext(state, preset.params).maxTokens === params.maxTokens;
  return {
    preset: state.activePreset,
    values: { ...ownedParams(state, params), ...(isPresetLimit && { maxTokens: preset.params.maxTokens }) },
    recommended: RECOMMENDED_SAMPLING_KEYS.filter((key) => !held.includes(key)),
    byModel: state.rememberParamsPerModel
      ? Object.fromEntries(
          Object.entries(state.paramsByModel).map(([model, params]) => [
            model,
            pick<Values, keyof Values>(normalizeSavedMinP(params), OWNED_KEYS),
          ]),
        )
      : {},
  };
}

function settingsForNewModel(state: ChatRuntime, own: CompareSettings): NewChat {
  if (own.newChat) return own.newChat;
  const now = newChatNow(state);
  const preset = state.customPresets.find(({ name }) => name === own.preset);
  if (preset) {
    const values = { ...getPresetOwnedParams(preset.params), ...(own.imported && pick(now.values, INSTRUCTION_KEYS)) };
    return { ...now, values, recommended: [], byModel: {} };
  }
  return getPresetSource(state.activePreset) === "custom"
    ? { ...now, values: getPresetOwnedParams(DEFAULT_INFERENCE_PARAMS), recommended: RECOMMENDED_SAMPLING_KEYS }
    : now;
}

function modelSettings(state: ChatRuntime, own: CompareSettings): Settings {
  const { checkpoint } = state.params;
  const ran = own.models[checkpoint] ?? { values: {}, recommended: [] };
  const { values, recommended, byModel } = settingsForNewModel(state, own);
  const remembered = byModel[checkpoint] ?? {};
  const follows = recommended.filter(
    (key) =>
      !(key in ran.values) &&
      // A connected model has no load to recommend anything: it keeps what New chat shows.
      !isExternalModelId(checkpoint) &&
      (remembered[key] === undefined || key in (thinkingSampling(state) ?? {})),
  );
  return {
    values: without({ ...values, ...remembered, ...ran.values }, [...follows, ...ran.recommended]),
    recommended: [...new Set([...follows, ...ran.recommended])],
  };
}

function effective(state: ChatRuntime, own: CompareSettings): InferenceParams {
  const model = recommendation(state);
  const { values, recommended } = modelSettings(state, own);
  return {
    ...state.params,
    ...values,
    ...pick(model, [...recommended, ...own.recommended]),
    ...own.values,
  };
}

function paramsIn(state: ChatRuntime, own: CompareSettings | undefined): InferenceParams {
  return capParamsToLoadedContext(state, own ? effective(state, own) : state.params);
}

function presetIn(
  state: ChatRuntime,
  own: CompareSettings | undefined,
): Pick<ChatRuntime, "activePreset" | "activePresetSource"> {
  if (!own) return { activePreset: state.activePreset, activePresetSource: state.activePresetSource };
  const custom = getPresetSource(own.preset) === "custom";
  const preset = custom ? state.customPresets.find(({ name }) => name === own.preset) : BUILTIN_PRESETS[0];
  // Deleted since: its values stay, under no saved name.
  if (!preset) return { activePreset: BUILTIN_PRESETS[0].name, activePresetSource: "modified" };
  const same = custom
    ? isSamePresetConfig(capParamsToLoadedContext(state, preset.params), paramsIn(state, own))
    : isSamePresetConfig(preset.params, { ...preset.params, ...own.values, minPMode: preset.params.minPMode }) &&
      !RECOMMENDED_SAMPLING_KEYS.some((key) => key in own.values);
  return { activePreset: preset.name, activePresetSource: same ? getPresetSource(preset.name) : "modified" };
}

/** What the open chat holds itself, which a model's load leaves alone. */
export function chatOwnedSamplingKeys(): RecommendedSamplingKey[] {
  const held = heldSamplingKeys();
  const { activeThreadId } = useChatRuntimeStore.getState();
  const own = activeThreadId !== null && useCompareSettingsStore.getState().maxTokensByChat[activeThreadId] !== undefined;
  return own && !held.includes("maxTokens") ? [...held, "maxTokens"] : held;
}

export function withChatMaxTokens<T extends ChatRuntime>(state: T, threadId: string | null | undefined): T {
  const maxTokens = threadId ? useCompareSettingsStore.getState().maxTokensByChat[threadId] : undefined;
  if (maxTokens === undefined) return state;
  return { ...state, params: capParamsToLoadedContext(state, { ...state.params, maxTokens }) };
}

export function withCompareSettings<T extends ChatRuntime>(
  run: T,
  pairId: string | undefined,
  pane: ComparePaneKey | undefined,
  threadId: string | undefined,
): T {
  if (!pairId) return withChatMaxTokens(run, threadId);
  const { openId, byPair } = useCompareSettingsStore.getState();
  if (pairId === openId) useCompareSettingsStore.setState({ pane });
  const own = byPair[pairId];
  const ran = { ...run, params: paramsIn(run, own) };
  if (threadId !== undefined) {
    rows.get(pairId)?.set(threadId, run.params.checkpoint);
    recommendedByRow.set(threadId, pick(recommendation(run), RECOMMENDED_SAMPLING_KEYS));
    ranRows.add(threadId);
  }
  if (own) noteRun(run, pairId, own);
  return ran;
}

function noteRun(run: ChatRuntime, pairId: string, own: CompareSettings): void {
  const { checkpoint } = run.params;
  const model = recommendation(run);
  const { values, recommended } = modelSettings(run, own);
  // A custom preset's or edited value stays pinned, also where it equals the recommendation.
  const unpinned =
    !isExternalModelId(checkpoint) && (own.newChat || !(checkpoint in own.models))
      ? settingsForNewModel(run, own).recommended
      : [];
  const follows = RECOMMENDED_SAMPLING_KEYS.filter(
    (key) => recommended.includes(key) || (unpinned.includes(key) && values[key] === model[key]),
  );
  put(pairId, {
    ...own,
    models: { ...own.models, [checkpoint]: { values: without(values, follows), recommended: follows } },
  });
  keep(pairId);
}

const SAVE_DELAY_MS = 400;
// One slot: an unsent Compare's id is minted per visit, and the next one replaces it.
const UNSAVED_KEY = "chat-draft-compare-settings";
/** Per Compare, its rows and the model each ran last. Absent until they were read. */
const rows = new Map<string, Map<string, string | undefined>>();
const recommendedByRow = new Map<string, Values>();
const savedRows = new Map<string, string>();
const sending = new Map<string, CompareRow>();
const beacons = new Map<string, { row: CompareRow; done: Promise<void> }>();
const appliedReads = new Map<string, number>();
let reads = 0;
const unsaved = new Set<string>();
/** Of those, the ones changed here; the others only ran. */
const edited = new Set<string>();
/** Rows whose last run is not saved yet. */
const ranRows = new Set<string>();
let saveTimer: ReturnType<typeof setTimeout> | undefined;
let edits = 0;

function modelByRow(pairId: string): Map<string, string | undefined> {
  let found = rows.get(pairId);
  if (!found) rows.set(pairId, (found = new Map()));
  return found;
}

function toRow(own: CompareSettings, model?: string, rowId?: string): CompareRow {
  const ran = model === undefined ? undefined : own.models[model];
  const recommended = RECOMMENDED_SAMPLING_KEYS.filter(
    (key) => !(key in own.values) && (own.recommended.includes(key) || ran?.recommended.includes(key)),
  );
  const values: Values = {
    ...ran?.values,
    ...pick((rowId !== undefined && recommendedByRow.get(rowId)) || {}, recommended),
    ...own.values,
  };
  const row: Record<string, unknown> = {};
  // null takes back what an earlier save wrote.
  for (const key of OWNED_KEYS) row[key] = values[key] ?? null;
  for (const [key, marker] of Object.entries(THREAD_SAMPLING_EDIT_MARKERS)) {
    row[marker] = row[key] === null ? null : !(recommended as readonly string[]).includes(key);
  }
  row.compare = {
    preset: own.preset,
    changed: OWNED_KEYS.filter((key) => key in own.values || (own.recommended as readonly string[]).includes(key)),
    recommended,
    ...(ran && { model }),
  };
  return row;
}

function savedValues(row: CompareRow): Values {
  const values = normalizeSavedThreadScopedSettings(row) as Values;
  return typeof row.maxTokens === "number" ? { ...values, maxTokens: row.maxTokens } : values;
}

function fromRows(saved: readonly (ThreadScopedSettings | null | undefined)[]): CompareSettings | undefined {
  let own: CompareSettings | undefined;
  for (const row of saved as readonly (CompareRow | null | undefined)[]) {
    if (!row?.compare) continue;
    const { preset, changed = [], recommended: follows = [], model } = row.compare;
    const values = savedValues(row);
    const recommended = RECOMMENDED_SAMPLING_KEYS.filter((key) => follows.includes(key));
    const split = (here: boolean): Settings => ({
      values: pick(
        values,
        OWNED_KEYS.filter((key) => changed.includes(key) === here && !follows.includes(key)),
      ),
      recommended: recommended.filter((key) => changed.includes(key) === here),
    });
    own ??= { preset, ...split(true), models: {} };
    if (!("systemPrompt" in values) && (model !== undefined || changed.includes("systemPrompt"))) own.imported = true;
    if (model !== undefined) own.models[model] = split(false);
  }
  return own;
}

function recallRecommended(rowId: string, model: string | undefined, settings: ThreadScopedSettings | null | undefined): void {
  const row = settings as CompareRow | null | undefined;
  const compare = row?.compare;
  if (!compare?.model || compare.model !== model) return;
  const saved = savedValues(row as CompareRow);
  recommendedByRow.set(rowId, pick(saved, RECOMMENDED_SAMPLING_KEYS.filter((key) => compare.recommended?.includes(key))));
}

interface Slot {
  pairId: string;
  own?: CompareSettings;
  waiting?: Waiting;
}

function readSlot(pairId: string): Slot | undefined {
  try {
    const slot: Slot | null = JSON.parse(sessionStorage.getItem(UNSAVED_KEY) ?? "null");
    return slot?.pairId === pairId ? slot : undefined;
  } catch {
    return undefined;
  }
}

function writeSlot(slot: Slot): void {
  try {
    if (slot.own || slot.waiting) sessionStorage.setItem(UNSAVED_KEY, JSON.stringify(slot));
    else if (readSlot(slot.pairId)) sessionStorage.removeItem(UNSAVED_KEY);
  } catch {
    // Storage is full or off: the settings last until the page goes.
  }
}

function saveNow(leaving = false): void {
  clearTimeout(saveTimer);
  for (const pairId of unsaved) {
    const own = useCompareSettingsStore.getState().byPair[pairId];
    if (!own) continue;
    for (const [id, model] of modelByRow(pairId)) {
      const row = toRow(own, model, id);
      const json = JSON.stringify(row);
      ranRows.delete(id);
      if (savedRows.get(id) === json) continue;
      savedRows.set(id, json);
      sending.set(id, row);
      if (leaving) continue;
      mergeThreadScopedSettingsIntoRow(id, row).then(
        () => sending.get(id) === row && sending.delete(id),
        () => saveAgain(id),
      );
    }
  }
  unsaved.clear();
  edited.clear();
  if (!leaving) return;
  for (const [id, row] of sending) {
    if (beacons.get(id)?.row === row) continue;
    const done = sendThreadScopedSettingsBeacon(id, row, true).then((saved) => {
      if (beacons.get(id)?.row === row) beacons.delete(id);
      if ((sending.get(id) ?? row) !== row) return;
      if (!saved) return saveAgain(id);
      sending.delete(id);
      savedRows.set(id, JSON.stringify(row));
    });
    beacons.set(id, { row, done });
  }
  for (const id of unsavedReleases.keys()) {
    const release = startRelease(id);
    void sendThreadScopedSettingsBeacon(id, RELEASED, true).then((saved) => saved && releaseSaved(id, release));
  }
}

function saveAgain(id: string): void {
  savedRows.delete(id);
  for (const [pairId, models] of rows) {
    if (!models.has(id)) continue;
    unsaved.add(pairId);
    edited.add(pairId);
  }
}

/** The page was hidden, not closed: what it sent then can have failed. */
async function saveAfterBeacons(ids: readonly string[]): Promise<void> {
  const sent = ids.flatMap((id) => beacons.get(id)?.done ?? []);
  if (sent.length > 0) await Promise.all(sent);
  saveNow();
}

if (typeof window !== "undefined") {
  window.addEventListener("beforeunload", () => saveNow(true));
  window.addEventListener("pagehide", () => saveNow(true));
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") saveNow(true);
  });
}

function put(pairId: string, own: CompareSettings): void {
  useCompareSettingsStore.setState(({ byPair }) => ({ byPair: { ...byPair, [pairId]: own } }));
}

function keep(pairId: string): void {
  const unasked = modelByRow(pairId).size === 0;
  if (unasked || readSlot(pairId)) writeSlot({ pairId, own: useCompareSettingsStore.getState().byPair[pairId] });
  if (unasked) return;
  clearTimeout(saveTimer);
  unsaved.add(pairId);
  saveTimer = setTimeout(saveNow, SAVE_DELAY_MS);
}

/** Its rows were read. What is already on this page is newer. */
export function adoptCompareSettings(
  pairId: string,
  read: readonly { id: string; modelId?: string; settings?: ThreadScopedSettings | null }[],
): void {
  const models = modelByRow(pairId);
  for (const { id, modelId, settings } of read) {
    if (!models.has(id)) models.set(id, (settings as CompareRow | null | undefined)?.compare?.model ?? modelId);
    if (!recommendedByRow.has(id)) recallRecommended(id, models.get(id), settings);
  }
  const slot = readSlot(pairId);
  if (!useCompareSettingsStore.getState().byPair[pairId]) {
    const own = fromRows(read.map(({ settings }) => settings)) ?? slot?.own;
    if (own) put(pairId, own);
  }
  if (slot?.waiting && !useCompareSettingsStore.getState().waiting[pairId]) {
    useCompareSettingsStore.setState(({ waiting }) => ({ waiting: { ...waiting, [pairId]: slot.waiting } }));
  }
  settleCompareSettings(pairId);
}

export function settleCompareSettings(pairId: string): void {
  const state = useChatRuntimeStore.getState();
  const { byPair, waiting } = useCompareSettingsStore.getState();
  const held = waiting[pairId];
  if (!held || !rows.has(pairId) || !state.settingsHydrated) return;
  useCompareSettingsStore.setState({ waiting: { ...waiting, [pairId]: undefined } });
  const own = held.changes.reduce(withChange, byPair[pairId] ?? unchanged(held.newChat ?? newChatNow(state)));
  put(pairId, withRowModels(state, pairId, own));
  writeSlot({ pairId });
  edited.add(pairId);
  keep(pairId);
}

export function compareSettingsForRow(pairId: string, rowId: string): ThreadScopedSettings | undefined {
  adoptCompareSettings(pairId, [{ id: rowId }]);
  const own = useCompareSettingsStore.getState().byPair[pairId];
  return own && toRow(own);
}

export function compareRowSaved(pairId: string): void {
  writeSlot({ pairId });
}

export async function refreshCompareSettings(pairId: string): Promise<void> {
  // A run alone changed nothing here, so it is saved over what the other tab wrote, not before it.
  const onlyRan = !edited.has(pairId) && unsaved.delete(pairId);
  try {
    await readCompareSettings(pairId);
  } finally {
    if (onlyRan) keep(pairId);
  }
}

async function readCompareSettings(pairId: string): Promise<void> {
  const ids = [...modelByRow(pairId).keys()];
  const before = edits;
  await saveAfterBeacons(ids);
  await Promise.all(ids.map(awaitThreadScopedSettingsWrite));
  forgetThreadReads(ids);
  const { getStoredChatThread } = await import("../utils/chat-history-storage");
  const turn = ++reads;
  const noted = ids.map((id) => recommendedByRow.get(id));
  const read = await Promise.all(ids.map((id) => getStoredChatThread(id)));
  const own = fromRows(read.map((row) => row?.settings));
  // A row still unsaved, or whose save failed, is newer here.
  if (!own || edits !== before || ids.some((id) => sending.has(id)) || turn < (appliedReads.get(pairId) ?? 0)) return;
  appliedReads.set(pairId, turn);
  ids.forEach((id, index) => {
    savedRows.delete(id);
    if (recommendedByRow.get(id) === noted[index] && !ranRows.has(id)) {
      const settings = read[index]?.settings;
      const models = modelByRow(pairId);
      models.set(id, (settings as CompareRow | null | undefined)?.compare?.model ?? models.get(id));
      recallRecommended(id, models.get(id), settings);
    }
  });
  const here = useCompareSettingsStore.getState().byPair[pairId];
  const ranHere = ids.flatMap((id) => (ranRows.has(id) && modelByRow(pairId).get(id)) || []);
  put(pairId, {
    ...own,
    newChat: here?.newChat,
    models: { ...here?.models, ...own.models, ...pick(here?.models ?? {}, ranHere) },
  });
}

export function openCompareSettings(pairId: string): void {
  useCompareSettingsStore.setState({ openId: pairId, pane: undefined });
}

export function closeCompareSettings(): void {
  saveNow();
  useCompareSettingsStore.setState({ openId: null });
}

export async function settleThreadScopedSettingsForCopy(threadId: string): Promise<void> {
  await saveAfterBeacons([threadId]);
  if (unsavedReleases.has(threadId)) await saveReleasedMaxTokens(threadId);
  await settleChatSettingsForCopy(threadId);
}

function unchanged(newChat: NewChat): CompareSettings {
  return { preset: newChat.preset, values: {}, recommended: [], models: {}, newChat };
}

function withChange(
  own: CompareSettings,
  { preset, set, recommend = [], undo = [], pick: picked }: Change,
): CompareSettings {
  const values = picked ? {} : without(own.values, [...recommend, ...undo]);
  return {
    ...own,
    preset: preset ?? own.preset,
    values: { ...values, ...set },
    recommended: [...new Set([...(picked ? [] : own.recommended), ...recommend])],
  };
}

function change(next: Change): void {
  const state = useChatRuntimeStore.getState();
  const { openId, byPair, waiting } = useCompareSettingsStore.getState();
  if (openId === null) return;
  edits += 1;
  const own = byPair[openId];
  if (!own && (!rows.has(openId) || !state.settingsHydrated)) {
    const held: Waiting = {
      newChat: waiting[openId]?.newChat ?? (state.settingsHydrated ? newChatNow(state) : undefined),
      changes: [...(waiting[openId]?.changes ?? []), next],
    };
    useCompareSettingsStore.setState({ waiting: { ...waiting, [openId]: held } });
    writeSlot({ pairId: openId, waiting: held });
    return;
  }
  put(openId, withRowModels(state, openId, withChange(own ?? unchanged(newChatNow(state)), next)));
  edited.add(openId);
  keep(openId);
}

function withRowModels(state: ChatRuntime, pairId: string, own: CompareSettings): CompareSettings {
  const models = { ...own.models };
  for (const checkpoint of modelByRow(pairId).values()) {
    if (!checkpoint || checkpoint in models) continue;
    const loaded = checkpoint === state.params.checkpoint;
    models[checkpoint] = modelSettings(
      // Not known for another model: assume it reasons, and let its table decide.
      loaded ? state : { ...state, supportsReasoning: true, params: { ...state.params, checkpoint } },
      own,
    );
  }
  return { ...own, models };
}

/** Max Tokens at the top means each model's own window. */
function ownedParams(state: ChatRuntime, params: InferenceParams): PresetOwnedParams {
  const owned = getPresetOwnedParams(params);
  const top = capParamsToLoadedContext(state, { ...state.params, maxTokens: Number.POSITIVE_INFINITY }).maxTokens;
  return owned.maxTokens >= top ? { ...owned, maxTokens: REMEMBERED_MAX_TOKENS_MAX } : owned;
}

/** The setting the next setParams was called for: typing the number already shown is a choice too. */
let editedKey: RecommendedSamplingKey | undefined;

const setParams: ChatRuntime["setParams"] = (params, options) => {
  const state = useChatRuntimeStore.getState();
  const edited = editedKey;
  editedKey = undefined;
  const next = ownedParams(state, params);
  const others = (Object.keys(params) as (keyof InferenceParams)[]).filter(
    (key) => !(key in next) && params[key] !== state.params[key],
  );
  if (others.length > 0) state.setParams({ ...state.params, ...pick(params, others) });
  if (options?.fromPreset) {
    const picked = getPresetOwnedParams(params);
    change(
      options.pinsSampling
        ? { pick: true, set: picked }
        : { pick: true, set: without(picked, RECOMMENDED_SAMPLING_KEYS), recommend: RECOMMENDED_SAMPLING_KEYS },
    );
    return;
  }
  const shown = ownedParams(state, shownState(state).params);
  const moved = new Set(OWNED_KEYS.filter((key) => next[key] !== shown[key]));
  if (edited) moved.add(edited);
  // The number and who picks it are one choice.
  if (moved.has("minP") || moved.has("minPMode")) moved.add("minP").add("minPMode");
  if (moved.size > 0) change({ set: pick(next, [...moved]) });
};

const setActivePreset: ChatRuntime["setActivePreset"] = (name) => {
  const { customPresets } = useChatRuntimeStore.getState();
  const preset = [...BUILTIN_PRESETS, ...customPresets].find((entry) => entry.name === name);
  // The panel lowers a pick to the shown model's limit; the other side can have a higher one.
  change({ preset: name, ...(preset && { set: { maxTokens: preset.params.maxTokens } }) });
};

const setActivePresetSource: ChatRuntime["setActivePresetSource"] = (source, edited) => {
  editedKey = source === "modified" ? edited : undefined;
  const { openId, byPair, waiting } = useCompareSettingsStore.getState();
  if (source === "builtin-default" && openId !== null && (byPair[openId] || waiting[openId])) {
    change({ undo: RECOMMENDED_SAMPLING_KEYS });
  }
};

const releasePresetEditedKeys: ChatRuntime["releasePresetEditedKeys"] = (keys) =>
  change({ recommend: RECOMMENDED_SAMPLING_KEYS.filter((key) => keys.includes(key)) });

const setCustomPresets: ChatRuntime["setCustomPresets"] = (presets) => {
  const state = useChatRuntimeStore.getState();
  state.setCustomPresets(presets);
  const before = state.customPresets.find(({ name }) => name === state.activePreset);
  if (!before) return;
  const after = presets.find(({ name }) => name === before.name);
  if (!after) pickInNewChat(BUILTIN_PRESETS[0]);
  else if (after !== before && state.activePresetSource === "custom") pickInNewChat(after);
};

function pickInNewChat(preset: Preset): void {
  const state = useChatRuntimeStore.getState();
  const source = getPresetSource(preset.name);
  state.setParams(applyPresetForProvider(state.params, preset, null), {
    minPChoiceEdited: true,
    fromPreset: true,
    pinsSampling: source === "custom",
  });
  state.setActivePreset(preset.name);
  state.setActivePresetSource(source);
}

/** Chats whose Max Tokens was changed in them: a read from before that does not bring the old one back. */
const releasedMaxTokens = new Set<string>();

/** Per chat, its latest clear, which is saved only when that one is. */
const unsavedReleases = new Map<string, symbol>();
const RELEASED: CompareRow = { maxTokens: null };

async function saveReleasedMaxTokens(threadId: string): Promise<void> {
  const release = startRelease(threadId);
  await mergeThreadScopedSettingsIntoRow(threadId, RELEASED);
  releaseSaved(threadId, release);
}

function startRelease(threadId: string): symbol {
  const release = Symbol();
  unsavedReleases.set(threadId, release);
  return release;
}

function releaseSaved(threadId: string, release: symbol): void {
  if (unsavedReleases.get(threadId) === release) unsavedReleases.delete(threadId);
}

export function adoptChatMaxTokens(threadId: string, settings: ThreadScopedSettings | null | undefined): void {
  const row = settings as CompareRow | null | undefined;
  const { changed, recommended } = row?.compare ?? {};
  // A model's own window stays every chat's; a limit set there or by a preset goes along.
  const held = row?.compare && (changed?.includes("maxTokens") || !recommended?.includes("maxTokens"));
  const own = held ? (row.maxTokens ?? undefined) : undefined;
  if (own !== undefined && releasedMaxTokens.has(threadId)) {
    void saveReleasedMaxTokens(threadId).catch(() => undefined);
    return;
  }
  const { maxTokensByChat } = useCompareSettingsStore.getState();
  if (!(threadId in maxTokensByChat) || maxTokensByChat[threadId] !== own) putChatMaxTokens(threadId, own);
}

function putChatMaxTokens(threadId: string, maxTokens: number | undefined): void {
  useCompareSettingsStore.setState(({ maxTokensByChat }) => ({
    maxTokensByChat: { ...maxTokensByChat, [threadId]: maxTokens },
  }));
}

const setChatParams: ChatRuntime["setParams"] = (params, options) => {
  const state = useChatRuntimeStore.getState();
  const threadId = state.activeThreadId;
  if (threadId !== null && (options?.fromPreset || params.maxTokens !== shownState(state).params.maxTokens)) {
    releasedMaxTokens.add(threadId);
    // Not read yet: adoptChatMaxTokens saves it if the chat turns out to have its own.
    if (useCompareSettingsStore.getState().maxTokensByChat[threadId] !== undefined) {
      putChatMaxTokens(threadId, undefined);
      void saveReleasedMaxTokens(threadId).catch(() => undefined);
    }
    state.setParams(params, options);
    return;
  }
  state.setParams({ ...params, maxTokens: state.params.maxTokens }, options);
};

type Reasoning = ReturnType<typeof useCompareReasoningStore.getState>;
let last: { state: ChatRuntime; compare: CompareSettingsState; reasoning: Reasoning; shown: ChatRuntime } | null = null;

function shownState(state: ChatRuntime): ChatRuntime {
  const compare = useCompareSettingsStore.getState();
  const reasoning = useCompareReasoningStore.getState();
  if (last?.state === state && last.compare === compare && last.reasoning === reasoning) return last.shown;
  const shown = compare.openId === null ? shownChat(state) : shownCompare(state, compare, compare.openId);
  if (shown !== state && last && shallow(last.shown.params, shown.params)) shown.params = last.shown.params;
  last = { state, compare, reasoning, shown };
  return shown;
}

function shownChat(state: ChatRuntime): ChatRuntime {
  const threadId = state.activeThreadId;
  const { maxTokensByChat } = useCompareSettingsStore.getState();
  if (threadId === null || (threadId in maxTokensByChat && maxTokensByChat[threadId] === undefined)) return state;
  return { ...withChatMaxTokens(state, threadId), setParams: setChatParams };
}

function shownCompare(state: ChatRuntime, { byPair, waiting, pane }: CompareSettingsState, pairId: string): ChatRuntime {
  const held = byPair[pairId] ? undefined : waiting[pairId];
  const own = held ? held.changes.reduce(withChange, unchanged(held.newChat ?? newChatNow(state))) : byPair[pairId];
  const model = withComparePaneReasoning(state, pane);
  return {
    ...state,
    ...presetIn(model, own),
    params: paramsIn(model, own),
    setParams,
    setActivePreset,
    setActivePresetSource,
    releasePresetEditedKeys,
    setCustomPresets,
  };
}

export function useRunSettingsStore<T>(selector: (state: ChatRuntime) => T): T {
  useCompareSettingsStore();
  useCompareReasoningStore();
  return useChatRuntimeStore((state) => selector(shownState(state)));
}
useRunSettingsStore.getState = () => shownState(useChatRuntimeStore.getState());

export function inheritedSystemPrompt(): string | undefined {
  const prompt = newChatInheritedSystemPrompt();
  return prompt === useRunSettingsStore.getState().params.systemPrompt ? prompt : undefined;
}
