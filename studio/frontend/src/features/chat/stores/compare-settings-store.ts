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
  reasoningDefaultVersion,
  samplingEditVersion,
  sendThreadScopedSettingsBeacon,
  settleThreadScopedSettingsForCopy as settleChatSettingsForCopy,
  threadCapturesSampling as chatCapturesSampling,
  threadScopedDefault,
  useChatRuntimeStore,
} from "./chat-runtime-store";
import {
  type ComparePaneChoice,
  type ComparePaneKey,
  type CompareThinking,
  isComparePaneKey,
  useCompareReasoningStore,
  withComparePaneReasoning,
} from "./compare-reasoning-store";

type ChatRuntime = ReturnType<typeof useChatRuntimeStore.getState>;
type Values = Partial<PresetOwnedParams>;

interface Settings {
  values: Values;
  recommended: readonly RecommendedSamplingKey[];
}

/** New chat as of the Compare's first change; later New chat edits don't reach it. */
interface NewChat extends Settings {
  preset: string;
  byModel: Record<string, Values>;
}

interface CompareSettings extends Settings {
  preset: string;
  models: Record<string, Settings>;
  newChat?: NewChat;
  /** An import leaves its instructions out, so a same-named preset here doesn't supply them. */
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

function put<K extends "byPair" | "waiting" | "maxTokensByChat">(
  map: K,
  id: string,
  value: CompareSettingsState[K][string],
): void {
  useCompareSettingsStore.setState((state) => ({ ...state, [map]: { ...state[map], [id]: value } }));
}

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

function newChatNow(state: ChatRuntime): NewChat {
  const held =
    getPresetSource(state.activePreset) === "custom" ? RECOMMENDED_SAMPLING_KEYS : state.presetEditedKeys;
  const defaults = THREAD_SCOPED_PARAM_KEYS.map((key) => [key, threadScopedDefault(key)]);
  const params: InferenceParams = {
    ...state.params,
    ...Object.fromEntries(defaults.filter(([, value]) => value !== undefined)),
  };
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
      !isExternalModelId(checkpoint) &&
      (remembered[key] === undefined || key in (thinkingSampling(state) ?? {})),
  );
  return {
    values: without({ ...values, ...remembered, ...ran.values }, [...follows, ...ran.recommended]),
    recommended: [...new Set([...follows, ...ran.recommended])],
  };
}

function paramsIn(state: ChatRuntime, own: CompareSettings | undefined): InferenceParams {
  if (!own) return capParamsToLoadedContext(state, state.params);
  const { values, recommended } = modelSettings(state, own);
  return capParamsToLoadedContext(state, {
    ...state.params,
    ...values,
    ...pick(recommendation(state), [...recommended, ...own.recommended]),
    ...own.values,
  });
}

function presetIn(
  state: ChatRuntime,
  own: CompareSettings | undefined,
): Pick<ChatRuntime, "activePreset" | "activePresetSource"> {
  if (!own) return { activePreset: state.activePreset, activePresetSource: state.activePresetSource };
  const custom = getPresetSource(own.preset) === "custom";
  const preset = custom ? state.customPresets.find(({ name }) => name === own.preset) : BUILTIN_PRESETS[0];
  if (!preset) return { activePreset: BUILTIN_PRESETS[0].name, activePresetSource: "modified" };
  const same = custom
    ? isSamePresetConfig(capParamsToLoadedContext(state, preset.params), paramsIn(state, own))
    : isSamePresetConfig(preset.params, { ...preset.params, ...own.values, minPMode: preset.params.minPMode }) &&
      !RECOMMENDED_SAMPLING_KEYS.some((key) => key in own.values);
  return { activePreset: preset.name, activePresetSource: same ? getPresetSource(preset.name) : "modified" };
}

function maxTokensIn(threadId: string | null | undefined): number | undefined {
  return useCompareSettingsStore.getState().maxTokensByChat[threadId ?? ""];
}

export function threadCapturesSampling(): boolean {
  return useCompareSettingsStore.getState().openId !== null || chatCapturesSampling();
}

/** Where the sliders on the page are, and whether they are its own instead of the model's. */
export function samplingPlace() {
  const { openId } = useCompareSettingsStore.getState();
  const { activeThreadId, params } = useChatRuntimeStore.getState();
  if (openId !== null) return { id: openId, own: true, version: edits };
  const own = heldSamplingKeys().length > 0 || params.repetitionPenalty !== threadScopedDefault("repetitionPenalty");
  return { id: activeThreadId, own, version: samplingEditVersion };
}

export function chatOwnedSamplingKeys(): RecommendedSamplingKey[] {
  const held = heldSamplingKeys();
  const own = maxTokensIn(useChatRuntimeStore.getState().activeThreadId) !== undefined;
  return own && !held.includes("maxTokens") ? [...held, "maxTokens"] : held;
}

export function withChatMaxTokens<T extends ChatRuntime>(state: T, threadId: string | null | undefined): T {
  const maxTokens = maxTokensIn(threadId);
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
    const known = rows.get(pairId);
    known?.set(threadId, {
      pane,
      sent: known.get(threadId)?.sent,
      model: run.params.checkpoint,
      recommended: pick(recommendation(run), RECOMMENDED_SAMPLING_KEYS),
      ranSinceSave: true,
      thought: { choice: thinkingOf(run), version: reasoningDefaultVersion() },
    });
  }
  if (own) noteRun(run, pairId, own);
  if (pane) keepThinking(pairId, pane, thinkingOf(run));
  return ran;
}

function keepThinking(pairId: string, pane: ComparePaneKey, choice: ComparePaneChoice): void {
  const { byPair, setChoice } = useCompareReasoningStore.getState();
  const chosen = byPair[pairId];
  if (!chosen || chosen[pane] || Object.keys(choice).length === 0) return;
  setChoice(pairId, pane, choice);
  keep(pairId);
}

function thinkingOf(run: ChatRuntime): ComparePaneChoice {
  if (!run.supportsReasoning) return {};
  return {
    ...(run.supportsReasoningOff && !run.reasoningAlwaysOn && { enabled: run.reasoningEnabled }),
    ...(run.reasoningStyle !== "enable_thinking" && { effort: run.reasoningEffort }),
  };
}

function noteRun(run: ChatRuntime, pairId: string, own: CompareSettings): void {
  const { checkpoint } = run.params;
  const model = recommendation(run);
  const { values, recommended } = modelSettings(run, own);
  // Custom or edited values stay pinned, even where they equal the recommendation.
  const unpinned =
    !isExternalModelId(checkpoint) && (own.newChat || !(checkpoint in own.models))
      ? settingsForNewModel(run, own).recommended
      : [];
  const follows = RECOMMENDED_SAMPLING_KEYS.filter(
    (key) => recommended.includes(key) || (unpinned.includes(key) && values[key] === model[key]),
  );
  put("byPair", pairId, {
    ...own,
    models: { ...own.models, [checkpoint]: { values: without(values, follows), recommended: follows } },
  });
  keep(pairId);
}

const SAVE_DELAY_MS = 400;
const UNSAVED_KEY = "chat-draft-compare-settings";

interface Row {
  pane?: ComparePaneKey;
  model?: string;
  recommended?: Values;
  sent?: string;
  ranSinceSave?: boolean;
  thought?: { choice: ComparePaneChoice; version: string };
}

interface Outgoing {
  settings: CompareRow;
  sending?: Promise<void>;
  leaving?: boolean;
}

const rows = new Map<string, Map<string, Row>>();
/** True when edited, false when it only ran. */
const unsaved = new Map<string, boolean>();
const outbox = new Map<string, Outgoing>();
const appliedReads = new Map<string, number>();
let saveTimer: ReturnType<typeof setTimeout> | undefined;
let reads = 0;
let edits = 0;

function toRow(own: CompareSettings, { model, recommended: noted = {} }: Row = {}): CompareRow {
  const ran = model === undefined ? undefined : own.models[model];
  const recommended = RECOMMENDED_SAMPLING_KEYS.filter(
    (key) => !(key in own.values) && (own.recommended.includes(key) || ran?.recommended.includes(key)),
  );
  const values: Values = { ...ran?.values, ...pick(noted, recommended), ...own.values };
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

function savedCompare(settings: ThreadScopedSettings | null | undefined) {
  const { compare, maxTokens } = (settings ?? {}) as CompareRow;
  if (!compare) return undefined;
  const values = normalizeSavedThreadScopedSettings(settings) as Values;
  if (typeof maxTokens === "number") values.maxTokens = maxTokens;
  const recommended = RECOMMENDED_SAMPLING_KEYS.filter((key) => compare.recommended?.includes(key));
  return { ...compare, changed: compare.changed ?? [], recommended, values };
}

function fromRows(read: readonly (ThreadScopedSettings | null | undefined)[]): CompareSettings | undefined {
  let own: CompareSettings | undefined;
  for (const settings of read) {
    const saved = savedCompare(settings);
    if (!saved) continue;
    const { preset, changed, recommended, model, values } = saved;
    const split = (here: boolean): Settings => ({
      values: without(pick(values, OWNED_KEYS.filter((key) => changed.includes(key) === here)), recommended),
      recommended: recommended.filter((key) => changed.includes(key) === here),
    });
    own ??= { preset, ...split(true), models: {} };
    if (!("systemPrompt" in values) && (model !== undefined || changed.includes("systemPrompt"))) own.imported = true;
    if (model !== undefined) own.models[model] = split(false);
  }
  return own;
}

function recall(row: Row, settings: ThreadScopedSettings | null | undefined, modelId = row.model): void {
  const saved = savedCompare(settings);
  row.model = saved?.model ?? modelId;
  if (saved?.model) row.recommended = pick(saved.values, saved.recommended);
}

interface Slot {
  pairId: string;
  own?: CompareSettings;
  waiting?: Waiting;
  thinking?: CompareThinking;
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
    if (slot.own || slot.waiting || slot.thinking) sessionStorage.setItem(UNSAVED_KEY, JSON.stringify(slot));
    else if (readSlot(slot.pairId)) sessionStorage.removeItem(UNSAVED_KEY);
  } catch {
    // Storage is full or off: the settings last until the page goes.
  }
}

function saveNow(leaving = false): void {
  clearTimeout(saveTimer);
  for (const pairId of unsaved.keys()) {
    const own = useCompareSettingsStore.getState().byPair[pairId];
    for (const [id, row] of rows.get(pairId) ?? []) {
      const settings = { ...(own && toRow(own, row)), ...thinkingToRow(pairId, row.pane) };
      const sent = JSON.stringify(settings);
      if (row.sent !== sent) outbox.set(id, { settings });
      Object.assign(row, { sent, ranSinceSave: false });
    }
  }
  unsaved.clear();
  send(leaving);
}

/** Leaving cancels a save on its way, so that is sent again. */
function send(leaving = false): void {
  for (const [id, { settings, ...last }] of outbox) {
    if (last.sending && (last.leaving || !leaving)) continue;
    const entry: Outgoing = { settings, leaving };
    outbox.set(id, entry);
    const saving = leaving
      ? sendThreadScopedSettingsBeacon(id, settings, true)
      : mergeThreadScopedSettingsIntoRow(id, settings).then(() => true, () => false);
    entry.sending = saving.then((saved) => {
      entry.sending = undefined;
      if (saved && outbox.get(id) === entry) outbox.delete(id);
    });
  }
}

async function saveAfterSending(ids: readonly string[]): Promise<void> {
  await Promise.all(ids.map((id) => outbox.get(id)?.sending));
  saveNow();
}

if (typeof window !== "undefined") {
  window.addEventListener("beforeunload", () => saveNow(true));
  window.addEventListener("pagehide", () => saveNow(true));
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") saveNow(true);
  });
}

function keep(pairId: string, edited = false): void {
  const unasked = !rows.get(pairId)?.size;
  if (unasked || readSlot(pairId)) {
    const { byPair, waiting } = useCompareSettingsStore.getState();
    writeSlot({ pairId, own: byPair[pairId], waiting: waiting[pairId], thinking: useCompareReasoningStore.getState().byPair[pairId] });
  }
  if (unasked) return;
  clearTimeout(saveTimer);
  unsaved.set(pairId, edited || unsaved.get(pairId) === true);
  saveTimer = setTimeout(saveNow, SAVE_DELAY_MS);
}

export function adoptCompareSettings(
  pairId: string,
  read: readonly { id: string; modelId?: string; pane?: string; settings?: ThreadScopedSettings | null }[],
): void {
  const known = rows.get(pairId) ?? new Map<string, Row>();
  rows.set(pairId, known);
  // Match the pane selector: history is newest first.
  const active = new Map<ComparePaneKey, string>();
  const selected = read.filter(({ id, pane }) => {
    if (!isComparePaneKey(pane)) return true;
    if (active.has(pane)) return false;
    active.set(pane, id);
    return true;
  });
  for (const [id, { pane }] of known) {
    if (pane && active.has(pane) && active.get(pane) !== id) known.delete(id);
  }
  for (const { id, modelId, pane, settings } of selected) {
    const row = known.get(id) ?? {};
    if (isComparePaneKey(pane)) row.pane = pane;
    if (row.pane && !useCompareReasoningStore.getState().byPair[pairId]?.[row.pane]) {
      adoptThinking(pairId, row.pane, settings);
    }
    if (!row.recommended) recall(row, settings, row.model ?? modelId);
    known.set(id, row);
  }
  const slot = readSlot(pairId);
  if (!useCompareSettingsStore.getState().byPair[pairId]) {
    const own = fromRows(selected.map(({ settings }) => settings)) ?? slot?.own;
    if (own) put("byPair", pairId, own);
  }
  if (slot?.waiting && !useCompareSettingsStore.getState().waiting[pairId]) {
    put("waiting", pairId, slot.waiting);
  }
  if (slot?.thinking) {
    useCompareReasoningStore.setState(({ byPair }) => ({
      byPair: { ...byPair, [pairId]: { ...slot.thinking, ...byPair[pairId] } },
    }));
  }
  settleCompareSettings(pairId);
}

export function settleCompareSettings(pairId: string): void {
  const state = useChatRuntimeStore.getState();
  const { byPair, waiting } = useCompareSettingsStore.getState();
  const held = waiting[pairId];
  if (!held || !rows.has(pairId) || !state.settingsHydrated) return;
  put("waiting", pairId, undefined);
  writeSlot({ pairId });
  edit(state, pairId, withHeld(state, held, byPair[pairId]));
}

function withHeld(state: ChatRuntime, held: Waiting, own = unchanged(held.newChat ?? newChatNow(state))) {
  return held.changes.reduce(withChange, own);
}

export function compareSettingsForRow(pairId: string, rowId: string, pane?: string): ThreadScopedSettings | undefined {
  adoptCompareSettings(pairId, [{ id: rowId, pane }]);
  const own = useCompareSettingsStore.getState().byPair[pairId];
  const row = { ...(own && toRow(own)), ...thinkingToRow(pairId, rows.get(pairId)?.get(rowId)?.pane) };
  return Object.keys(row).length > 0 ? row : undefined;
}

function thinkingToRow(pairId: string, pane: ComparePaneKey | undefined): ThreadScopedSettings {
  const { enabled, effort } = (pane && useCompareReasoningStore.getState().byPair[pairId]?.[pane]) ?? {};
  return {
    ...(enabled !== undefined && { reasoningEnabled: enabled }),
    ...(effort !== undefined && { reasoningEffort: effort }),
  };
}

function adoptThinking(pairId: string, pane: ComparePaneKey, settings: ThreadScopedSettings | null | undefined): void {
  const { reasoningEnabled: enabled, reasoningEffort: effort } = normalizeSavedThreadScopedSettings(settings);
  if (enabled === undefined && effort === undefined) return;
  useCompareReasoningStore.getState().setChoice(pairId, pane, { enabled, effort });
}

export function setCompareThinking(pairId: string, pane: ComparePaneKey, choice: ComparePaneChoice): void {
  const { modelByPane, setChoice } = useCompareReasoningStore.getState();
  edits += 1;
  setChoice(pairId, pane, choice);
  keep(pairId, true);
  const live = useChatRuntimeStore.getState();
  for (const { pane: side, model, thought } of rows.get(pairId)?.values() ?? []) {
    if (!side || !model || modelByPane[side] !== model) continue;
    // Only the last loaded model owns the live settings.
    if (model === live.params.checkpoint) keepThinking(pairId, side, thinkingOf(live));
    else if (thought?.version === reasoningDefaultVersion()) keepThinking(pairId, side, thought.choice);
  }
}

export function compareRowSaved(pairId: string): void {
  writeSlot({ pairId });
}

export async function refreshCompareSettings(pairId: string): Promise<void> {
  // A run alone changed nothing here: save it after the read, over the other tab's write.
  const onlyRan = unsaved.get(pairId) === false && unsaved.delete(pairId);
  await readCompareSettings(pairId).finally(() => onlyRan && keep(pairId));
}

async function readCompareSettings(pairId: string): Promise<void> {
  const known = [...(rows.get(pairId) ?? [])];
  const ids = known.map(([id]) => id);
  const before = edits;
  await saveAfterSending(ids);
  await Promise.all(ids.map(awaitThreadScopedSettingsWrite));
  forgetThreadReads(ids);
  const { getStoredChatThread } = await import("../utils/chat-history-storage");
  const turn = ++reads;
  const read = await Promise.all(ids.map((id) => getStoredChatThread(id)));
  const own = fromRows(read.map((thread) => thread?.settings));
  const here = useCompareSettingsStore.getState().byPair[pairId];
  if (edits !== before || turn < (appliedReads.get(pairId) ?? 0)) return;
  if (ids.some((id) => outbox.has(id) || !rows.get(pairId)?.has(id))) return;
  appliedReads.set(pairId, turn);
  const models = { ...here?.models, ...own?.models };
  known.forEach(([id, asked], index) => {
    const row = rows.get(pairId)?.get(id) ?? asked;
    row.sent = undefined;
    if (row.pane) adoptThinking(pairId, row.pane, read[index]?.settings);
    const ranHere = row.ranSinceSave && row.model && here?.models[row.model];
    if (ranHere) models[row.model as string] = ranHere;
    if (!row.ranSinceSave && row === asked) recall(row, read[index]?.settings);
  });
  if (own) put("byPair", pairId, { ...own, newChat: here?.newChat, models });
}

export function openCompareSettings(pairId: string): void {
  useCompareSettingsStore.setState({ openId: pairId, pane: undefined });
}

export function closeCompareSettings(): void {
  saveNow();
  useCompareSettingsStore.setState({ openId: null });
}

export async function settleThreadScopedSettingsForCopy(threadId: string): Promise<void> {
  await saveAfterSending([threadId]);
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
    put("waiting", openId, held);
    writeSlot({ pairId: openId, waiting: held, thinking: readSlot(openId)?.thinking });
    return;
  }
  edit(state, openId, withChange(own ?? unchanged(newChatNow(state)), next));
}

function edit(state: ChatRuntime, pairId: string, own: CompareSettings): void {
  const models = { ...own.models };
  for (const { model: checkpoint } of rows.get(pairId)?.values() ?? []) {
    if (!checkpoint || checkpoint in models) continue;
    const loaded = checkpoint === state.params.checkpoint;
    models[checkpoint] = modelSettings(
      // Not known for another model: assume it reasons, and let its table decide.
      loaded ? state : { ...state, supportsReasoning: true, params: { ...state.params, checkpoint } },
      own,
    );
  }
  put("byPair", pairId, { ...own, models });
  keep(pairId, true);
}

function ownedParams(state: ChatRuntime, params: InferenceParams): PresetOwnedParams {
  const owned = getPresetOwnedParams(params);
  const top = capParamsToLoadedContext(state, { ...state.params, maxTokens: Number.POSITIVE_INFINITY }).maxTokens;
  return owned.maxTokens >= top ? { ...owned, maxTokens: REMEMBERED_MAX_TOKENS_MAX } : owned;
}

/** The setting the next setParams was for; retyping the number already shown still counts. */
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
  if (moved.has("minP") || moved.has("minPMode")) moved.add("minP").add("minPMode");
  if (moved.size > 0) change({ set: pick(next, [...moved]) });
};

const setActivePreset: ChatRuntime["setActivePreset"] = (name) => {
  const { customPresets } = useChatRuntimeStore.getState();
  const preset = [...BUILTIN_PRESETS, ...customPresets].find((entry) => entry.name === name);
  // The panel caps a pick at the shown model's limit; the other side may allow more.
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

/** Chats whose Max Tokens was changed here: a read from before does not restore the old one. */
const releasedMaxTokens = new Set<string>();

function saveReleasedMaxTokens(threadId: string): void {
  outbox.set(threadId, { settings: { maxTokens: null } });
  send();
}

export function adoptChatMaxTokens(threadId: string, settings: ThreadScopedSettings | null | undefined): void {
  const saved = savedCompare(settings);
  const held = saved && (saved.changed.includes("maxTokens") || !saved.recommended.includes("maxTokens"));
  const own = held ? saved.values.maxTokens : undefined;
  if (own !== undefined && releasedMaxTokens.has(threadId)) saveReleasedMaxTokens(threadId);
  else put("maxTokensByChat", threadId, own);
}

const setChatParams: ChatRuntime["setParams"] = (params, options) => {
  const state = useChatRuntimeStore.getState();
  const threadId = state.activeThreadId;
  if (threadId !== null && (options?.fromPreset || params.maxTokens !== shownState(state).params.maxTokens)) {
    releasedMaxTokens.add(threadId);
    if (maxTokensIn(threadId) !== undefined) {
      put("maxTokensByChat", threadId, undefined);
      saveReleasedMaxTokens(threadId);
    }
    state.setParams(params, options);
  } else {
    state.setParams({ ...params, maxTokens: state.params.maxTokens }, options);
  }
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
  const held = waiting[pairId];
  const own = byPair[pairId] ?? (held && withHeld(state, held));
  const model = withComparePaneReasoning(state, pane, pairId);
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
useRunSettingsStore.whenIdle = () => new Promise<void>((resolve) => {
  if (!useChatRuntimeStore.getState().modelLoading) return resolve();
  const unsubscribe = useChatRuntimeStore.subscribe((state) => {
    if (state.modelLoading) return;
    unsubscribe();
    resolve();
  });
});

export function inheritedSystemPrompt(): string | undefined {
  const prompt = newChatInheritedSystemPrompt();
  return prompt === useRunSettingsStore.getState().params.systemPrompt ? prompt : undefined;
}
