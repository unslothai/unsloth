// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
/* eslint-disable @typescript-eslint/no-explicit-any */
import assert from "node:assert/strict";
import { beforeEach, mock, test } from "node:test";

import * as draftPick from "../src/features/chat/utils/draft-project-pick.ts";
import * as schedule from "../src/features/scheduled-tasks/schedule.ts";
import { jsxRuntime, open, type Props, react, zustandCreate } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const SRC = new URL("../src/", import.meta.url);
const SIGNED_OUT = "unsloth:auth-session-cleared";
const SESSION_MARK = "unsloth_auth_session_mark";

const t = (key: string) => key.split(".").at(-1)!;
const TASK = {
  id: "7", title: "Prices", named: true, prompt: "saved", schedule: { kind: "daily", time: "09:00" }, timezone: "UTC",
  notify: "all", model: null, reasoningEffort: null, allowModelLoad: false, archiveSuccessful: false, projectId: null, threadId: null,
};

let listeners: Record<string, (event: Props) => void>;
let writes: any[];
let world: ReturnType<typeof makeWorld>;

function makeWorld() {
  listeners = {};
  writes = [];
  const globals = globalThis as any;
  globals.window = {
    addEventListener: (type: string, listener: (event: Props) => void) => {
      const earlier = listeners[type];
      listeners[type] = (event) => { earlier?.(event); listener(event); };
    },
  };
  globals.document = { getElementById: () => null };
  globals.requestAnimationFrame = () => 0;

  const global = { systemPrompt: "saved", systemVariables: "" };
  const chat = zustandCreate(() => ({
    incognito: false, activeThreadId: null, rememberParamsPerModel: true,
    params: { checkpoint: "other", maxTokens: 100 },
    paramsByModel: Object.fromEntries(["a", "b"].map((id) => [id, { systemPrompt: "saved" }])),
    setRememberedParamsForModel: (id: string, patch: Props) => writes.push({ id, ...patch }),
  }));
  const failures = { portrait: false, sampling: false };
  const sampling: Record<string, Props> = {};
  const server: { writing?: Promise<void> } = {};
  const picked: { id: string; key: string }[] = [];
  const personas: string[] = [];
  const names = new Proxy({}, { get: (_t, name) => name });
  const nothing = () => undefined;
  const known: Props = {
    react,
    zustand: { create: zustandCreate },
    "zustand/react/shallow": { useShallow: (select: unknown) => select },
    "react/jsx-runtime": jsxRuntime,
    "@/i18n": { useT: () => t, useLocale: () => "en-US" },
    "@/lib/utils": { cn: () => "" },
    "@/lib/time-format": { useTimeFormat: () => "24h" },
    "@/lib/toast": { toast: { success: nothing, error: nothing } },
    "@/lib/error-message": { errorMessage: String },
    "@/lib/api-base": { isTauri: false },
    "@/features/auth": { AUTH_SESSION_CLEARED_EVENT: SIGNED_OUT, AUTH_SESSION_MARK_KEY: SESSION_MARK },
    "@/components/ui/dialog": new Proxy({}, {
      get: (_t, name) => name === "Dialog" ? (props: Props) => (props.open ? { type: "Window", props } : null) : name,
    }),
    "../stores/chat-runtime-store": { useChatRuntimeStore: chat },
    "../utils/draft-project-pick": draftPick,
    "../hooks/use-device-settings-sync": {
      refreshGlobalPrompt: async () => {},
      saveGlobalPrompt: async (value: Props) => {
        writes.push(value);
        await server.writing;
        Object.assign(global, value);
        return null;
      },
    },
    "./learned-memory-section": {},
    "./schedule": schedule,
    "@/hooks/use-scroll-fades": { useScrollFades: () => ({ attach: nothing, onScroll: nothing }) },
    "@/components/assistant-ui/skill-mentions": {
      useTextareaSkillMentions: () => ({ update: nothing, onKeyDown: nothing, close: nothing, inputProps: {} }),
    },
    "@/features/chat/components/thinking-note": {},
    "@/features/chat/hooks/use-loaded-thinking": { useLoadedThinking: () => null },
    "@/features/chat/thinking-levels": { THINKING_LEVELS: [], isThinkingLevel: () => false },
    "./task-model-picker": { TaskModelPicker: "TaskModelPicker", useTaskModelMissing: () => false },
    "./store": {
      useScheduledTasksStore: (select: any) => select({
        refresh: async () => {},
        create: async (input: Props) => { writes.push(input); },
        update: async (id: string, patch: Props) => { writes.push({ id, ...patch }); },
      }),
    },
    "@/features/native-intents": { useNativeFileDrop: () => ({ dragHandlers: {} }) },
    "@/hooks/use-object-url": { useObjectUrl: () => null },
    "@/lib/open-file-picker": { openFilePicker: (_accept: string, pick: (files: unknown[]) => void) => pick(["portrait"]) },
    "../avatar-upload": {
      avatarFits: () => true,
      applyAvatarChoice: async (persona: Props, choice: unknown) => {
        if (choice && failures.portrait) throw new Error("no portrait");
        return persona;
      },
    },
    "../store": { useCharactersStore: { getState: () => ({ upsertPersona: nothing, refreshPersonas: async () => {} }) } },
    "../api": {
      createPersona: async (input: Props) => {
        writes.push(input);
        personas.push(input.name);
        return { ...input, id: `made-${personas.length}` };
      },
      updatePersona: async (id: string, input: Props) => {
        writes.push({ id, ...input });
        return { ...input, id };
      },
    },
    "@/features/chat/api/model-sampling-defaults-api": {
      readSavedSampling: async (id: string) => {
        if (failures.sampling) throw new Error("no answer");
        return sampling[id] ?? null;
      },
      writeSavedSampling: async (id: string, value: Props) => {
        await server.writing;
        if (failures.sampling) throw new Error("no answer");
        sampling[id] = value;
      },
    },
    "@/features/chat/lib/saved-sampling-models": { noteSavedSampling: nothing },
    "@/features/chat/api/recommended-sampling": { readRecommendedSampling: async () => { throw new Error("offline"); } },
    "@/features/chat/types/runtime": { DEFAULT_INFERENCE_PARAMS: { maxTokens: 100 }, MAX_SAMPLING_SEED: 99 },
    "@/features/chat/provider-capabilities": {
      externalReasoningTakesEffort: () => true,
      getExternalReasoningCapabilities: () => ({ reasoningEffortLevels: ["low", "high"] }),
      getExternalMinOutputTokens: () => 1,
      getExternalMaxOutputTokens: () => 1000,
    },
    "@/features/chat/served-window-refresh": { ensureServedWindow: nothing },
    "./model-reasoning-effort": {
      useModelReasoningEffortStore: (select: any) => select({ effortByModel: {}, setModelReasoningEffort: nothing }),
    },
    "../api/templates": { validateChatTemplate: async () => ({ valid: true }) },
    "../model-config/per-model-config": { chatTemplateByteLength: (s: string) => s.length, isChatTemplateWithinLimit: () => true, MAX_CHAT_TEMPLATE_BYTES: 9 },
  };
  const loaded: Props = {};
  const real: Record<string, string> = {
    "@/features/chat/sandbox-level": "features/chat/sandbox-level.ts",
    "@/stores/window-drafts": "stores/window-drafts.ts",
    "../stores/personalization-drafts-store": "features/settings/stores/personalization-drafts-store.ts",
    "../utils/prompt-variables": "features/chat/utils/prompt-variables.ts",
    "./effort-row": "features/scheduled-tasks/effort-row.tsx",
    "./schedule-fields": "features/scheduled-tasks/schedule-fields.tsx",
  };
  const stubs: Props = new Proxy(known, {
    has: () => true,
    get: (_t, specifier: string) =>
      known[specifier] ?? (real[specifier] ? (loaded[specifier] ??= load(real[specifier])) : names),
  });
  const load = (path: string) => loadWithStubs<Props>(new URL(path, SRC), stubs);
  const { SystemPromptEditorDialog } = load("features/chat/components/system-prompt-editor-dialog.tsx");
  known["@/features/chat"] = {
    SystemPromptEditorDialog,
    ParamSlider: "ParamSlider",
    latestModelPick: (ids: string[], key: string) => {
      for (let i = picked.length - 1; i >= 0; i--) {
        const item = picked[i];
        if (item.key === key && ids.includes(item.id)) return { id: item.id, serial: i + 1 };
      }
    },
    getPromptVariablesError: (raw: string) => load("features/chat/utils/prompt-variables.ts").getPromptVariablesError(raw),
    refreshContextUsage: async () => {},
    useChatRuntimeStore: chat,
    useGlobalSystemPromptStore: (select: any) => select(global),
    listMcpServers: async () => [],
    useSkillsCatalog: () => ({ skills: [], initialized: true, error: null }),
    useChatProjects: () => ({ projects: [] }),
    useModelDisplayNamesVersion: () => 0,
    useExternalProvidersStore: (select: any) => select({ providers: [] }),
    parseExternalModelId: () => null,
    subscribeModelCatalog: nothing,
    modelCatalogVersion: () => 0,
  };
  known["@/features/chat/served-windows"] = { subscribeServedWindows: nothing, servedWindowsVersion: () => 0 };

  let chatDraft: Props;
  const prompts: Record<string, string> = {};
  function ChatPrompt({ id }: Props) {
    chatDraft ??= load("features/chat/hooks/use-system-prompt-draft.ts");
    const draft = chatDraft.useSystemPromptDraft(id);
    const [shown, setShown] = react.useState(false);
    const prompt = prompts[id] ?? "saved";
    return [
      { type: "Button", props: { children: "open", onClick: () => { draft.open(); setShown(true); } } },
      { type: "Button", props: { children: "type beside", onClick: () => { prompts[id] = "beside"; draft.typedBeside(); } } },
      { type: SystemPromptEditorDialog, props: {
        open: shown, onOpenChange: setShown, systemPrompt: prompt, systemVariables: "", canClearDefault: true,
        draft: draft.draft, onDraftChange: draft.keep,
        onSave: (value: Props, clearDefault: boolean) => {
          writes.push({ id, ...value, clearDefault });
          prompts[id] = value.systemPrompt;
        },
      } },
    ];
  }
  return {
    chat, failures, global, personas, picked, prompts, sampling, server, tasks: { 7: TASK, 8: { ...TASK, id: "8" } } as Props,
    TaskDialog: load("features/scheduled-tasks/task-dialog.tsx").TaskDialog,
    PersonaDialog: load("features/characters/components/persona-dialog.tsx").PersonaDialog,
    ModelGenerationDefaults: load("features/model-picker/components/model-generation-defaults.tsx").ModelGenerationDefaults,
    ConnectedModelSettingsDialog: load("features/model-picker/components/model-selector/connected-model-settings-dialog.tsx").ConnectedModelSettingsDialog,
    ChatTemplateEditorDialog: load("features/model-picker/components/chat-template-editor-dialog.tsx").ChatTemplateEditorDialog,
    GlobalSystemPromptSection: load("features/settings/components/global-system-prompt-section.tsx").GlobalSystemPromptSection,
    ChatPrompt,
  };
}

beforeEach(() => {
  world = makeWorld();
});

type View = ReturnType<typeof open> & { box: () => Props; esc: () => Promise<void>; save: () => Promise<void> };
type Case = { ids: [string, string]; original: string; save: string; show: (id: string) => Promise<View> };

async function show(component: any, props: (close: () => void) => Props, label: string, button?: (view: any) => Promise<void>): Promise<View> {
  let mounted = true;
  const Host = () => (mounted ? { type: component, props: props(() => (mounted = false)) } : null);
  const view = open(Host);
  await view.settle();
  if (button) await button(view);
  const frame = () => view.find("Window").at(-1)!.props;
  return {
    ...view,
    box: () => view.find("Textarea").at(-1)!.props,
    type: async (value) => {
      view.find("Textarea").at(-1)!.props.onChange({ target: { value } });
      await view.settle();
    },
    esc: async () => {
      frame().onOpenChange(false);
      await view.settle();
    },
    save: async () => {
      const form = view.find("form").at(-1);
      if (form) form.props.onSubmit({ preventDefault() {} });
      else await view.click(label);
      await view.settle();
    },
  };
}
const press = (label: string) => (view: any) => view.click(label);
const edit = async (view: any) => {
  view.find("Button", { "aria-label": "Edit system prompt" })[0].props.onClick();
  await view.settle();
};

const CASES: Record<string, Case> = {
  "new task from a chat": { ids: ["a", "b"], original: "", save: "create",
    show: (id) => show(world.TaskDialog, (onClose) => ({ task: null, chat: { id, title: id }, onClose }), "create") },
  "scheduled task": { ids: ["7", "8"], original: "saved", save: "save",
    show: (id) => show(world.TaskDialog, (onClose) => ({ task: world.tasks[id], onClose }), "save") },
  "chat system prompt": { ids: ["a", "b"], original: "saved", save: "Save",
    show: (id) => show(world.ChatPrompt, () => ({ id }), "Save", press("open")) },
  "global system prompt": { ids: ["", ""], original: "saved", save: "Save",
    show: () => show(world.GlobalSystemPromptSection, () => ({}), "Save", press("edit")) },
  "new persona": { ids: ["new", "p1"], original: "", save: "save",
    show: (id) => show(world.PersonaDialog, (onClose) => ({ open: true, persona: id === "new" ? null : { id, name: id, description: "" }, onClose }), "save") },
  "model default prompt": { ids: ["a", "b"], original: "saved", save: "Save",
    show: (id) => show(world.ModelGenerationDefaults, () => ({ modelId: id, checkpointIds: MODEL_IDS[id] }), "Save", edit) },
  "connected model settings": { ids: ["a", "b"], original: "saved", save: "Save",
    show: (id) => show(world.ConnectedModelSettingsDialog, (close) => ({ open: true, checkpointId: id, modelId: id, onOpenChange: close }), "Save") },
  "chat template": { ids: ["a", "b"], original: "saved", save: "save",
    show: (id) => show(world.ChatTemplateEditorDialog, (close) => ({ open: true, modelKey: id, value: "saved", defaultTemplate: "", onOpenChange: close, onSave: (template: string) => writes.push({ id, template }) }), "save") },
};
const MODEL_IDS: Record<string, string[]> = { a: ["a"], b: ["b"], org: ["org/repo", "/cache/snapshot"] };
const name = async (view: View) => {
  view.find("Input", { id: "persona-name" })[0]?.props.onChange({ target: { value: "Ann" } });
  await view.settle();
};
const canSave = (view: View, { save }: Case) =>
  !view.find("Button").filter((e) => e.props.children === save || String(e.props.children).includes(save)).at(-1)!.props.disabled;

for (const [what, window] of Object.entries(CASES)) {
  const [id, other] = window.ids;
  const cancel = window.save === "Save" ? "Cancel" : "cancel";

  test(`${what}: text typed before Esc or a click outside is there on reopening, until Save or Cancel`, async () => {
    let view = await window.show(id);
    assert.equal(view.box().value, window.original);
    await name(view);
    await view.type("typed");
    await view.esc();
    assert.deepEqual(writes, [], "closing must not save");

    view = await window.show(id);
    assert.equal(view.box().value, "typed");
    assert.equal(canSave(view, window), true);
    await view.click(cancel);

    view = await window.show(id);
    assert.equal(view.box().value, window.original);
    await name(view);
    await view.type("typed again");
    await view.save();
    if (what !== "model default prompt") assert.equal(writes.length, 1);
    assert.equal(view.find("Window").length, 0);
    if (!window.original) assert.equal((await window.show(id)).box().value, "");
  });

  if (id !== other) {
    test(`${what}: the text stays with the one it was typed for`, async () => {
      const view = await window.show(id);
      await view.type("typed");
      await view.esc();
      assert.equal((await window.show(other)).box().value, window.original);
      assert.equal((await window.show(id)).box().value, "typed");
    });
  }

  for (const [where, type, event] of [
    ["here", SIGNED_OUT, {}],
    ["in another tab", "storage", { key: SESSION_MARK, newValue: null }],
  ] as const) {
    test(`${what}: signing out ${where} drops the text`, async () => {
      const view = await window.show(id);
      await view.type("private");
      await view.esc();
      listeners.storage({ key: "unrelated", newValue: null });
      assert.equal((await window.show(id)).box().value, "private");
      listeners[type](event);
      assert.equal((await window.show(id)).box().value, window.original);
    });
  }
}

test("a task window keeps its whole form, and opens Advanced on what was set there", async () => {
  const { show } = CASES["new task from a chat"];
  let view = await show("a");
  const pick = async (id: RegExp, value: unknown, handler: string) => {
    const field = [...view.find("Select"), ...view.find("Input"), ...view.find("Switch")].find((e) => {
      const trigger = JSON.stringify(e.props.children ?? "");
      return id.test(e.props.id ?? "") || id.test(trigger);
    })!;
    field.props[handler](value);
    await view.settle();
  };
  await pick(/-repeat"/, "weekly", "onValueChange");
  await pick(/-web-search$/, true, "onCheckedChange");
  view.find("button").find((e) => "aria-expanded" in e.props)!.props.onClick();
  await view.settle();
  await pick(/-notify"/, "none", "onValueChange");
  await view.type("typed");
  await view.esc();

  view = await show("a");
  await view.save();
  assert.equal(writes[0].schedule.kind, "weekly");
  assert.equal(writes[0].notify, "none");
  assert.deepEqual(writes[0].tools, ["web_search"]);
  assert.equal(writes[0].threadId, "a");
  view = await show("a");
  await pick(/-repeat"/, "daily", "onValueChange");
  assert.equal(view.box().value, "", "a created task leaves the next one empty");
});

for (const [what, id] of [["new task from a chat", "a"], ["scheduled task", "7"]] as const)
test(`${what}: a repeat kept overnight still runs on the day it showed`, async () => {
  const { show } = CASES[what];
  mock.timers.enable({ apis: ["Date"], now: new Date(2026, 11, 21, 12) });
  try {
    let view = await show(id);
    const repeat = view.find("Select").find((e) => /-repeat"/.test(JSON.stringify(e.props.children ?? "")))!;
    repeat.props.onValueChange("weekly");
    await view.type("typed");
    await view.esc();
    mock.timers.setTime(new Date(2026, 11, 22, 12).getTime());
    view = await show(id);
    await view.save();
  } finally {
    mock.timers.reset();
  }
  assert.deepEqual(writes[0].schedule.days, [1]);
});

test("typing in the box beside the prompt window outdates what the window kept", async () => {
  let view = await CASES["model default prompt"].show("a");
  await view.type("in the window");
  await view.esc();
  view.find("Textarea")[0].props.onChange({ target: { value: "beside" } });
  await view.settle();
  await edit(view);
  assert.equal(view.box().value, "beside");

  view = await CASES["chat system prompt"].show("a");
  await view.type("in the window");
  await view.esc();
  await view.click("type beside");
  await view.click("open");
  assert.equal(view.box().value, "beside");
});

test("a kept task edit saves only what was typed, not what changed elsewhere since", async () => {
  const { show } = CASES["scheduled task"];
  let view = await show("7");
  await view.type("typed");
  await view.esc();
  world.tasks[7] = { ...TASK, notify: "none", schedule: { kind: "daily", time: "18:00" } };
  view = await show("7");
  await view.save();
  assert.deepEqual(writes, [{ id: "7", prompt: "typed" }]);

  view = await show("7");
  view.find("Switch").find((e) => /-web-search$/.test(e.props.id ?? ""))!.props.onCheckedChange(true);
  await view.esc();
  world.tasks[7] = { ...TASK, maxRunMinutes: 5 };
  view = await show("7");
  await view.save();
  assert.deepEqual(writes[1], { id: "7", tools: ["web_search"] });
});

const remember = (id: string, systemPrompt: string) =>
  world.chat.setState((state: Props) => ({ paramsByModel: { ...state.paramsByModel, [id]: { systemPrompt } } }));
const SAVE_ELSEWHERE: Record<string, (text: string) => void> = {
  "scheduled task": (prompt) => { world.tasks[7] = { ...TASK, prompt }; },
  "chat system prompt": (prompt) => { world.prompts.a = prompt; },
  "model default prompt": (prompt) => remember("a", prompt),
  "connected model settings": (prompt) => remember("a", prompt),
};

for (const [what, saveElsewhere] of Object.entries(SAVE_ELSEWHERE)) {
  test(`${what}: text saved since shows instead of what was typed over the old one`, async () => {
    const { show, ids: [id] } = CASES[what];
    let view = await show(id);
    await view.type("typed");
    await view.esc();
    saveElsewhere("newer");
    view = await show(id);
    assert.equal(view.box().value, "newer");
    await view.esc();
    saveElsewhere("saved");
    view = await show(id);
    assert.equal(view.box().value, "typed", "a model picked and left again keeps the edit");
    await view.esc();
    saveElsewhere("newer");
    view = await show(id);
    await view.type("newer, edited");
    await view.esc();
    assert.equal((await show(id)).box().value, "newer, edited");
  });
}

const defaultsPage = (id = "a") =>
  show(world.ModelGenerationDefaults, () => ({ modelId: id, checkpointIds: MODEL_IDS[id] }), "save");
const slider = (view: View, label: string) => view.find("ParamSlider", { label })[0].props;
const isUnsaved = (view: View) => view.find("p").some(({ props }) => props.children === "Unsaved changes");
const SLIDERS = ["temperature", "topP", "topK", "minP", "repetitionPenalty", "presencePenalty", "maxTokens"];
const shownDefaults = async (view: View) => {
  const all: Props = Object.fromEntries(SLIDERS.map((label) => [label, slider(view, label).value]));
  all.minPIsAuto = Boolean(slider(view, "minP").format);
  all.seed = view.find("Input")[0].props.value;
  all.prompt = view.text();
  await edit(view);
  all.variables = view.find("Textarea", { "aria-label": "Prompt variables JSON" })[0]?.props.value ?? "";
  await view.click("Cancel");
  return all;
};
const SAVED_SAMPLING = { temperature: 0.7, topP: 0.8, topK: 40, minP: 0.05, repetitionPenalty: 1.1, presencePenalty: 0.1 };
const TYPED: Props = {
  temperature: 0.3, topP: 0.4, topK: 5, minP: 0.2, repetitionPenalty: 1.5, presencePenalty: 0.6, maxTokens: 640,
  minPIsAuto: false, seed: "42", prompt: "typed", variables: '{"env":"typed"}',
};
const changeAll = async (view: View) => {
  await edit(view);
  if (!view.find("Textarea", { "aria-label": "Prompt variables JSON" }).length) {
    view.find("Button").find((e) => "aria-expanded" in e.props)!.props.onClick();
    await view.settle();
  }
  view.find("Textarea", { "aria-label": "Prompt variables JSON" })[0].props.onChange({ target: { value: TYPED.variables } });
  await view.settle();
  await view.type(TYPED.prompt);
  await view.click("Save");
  for (const label of SLIDERS) slider(view, label).onChange(TYPED[label]);
  await view.settle();
  view.find("Input")[0].props.onChange({ target: { value: TYPED.seed } });
  await view.settle();
};
const pickInChat = (id: string, patch: Props) => {
  world.chat.setState((state: Props) => ({ paramsByModel: { ...state.paramsByModel, [id]: { ...state.paramsByModel[id], ...patch } } }));
  for (const key of Object.keys(patch)) world.picked.push({ id, key });
};

test("a model's default config page keeps every change until Save or Discard, for that model only", async () => {
  world.sampling.a = world.sampling.b = SAVED_SAMPLING;
  let view = await defaultsPage();
  const saved = await shownDefaults(view);
  assert.equal(view.has("discard"), false);
  await changeAll(view);
  assert.deepEqual(await shownDefaults(view), TYPED);

  view = await defaultsPage("b");
  assert.deepEqual([await shownDefaults(view), isUnsaved(view)], [saved, false]);
  await view.type("typed for b");

  view = await defaultsPage();
  assert.deepEqual([await shownDefaults(view), isUnsaved(view)], [TYPED, true]);
  assert.deepEqual([writes, world.sampling.a], [[], SAVED_SAMPLING], "leaving must not save");
  await view.click("discard");
  assert.deepEqual([await shownDefaults(view), isUnsaved(view)], [saved, false]);
  assert.deepEqual(await shownDefaults(await defaultsPage()), saved);
  assert.equal((await defaultsPage("b")).text(), "typed for b");

  await changeAll(view);
  view = await defaultsPage();
  await view.save();
  assert.equal(isUnsaved(view), false);
  assert.equal(isUnsaved(await defaultsPage()), false);
  const { maxTokens, seed, prompt, variables } = TYPED;
  const typedSampling = Object.fromEntries(Object.keys(SAVED_SAMPLING).map((key) => [key, TYPED[key]]));
  assert.deepEqual(world.sampling.a, typedSampling);
  assert.deepEqual(writes, [{
    id: "a", ...typedSampling, minPMode: "custom", maxTokens, seed: Number(seed), systemPrompt: prompt, systemVariables: variables,
  }]);
});

test("Min P set back to Auto on a model's default config page is still Auto on return, unless Chat saved one since", async () => {
  world.sampling.a = SAVED_SAMPLING;
  let view = await defaultsPage();
  view.find("button")[0].props.onClick();
  await view.settle();
  world.sampling.a = { ...SAVED_SAMPLING, minP: 0.3 };
  view = await defaultsPage();
  assert.deepEqual([(await shownDefaults(view)).minPIsAuto, isUnsaved(view)], [false, false]);
  world.sampling.a = SAVED_SAMPLING;
  view = await defaultsPage();
  assert.equal((await shownDefaults(view)).minPIsAuto, true);
  await view.save();
  assert.equal(world.sampling.a.minP, undefined);
});

test("a model's default saved in Chat since shows instead of an older change on that page", async () => {
  world.sampling.a = SAVED_SAMPLING;
  let view = await defaultsPage();
  await changeAll(view);
  world.sampling.a = { ...SAVED_SAMPLING, temperature: 1.1, minP: 0.3 };
  pickInChat("a", { systemPrompt: "newer", seed: null });
  view = await defaultsPage();
  assert.deepEqual(await shownDefaults(view), { ...TYPED, temperature: 1.1, minP: 0.3, prompt: "newer", seed: "" });
  slider(view, "topK").onChange(6);
  slider(view, "maxTokens").onChange(704);
  await view.settle();
  await view.save();
  const { temperature, minP, topP, topK } = world.sampling.a;
  assert.deepEqual([temperature, minP, topP, topK], [1.1, 0.3, 0.4, 6], "another change does not bring the older one back");
  assert.deepEqual([writes[0].systemPrompt, writes[0].seed, writes[0].maxTokens], [undefined, undefined, 704]);

  pickInChat("a", { maxTokens: 200, systemVariables: "{}" });
  await changeAll(await defaultsPage());
  pickInChat("a", { maxTokens: 300, systemVariables: '{"env":"newer"}' });
  const shown = await shownDefaults(await defaultsPage());
  assert.deepEqual([shown.maxTokens, shown.variables, shown.prompt], [300, '{"env":"newer"}', "typed"]);
});

test("typing again after a Chat edit keeps only the fields edited last in the Hub", async () => {
  const view = await defaultsPage();
  await view.type("first");
  slider(view, "temperature").onChange(0.3);
  slider(view, "maxTokens").onChange(512);
  await view.settle();
  pickInChat("a", { systemPrompt: "other window", temperature: 1.1, maxTokens: 256 });
  await view.settle();
  await view.type("first, continued");
  slider(view, "temperature").onChange(0.4);
  await view.settle();
  const reopened = await defaultsPage();
  assert.deepEqual([reopened.text(), slider(reopened, "temperature").value, slider(reopened, "maxTokens").value],
    ["first, continued", 0.4, 256]);
});

for (const when of ["before", "during"] as const) {
  test(`a Chat edit ${when} saving a restored Hub draft wins for that field`, async () => {
    const first = await defaultsPage();
    await first.type("old prompt");
    slider(first, "temperature").onChange(0.3);
    slider(first, "topK").onChange(6);
    await first.settle();
    first.close();
    const view = await defaultsPage();
    assert.equal(view.text(), "old prompt");
    const update = () => pickInChat("a", { systemPrompt: "new prompt", temperature: 1.1 });
    if (when === "before") update();
    slider(view, "maxTokens").onChange(512);
    await view.settle();
    let finish = () => {};
    world.server.writing = new Promise((done) => { finish = done; });
    await view.save();
    if (when === "during") update();
    finish();
    await view.settle();
    assert.deepEqual(writes, [{ id: "a", topK: 6, maxTokens: 512 }]);
    assert.equal(view.text(), "new prompt");
    if (when === "before") assert.deepEqual(world.sampling.a, { topK: 6 });
  });
}

test("saving a Hub prompt does not overwrite newer Chat sliders that were not saved to the API", async () => {
  world.sampling.a = SAVED_SAMPLING;
  let view = await defaultsPage();
  slider(view, "temperature").onChange(0.3);
  slider(view, "minP").onChange(0.2);
  await view.settle();
  await view.type("keep this prompt");
  pickInChat("a", { temperature: 1.1, minPMode: "server-default" });
  view = await defaultsPage();
  await view.save();
  assert.deepEqual(writes, [{ id: "a", systemPrompt: "keep this prompt" }]);
  assert.deepEqual(world.sampling.a, SAVED_SAMPLING);
});

test("a default config page combines what is stored under a model's two ids, the first one winning", async () => {
  const [repo, snapshot] = MODEL_IDS.org;
  world.chat.setState({ paramsByModel: { [repo]: { systemPrompt: "repo" }, [snapshot]: { systemPrompt: "snapshot", seed: 7, maxTokens: 300 } } });
  const { prompt, seed, maxTokens } = await shownDefaults(await defaultsPage("org"));
  assert.deepEqual([prompt, seed, maxTokens], ["repo", "7", 300]);
});

for (const chosen of MODEL_IDS.org) {
  test(`a default chosen in Chat for a model loaded as ${chosen} shows instead of an older change on its default config page`, async () => {
    world.chat.setState({ setRememberedParamsForModel: pickInChat });
    let view = await defaultsPage("org");
    await changeAll(view);
    await view.save();
    await view.type("typed over it");
    slider(view, "topK").onChange(6);
    await view.settle();
    pickInChat(chosen, { systemPrompt: "newer", maxTokens: 300, seed: 7, systemVariables: "{}" });
    view = await defaultsPage("org");
    const { prompt, maxTokens, seed, variables, topK } = await shownDefaults(view);
    assert.deepEqual([prompt, maxTokens, seed, variables, topK], ["newer", 300, "7", "{}", 6]);
    await view.save();
    assert.equal(world.chat.getState().paramsByModel[chosen].systemPrompt, "newer");
  });
}

test("settings Chat files by itself for a model leave a change on its default config page alone", async () => {
  world.chat.setState({ paramsByModel: {} });
  await changeAll(await defaultsPage());
  world.chat.setState({ paramsByModel: { a: { systemPrompt: "for all chats", systemVariables: "", maxTokens: 2 ** 31 - 1, seed: null } } });
  const { prompt, variables, maxTokens, seed } = await shownDefaults(await defaultsPage());
  assert.deepEqual([prompt, variables, maxTokens, seed], [TYPED.prompt, TYPED.variables, TYPED.maxTokens, TYPED.seed]);

});

test("turning per-model memory off or on leaves a change on a model's default config page alone", async () => {
  pickInChat("a", { systemPrompt: "picked", systemVariables: "{}", maxTokens: 200, seed: 7 });
  for (const rememberParamsPerModel of [false, true]) {
    await changeAll(await defaultsPage());
    world.chat.setState({ rememberParamsPerModel });
    if (rememberParamsPerModel) {
      world.chat.setState({ paramsByModel: { a: { systemPrompt: "global", systemVariables: "", maxTokens: 512, seed: null } } });
    }
    const { prompt, variables, maxTokens, seed } = await shownDefaults(await defaultsPage());
    assert.deepEqual([prompt, variables, maxTokens, seed], [TYPED.prompt, TYPED.variables, TYPED.maxTokens, TYPED.seed]);
  }
});

for (const [button, fails] of [["save", false], ["save", true], ["Reset sampling", false]] as const) {
  test(`a default config page opened again while "${button}" is ${fails ? "failing" : "running"} loses nothing typed there`, async () => {
    world.sampling.a = SAVED_SAMPLING;
    world.chat.setState({
      setRememberedParamsForModel: (id: string, patch: Props) => pickInChat(id, patch),
      beginForgetRememberedSampling: () => {}, forgetRememberedSamplingForModel: () => {}, hydratePersistedSettings: async () => {},
    });
    let finish = () => {};
    world.server.writing = new Promise((done) => { finish = done; });
    const first = await defaultsPage();
    await changeAll(first);
    await first.click(button);
    first.close();

    const view = await defaultsPage();
    const typeMore = async () => {
      if (view.find("Textarea")[0].props.disabled) return;
      await view.type("typed later");
      slider(view, "topK").onChange(6);
      await view.settle();
    };
    await typeMore();
    world.failures.sampling = fails;
    finish();
    await view.settle();
    world.failures.sampling = false;
    if (fails && view.has("Retry")) await view.click("Retry");
    if (button === "save") assert.equal(isUnsaved(view), fails);
    await typeMore();

    const again = await defaultsPage();
    const { prompt, topK, temperature } = await shownDefaults(again);
    assert.deepEqual([prompt, topK], ["typed later", 6]);
    if (button === "save") assert.equal(temperature, TYPED.temperature);
    await again.save();
    assert.equal(world.sampling.a.topK, 6);
    if (button === "save") assert.equal(world.sampling.a.temperature, TYPED.temperature);
  });
}

test("a model's default config page that could not read the saved settings still has the changes after Retry", async () => {
  await changeAll(await defaultsPage());
  world.failures.sampling = true;
  let view = await defaultsPage();
  assert.deepEqual([view.text(), isUnsaved(view)], ["typed", true]);
  view = await defaultsPage();
  world.failures.sampling = false;
  await view.click("Retry");
  assert.deepEqual(await shownDefaults(view), TYPED);
});

test("signing out drops what was changed on a model's default config page", async () => {
  await changeAll(await defaultsPage());
  listeners[SIGNED_OUT]({});
  const view = await defaultsPage();
  assert.deepEqual([view.text(), slider(view, "topK").value, isUnsaved(view)], ["saved", undefined, false]);
});

test("text kept in the prompt window outlives leaving, saving and discarding the page under it", async () => {
  const kept = async (view: View) => {
    await edit(view);
    const { value } = view.box();
    await view.esc();
    return value;
  };
  let view = await defaultsPage();
  await view.type("on the page");
  await edit(view);
  await view.type("half written");
  await view.esc();
  view = await defaultsPage();
  assert.equal(view.text(), "on the page");
  assert.equal(await kept(view), "half written");
  await view.click("discard");
  assert.equal(await kept(view), "saved", "it was typed over the discarded text");

  await edit(view);
  await view.type("half written");
  await view.esc();
  slider(view, "topK").onChange(5);
  await view.settle();
  await view.save();
  slider(view, "topK").onChange(6);
  await view.settle();
  await view.click("discard");
  assert.equal(await kept(view), "half written");
});

const LIVE: Record<string, { save: (text: string) => void; show: () => Promise<View> }> = {
  "connected model settings": { save: (text) => remember("a", text), show: () => CASES["connected model settings"].show("a") },
  "chat template": {
    save: (text) => { template = text; },
    show: () => show(world.ChatTemplateEditorDialog, (close) => ({ open: true, modelKey: "a", value: template, defaultTemplate: "", onOpenChange: close, onSave: () => {} }), "save"),
  },
};
let template = "saved";

for (const [what, { save, show }] of Object.entries(LIVE)) {
  test(`${what}: an edit of a value that arrived after opening is kept, and never covers a later one`, async () => {
    template = "saved";
    let view = await show();
    save("arrived");
    await view.settle();
    assert.equal(view.box().value, "arrived");
    await view.type("arrived, edited");
    await view.type("arrived, edited twice");
    await view.esc();
    view = await show();
    assert.equal(view.box().value, "arrived, edited twice");
    save("later");
    await view.settle();
    await view.type("arrived, edited three times");
    await view.esc();
    assert.equal((await show()).box().value, "later");
  });
}

test("a scheduled task's text typed over the old one is dropped when a newer one was saved meanwhile", async () => {
  const { show } = CASES["scheduled task"];
  let view = await show("7");
  world.tasks[7] = { ...TASK, prompt: "newer" };
  await view.settle();
  assert.equal(view.box().value, "saved", "this window shows what it opened with");
  await view.type("saved, edited");
  await view.esc();
  view = await show("7");
  assert.equal(view.box().value, "newer");
  view.find("Input", { id: view.find("Input")[0].props.id })[0].props.onChange({ target: { value: "Renamed" } });
  await view.settle();
  await view.save();
  assert.deepEqual(writes, [{ id: "7", title: "Renamed" }], "the dropped text does not come back with another edit");
});

const control = (view: View, id: string) =>
  [...view.find("Select"), ...view.find("Switch")].find((e) =>
    new RegExp(`-${id}(?![\\w-])`).test(JSON.stringify([e.props.id, e.props.children ?? ""])))!.props;

for (const [what, saved, raise] of [
  ["Computer use", { tools: ["code"] }, (view) => control(view, "computer").onCheckedChange(true)],
  ["Full access", { tools: ["code"] }, (view) => control(view, "access").onValueChange("full")],
  ["the Low sandbox", { tools: ["code"] }, (view) => control(view, "sandbox").onValueChange("low")],
  ["Code on a task saved with full access", { tools: [], access: "full" }, (view) => control(view, "code").onCheckedChange(true)],
] as Array<[string, Props, (view: View) => void]>) {
  test(`${what}, turned on before Esc, is not granted by saving something else later`, async () => {
    world.tasks[7] = { ...TASK, access: "sandboxed", sandboxLevel: "high", ...saved };
    const { show } = CASES["scheduled task"];
    let view = await show("7");
    raise(view);
    control(view, "web-search").onCheckedChange(true);
    await view.settle();
    await view.esc();
    view = await show("7");
    assert.equal(control(view, "web-search").checked, true, "the rest of the window is kept");
    await view.type("typed");
    await view.save();
    assert.deepEqual(writes, [{ id: "7", prompt: "typed", tools: ["web_search", ...saved.tools] }]);
  });
}

test("the skills picked before All come back in a reopened task window", async () => {
  world.tasks[7] = { ...TASK, skills: ["notes"] };
  const { show } = CASES["scheduled task"];
  let view = await show("7");
  control(view, "skills-which").onValueChange("all");
  await view.settle();
  await view.esc();
  view = await show("7");
  assert.equal(control(view, "skills-which").value, "all");
  control(view, "skills-which").onValueChange("chosen");
  await view.type("typed");
  await view.save();
  assert.deepEqual(writes, [{ id: "7", prompt: "typed" }]);
});

test("a persona whose portrait failed is not created a second time", async () => {
  const { show } = CASES["new persona"];
  world.failures.portrait = true;
  let view = await show("new");
  await name(view);
  await view.type("typed");
  view.find("Button", { variant: "outline" })[0].props.onClick();
  await view.settle();
  await view.save();
  assert.equal(view.box().value, "typed");
  world.failures.portrait = false;
  await view.save();
  assert.deepEqual(world.personas, ["Ann"]);
  assert.equal(writes.at(-1).id, "made-1");

  world.failures.portrait = true;
  view = await show("new");
  await name(view);
  view.find("Button", { variant: "outline" })[0].props.onClick();
  await view.settle();
  await view.save();
  await view.esc();
  assert.equal((await show("new")).find("Input", { id: "persona-name" })[0].props.value, "");
});

test("resetting a typed prompt to blank still submits the field after a remote edit", async () => {
  world.global.systemPrompt = "";
  const view = await CASES["global system prompt"].show("");
  await view.type("draft");
  world.global.systemPrompt = "Elsewhere";
  await view.settle();
  await view.click("Reset");
  await view.save();
  assert.deepEqual(writes.at(-1), { systemPrompt: "" });
});

test("a reopened prompt editor waits for the first save before submitting a revert", async () => {
  const { show } = CASES["global system prompt"];
  const first = await show("");
  let finish!: () => void;
  world.server.writing = new Promise((done) => { finish = done; });
  await first.type("submitted");
  await first.save();
  first.close();
  const next = await show("");
  await next.type("saved");
  next.find("Button").find((e) => "aria-expanded" in e.props)!.props.onClick();
  await next.settle();
  const variables = next.find("Textarea", { "aria-label": "Prompt variables JSON" })[0];
  variables.props.onChange({ target: { value: "{}" } });
  await next.settle();
  assert.equal(next.enabled("Save"), false);
  finish();
  await next.settle();
  assert.equal(next.enabled("Save"), true);
  await next.save();
  assert.deepEqual(writes.at(-1), { systemPrompt: "saved", systemVariables: "{}" });
});

test("finishing a prompt save keeps a newer draft in reopened Settings", async () => {
  const { show } = CASES["global system prompt"];
  const first = await show("");
  let finish!: () => void;
  world.server.writing = new Promise((done) => { finish = done; });
  await first.type("submitted");
  await first.save();
  first.close();
  const reopened = await show("");
  await reopened.type("new edit");
  finish();
  await reopened.settle();
  await reopened.esc();
  assert.equal(reopened.text(), "new edit");
});

test("the global prompt's box and window show the same text and save the same variables", async () => {
  const { show } = CASES["global system prompt"];
  let view = await show("");
  await view.type("typed");
  view.find("Button").find((e) => "aria-expanded" in e.props)!.props.onClick();
  await view.settle();
  const variables = () => view.find("Textarea", { "aria-label": "Prompt variables JSON" })[0];
  variables().props.onChange({ target: { value: "{" } });
  await view.settle();
  await view.esc();
  assert.equal(view.text(), "typed");

  await view.type("typed below");
  await view.click("save");
  assert.deepEqual(writes, []);
  assert.equal(variables().props.value, "{", "invalid variables open the window that shows them");
  variables().props.onChange({ target: { value: '{"env":"x"}' } });
  await view.settle();
  await view.esc();
  await view.click("save");
  assert.deepEqual(writes, [{ systemPrompt: "typed below", systemVariables: '{"env":"x"}' }]);

  view = await show("");
  await view.esc();
  await view.type("in the box");
  await view.click("edit");
  await view.type("in the window");
  await view.click("Cancel");
  assert.equal(view.text(), "in the box", "Cancel in the window drops only what was typed there");
});

test("a read-only chat template shows the template, not an edit kept for it", async () => {
  const view = await CASES["chat template"].show("a");
  await view.type("typed");
  await view.esc();
  const viewer = await show(world.ChatTemplateEditorDialog, (close) => ({ open: true, readOnly: true, modelKey: "a", value: "saved", onOpenChange: close }), "");
  assert.equal(viewer.box().value, "saved");
});

test("a chat's draft keeps following a prompt nobody typed over, and drops the tick for new chats", async () => {
  const { show } = CASES["chat system prompt"];
  let view = await show("a");
  await view.click("Reset");
  await view.esc();
  view = await show("a");
  assert.equal(view.box().value, "");
  assert.equal(view.find("Checkbox")[0].props.checked, false);
  await view.type("saved");
  await view.esc();
  world.prompts.a = "from a preset";
  view = await show("a");
  assert.equal(view.box().value, "from a preset");
});

function openChat(props: { id: string }) {
  const view = open(world.ChatPrompt as any, () => props);
  const write = async (text: string) => {
    await view.click("open");
    view.find("Textarea").at(-1)!.props.onChange({ target: { value: text } });
    await view.settle();
    view.find("Window")[0].props.onOpenChange(false);
    await view.settle();
  };
  const read = async () => {
    await view.click("open");
    const { value } = view.find("Textarea").at(-1)!.props;
    view.find("Window")[0].props.onOpenChange(false);
    await view.settle();
    return value;
  };
  const chat = async (state: Props) => {
    world.chat.setState(state);
    await view.settle();
  };
  return { ...view, write, read, chat };
}

test("an unsent chat moved into a project takes its draft along, and the next chat there does not", async () => {
  const props = { id: "single:n1" };
  const { settle, write, read } = openChat(props);
  const goTo = async (id: string) => {
    props.id = id;
    await settle();
  };
  await settle();
  await write("typed");
  draftPick.carryDraftToProject("p");
  await goTo("project:p:old");
  draftPick.settleCarriedDraft("p", "n2");
  await goTo("project:p:n2");
  assert.equal(draftPick.takeCarriedDraft("p", "n2"), true);
  assert.equal(await read(), "typed");
  await goTo("project:p:n3");
  assert.equal(await read(), "saved");
  await goTo("single:n1");
  assert.equal(await read(), "saved");
});

test("a temporary chat takes its draft with it, unless it is saved", async () => {
  const { settle, write, read, chat } = openChat({ id: "k" });
  await settle();
  await write("normal");
  await chat({ incognito: true });
  assert.equal(await read(), "saved");
  await write("temporary");
  await chat({ incognito: false });
  assert.equal(await read(), "normal");
  await chat({ incognito: true });
  assert.equal(await read(), "saved", "turning temporary off and on starts clean");

  await write("sent");
  await chat({ activeThreadId: "t1" });
  assert.equal(await read(), "sent");
  await chat({ incognito: false });
  assert.equal(await read(), "sent", "saving the chat keeps its draft");
});
