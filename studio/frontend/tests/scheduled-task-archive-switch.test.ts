// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import * as jsxRuntime from "react/jsx-runtime";
import { renderToStaticMarkup } from "react-dom/server";
import type { ScheduledTask } from "../src/features/scheduled-tasks/api.ts";
import * as schedule from "../src/features/scheduled-tasks/schedule.ts";
import type * as TaskDialogModule from "../src/features/scheduled-tasks/task-dialog.tsx";
import * as sandboxLevel from "../src/features/chat/sandbox-level.ts";
import * as thinkingLevels from "../src/features/chat/thinking-levels.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const saved = <T extends object>(_key: string, form: () => T) => {
  const values = form();
  return { field: (name: keyof T) => [values[name], () => {}], forget: () => {} };
};

const NOTES = [{ name: "notes", valid: true, enabled: true, shadowed: false }];
let fake: Record<string, unknown> = {};

const box = ({ children }: { children?: React.ReactNode }) =>
  React.createElement("div", null, children);
const none = () => null;

const loadDialog = (url: URL, stubs: Record<string, unknown>) =>
  loadWithStubs<typeof TaskDialogModule>(url, {
    ...stubs,
    "./schedule-fields": loadWithStubs(new URL("./schedule-fields.tsx", url), stubs),
    "./effort-row": {
      EffortRow: none,
      useTaskConnection: () => undefined,
      useTaskEffort: (_model: unknown, effort: unknown) => effort,
    },
  });
const { TaskDialog } = loadDialog(
  new URL("../src/features/scheduled-tasks/task-dialog.tsx", import.meta.url),
  {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    "@/lib/ime-key": { isImeKey: () => false },
    "@/lib/time-format": { useTimeFormat: () => "24h" },
    "@hugeicons/core-free-icons": {},
    "@/lib/folder-icons": {},
    "@hugeicons/react": { HugeiconsIcon: none },
    "@/components/ui/button": { Button: box },
    "@/components/ui/checkbox": { Checkbox: none },
    "@/components/ui/dialog": {
      Dialog: box,
      DialogContent: box,
      DialogDescription: box,
      DialogFooter: box,
      DialogHeader: box,
      DialogTitle: box,
    },
    "@/components/ui/calendar": { Calendar: none },
    "@/components/ui/input": { Input: none },
    "@/components/ui/popover": { Popover: box, PopoverContent: box, PopoverTrigger: box },
    "@/hooks/use-scroll-fades": { useScrollFades: () => ({ scrolled: false, moreBelow: false, attach: none, onScroll: none, className: "" }) },
    "@/components/ui/select": {
      Select: box,
      SelectContent: box,
      SelectGroup: box,
      SelectItem: box,
      SelectLabel: box,
      SelectTrigger: box,
      SelectValue: none,
    },
    "@/components/ui/switch": {
      Switch: ({ id, disabled }: { id: string; disabled?: boolean }) => React.createElement("input", { type: "checkbox", id, disabled }),
    },
    "@/components/ui/textarea": { Textarea: none },
    "./zone-picker": { ZonePicker: none },
    "./time-field": { TimeField: none },
    "@/components/assistant-ui/skill-mentions": {
      useTextareaSkillMentions: () => ({ update: none, onKeyDown: () => false, popover: null, close: none, inputProps: {} }),
    },
    "@/components/ui/tooltip": { Tooltip: box, TooltipContent: none, TooltipTrigger: box },
    "@/features/chat": {
      buildExternalModelId: (provider: string, model: string) => `${provider}::${model}`,
      externalReasoningTakesEffort: () => false,
      getExternalReasoningCapabilities: () => ({}),
      listMcpServers: async () => [],
      listSkills: async () => [],
      useSkillsCatalog: () => ({ skills: NOTES, initialized: true, error: null, loading: false, ...fake }),
      providerModelDisplayName: (model: string) => model,
      useChatProjects: () => ({ projects: [{ id: "proj-1", name: "Reports", archived: false, ...(fake.project ?? {}) }] }),
      useModelDisplayNamesVersion: () => 0,
      useChatRuntimeStore: (select: (state: unknown) => unknown) =>
        select({ params: { checkpoint: null }, supportsReasoning: false, reasoningStyle: "", reasoningAlwaysOn: false }),
      useExternalProvidersStore: (select: (state: unknown) => unknown) =>
        select({ providers: [] }),
    },
    "@/features/chat/components/thinking-note": { ThinkingNote: none },
    "@/features/chat/hooks/use-loaded-thinking": { useLoadedThinking: () => null },
    "@/features/chat/sandbox-level": sandboxLevel,
    "@/features/chat/thinking-levels": thinkingLevels,
    "@/features/hub": {
      useDeviceInventorySources: () => ({ localModels: { rows: [] }, cachedGguf: { rows: [] } }),
    },
    "@/i18n": { useT: () => (key: string) => key, useLocale: () => "en-US" },
    "@/lib/api-base": { isTauri: false },
    "@/lib/chevron-icons": {},
    "@/lib/native-notifications": { primeNativeNotificationPermission: async () => {} },
    "@/lib/toast": { toast: { error: () => {} } },
    "@/stores/window-drafts": { useWindowForm: saved },
    "@/lib/utils": { cn: (...names: unknown[]) => names.filter(Boolean).join(" ") },
    "./schedule": schedule,
    "./store": {
      useScheduledTasksStore: (select: (state: unknown) => unknown) =>
        select({ create: async () => {}, update: async () => {}, ...fake }),
    },
    "./task-model-pick": { taskModelSelection: () => ({ id: "", ggufVariant: null }) },
    "./task-model-picker": { TaskModelPicker: none, useTaskModelMissing: () => false },
  },
);

const ARCHIVE = "scheduledTasks.form.archiveSuccessful";

function savedTask(changes: Partial<ScheduledTask>): ScheduledTask {
  return {
    id: "task-1",
    title: "Morning summary",
    prompt: "Summarize the news",
    schedule: { kind: "daily", time: "09:00" },
    timezone: "UTC",
    enabled: true,
    notify: "all",
    named: true,
    model: null,
    reasoningEffort: null,
    allowModelLoad: false,
    archiveSuccessful: false,
    projectId: "proj-1",
    threadId: null,
    status: "active",
    nextRunAt: null,
    createdAt: 0,
    updatedAt: 0,
    lastRun: null,
    ...changes,
  };
}

function render(props: Partial<React.ComponentProps<typeof TaskDialog>>, state: Record<string, unknown> = {}): string {
  fake = state;
  return renderToStaticMarkup(
    React.createElement(TaskDialog, { task: null, onClose: () => {}, ...props }),
  );
}

test("a task that replies in a chat does not offer to archive its runs", () => {
  const fromChat = render({ initialProjectId: "proj-1", chat: { id: "chat-1", title: "Notes" } });
  assert.ok(fromChat.includes("scheduledTasks.form.project"), "Advanced is open");
  assert.ok(!fromChat.includes(ARCHIVE));
  assert.ok(!render({ task: savedTask({ threadId: "chat-1" }) }).includes(ARCHIVE));
  assert.ok(!render({ task: savedTask({ threadId: "chat-1", archiveSuccessful: true, projectId: null }) }).includes(ARCHIVE));
});

test("a task that opens a new chat per run still offers to archive it", () => {
  assert.ok(render({ initialProjectId: "proj-1" }).includes(ARCHIVE));
  assert.ok(render({ task: savedTask({}) }).includes(ARCHIVE));
});
test("Access and Sandbox show only once Code or computer use is on, with the Full access warning", () => {
  assert.ok(!render({}).includes("scheduledTasks.form.accessSandboxed"));
  const sandboxed = render({ task: savedTask({ tools: ["code"], access: "sandboxed" }) });
  assert.ok(sandboxed.includes("scheduledTasks.form.sandboxHigh"));
  assert.ok(!sandboxed.includes("scheduledTasks.form.fullAccessWarning"));
  const full = render({ task: savedTask({ tools: ["code"], access: "full" }) });
  assert.ok(full.includes("scheduledTasks.form.fullAccessWarning"));
  assert.ok(!full.includes("scheduledTasks.form.sandboxHigh"));
});

test("the Sandbox row says where High is off in the task's project", () => {
  const picked = { workingFolder: "/work/app", sandboxWorkingFolder: false };
  for (const [name, project, changes, off] of [
    ["a picked folder", picked, {}, true],
    ["a picked folder on Low", picked, { sandboxLevel: "low" }, false],
    ["a picked folder that keeps the sandbox", { ...picked, sandboxWorkingFolder: true }, {}, false],
    ["Unsloth's own folder", {}, {}, false],
    ["no project", picked, { projectId: null }, false],
  ] as const) {
    const html = render({ task: savedTask({ tools: ["code"], access: "sandboxed", ...changes }) }, { project });
    assert.equal(html.includes("settings.sandbox.levelHighFolderShort"), off, name);
    assert.equal(html.includes("scheduledTasks.form.sandboxHint"), !off, name);
  }
});

test("computer use is locked with the reason where it can't run, unless the task already has it", () => {
  const computerSwitch = (html: string) => html.match(/<input[^>]*id="[^"]*-computer"[^>]*>/)?.[0] ?? "";
  const reason = { computerUseUnavailable: "This desktop can't report when it was last used." };
  const fresh = render({}, reason);
  assert.ok(fresh.includes("scheduledTasks.form.computerUseUnavailableHere"));
  assert.ok(fresh.includes("This desktop can&#x27;t report when it was last used."));
  assert.match(computerSwitch(fresh), /disabled=""/);
  const kept = render({ task: savedTask({ tools: ["computer"], access: "full" }) }, reason);
  assert.doesNotMatch(computerSwitch(kept), /disabled=""/);
  assert.ok(kept.includes("scheduledTasks.form.computerUseNeedsFull"));
  const unknown = render({});
  assert.ok(!unknown.includes("scheduledTasks.form.computerUseUnavailableHere"));
  assert.doesNotMatch(computerSwitch(unknown), /disabled=""/);
  for (const [code, key] of [["off", "computerUseOff"], ["no_idle_time", "computerUseNoIdleTime"]]) {
    const html = render({}, { ...reason, computerUseUnavailableCode: code });
    assert.ok(html.includes(`scheduledTasks.form.${key}`));
    assert.ok(!html.includes("scheduledTasks.form.computerUseUnavailableHere"));
  }
});

test("picked skills list as a checklist and read unavailable only once a loaded catalog lacks them", () => {
  const picked = render({ task: savedTask({ skills: ["notes", "gone"] }) });
  assert.ok(picked.includes("scheduledTasks.form.skillsChosen"));
  assert.ok(picked.includes("scheduledTasks.form.skillUnavailable"));
  const all = render({ task: savedTask({ skills: "*" }) });
  assert.ok(all.includes("scheduledTasks.form.skillsWhich"));
  assert.ok(!all.includes("scheduledTasks.form.skillUnavailable"));
  for (const state of [{ initialized: false }, { error: "boom" }]) {
    const html = render({ task: savedTask({ skills: ["notes"] }) }, { skills: [], ...state });
    assert.ok(html.includes(">notes<") && !html.includes("scheduledTasks.form.skillUnavailable"), JSON.stringify(state));
  }
});

test("an empty skill pick says why Create is off, unless there is nothing to pick", () => {
  const empty = (state: Record<string, unknown>) => render({ task: savedTask({ skills: [] }) }, state);
  assert.ok(empty({}).includes("scheduledTasks.form.skillsPickOne"));
  for (const [state, note] of [[{ skills: [] }, "skillsEmpty"], [{ skills: [], error: "boom" }, "skillsLoadError"]] as const) {
    const html = empty(state);
    assert.ok(html.includes(`scheduledTasks.form.${note}`));
    assert.ok(!html.includes("scheduledTasks.form.skillsPickOne"));
  }
});

test("an out-of-range tool call limit shows its range error", () => {
  assert.ok(render({ task: savedTask({ maxToolCalls: 500 }) }).includes("scheduledTasks.form.toolCallsRange"));
  assert.ok(!render({}).includes("scheduledTasks.form.toolCallsRange"));
});
