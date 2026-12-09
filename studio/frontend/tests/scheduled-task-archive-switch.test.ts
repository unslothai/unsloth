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
import { loadWithStubs } from "./helpers/module-stubs.ts";

const box = ({ children }: { children?: React.ReactNode }) =>
  React.createElement("div", null, children);
const none = () => null;

const { TaskDialog } = loadWithStubs<typeof TaskDialogModule>(
  new URL("../src/features/scheduled-tasks/task-dialog.tsx", import.meta.url),
  {
    react: React,
    "react/jsx-runtime": jsxRuntime,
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
    "@/hooks/use-scroll-fades": {
      useScrollFades: () => ({ scrolled: false, moreBelow: false, attach: () => {}, onScroll: () => {}, className: "" }),
    },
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
      Switch: ({ id }: { id: string }) => React.createElement("input", { type: "checkbox", id }),
    },
    "@/components/ui/textarea": { Textarea: none },
    "./zone-picker": { ZonePicker: none },
    "@/components/ui/tooltip": { Tooltip: box, TooltipContent: none, TooltipTrigger: box },
    "@/features/chat": {
      buildExternalModelId: (provider: string, model: string) => `${provider}::${model}`,
      externalReasoningTakesEffort: () => false,
      getExternalReasoningCapabilities: () => ({}),
      listMcpServers: async () => [],
      providerModelDisplayName: (model: string) => model,
      useChatProjects: () => ({ projects: [{ id: "proj-1", name: "Reports", archived: false }] }),
      useModelDisplayNamesVersion: () => 0,
      useChatRuntimeStore: (select: (state: unknown) => unknown) =>
        select({ params: { checkpoint: null }, supportsReasoning: false, reasoningStyle: "", reasoningAlwaysOn: false }),
      useExternalProvidersStore: (select: (state: unknown) => unknown) =>
        select({ providers: [], connectionsEnabled: false }),
    },
    "@/features/hub": {
      useDeviceInventorySources: () => ({ localModels: { rows: [] }, cachedGguf: { rows: [] } }),
    },
    "@/i18n": { useT: () => (key: string) => key, useLocale: () => "en-US" },
    "@/lib/api-base": { isTauri: false },
    "@/lib/chevron-icons": {},
    "@/lib/native-notifications": { primeNativeNotificationPermission: async () => {} },
    "@/lib/toast": { toast: { error: () => {} } },
    "@/lib/utils": { cn: (...names: unknown[]) => names.filter(Boolean).join(" ") },
    "./schedule": schedule,
    "./store": {
      useScheduledTasksStore: (select: (state: unknown) => unknown) =>
        select({ create: async () => {}, update: async () => {} }),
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

function render(props: Partial<React.ComponentProps<typeof TaskDialog>>): string {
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
