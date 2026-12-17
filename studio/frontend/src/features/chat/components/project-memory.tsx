// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  type LearnedMemory,
  requestLearnedMemory,
} from "@/features/settings/api/learned-memory";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { useT } from "@/i18n";
import { useEffect, useState } from "react";

import type { ProjectMemoryMode } from "../types";

const MODES = ["default", "project_only", "off"] as const;
const MODE_KEYS = {
  default: "default",
  project_only: "projectOnly",
  off: "off",
} as const;
const SHOWN_FACTS = 5;

function openMemorySettings(projectId?: string) {
  useSettingsDialogStore.getState().openDialog("personalization", {
    scrollTarget: "chat-memory",
    ...(projectId ? { memoryScope: { projectId } } : {}),
  });
}

function useLearnedMemory(projectId?: string): LearnedMemory | null {
  const [memory, setMemory] = useState<LearnedMemory | null>(null);
  // Reread once Settings closes: "Turn it on" and "Manage memories" edit it there.
  const settingsOpen = useSettingsDialogStore((state) => state.open);
  useEffect(() => {
    if (settingsOpen) return;
    let live = true;
    const query = projectId
      ? new URLSearchParams({ project_id: projectId }).toString()
      : "";
    void requestLearnedMemory(query).then(
      (loaded) => live && setMemory(loaded),
      () => live && setMemory(null),
    );
    return () => {
      live = false;
    };
  }, [projectId, settingsOpen]);
  return memory;
}

export function ProjectMemoryModeSelect({
  value,
  onChange,
  disabled,
  className,
}: {
  value: ProjectMemoryMode;
  onChange: (value: ProjectMemoryMode) => void;
  disabled?: boolean;
  className?: string;
}) {
  const t = useT();
  return (
    <Select
      value={value}
      onValueChange={(next) => onChange(next as ProjectMemoryMode)}
      disabled={disabled}
    >
      <SelectTrigger
        aria-label={t("projectDialog.memory.title")}
        className={className}
      >
        <SelectValue>
          {t(`projectDialog.memory.${MODE_KEYS[value]}`)}
        </SelectValue>
      </SelectTrigger>
      <SelectContent align="start" className="max-w-80">
        {MODES.map((mode) => (
          <SelectItem key={mode} value={mode}>
            <span className="flex flex-col items-start gap-0.5">
              <span>{t(`projectDialog.memory.${MODE_KEYS[mode]}`)}</span>
              <span className="text-xs whitespace-normal text-muted-foreground">
                {t(`projectDialog.memory.${MODE_KEYS[mode]}Hint`)}
              </span>
            </span>
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

function SettingsOffNote() {
  const t = useT();
  return (
    <p className="text-ui-13 text-muted-foreground">
      {t("projectDialog.memory.settingsOff")}{" "}
      <button
        type="button"
        className="underline underline-offset-4 hover:text-foreground"
        onClick={() => openMemorySettings()}
      >
        {t("projectDialog.memory.openSettings")}
      </button>
    </p>
  );
}

/** Create dialog: the mode only, since a project has no memories before it exists. */
export function NewProjectMemory({
  value,
  onChange,
  disabled,
}: {
  value: ProjectMemoryMode;
  onChange: (value: ProjectMemoryMode) => void;
  disabled?: boolean;
}) {
  const memory = useLearnedMemory();
  return (
    <div className="flex min-w-0 flex-col gap-1.5">
      <ProjectMemoryModeSelect
        value={value}
        onChange={onChange}
        disabled={disabled}
        className="w-fit"
      />
      {memory && !memory.enabled && value !== "off" && <SettingsOffNote />}
    </div>
  );
}

export function ProjectMemorySection({
  projectId,
  value,
  onChange,
  disabled,
}: {
  projectId: string;
  value: ProjectMemoryMode;
  onChange: (value: ProjectMemoryMode) => void;
  disabled?: boolean;
}) {
  const t = useT();
  const memory = useLearnedMemory(projectId);
  const facts = memory ? Object.entries(memory.entries) : [];
  return (
    <div className="flex flex-col gap-1.5">
      <h3 className="text-ui-15 font-medium text-foreground">
        {t("projectDialog.memory.title")}
      </h3>
      <p className="text-ui-13 text-muted-foreground">
        {t("projectDialog.memory.description")}
      </p>
      <ProjectMemoryModeSelect
        value={value}
        onChange={onChange}
        disabled={disabled}
        className="mt-0.5 w-fit"
      />
      {memory && !memory.enabled && value !== "off" && <SettingsOffNote />}
      {memory && (
        <div className="mt-1 rounded-xl border border-border/60 px-3 py-2.5 text-ui-13">
          {facts.length > 0 ? (
            <ul className="list-disc space-y-1 ps-4">
              {facts.slice(0, SHOWN_FACTS).map(([key, { value: fact }]) => (
                <li key={key} className="break-words">
                  {fact}
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-muted-foreground">
              {t("projectDialog.memory.empty")}
              {memory.enabled &&
                value !== "off" &&
                ` ${t("projectDialog.memory.emptyHint")}`}
            </p>
          )}
          <div className="mt-2 flex items-center justify-between gap-2 text-xs text-muted-foreground">
            <span>
              {facts.length > SHOWN_FACTS &&
                t("projectDialog.memory.more", {
                  count: facts.length - SHOWN_FACTS,
                })}
            </span>
            <button
              type="button"
              className="underline underline-offset-4 hover:text-foreground"
              onClick={() => openMemorySettings(projectId)}
            >
              {t("projectDialog.memory.manage")}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
