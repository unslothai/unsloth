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
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { FOLDER_ROW_CLASS } from "@/features/rag/components/linked-folders-manager";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { useEffect, useState } from "react";

import type { ProjectMemoryMode } from "../types";
import { refreshContextUsage } from "../utils/refresh-context-usage";
import {
  ProjectSettingsCard,
  ProjectSettingsEmpty,
  ProjectSettingsMore,
  ProjectSettingsRow,
  ProjectSettingsSection,
} from "./project-settings-card";

const MODES = ["default", "project_only", "off"] as const;
const MODE_KEYS = {
  default: "default",
  project_only: "projectOnly",
  off: "off",
} as const;
const SHOWN_FACTS = 3;

function openMemorySettings(projectId?: string) {
  useSettingsDialogStore.getState().openDialog("personalization", {
    scrollTarget: "chat-memory",
    ...(projectId ? { memoryScope: { projectId } } : {}),
  });
}

function useLearnedMemory(projectId?: string): [LearnedMemory | null, () => void] {
  const [memory, setMemory] = useState<LearnedMemory | null>(null);
  const [round, setRound] = useState(0);
  // Reread once Settings closes, where memories are edited.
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
  }, [projectId, settingsOpen, round]);
  return [memory, () => setRound((value) => value + 1)];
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
  const [memory] = useLearnedMemory();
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
}: {
  projectId: string;
  value: ProjectMemoryMode;
  onChange: (value: ProjectMemoryMode) => void;
}) {
  const t = useT();
  const [memory, reload] = useLearnedMemory(projectId);
  const [all, setAll] = useState(false);
  const facts = Object.entries(memory?.entries ?? {});
  const shown = all ? facts : facts.slice(0, SHOWN_FACTS);
  const on = value !== "off";
  async function turnOn() {
    if (!memory) return;
    try {
      await requestLearnedMemory("", { revision: memory.revision, enabled: true });
      void refreshContextUsage({ invalidate: true });
    } catch (error) {
      toast.error(t("projectDialog.settings.memoryFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    }
    reload();
  }
  return (
    <ProjectSettingsSection
      title={t("projectDialog.memory.title")}
      hint={t("projectDialog.memory.description")}
      action={
        facts.length > 0
          ? { label: t("browser.manage"), run: () => openMemorySettings(projectId) }
          : undefined
      }
    >
      <ProjectSettingsCard limit={null}>
        {memory && !memory.enabled ? (
          <ProjectSettingsRow
            label={t("projectDialog.settings.memoryOff")}
            detail={t("projectDialog.settings.memoryOffHint")}
          >
            <Button type="button" size="sm" variant="outline" onClick={() => void turnOn()}>
              {t("projectDialog.memory.openSettings")}
            </Button>
          </ProjectSettingsRow>
        ) : (
          <ProjectSettingsRow
            label={t("projectDialog.settings.useMemory")}
            detail={t("projectDialog.settings.useMemoryHint")}
          >
            <Switch
              checked={on}
              onCheckedChange={(next) => onChange(next ? "default" : "off")}
              aria-label={t("projectDialog.settings.useMemory")}
              data-project-memory=""
            />
          </ProjectSettingsRow>
        )}
        {on && memory?.enabled !== false && (
          <ProjectSettingsRow
            label={t("projectDialog.settings.personal")}
            detail={t("projectDialog.settings.personalHint")}
          >
            <Switch
              checked={value === "default"}
              onCheckedChange={(next) => onChange(next ? "default" : "project_only")}
              aria-label={t("projectDialog.settings.personal")}
              data-project-personal-memory=""
            />
          </ProjectSettingsRow>
        )}
        {shown.map(([key, { value: fact }]) => (
          <p key={key} className={cn(FOLDER_ROW_CLASS, "px-4 text-ui-13 break-words text-muted-foreground")}>
            {fact}
          </p>
        ))}
        {facts.length > shown.length && (
          <ProjectSettingsMore count={facts.length - shown.length} onClick={() => setAll(true)} />
        )}
        {facts.length === 0 && on && memory?.enabled && (
          <ProjectSettingsEmpty text={t("projectDialog.settings.savedNone")} />
        )}
      </ProjectSettingsCard>
    </ProjectSettingsSection>
  );
}
