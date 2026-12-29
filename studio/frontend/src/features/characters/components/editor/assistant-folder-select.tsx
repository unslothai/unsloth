// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectSeparator,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { projectForFolder } from "@/features/chat/components/folder-chooser";
import { useFolderChoice } from "@/features/chat/components/working-folder-picker";
import { createChatProject, useChatProjects } from "@/features/chat/hooks/use-chat-projects";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { useEffect, useRef, useState } from "react";

const NONE = "__none__";
const NEW = "__new__";
const CHOOSE = "__choose__";

/** A project carries the folder, so tools, sources and access rules are the project's own. */
export function AssistantFolderSelect({
  value,
  name,
  compact,
  onChange,
}: {
  value: string | undefined;
  name: string;
  compact: boolean;
  onChange: (projectId: string | undefined) => void;
}) {
  const t = useT();
  const { projects, hasLoaded } = useChatProjects();
  const [creating, setCreating] = useState(false);
  // Read after the wait: an older onChange would undo edits made during it.
  const latest = useRef(onChange);
  useEffect(() => {
    latest.current = onChange;
  }, [onChange]);
  const { available, picking, change, browser } = useFolderChoice({
    onChange: async (selection) => {
      if (!selection) return;
      const { id } = await projectForFolder(selection);
      latest.current(id);
    },
  });
  const listed = projects.filter((project) => !project.archived || project.id === value);
  const missing = Boolean(value && hasLoaded && !projects.some(({ id }) => id === value));

  async function create() {
    setCreating(true);
    try {
      const made = await createChatProject(name.trim() || t("characters.assistants.folder"));
      latest.current(made.id);
    } catch (error) {
      toast.error(t("projectDialog.workingFolder.changeFailed"), {
        description: error instanceof Error ? error.message : String(error),
      });
    } finally {
      setCreating(false);
    }
  }

  return (
    <>
      <Select
        value={value ?? NONE}
        disabled={creating || picking}
        onValueChange={(next) => {
          if (next === NEW) void create();
          else if (next === CHOOSE) void change(true);
          else onChange(next === NONE ? undefined : next);
        }}
      >
        <SelectTrigger
          size={compact ? "sm" : undefined}
          className={compact ? "w-48" : "w-full sm:w-80"}
          aria-label={t("characters.assistants.folder")}
        >
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value={NONE}>{t("characters.assistants.noFolder")}</SelectItem>
          {missing && value ? (
            <SelectItem value={value}>{t("characters.assistants.missingFolder")}</SelectItem>
          ) : null}
          {listed.map((project) => (
            <SelectItem key={project.id} value={project.id}>
              {project.name}
            </SelectItem>
          ))}
          <SelectSeparator />
          <SelectItem value={NEW}>{t("characters.assistants.newFolder")}</SelectItem>
          {available ? (
            <SelectItem value={CHOOSE}>{t("projectDialog.workingFolder.choose")}</SelectItem>
          ) : null}
        </SelectContent>
      </Select>
      {browser}
    </>
  );
}
