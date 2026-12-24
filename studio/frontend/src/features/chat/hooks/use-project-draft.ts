// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { translate } from "@/i18n";
import { toast } from "@/lib/toast";
import { useEffect, useRef, useState } from "react";
import type { ProjectPatch, ProjectRecord } from "../types";
import { updateStoredChatProject } from "../utils/chat-history-storage";
import { withSkillChoices } from "../utils/project-skill-rows";

/** The project as shown: a change shows at once and saves behind it, one at a time. */
export function useProjectDraft(project: ProjectRecord) {
  const [draft, setDraft] = useState(project);
  const [seen, setSeen] = useState(project);
  const [saving, setSaving] = useState(0);
  const queue = useRef<Promise<unknown>>(Promise.resolve());
  const latest = useRef(project);
  useEffect(() => {
    latest.current = project;
  }, [project]);
  if (project !== seen) {
    setSeen(project);
    // A reload that raced a save still lacks it.
    if (saving === 0) setDraft(project);
  }

  function change(patch: ProjectPatch, saved?: () => void): Promise<unknown> {
    const { skillChoices, ...rest } = patch;
    setDraft((current) => ({
      ...current,
      ...rest,
      ...(skillChoices && { skillChoices: withSkillChoices(current.skillChoices, skillChoices) }),
    }));
    setSaving((count) => count + 1);
    queue.current = queue.current
      .then(() => updateStoredChatProject(project.id, patch))
      .then(
        () => saved?.(),
        (error: unknown) => {
          setDraft(latest.current);
          toast.error(translate("projectDialog.edit.saveFailed"), {
            description: error instanceof Error ? error.message : undefined,
          });
        },
      )
      .finally(() => setSaving((count) => count - 1));
    return queue.current;
  }

  const adopt = (record: ProjectRecord) => setDraft(record);

  return { draft, change, adopt };
}
