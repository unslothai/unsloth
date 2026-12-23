// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Badge } from "@/components/ui/badge";
import { Checkbox } from "@/components/ui/checkbox";
import { Switch } from "@/components/ui/switch";
import { useT } from "@/i18n";
import { useEffect, useState } from "react";
import { type SkillRecord, fetchFolderSkills, useSkillsCatalog } from "../api/skills-api";
import { projectSkillRows } from "../utils/project-skill-rows";

export type ProjectSkillsDraft = { choices: Record<string, boolean>; folder: boolean };

export function ProjectSkillsSection({ projectId, folder, value, onChange, disabled }: {
  projectId: string;
  /** The working folder: another one is another set of skills. */
  folder: string | null;
  value: ProjectSkillsDraft;
  onChange: (value: ProjectSkillsDraft) => void;
  disabled: boolean;
}) {
  const t = useT();
  const { skills, initialized } = useSkillsCatalog();
  const [found, setFound] = useState<{ folder: string | null; skills: SkillRecord[] }>({ folder: null, skills: [] });
  useEffect(() => {
    if (!folder) return;
    let cancelled = false;
    void fetchFolderSkills(projectId).then(
      (next) => !cancelled && setFound({ folder, skills: next.skills }),
      () => undefined,
    );
    return () => {
      cancelled = true;
    };
  }, [projectId, folder]);

  const inFolder = folder && found.folder === folder ? found.skills.filter((skill) => skill.valid && !skill.shadowed) : [];
  const rows = projectSkillRows(skills, value.folder ? inFolder : [], value.choices);

  function choose(name: string, on: boolean | null) {
    const { [name]: _, ...rest } = value.choices;
    onChange({ ...value, choices: on === null ? rest : { ...rest, [name]: on } });
  }

  return (
    <fieldset disabled={disabled} className="flex min-w-0 flex-col gap-1.5" data-project-skills="">
      <legend className="text-ui-15 font-medium text-foreground">{t("skills.title")}</legend>
      <p className="text-ui-13 text-muted-foreground">{t("projectDialog.edit.skillsHint")}</p>
      {inFolder.length > 0 && (
        <label className="mt-1 flex items-start gap-2 text-ui-13">
          <Checkbox
            className="mt-0.5"
            checked={value.folder}
            onCheckedChange={(next) => onChange({ ...value, folder: next === true })}
            data-folder-skills=""
          />
          <span className="flex flex-col">
            {t("projectDialog.edit.folderSkills", { count: inFolder.length })}
            <span className="text-muted-foreground">{t("projectDialog.edit.folderSkillsHint")}</span>
          </span>
        </label>
      )}
      {initialized && rows.length === 0 ? (
        <p className="text-ui-13 text-muted-foreground">{t("skills.none")}</p>
      ) : (
        <ul className="mt-1 max-h-44 divide-y divide-border/60 overflow-y-auto rounded-xl border border-border/80 px-3">
          {rows.map((row) => (
            <li key={row.name} className="flex min-h-10 items-center gap-2 py-1.5 text-ui-13" title={row.description}>
              <span className="min-w-0 truncate font-medium">{row.name}</span>
              {row.fromFolder && <Badge variant="outline">{t("projectDialog.edit.fromFolder")}</Badge>}
              <span className="ms-auto flex shrink-0 items-center gap-2">
                {row.chosen && (
                  <button
                    type="button"
                    className="text-xs text-muted-foreground underline-offset-2 hover:text-foreground hover:underline"
                    onClick={() => choose(row.name, null)}
                  >
                    {t("projectDialog.edit.useDefault")}
                  </button>
                )}
                <Switch
                  size="sm"
                  checked={row.on}
                  onCheckedChange={(on) => choose(row.name, on)}
                  aria-label={t(row.on ? "skills.disable" : "skills.enable", { name: row.name })}
                />
              </span>
            </li>
          ))}
        </ul>
      )}
    </fieldset>
  );
}
