// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Badge } from "@/components/ui/badge";
import { Switch } from "@/components/ui/switch";
import { openAppsPage } from "@/features/connectors";
import { useT } from "@/i18n";
import { useEffect, useState } from "react";
import { type SkillRecord, fetchFolderSkills, useSkillsCatalog } from "../api/skills-api";
import { projectSkillRows } from "../utils/project-skill-rows";
import { ProjectSettingsCard, ProjectSettingsEmpty, ProjectSettingsRow, ProjectSettingsSection } from "./project-settings-card";

export type ProjectSkillsDraft = { choices: Record<string, boolean>; folder: boolean };

export function ProjectSkillsSection({ projectId, folder, value, onChange }: {
  projectId: string;
  folder: string | null;
  value: ProjectSkillsDraft;
  onChange: (value: ProjectSkillsDraft) => void;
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
    <ProjectSettingsSection
      title={t("skills.title")}
      hint={t("projectDialog.edit.skillsHint")}
      action={rows.length > 0 ? { label: t("browser.manage"), run: () => openAppsPage({ tab: "skills" }) } : undefined}
    >
      {inFolder.length > 0 && (
        <ProjectSettingsCard>
          <ProjectSettingsRow
            label={t("projectDialog.edit.folderSkills", { count: inFolder.length })}
            detail={t("projectDialog.edit.folderSkillsHint")}
          >
            <Switch
              checked={value.folder}
              onCheckedChange={(next) => onChange({ ...value, folder: next })}
              aria-label={t("projectDialog.edit.folderSkills", { count: inFolder.length })}
              data-folder-skills=""
            />
          </ProjectSettingsRow>
        </ProjectSettingsCard>
      )}
      <ProjectSettingsCard>
        {initialized && rows.length === 0 ? (
          <ProjectSettingsEmpty
            text={t("skills.none")}
            action={{ label: t("settings.connectors.add"), run: () => openAppsPage({ add: true, tab: "skills" }) }}
          />
        ) : (
          rows.map((row) => (
            <ProjectSettingsRow
              key={row.name}
              label={row.name}
              title={row.description}
              badge={row.fromFolder && <Badge variant="outline">{t("projectDialog.edit.fromFolder")}</Badge>}
            >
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
                checked={row.on}
                onCheckedChange={(on) => choose(row.name, on)}
                aria-label={t(row.on ? "skills.disable" : "skills.enable", { name: row.name })}
              />
            </ProjectSettingsRow>
          ))
        )}
      </ProjectSettingsCard>
    </ProjectSettingsSection>
  );
}
