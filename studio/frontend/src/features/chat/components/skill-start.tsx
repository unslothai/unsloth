// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { GithubIcon, PencilEdit02Icon, Upload01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { SKILL_TEMPLATES, type SkillTemplate } from "../skill-templates";

export function SkillStart({ request, error, onRequest, onDescribe, onTemplate, onByHand, onImport }: {
  request: string;
  error: string | null;
  onRequest: (request: string) => void;
  onDescribe: () => void;
  onTemplate: (template: SkillTemplate) => void;
  onByHand: () => void;
  onImport: (from: "github" | "file") => void;
}) {
  const t = useT();
  return (
    <div className="flex min-w-0 flex-col gap-5" data-skill-start="">
      <form
        className="flex flex-col gap-2 rounded-2xl border border-border/80 bg-muted/40 p-2 focus-within:border-ring dark:bg-muted/20"
        onSubmit={(event) => {
          event.preventDefault();
          if (request.trim()) onDescribe();
        }}
      >
        <Textarea
          autoFocus={true}
          rows={3}
          value={request}
          aria-label={t("skills.startTitle")}
          placeholder={t("skills.startPlaceholder")}
          onChange={(event) => onRequest(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault();
              if (request.trim()) onDescribe();
            }
          }}
          className="max-h-48 min-h-20 resize-none border-0 !bg-transparent px-2.5 py-2 text-sm shadow-none focus-visible:ring-0"
        />
        <Button type="submit" variant="primary" className="self-end" disabled={!request.trim()} data-skill-draft="">
          {t("skills.draft")}
        </Button>
      </form>
      {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
      <section className="flex flex-col gap-2">
        <h3 className="text-sm font-medium">{t("skills.templates")}</h3>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {SKILL_TEMPLATES.map((template) => (
            <button
              key={template.name}
              type="button"
              onClick={() => onTemplate(template)}
              data-skill-template={template.name}
              className="flex min-w-0 items-center gap-3 rounded-2xl border border-border/80 p-3 text-start transition-colors hover:bg-muted/60 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
            >
              <span className="flex size-9 shrink-0 items-center justify-center rounded-[10px] bg-muted text-muted-foreground">
                <HugeiconsIcon icon={template.icon} strokeWidth={1.75} className="size-4.5" />
              </span>
              <span className="flex min-w-0 flex-col">
                <span className="truncate text-sm font-medium">{template.title}</span>
                <span className="truncate text-xs text-muted-foreground">{template.about}</span>
              </span>
            </button>
          ))}
        </div>
      </section>
      <div className="flex flex-wrap gap-1 border-t border-border/60 pt-3">
        {([
          [GithubIcon, "skills.fromGithub", () => onImport("github")],
          [Upload01Icon, "skills.fromFile", () => onImport("file")],
          [PencilEdit02Icon, "skills.byHand", onByHand],
        ] as const).map(([icon, label, run]) => (
          <Button key={label} type="button" variant="ghost" size="sm" className="text-muted-foreground" onClick={run}>
            <HugeiconsIcon icon={icon} data-icon="inline-start" />
            {t(label)}
          </Button>
        ))}
      </div>
    </div>
  );
}
