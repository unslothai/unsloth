// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { FlowActions, FlowHead, focusesFields } from "@/components/flow-dialog";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { OwnCard, TileSection } from "@/features/connectors/connector-gallery";
import { AppIconFrame } from "@/features/connectors/connector-layout";
import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { Alert02Icon, GithubIcon, PencilEdit02Icon, Upload01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useMemo } from "react";
import { compareModelDisplayName } from "../lib/external-model-label";
import { SKILL_TEMPLATES, type SkillTemplate } from "../skill-templates";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";

export function SkillTemplates({ title, query = "", quiet, onTemplate }: {
  title: string;
  query?: string;
  quiet?: boolean;
  onTemplate: (template: SkillTemplate) => void;
}) {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const tiles = SKILL_TEMPLATES
    .filter(({ title: name, about }) => words.every((word) => `${name} ${about}`.toLowerCase().includes(word)))
    .map((template) => ({
      id: template.name, label: template.title, description: template.about,
      icon: <AppIconFrame><HugeiconsIcon icon={template.icon} strokeWidth={1.75} className="size-5 text-muted-foreground" /></AppIconFrame>,
      onClick: () => onTemplate(template),
    }));
  return tiles.length > 0 && <TileSection quiet={quiet} title={title} tiles={tiles} />;
}

export function SkillStart({ request, error, onRequest, onDescribe, onPickModel, onTemplate, onByHand, onImport }: {
  request: string;
  error: string | null;
  onRequest: (request: string) => void;
  onDescribe: () => void;
  onPickModel: () => void;
  onTemplate: (template: SkillTemplate) => void;
  onByHand: () => void;
  onImport: (from: "github" | "file") => void;
}) {
  const t = useT();
  const checkpoint = useChatRuntimeStore((state) => state.params.checkpoint);
  const model = useMemo(() => (checkpoint ? compareModelDisplayName(checkpoint) : null), [checkpoint]);
  const submit = () => {
    if (model && request.trim()) onDescribe();
  };
  return (
    <div className="@container flex min-w-0 flex-col gap-6" data-skill-start="">
      <FlowHead title={t("skills.newSkill")} description={t("settings.connectors.aboutSkills")} />
      <form
        className="flex flex-col gap-2.5"
        onSubmit={(event) => {
          event.preventDefault();
          submit();
        }}
      >
        <label htmlFor="skill-request" className="text-sm font-medium">{t("skills.startTitle")}</label>
        <div className="flex flex-col rounded-3xl border border-border bg-background p-2 transition-colors focus-within:border-ring dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]">
          <Textarea
            id="skill-request"
            autoFocus={focusesFields()}
            rows={2}
            value={request}
            placeholder={t("skills.startPlaceholder")}
            onChange={(event) => onRequest(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                submit();
              }
            }}
            className="max-h-40 min-h-16 resize-none rounded-2xl border-0 !bg-transparent px-2.5 py-2 text-sm shadow-none focus-visible:ring-0"
          />
          <div className="flex flex-wrap items-center justify-end gap-x-3 gap-y-2 ps-2.5">
            <span className="me-auto min-w-0 text-xs text-pretty text-muted-foreground" data-skill-writer="">
              {model ? t("skills.writtenBy", { model }) : t("skills.noModel")}
            </span>
            {model ? (
              <Button type="submit" variant="primary" disabled={!request.trim()} data-skill-draft="">{t("skills.draft")}</Button>
            ) : (
              <Button type="button" variant="outline" onClick={onPickModel} data-skill-model="">{t("onboarding.done.pickModelAction")}</Button>
            )}
          </div>
        </div>
        {error && (
          <div role="alert" className="flex flex-wrap items-center gap-x-3 gap-y-2 text-sm text-destructive">
            <HugeiconsIcon icon={Alert02Icon} aria-hidden={true} className="size-4 shrink-0" />
            <span className="min-w-0 flex-1 basis-48 [overflow-wrap:anywhere]">{error}</span>
            <Button type="button" size="sm" variant="outline" className="text-foreground" onClick={onPickModel}>{t("onboarding.done.pickModelAction")}</Button>
          </div>
        )}
      </form>
      <OwnCard icon={PencilEdit02Icon} title={t("skills.own")} hint={t("skills.ownHint")} onClick={onByHand} data-own-card="" />
      <SkillTemplates quiet={true} title={t("skills.templates")} onTemplate={onTemplate} />
      <FlowActions
        start={<div className="-ms-2 flex flex-wrap items-center gap-1">{([
          [GithubIcon, "skills.fromGithub", () => onImport("github")],
          [Upload01Icon, "skills.fromFile", () => onImport("file")],
        ] as const).map(([icon, label, run]) => (
          <Button key={label} type="button" variant="ghost" size="sm" className="text-muted-foreground max-sm:px-2 max-sm:[&_svg]:hidden" onClick={run}>
            <HugeiconsIcon icon={icon} data-icon="inline-start" />
            {t(label)}
          </Button>
        ))}</div>}
      />
    </div>
  );
}
