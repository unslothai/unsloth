// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { useT } from "@/i18n";
import { matchesSearch, searchTerms } from "@/lib/search-match";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { MoreHorizontalIcon, PencilEdit02Icon, PlusSignIcon, Refresh01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useEffect, useId, useState } from "react";
import {
  listSkills,
  setAllSkillsEnabled,
  setSkillEnabled,
  type SkillRecord,
  useSkillsCatalog,
} from "../api/skills-api";
import type { SkillTemplate } from "../skill-templates";
import { SkillIcon, skillKey } from "./chat-skills-dialog";
import { OwnCard } from "@/features/connectors/connector-gallery";
import { SkillTemplates } from "./skill-start";

const SECTIONS: ReadonlyArray<SkillRecord["source"]> = ["agents", "claude", "bundled"];
// `*` is the bulk-change sentinel because skill names cannot contain it.
const ALL_SKILLS = "*";

export function SkillsSection({
  query,
  onOpen,
  onNew,
}: {
  query: string;
  onOpen: (skill: SkillRecord) => void;
  onNew: (template?: SkillTemplate) => void;
}): ReactElement {
  const t = useT();
  const { skills, loading, error } = useSkillsCatalog();
  const [changing, setChanging] = useState<string | null>(null);
  const [confirmingReset, setConfirmingReset] = useState(false);
  useEffect(() => {
    void listSkills(true).catch(() => undefined);
  }, []);

  const terms = searchTerms(query.trim());
  const shown = skills.filter((skill) => matchesSearch(terms, skill.name, skill.description));
  const usable = skills.filter((skill) => skill.valid && !skill.shadowed);

  const run = async (key: string, change: () => Promise<unknown>) => {
    setChanging(key);
    try {
      await change();
    } catch (cause) {
      toast.error(t("skills.updateError"), {
        description: cause instanceof Error ? cause.message : undefined,
      });
    } finally {
      setChanging(null);
    }
  };
  const toggleAll = (enabled: boolean | null) =>
    run(ALL_SKILLS, () => setAllSkillsEnabled(enabled));
  const refresh = () => void listSkills(true).catch(() => undefined);

  return (
    <section className="flex flex-col gap-3 pt-3" data-skills-section="" data-settings-label={t("skills.title")}>
      {query.trim() ? null : (
        <OwnCard icon={PencilEdit02Icon} title={t("skills.own")} hint={t("skills.ownPageHint")} onClick={() => onNew()} data-own-card="" />
      )}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="font-heading text-lg font-medium text-foreground">{t("skills.title")}</h2>
        <div className="flex items-center">
          <DropdownMenu>
            <DropdownMenuTrigger asChild={true}>
              <Button
                type="button"
                size="icon-sm"
                variant="ghost"
                disabled={changing !== null}
                aria-label={t("skills.bulkActions")}
                title={t("skills.bulkActions")}
              >
                {loading || changing === ALL_SKILLS ? (
                  <Spinner />
                ) : (
                  <HugeiconsIcon icon={MoreHorizontalIcon} strokeWidth={2} />
                )}
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end">
              <DropdownMenuItem disabled={loading} onSelect={refresh}>
                <HugeiconsIcon icon={Refresh01Icon} strokeWidth={1.75} />
                {t("skills.refresh")}
              </DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                disabled={loading || usable.length === 0 || usable.every((skill) => skill.enabled)}
                onSelect={() => void toggleAll(true)}
              >
                {t("skills.enableAll")}
              </DropdownMenuItem>
              <DropdownMenuItem
                disabled={loading || !usable.some((skill) => skill.enabled)}
                onSelect={() => void toggleAll(false)}
              >
                {t("skills.disableAll")}
              </DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuItem onSelect={() => setConfirmingReset(true)}>
                {t("skills.resetAll")}
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
      </div>
      {error ? (
        <div role="alert" className="rounded-xl border border-destructive/30 bg-destructive/5 p-4 text-sm text-destructive">
          {error}
        </div>
      ) : null}
      {shown.length > 0 ? (
        <div className="-mx-3 flex flex-col">
          {SECTIONS.flatMap((source) => shown.filter((skill) => skill.source === source)).map((skill) => (
            <SkillRow
              key={skillKey(skill)}
              skill={skill}
              changing={changing !== null}
              onOpen={() => onOpen(skill)}
              onToggle={(enabled) => void run(skill.name, () => setSkillEnabled(skill.name, enabled))}
            />
          ))}
        </div>
      ) : null}
      {!loading && shown.length === 0 && !error ? (
        <div className="flex flex-col items-center gap-3 py-10 text-center text-sm text-muted-foreground">
          <p>{query.trim() ? t("skills.noMatch", { query: query.trim() }) : t("skills.empty")}</p>
          {query.trim() ? null : (
            <Button type="button" variant="outline" size="sm" onClick={() => onNew()}>
              <HugeiconsIcon icon={PlusSignIcon} strokeWidth={2} />
              {t("skills.newSkill")}
            </Button>
          )}
        </div>
      ) : null}
      <SkillTemplates title={t("skills.examples")} query={query} onTemplate={onNew} />
      <AlertDialog open={confirmingReset} onOpenChange={setConfirmingReset}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t("skills.resetTitle")}</AlertDialogTitle>
            <AlertDialogDescription>{t("skills.resetDescription")}</AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => {
                setConfirmingReset(false);
                void toggleAll(null);
              }}
            >
              {t("skills.reset")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </section>
  );
}

function sourceSuffix(source: SkillRecord["source"]): "Agents" | "Claude" | "Bundled" {
  return source === "agents" ? "Agents" : source === "claude" ? "Claude" : "Bundled";
}

function SkillRow({
  skill,
  changing,
  onOpen,
  onToggle,
}: {
  skill: SkillRecord;
  changing: boolean;
  onOpen: () => void;
  onToggle: (enabled: boolean) => void;
}): ReactElement {
  const t = useT();
  const usable = skill.valid && !skill.shadowed;
  const on = usable && skill.enabled;
  const descriptionId = useId();
  return (
    <div
      className={cn(
        "pointer-events-none relative flex min-w-0 items-center gap-4 rounded-xl px-3 py-[calc(15px*var(--ui-space-scale,1))] transition-colors hover:bg-muted/70 dark:hover:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]",
        skill.shadowed && "opacity-60",
      )}
    >
      <button
        type="button"
        onClick={onOpen}
        aria-label={skill.name}
        aria-describedby={descriptionId}
        title={(skill.valid ? skill.description : skill.error) ?? undefined}
        className="pointer-events-auto absolute inset-0 cursor-pointer rounded-xl focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
      />
      <SkillIcon />
      <div className="flex min-w-0 flex-1 flex-col gap-[calc(2px*var(--ui-space-scale,1))]">
        <div className="flex min-w-0 items-center gap-2">
          <span className={cn("truncate text-ui-15 leading-ui-20 font-medium", on ? "text-foreground" : "text-muted-foreground")}>
            {skill.name}
          </span>
          {skill.shadowed ? <Badge variant="secondary">{t("skills.shadowed")}</Badge> : null}
          {skill.linked ? <Badge variant="outline">{t("skills.linked")}</Badge> : null}
          {skill.user_invocable === false ? (
            <Badge variant="outline" title={t("skills.agentOnlyHint")}>
              {t("skills.agentOnly")}
            </Badge>
          ) : null}
          {skill.valid ? null : <Badge variant="destructive">{t("skills.notWorking")}</Badge>}
        </div>
        <p
          id={descriptionId}
          className={cn(
            "truncate text-sm leading-ui-20",
            skill.valid ? "text-muted-foreground" : "text-destructive",
          )}
        >
          {skill.valid ? skill.description : skill.error}
        </p>
      </div>
      <span
        className="shrink-0 text-sm text-muted-foreground @max-[430px]:hidden"
        title={t(`skills.section${sourceSuffix(skill.source)}Hint`)}
      >
        {t(`skills.source${sourceSuffix(skill.source)}`)}
      </span>
      <Switch
        className="pointer-events-auto ms-4 shrink-0"
        checked={on}
        disabled={!usable || changing}
        aria-label={t(skill.enabled ? "skills.disable" : "skills.enable", { name: skill.name })}
        onCheckedChange={onToggle}
      />
    </div>
  );
}
