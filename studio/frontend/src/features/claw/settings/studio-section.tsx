// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Settings01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, Suspense, lazy, useEffect, useState } from "react";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Switch } from "@/components/ui/switch";
import { type KnowledgeBase, listKnowledgeBases } from "@/features/rag";
import { useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import type { ClawSettings, DeepPartial } from "../types";
import { SELECT_TRIGGER, SettingsRow, SettingsSection } from "./settings-ui";

const KnowledgeBaseDialog = lazy(() =>
  import("@/features/rag/components/knowledge-base-dialog").then((module) => ({
    default: module.KnowledgeBaseDialog,
  })),
);

const NONE = "none";

/** What the agent uses from the rest of Unsloth: a knowledge base and news of training runs. */
export function StudioSection({
  settings,
  save,
  name,
}: {
  settings: ClawSettings;
  save: (patch: DeepPartial<ClawSettings>) => Promise<boolean>;
  name: string;
}): ReactElement {
  const t = useT();
  const [bases, setBases] = useState<KnowledgeBase[] | null>(null);
  const [managing, setManaging] = useState(false);
  const [open, setOpen] = useState(false);
  useEffect(() => {
    if (managing) return;
    listKnowledgeBases().then(setBases, () => setBases([]));
  }, [managing]);
  // A deleted base reads as none, as the agent treats it.
  const current = bases?.find((base) => base.id === settings.knowledge.base);
  const none = t("claw.settings.studio.knowledgeNone");
  return (
    <SettingsSection title={t("claw.settings.studio.label")} anchor="studio">
      <SettingsRow
        label={t("claw.settings.studio.knowledge")}
        description={t("claw.settings.studio.knowledgeHint", { name })}
        onLabelClick={() => setOpen(true)}
        field={true}
      >
        <DropdownMenu open={open} onOpenChange={setOpen}>
          <DropdownMenuTrigger asChild={true}>
            <button
              type="button"
              className={cn(SELECT_TRIGGER, "flex cursor-pointer items-center")}
              aria-label={`${t("claw.settings.studio.knowledge")}: ${current?.name ?? none}`}
              data-claw-knowledge=""
            >
              <span className="min-w-0 truncate">{current?.name ?? none}</span>
              <HugeiconsIcon icon={ChevronDownStandardIcon} strokeWidth={2} className="size-4 shrink-0 text-muted-foreground" />
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent
            align="end"
            className="max-h-[min(20rem,var(--radix-dropdown-menu-content-available-height))]"
            outside={
              <>
                <DropdownMenuSeparator />
                <DropdownMenuItem onSelect={() => setManaging(true)} data-claw-knowledge-manage="">
                  <HugeiconsIcon icon={Settings01Icon} strokeWidth={1.75} />
                  {t("claw.settings.studio.manage")}
                </DropdownMenuItem>
              </>
            }
          >
            <DropdownMenuRadioGroup
              value={current?.id ?? NONE}
              onValueChange={(value) => void save({ knowledge: { base: value === NONE ? null : value } })}
            >
              <DropdownMenuRadioItem value={NONE}>{none}</DropdownMenuRadioItem>
              {(bases ?? []).map((base) => (
                <DropdownMenuRadioItem key={base.id} value={base.id}>
                  <span className="min-w-0 truncate" title={base.name}>{base.name}</span>
                </DropdownMenuRadioItem>
              ))}
            </DropdownMenuRadioGroup>
          </DropdownMenuContent>
        </DropdownMenu>
      </SettingsRow>
      <SettingsRow
        label={t("claw.settings.studio.training")}
        description={t("claw.settings.studio.trainingHint")}
      >
        <Switch
          checked={settings.training.notify}
          onCheckedChange={(notify) => void save({ training: { notify } })}
          aria-label={t("claw.settings.studio.training")}
        />
      </SettingsRow>
      {managing ? (
        <Suspense fallback={null}>
          <KnowledgeBaseDialog open={true} onOpenChange={setManaging} />
        </Suspense>
      ) : null}
    </SettingsSection>
  );
}
