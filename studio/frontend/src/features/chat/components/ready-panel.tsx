// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/* eslint-disable react-refresh/only-export-components */

import { FlowActions, FlowHead, FlowHero, FlowStep } from "@/components/flow-dialog";
import { Button } from "@/components/ui/button";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { ArrowUp02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import type { ReactNode } from "react";
import { sendServerToNewChat } from "../query-draft";

export function useTryInChat() {
  const navigate = useNavigate();
  return (text: string, serverId?: string) => {
    if (serverId) sendServerToNewChat(serverId);
    useSettingsDialogStore.getState().closeDialog();
    void navigate({ to: "/chat", search: { q: text } });
  };
}

const CHIPS = 6;

export function ReadyPanel({ icon, name, detail, chips = [], note, prompts, onTry, onDone, secondary }: {
  icon: ReactNode;
  name: string;
  detail: string;
  chips?: readonly string[];
  note?: ReactNode;
  prompts: readonly string[];
  onTry: (prompt: string) => void;
  onDone: () => void;
  secondary: { label: string; run: () => void };
}) {
  const t = useT();
  const title = t("settings.connectors.ready", { name });
  return (
    <FlowStep data-ready={name}>
      <FlowHead quiet={true} title={title} description={detail} />
      <FlowHero done={true} icon={icon} title={title} detail={detail} />
      <section className="flex flex-col gap-2.5">
        <h3 className="text-sm font-medium">{t("settings.connectors.tryAsking")}</h3>
        {prompts.map((prompt) => (
          <button
            key={prompt}
            type="button"
            onClick={() => onTry(prompt)}
            data-try-prompt=""
            className="group flex items-center gap-3 rounded-2xl border border-border/80 px-4 py-3 text-start text-sm transition-colors hover:bg-muted/60 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.05*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.09*var(--contrast-wash-gain,1)))]"
          >
            <span className="min-w-0 flex-1 [overflow-wrap:anywhere]">{prompt}</span>
            <HugeiconsIcon icon={ArrowUp02Icon} aria-hidden={true} className="size-4 shrink-0 rotate-45 text-muted-foreground transition-colors group-hover:text-foreground rtl:-rotate-45" />
          </button>
        ))}
      </section>
      {chips.length > 0 && (
        <section className="flex flex-col gap-2.5">
          <h3 className="text-sm font-medium">{t("skills.whatItDoes")}</h3>
          <ul className="flex flex-wrap gap-1.5">
            {chips.slice(0, CHIPS).map((chip) => (
              <li key={chip} className="max-w-52 truncate rounded-full bg-muted px-2.5 py-1 text-xs text-muted-foreground">{chip}</li>
            ))}
            {chips.length > CHIPS && <li className="px-1 py-1 text-xs text-muted-foreground">+{chips.length - CHIPS}</li>}
          </ul>
        </section>
      )}
      {note}
      <FlowActions
        start={<Button type="button" variant="ghost" className="-ms-3 text-muted-foreground" onClick={secondary.run} data-ready-more="">{secondary.label}</Button>}
      >
        <Button type="button" variant="dark" onClick={onDone} data-ready-done="">{t("common.done")}</Button>
      </FlowActions>
    </FlowStep>
  );
}
