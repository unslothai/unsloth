// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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

export function ReadyPanel({ icon, name, detail, chips = [], prompts, onTry, secondary }: {
  icon: ReactNode;
  name: string;
  detail: string;
  chips?: readonly string[];
  prompts: readonly string[];
  onTry: (prompt: string) => void;
  secondary: { label: string; run: () => void };
}) {
  const t = useT();
  return (
    <div
      className="flex min-w-0 flex-col gap-5 motion-safe:animate-in motion-safe:fade-in motion-safe:slide-in-from-bottom-2 motion-safe:duration-300"
      data-ready={name}
    >
      <div className="flex min-w-0 items-center gap-3.5">
        {icon}
        <div className="flex min-w-0 flex-col gap-0.5" role="status">
          <p className="truncate font-heading text-lg font-medium">{t("settings.connectors.ready", { name })}</p>
          <p className="text-sm text-muted-foreground">{detail}</p>
        </div>
      </div>
      {chips.length > 0 && (
        <ul className="flex flex-wrap gap-1.5">
          {chips.slice(0, 8).map((chip) => (
            <li key={chip} className="max-w-52 truncate rounded-full bg-muted px-2.5 py-1 text-xs text-muted-foreground">{chip}</li>
          ))}
          {chips.length > 8 && <li className="px-1 py-1 text-xs text-muted-foreground">+{chips.length - 8}</li>}
        </ul>
      )}
      <div className="flex flex-col gap-2">
        <p className="text-sm font-medium">{t("settings.connectors.tryAsking")}</p>
        {prompts.map((prompt) => (
          <button
            key={prompt}
            type="button"
            onClick={() => onTry(prompt)}
            data-try-prompt=""
            className="group flex items-center gap-3 rounded-2xl border border-border/80 px-4 py-3 text-start text-sm transition-colors hover:bg-muted/60 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
          >
            <span className="min-w-0 flex-1">{prompt}</span>
            <HugeiconsIcon icon={ArrowUp02Icon} aria-hidden={true} className="size-4 shrink-0 rotate-45 text-muted-foreground transition-colors group-hover:text-foreground rtl:-rotate-45" />
          </button>
        ))}
      </div>
      <Button type="button" variant="ghost" className="-ms-3 self-start text-muted-foreground" onClick={secondary.run}>
        {secondary.label}
      </Button>
    </div>
  );
}
