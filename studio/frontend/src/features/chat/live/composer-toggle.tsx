// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { PlusItemText, PLUS_ITEM_DESCRIPTIONS, plusOffText, usePlusToggle } from "@/components/assistant-ui/plus-menu-parts";
import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
// eslint-disable-next-line no-restricted-imports -- The characters barrel reaches back into @/features/chat (an import cycle).
import { useCharacterChat } from "@/features/characters/chat/character-chat-context";
import { useT } from "@/i18n";
import { Shapes01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ReactNode } from "react";
import { parseExternalModelId } from "../external-providers";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { useExternalProvidersStore } from "../stores/external-providers-store";
import { refreshContextUsage } from "../utils/refresh-context-usage";
import { liveRepliesNote } from "./live-replies";
import { useLiveRepliesState } from "./live-replies-state";

const PROBLEM_TEXT = {
  needsPrompt: "Needs a system prompt",
  unsupported: "Needs a model that takes a system prompt",
  needsContext: "Needs a larger context length",
};

function setLiveReplies(on: boolean): void {
  useChatRuntimeStore.getState().setLiveRepliesEnabled(on);
  void refreshContextUsage({ invalidate: true });
}

function useInRoleplay(): boolean {
  const chat = useCharacterChat();
  return chat !== null && !chat.soloAssistant;
}

function useProblem(skip: boolean): keyof typeof PROBLEM_TEXT | null {
  const model = useChatRuntimeStore((s) => (s.modelLoading ? "" : s.params.checkpoint));
  const loadId = useChatRuntimeStore((s) => s.activeLoadId);
  const threadId = useChatRuntimeStore((s) => s.activeThreadId);
  const ownPrompt = useChatRuntimeStore((s) => Boolean(s.params.systemPrompt?.trim()));
  const hasPrompt = useCharacterChat() !== null || ownPrompt;
  const providerId = parseExternalModelId(model)?.providerId;
  const savedAt = useExternalProvidersStore((s) => s.providers.find((provider) => provider.id === providerId)?.updatedAt);
  const window = useChatRuntimeStore((s) =>
    providerId ? s.externalContextWindows[model]?.window : s.loadedContextLength,
  );
  const version = JSON.stringify([savedAt ?? loadId, window]);
  const state = useLiveRepliesState(model, version, threadId, model !== "" && !skip);
  return skip ? null : liveRepliesNote(state, hasPrompt);
}

export function LiveRepliesMenuItem({ compare = false }: { compare?: boolean }) {
  const t = useT();
  const disabled = useInRoleplay();
  const enabled = useChatRuntimeStore((s) => s.liveRepliesEnabled);
  const problem = useProblem(compare || disabled);
  const on = enabled && !disabled && !problem;
  const toggle = usePlusToggle();
  return (
    <DropdownMenuItem
      disabled={disabled || problem !== null}
      className={on ? "text-primary font-medium" : undefined}
      onSelect={() => setLiveReplies(toggle(enabled))}
    >
      <HugeiconsIcon icon={Shapes01Icon} strokeWidth={2} />
      <PlusItemText
        label={t("settings.chat.menu.liveReplies")}
        description={
          disabled
            ? "Off in character chats"
            : problem
              ? PROBLEM_TEXT[problem]
              : on
                ? plusOffText("Live replies")
                : PLUS_ITEM_DESCRIPTIONS.liveReplies
        }
      />
    </DropdownMenuItem>
  );
}

export function LiveRepliesPill({
  glyph,
  compare = false,
}: {
  glyph: (icon: ReactNode) => ReactNode;
  compare?: boolean;
}) {
  const t = useT();
  const disabled = useInRoleplay();
  const problem = useProblem(compare);
  return (
    <button
      type="button"
      disabled={disabled}
      onClick={() => setLiveReplies(false)}
      className="composer-pill-btn"
      data-pill-label={t("settings.chat.menu.liveReplies")}
      data-active={disabled || problem ? "false" : "true"}
      aria-label={t("liveReplies.turnOff")}
      title={problem ? t(`liveReplies.${problem}`) : undefined}
    >
      {glyph(
        <HugeiconsIcon icon={Shapes01Icon} className="size-[calc(17px*var(--ui-space-scale,1))]" strokeWidth={2} />,
      )}
      <span>{t("settings.chat.menu.liveReplies")}</span>
    </button>
  );
}
