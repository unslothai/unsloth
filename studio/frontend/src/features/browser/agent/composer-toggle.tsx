// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { PlusItemText, PLUS_ITEM_DESCRIPTIONS, plusOffText, usePlusToggle } from "@/components/assistant-ui/plus-menu-parts";
import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { useChatRuntimeStore } from "@/features/chat";
import { useT } from "@/i18n";
import { CursorInWindowIcon } from "@/lib/browser-use-icon";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ReactNode } from "react";
import { useBrowserPanelAvailable } from "../panel-availability";
import { useBrowserStore } from "../store";
import { setBrowserAgentEnabled, useBrowserAgentStore } from "./agent-store";

export function useCurrentBrowserAgentEnabled(): [string, boolean] {
  const chat = useBrowserStore((state) => state.chat);
  const enabled = useBrowserAgentStore((state) => state.chats[chat]?.enabled ?? state.enabled);
  return [chat, enabled];
}

/** Off when the model lacks tools, as MCP is, or the chat has no panel (mobile, compare). */
export function useBrowserAgentDisabled(): boolean {
  const noTools = useChatRuntimeStore((s) => !!s.params.checkpoint && !s.modelLoading && !s.supportsTools);
  // Always call both hooks: short-circuit skips one, and React crashes on changed hook order.
  const panelAvailable = useBrowserPanelAvailable();
  return noTools || !panelAvailable;
}

export function BrowserAgentMenuItem() {
  const t = useT();
  const disabled = useBrowserAgentDisabled();
  const [chat, enabled] = useCurrentBrowserAgentEnabled();
  const on = enabled && !disabled;
  const toggle = usePlusToggle();
  return (
    <DropdownMenuItem
      disabled={disabled}
      className={on ? "text-primary font-medium" : undefined}
      onSelect={() => setBrowserAgentEnabled(chat, toggle(enabled))}
    >
      <HugeiconsIcon icon={CursorInWindowIcon} strokeWidth={2} />
      <PlusItemText
        label={t("settings.chat.menu.browserUse")}
        description={on ? plusOffText("Browser use") : PLUS_ITEM_DESCRIPTIONS.browserUse}
      />
    </DropdownMenuItem>
  );
}

/** Shown while browser use is on; a click turns it off. `glyph` wraps the icon like the other pills. */
export function BrowserAgentPill({ glyph }: { glyph: (icon: ReactNode) => ReactNode }) {
  const t = useT();
  const disabled = useBrowserAgentDisabled();
  const [chat, enabled] = useCurrentBrowserAgentEnabled();
  if (!enabled) return null;
  return (
    <button
      type="button"
      disabled={disabled}
      onClick={() => setBrowserAgentEnabled(chat, false)}
      className="composer-pill-btn"
      data-pill-label={t("chatExtras.browserUse.pill")}
      data-active={disabled ? "false" : "true"}
      aria-label={t("chatExtras.browserUse.disable")}
    >
      {glyph(
        <HugeiconsIcon
          icon={CursorInWindowIcon}
          className="size-[calc(17px*var(--ui-space-scale,1))]"
          strokeWidth={2}
        />,
      )}
      <span>{t("chatExtras.browserUse.pill")}</span>
    </button>
  );
}
