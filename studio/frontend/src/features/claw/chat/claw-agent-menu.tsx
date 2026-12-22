// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  BubbleChatIcon,
  Clock01Icon,
  InternetIcon,
  MoreHorizontalIcon,
  PencilEdit02Icon,
  PinIcon,
  PowerIcon,
  ReloadIcon,
  Settings01Icon,
  ViewIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { type ReactElement, useState } from "react";
import { ConfirmDestructiveDialog } from "@/components/confirm-destructive-dialog";
import { HEADER_ICON_BUTTON } from "@/components/media-page-link";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { openBrowserPage } from "@/features/browser";
import { isExternalModelId } from "@/features/chat";
import { useT } from "@/i18n";
import { FilterHorizontalCircleIcon, PinSolidIcon, TrashIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import { saveClawMenuPins } from "../api";
import { chooseChatView } from "../chat-view";
import { useClawStore } from "../store";
import type { ClawMenuPin } from "../types";
import { useOpenPanel } from "./claw-side-panel";
import { showAgentRunSettings } from "./panel-room";
import { useClawLifecycle } from "./use-claw-lifecycle";
import { useClawView } from "./use-claw-view";

const MENU = "pill-menu menu-soft-surface border-0 ring-0";
const PINNABLE: readonly ClawMenuPin[] = ["chat_view", "run_settings", "reboot", "delete"];
const NO_PINS: ClawMenuPin[] = [];

function Glyph({ icon }: { icon: IconSvgElement }): ReactElement {
  return <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-4" />;
}

function togglePin(item: ClawMenuPin): void {
  const status = useClawStore.getState().status;
  if (!status) return;
  const before = status.menu_pins ?? NO_PINS;
  const next = before.includes(item) ? before.filter((pin) => pin !== item) : [...before, item];
  const show = (pins: ClawMenuPin[]) =>
    useClawStore.setState((store) =>
      store.status ? { status: { ...store.status, menu_pins: pins } } : {},
    );
  show(next);
  void saveClawMenuPins(next).catch(() => show(before));
}

export function ClawAgentMenu({
  running,
  canToggle,
  browser,
  onNewConversation,
}: {
  running: boolean;
  canToggle: boolean;
  browser: boolean;
  onNewConversation: () => void;
}): ReactElement {
  const t = useT();
  const status = useClawStore((state) => state.status);
  const pins = status?.menu_pins ?? NO_PINS;
  const { busy, start, stop, reboot, erase } = useClawLifecycle();
  const { openConversation } = useClawView();
  const openPanel = useOpenPanel();
  const [confirming, setConfirming] = useState(false);
  const name = status?.name || t("claw.defaultName");
  const cloud = isExternalModelId(status?.model?.id);
  const simple = status?.chat_view !== "advanced";
  const fromTerminal = status?.controller === "cli";

  const actions: Record<
    ClawMenuPin,
    { icon: IconSvgElement; label: string; hint?: string; disabled?: boolean; run: () => void }
  > = {
    chat_view: {
      icon: simple ? ViewIcon : BubbleChatIcon,
      label: t(simple ? "claw.replies.toAdvanced" : "claw.replies.toSimple"),
      hint: t(simple ? "claw.replies.viewAdvanced" : "claw.replies.viewSimple"),
      run: () => chooseChatView(simple ? "advanced" : "simple"),
    },
    run_settings: {
      icon: FilterHorizontalCircleIcon,
      label: t("runSettings.title"),
      hint: cloud ? t("claw.actions.runSettingsCloud") : undefined,
      disabled: cloud,
      run: showAgentRunSettings,
    },
    reboot: {
      icon: ReloadIcon,
      label: t("claw.actions.reboot"),
      hint: t(fromTerminal ? "claw.actions.rebootTerminal" : "claw.actions.rebootHint"),
      disabled: !running || fromTerminal || busy !== null,
      run: () => void reboot(),
    },
    delete: {
      icon: TrashIcon,
      label: t("common.delete"),
      disabled: busy !== null,
      run: () => setConfirming(true),
    },
  };

  const row = (item: ClawMenuPin) => {
    const { icon, label, hint, disabled, run } = actions[item];
    const pinned = pins.includes(item);
    const pinLabel = t(pinned ? "shell.search.menu.unpin" : "shell.search.menu.pin");
    return (
      <div key={item} className="relative flex items-center" title={hint} data-claw-menu-item={item}>
        <DropdownMenuItem
          onSelect={run}
          disabled={disabled}
          variant={item === "delete" ? "destructive" : "default"}
          className="min-w-0 flex-1 pr-10"
        >
          <Glyph icon={icon} />
          <span className="truncate">{label}</span>
        </DropdownMenuItem>
        <DropdownMenuItem
          onSelect={(event) => {
            event.preventDefault();
            togglePin(item);
          }}
          aria-label={`${pinLabel}: ${label}`}
          title={pinLabel}
          className="absolute right-1.5 size-6 min-h-0 justify-center p-0 text-muted-foreground/70"
          data-claw-pin={pinned ? "on" : "off"}
        >
          <HugeiconsIcon icon={pinned ? PinSolidIcon : PinIcon} strokeWidth={1.75} className="size-3.5" />
        </DropdownMenuItem>
      </div>
    );
  };

  return (
    <>
      <DropdownMenu>
        <DropdownMenuTrigger asChild={true}>
          <button
            type="button"
            className={cn(HEADER_ICON_BUTTON, "rounded-full aria-expanded:bg-nav-surface-hover")}
            aria-label={t("claw.tabs.label")}
            title={t("claw.tabs.label")}
            data-claw-agent-menu=""
          >
            <HugeiconsIcon icon={MoreHorizontalIcon} strokeWidth={2.25} className="size-icon" />
          </button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" className={cn(MENU, "w-52")}>
          {running ? (
            <DropdownMenuItem onSelect={onNewConversation} title={t("claw.actions.newTooltip")}>
              <Glyph icon={PencilEdit02Icon} />
              {t("claw.actions.new")}
            </DropdownMenuItem>
          ) : null}
          {browser ? (
            <DropdownMenuItem onSelect={openBrowserPage}>
              <Glyph icon={InternetIcon} />
              {t("browser.title")}
            </DropdownMenuItem>
          ) : null}
          <DropdownMenuItem onSelect={() => openPanel("jobs")}>
            <Glyph icon={Clock01Icon} />
            {t("claw.tabs.jobs")}
          </DropdownMenuItem>
          <DropdownMenuItem onSelect={() => openPanel("settings")}>
            <Glyph icon={Settings01Icon} />
            {t("claw.tabs.settings")}
          </DropdownMenuItem>
          {canToggle ? (
            <>
              {PINNABLE.filter((item) => pins.includes(item)).map(row)}
              <DropdownMenuSub>
                <DropdownMenuSubTrigger className="gap-2.5">
                  <Glyph icon={MoreHorizontalIcon} />
                  {t("settings.chat.groups.advanced.title")}
                </DropdownMenuSubTrigger>
                <DropdownMenuSubContent sideOffset={6} className={cn(MENU, "w-56")}>{PINNABLE.map(row)}</DropdownMenuSubContent>
              </DropdownMenuSub>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                disabled={busy !== null || !status}
                onSelect={() => void (running ? stop() : start())}
                variant={running ? "destructive" : "default"}
                title={t(running ? "claw.actions.stopHint" : "claw.actions.startHint")}
              >
                <Glyph icon={PowerIcon} />
                {t(running ? "claw.actions.stop" : "claw.actions.start", { name })}
              </DropdownMenuItem>
            </>
          ) : null}
        </DropdownMenuContent>
      </DropdownMenu>
      <ConfirmDestructiveDialog
        open={confirming}
        onOpenChange={setConfirming}
        title={t("claw.actions.deleteTitle", { name })}
        description={t("claw.actions.deleteBody", { name })}
        confirmLabel={t("common.delete")}
        onConfirm={() => {
          setConfirming(false);
          void erase().then((done) => {
            if (done) openConversation(null);
          });
        }}
      />
    </>
  );
}
