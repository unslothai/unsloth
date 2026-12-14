// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useComposerModelPickerSource } from "@/components/assistant-ui/composer-model-picker/context";
import { usePlusMenuHintOnScreen } from "@/components/assistant-ui/plus-menu-hint";
import { MascotImg } from "@/components/mascot-img";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  AUTH_SESSION_CLEARED_EVENT,
  AUTH_SESSION_STORED_EVENT,
} from "@/features/auth";
import { useOnboardingStore } from "@/features/onboarding/store";
import { useT } from "@/i18n";
import { browserAccountKey } from "@/lib/account-transition";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { MicIcon } from "@/lib/mic-icon";
import { cn } from "@/lib/utils";
import {
  Attachment01Icon,
  Cancel01Icon,
  CodeIcon,
  DragDropVerticalIcon,
  FileSearchIcon,
  InternetIcon,
  LibrariesIcon,
  McpServerIcon,
  PlusSignIcon,
  Search01Icon,
  SparklesIcon,
  ViewIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { ArrowUpIcon } from "lucide-react";
import { type FC, useRef, useState, useSyncExternalStore } from "react";

// Per account, kept across sign-ins and out of Reset preferences: only the X hides it.
export const PLUS_MENU_INTRO_DISMISSED_PREFIX =
  "unsloth_plus_menu_intro_dismissed:";

/** Asks the composer's "+" panel to open (the composer listens; nothing happens without one). */
export const OPEN_PLUS_MENU_EVENT = "unsloth:open-plus-menu";

function dismissedKey(): string {
  return PLUS_MENU_INTRO_DISMISSED_PREFIX + browserAccountKey();
}

const listeners = new Set<() => void>();

function readDismissed(): boolean {
  try {
    return localStorage.getItem(dismissedKey()) === "true";
  } catch {
    return true;
  }
}

function dismiss(): void {
  try {
    localStorage.setItem(dismissedKey(), "true");
  } catch {
    // storage unavailable
  }
  for (const listener of listeners) {
    listener();
  }
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  const onStorage = (event: StorageEvent) => {
    if (
      event.key === null ||
      event.key.startsWith(PLUS_MENU_INTRO_DISMISSED_PREFIX)
    ) {
      listener();
    }
  };
  window.addEventListener("storage", onStorage);
  window.addEventListener(AUTH_SESSION_STORED_EVENT, listener);
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, listener);
  return () => {
    listeners.delete(listener);
    window.removeEventListener("storage", onStorage);
    window.removeEventListener(AUTH_SESSION_STORED_EVENT, listener);
    window.removeEventListener(AUTH_SESSION_CLEARED_EVENT, listener);
  };
}

const featureIcon = (icon: typeof Search01Icon) => (
  <HugeiconsIcon icon={icon} strokeWidth={1.9} className="size-4" />
);

const FEATURES = [
  { icon: featureIcon(Search01Icon), label: "Type to search any feature" },
  {
    icon: featureIcon(DragDropVerticalIcon),
    label: "Show, hide and reorder items",
  },
  { icon: featureIcon(McpServerIcon), label: "Skills and MCP in submenus" },
  { icon: featureIcon(ViewIcon), label: "Set its width and descriptions" },
] as const;

const openPlusMenu = () =>
  window.dispatchEvent(new Event(OPEN_PLUS_MENU_EVENT));

export const PlusMenuAnnouncement: FC<{ className?: string }> = ({
  className,
}) => {
  const source = useComposerModelPickerSource();
  const dismissed = useSyncExternalStore(subscribe, readDismissed, () => true);
  // Beside the onboarding dialog's edge it read as a doubled border.
  const onboarding = useOnboardingStore((s) => s.pages !== null);
  const underHint = usePlusMenuHintOnScreen();
  const [open, setOpen] = useState(false);
  const openMenuOnClose = useRef(false);

  // Chat only: Translate browses, and Compare and the API page own their composers.
  if (!source || source.browseOnly || source.selection) {
    return null;
  }

  const openMenuButton = (
    <Button
      variant="dark"
      size="hero"
      className="gap-1.5 px-5.5 py-2.5 text-[0.9rem]"
      onClick={() => {
        openMenuOnClose.current = true;
        setOpen(false);
      }}
    >
      Open the + menu
      <HugeiconsIcon
        icon={ChevronRightStandardIcon}
        strokeWidth={2}
        className="size-4"
      />
    </Button>
  );

  return (
    <>
      {!dismissed && !onboarding && (
        <div
          className={cn(
            "flex justify-center px-2 fade-in slide-in-from-bottom-2 animate-in duration-500",
            className,
          )}
          data-composer-announcement=""
          data-under-hint={underHint ? "" : undefined}
        >
          <div className="relative w-full max-w-[calc(460px*var(--ui-space-scale,1))]">
            <button
              type="button"
              onClick={() => setOpen(true)}
              className="glass-float-surface relative flex w-full items-center gap-4 overflow-hidden rounded-[calc(22px*var(--ui-space-scale,1))] py-5 pr-3 pl-5 text-left bg-white shadow-[var(--composer-shadow)] dark:bg-card focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <span className="relative flex min-w-0 flex-1 flex-col items-start gap-1">
                <span className="font-heading font-semibold text-base text-foreground tracking-[-0.01em]">
                  Meet the new + menu
                </span>
                <span className="inline-flex items-center gap-1 font-medium text-primary text-xs">
                  Learn more
                  <HugeiconsIcon
                    icon={ChevronRightStandardIcon}
                    strokeWidth={2}
                    className="size-3.5"
                  />
                </span>
              </span>
              <CardArt />
              <MascotImg
                src="unsloth-gem.png"
                aria-hidden="true"
                className="pointer-events-none absolute right-2 -bottom-1 h-[calc(92px*var(--ui-space-scale,1))] w-auto"
              />
            </button>
            <button
              type="button"
              onClick={dismiss}
              aria-label="Dismiss"
              className="glass-float-surface absolute -top-2 -right-2 flex size-6 items-center justify-center rounded-full text-muted-foreground bg-white shadow-[var(--composer-shadow)] dark:bg-card transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <HugeiconsIcon
                icon={Cancel01Icon}
                strokeWidth={2.25}
                className="size-3"
              />
            </button>
          </div>
        </div>
      )}
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent
          showCloseButton={false}
          className="content-start gap-0 p-6 sm:max-w-[calc(35rem*var(--ui-space-scale,1))]"
          onCloseAutoFocus={(event) => {
            if (!openMenuOnClose.current) {
              return;
            }
            openMenuOnClose.current = false;
            event.preventDefault();
            openPlusMenu();
          }}
        >
          <DialogClose asChild={true}>
            <Button
              variant="ghost"
              size="icon-sm"
              className="absolute top-3 right-3 z-10 max-sm:fixed max-sm:top-[calc(0.75rem+var(--studio-window-chrome-top,0px))]"
            >
              <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} />
              <span className="sr-only">Close</span>
            </Button>
          </DialogClose>
          <div className="mt-4 flex flex-col items-center gap-2.5 px-4 text-center">
            <NewBadge />
            <DialogTitle className="text-balance font-heading font-semibold text-[1.65rem] leading-tight tracking-[-0.02em]">
              Meet the new + menu
            </DialogTitle>
            <DialogDescription className="text-balance">
              Every chat feature in one place, beside the message box.
            </DialogDescription>
          </div>
          <div className="mt-8">
            <DialogHero />
          </div>
          <ul className="mx-auto mt-7 grid w-full max-w-[calc(488px*var(--ui-space-scale,1))] grid-cols-2 gap-2">
            {FEATURES.map((feature) => (
              <li
                key={feature.label}
                className="flex items-center gap-2 rounded-full bg-muted dark:bg-muted/50 py-2.5 pr-3 pl-3.5"
              >
                <span className="flex shrink-0 items-center justify-center text-primary">
                  {feature.icon}
                </span>
                <span className="whitespace-nowrap font-medium text-foreground text-[0.84rem] max-sm:whitespace-normal leading-snug">
                  {feature.label}
                </span>
              </li>
            ))}
          </ul>
          <div className="mt-6 mb-3 flex justify-center">{openMenuButton}</div>
        </DialogContent>
      </Dialog>
    </>
  );
};

const NewBadge: FC = () => (
  <span className="inline-flex items-center gap-1 rounded-full bg-primary/12 px-2 py-0.5 font-bold text-primary text-ui-11 uppercase tracking-wide">
    <HugeiconsIcon icon={SparklesIcon} strokeWidth={2} className="size-3" />
    New
  </span>
);

const CARD_ART_ICONS = [
  { id: "attach", icon: Attachment01Icon },
  { id: "web", icon: InternetIcon },
  { id: "code", icon: CodeIcon },
];

const CardArt: FC = () => (
  <span
    aria-hidden="true"
    className="relative block h-[calc(92px*var(--ui-space-scale,1))] w-[calc(164px*var(--ui-space-scale,1))] shrink-0"
  >
    <span className="absolute top-1 left-0 flex w-[calc(140px*var(--ui-space-scale,1))] -rotate-3 flex-col gap-0.5 rounded-xl bg-muted p-1.5">
      {CARD_ART_ICONS.map(({ id, icon }, index) => (
        <span
          key={id}
          className={cn(
            "flex items-center gap-1.5 rounded-full px-1.5 py-1",
            index === 1 && "bg-primary/12",
          )}
        >
          <HugeiconsIcon
            icon={icon}
            strokeWidth={2}
            className={cn(
              "size-3.5",
              index === 1 ? "text-primary" : "text-muted-foreground",
            )}
          />
          <span
            className={cn(
              "h-1.5 flex-1 rounded-full",
              index === 1 ? "bg-primary/70" : "bg-muted-foreground/25",
            )}
          />
        </span>
      ))}
    </span>
  </span>
);

const HERO_ROWS = [
  { section: "Add" },
  { icon: Attachment01Icon, labelKey: "settings.chat.menu.addFiles" },
  {
    icon: LibrariesIcon,
    labelKey: "settings.chat.menu.library",
    description: "Browse and search your files",
  },
  { section: "Tools" },
  {
    icon: InternetIcon,
    labelKey: "settings.chat.menu.webSearch",
    description: "Find real-time news, info and sources",
    active: true,
  },
  {
    icon: CodeIcon,
    labelKey: "settings.chat.menu.tools",
    description: "Run code and call tools",
  },
  {
    icon: FileSearchIcon,
    labelKey: "chatComposer.chatWithFiles",
    description: "Ask questions about your docs",
  },
] as const;

/** The panel above the composer it opens from, drawn small. */
const DialogHero: FC = () => {
  const t = useT();
  return (
    <div
      aria-hidden="true"
      className="mx-auto mt-2 flex w-full max-w-[calc(436px*var(--ui-space-scale,1))] flex-col gap-2"
    >
      <div className="relative z-10 flex flex-col rounded-[calc(18px*var(--ui-space-scale,1))] bg-white px-2 py-1.5 shadow-[var(--popup-shadow)] dark:bg-card">
        {HERO_ROWS.map((row, index) =>
          "section" in row ? (
            <span
              key={row.section}
              className={cn(
                "px-2.5 pb-0.5 text-muted-foreground text-ui-10",
                index > 0 ? "pt-2" : "pt-1",
              )}
            >
              {row.section}
            </span>
          ) : (
            <span
              key={row.labelKey}
              className={cn(
                "flex items-center gap-2 rounded-full px-2.5 py-1 text-ui-11",
                "active" in row && row.active && "bg-muted-foreground/10",
              )}
            >
              <HugeiconsIcon
                icon={row.icon}
                strokeWidth={1.75}
                className="size-3.5 shrink-0 text-foreground"
              />
              <span className="shrink-0 text-foreground">
                {t(row.labelKey)}
              </span>
              {"description" in row ? (
                <span className="min-w-0 truncate text-muted-foreground">
                  {row.description}
                </span>
              ) : null}
            </span>
          ),
        )}
      </div>
      <div className="flex flex-col gap-2 rounded-[calc(20px*var(--ui-space-scale,1))] bg-white px-2.5 pt-2.5 pb-2 shadow-[var(--composer-shadow)] dark:bg-card">
        <span className="px-1.5 text-muted-foreground text-ui-11">
          {t("chatComposer.placeholder")}
        </span>
        <div className="flex items-center gap-1.5 text-muted-foreground">
          <span className="flex size-6 shrink-0 items-center justify-center rounded-full bg-muted-foreground/10 text-foreground">
            <HugeiconsIcon
              icon={PlusSignIcon}
              className="size-4 stroke-[1.75px]"
            />
          </span>
          <span className="flex-1" />
          <MicIcon className="mx-1 size-4 shrink-0" />
          <span className="flex size-6 shrink-0 items-center justify-center rounded-full bg-primary text-primary-foreground">
            <ArrowUpIcon className="size-3.5 stroke-2" />
          </span>
        </div>
      </div>
    </div>
  );
};
