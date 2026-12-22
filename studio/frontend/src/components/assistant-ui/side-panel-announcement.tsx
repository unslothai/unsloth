// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useComposerModelPickerSource } from "@/components/assistant-ui/composer-model-picker/context";
import { usePlusMenuHintOnScreen } from "@/components/assistant-ui/plus-menu-hint";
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
import { useBrowserPanelAvailable, useBrowserStore } from "@/features/browser";
import { useOnboardingStore } from "@/features/onboarding/store";
import { type TranslationKey, useT } from "@/i18n";
import { browserAccountKey } from "@/lib/account-transition";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import {
  Activity01Icon,
  Cancel01Icon,
  Edit03Icon,
  FolderLibraryIcon,
  InternetIcon,
  MessageCirclePlusIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import {
  type FC,
  type ReactNode,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";

// Per account, kept across sign-ins and resets: only the X hides it.
const DISMISSED_PREFIX = "unsloth_side_panel_intro_dismissed:";

function dismissedKey(): string {
  return DISMISSED_PREFIX + browserAccountKey();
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
    if (event.key === null || event.key.startsWith(DISMISSED_PREFIX)) {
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

const VIEWS: readonly { icon: IconSvgElement; label: TranslationKey }[] = [
  { icon: InternetIcon, label: "browser.title" },
  { icon: Activity01Icon, label: "browser.surfaces.activity" },
  { icon: FolderLibraryIcon, label: "browser.surfaces.files" },
  { icon: Edit03Icon, label: "browser.surfaces.edits" },
  { icon: MessageCirclePlusIcon, label: "browser.surfaces.side" },
];

const EDGE =
  "ring-1 ring-[color-mix(in_oklab,var(--foreground)_calc(5%*var(--contrast-edge-gain,1)),transparent)]";
const SHEET = cn(EDGE, "bg-white shadow-[var(--popup-shadow)] dark:bg-card");

const Bar: FC<{ className?: string }> = ({ className }) => (
  <span
    className={cn("block h-1.5 rounded-full bg-muted-foreground/20", className)}
  />
);

const Bubble: FC<{ className?: string }> = ({ className }) => (
  <span
    className={cn(
      "block h-6 self-end rounded-full bg-muted-foreground/12",
      className,
    )}
  />
);

const PanelScene: FC = () => {
  const t = useT();
  return (
    <div
      className={cn(
        SHEET,
        "absolute inset-x-10 top-10 -bottom-4 flex overflow-hidden rounded-2xl",
      )}
    >
      <div className="flex min-w-0 flex-1 flex-col gap-2.5 p-5">
        <Bubble className="mb-2 w-3/5" />
        <Bar className="w-11/12" />
        <Bar className="w-full" />
        <Bar className="w-3/5" />
        <Bubble className="my-2 w-2/5" />
        <Bar className="w-4/5" />
        <Bar className="w-11/12" />
      </div>
      <div className="flex w-[46%] shrink-0 flex-col gap-0.5 border-border/60 border-s p-3">
        {VIEWS.map(({ icon, label }, index) => (
          <span
            key={label}
            className={cn(
              "flex items-center gap-2.5 rounded-full px-3 py-1.5 text-foreground text-ui-12",
              index === 0 && "bg-primary/10 text-primary",
            )}
          >
            <HugeiconsIcon
              icon={icon}
              strokeWidth={1.75}
              className="size-4 shrink-0"
            />
            <span className="truncate">{t(label)}</span>
          </span>
        ))}
      </div>
    </div>
  );
};

type DiffRow = { mark: " " | "+" | "-"; text: string; word?: string };

const DIFF: readonly DiffRow[] = [
  { mark: " ", text: "def load(path):" },
  { mark: "-", text: "    return pd.read_csv(", word: "path)" },
  { mark: "+", text: "    return pd.read_csv(", word: "path, dates)" },
  { mark: " ", text: "" },
  { mark: "+", text: "def monthly(rows):" },
  { mark: "+", text: "    return rows.sum()" },
  { mark: " ", text: "" },
];

const DIFF_ROW = {
  " ": { row: "text-muted-foreground", word: "" },
  "+": { row: "bg-emerald-500/10", word: "bg-emerald-500/25" },
  "-": { row: "bg-red-500/10", word: "bg-red-500/25" },
} as const;

const EditsScene: FC = () => (
  <div
    dir="ltr"
    className={cn(
      SHEET,
      "absolute inset-x-14 top-11 -bottom-4 overflow-hidden rounded-2xl",
    )}
  >
    <div className="flex items-center gap-2 px-4 py-3 text-ui-12">
      <span className="flex-1 font-medium text-foreground">sales.py</span>
      <span className="text-emerald-700 dark:text-emerald-400">+3</span>
      <span className="text-red-700 dark:text-red-400">−1</span>
    </div>
    <div className="font-mono text-foreground text-ui-11 leading-6">
      {DIFF.map(({ mark, text, word }, index) => (
        <div
          // biome-ignore lint/suspicious/noArrayIndexKey: fixed rows
          key={index}
          className={cn("flex gap-3 whitespace-pre px-4", DIFF_ROW[mark].row)}
        >
          <span className="w-2 text-muted-foreground">{mark}</span>
          <span>
            {text}
            {word ? (
              <span className={cn("rounded-[3px]", DIFF_ROW[mark].word)}>
                {word}
              </span>
            ) : null}
          </span>
        </div>
      ))}
    </div>
  </div>
);

const SideScene: FC = () => {
  const t = useT();
  return (
    <>
      <div
        className={cn(
          SHEET,
          "absolute start-10 top-14 -bottom-4 flex w-[56%] flex-col gap-2.5 rounded-2xl p-5 opacity-60",
        )}
      >
        <Bubble className="mb-2 w-1/2" />
        <Bar className="w-11/12" />
        <Bar className="w-4/5" />
        <Bar className="w-3/5" />
      </div>
      <div
        className={cn(
          SHEET,
          "absolute end-10 top-9 bottom-12 flex w-[50%] flex-col gap-2.5 rounded-2xl p-4",
        )}
      >
        <span className="mb-1 flex items-center gap-2 font-medium text-foreground text-ui-12">
          <HugeiconsIcon
            icon={MessageCirclePlusIcon}
            strokeWidth={1.75}
            className="size-4 text-primary"
          />
          {t("browser.surfaces.side")}
        </span>
        <span className="mb-1.5 block h-6 w-3/5 self-end rounded-full bg-primary/15" />
        <Bar className="w-full" />
        <Bar className="w-11/12" />
        <Bar className="w-1/2" />
      </div>
    </>
  );
};

const PAGES: readonly {
  title: TranslationKey;
  description: TranslationKey;
  scene: ReactNode;
}[] = [
  {
    title: "composerModelPicker.announcement.title",
    description: "composerModelPicker.announcement.description",
    scene: <PanelScene />,
  },
  {
    title: "composerModelPicker.announcement.editsTitle",
    description: "composerModelPicker.announcement.editsDescription",
    scene: <EditsScene />,
  },
  {
    title: "composerModelPicker.announcement.sideTitle",
    description: "composerModelPicker.announcement.sideDescription",
    scene: <SideScene />,
  },
];

const CardArt: FC = () => (
  <span
    aria-hidden="true"
    className={cn(
      EDGE,
      "absolute end-10 top-5 -bottom-2 flex w-[calc(148px*var(--ui-space-scale,1))] overflow-hidden rounded-xl bg-background shadow-[var(--composer-shadow)]",
    )}
  >
    <span className="flex flex-1 flex-col gap-1.5 p-3">
      <Bar className="h-1 w-3/4" />
      <Bar className="h-1 w-full" />
      <Bar className="h-1 w-1/2" />
    </span>
    <span className="flex w-[44%] flex-col gap-1.5 bg-primary/12 p-3">
      <Bar className="h-1 w-full bg-primary/70" />
      <Bar className="h-1 w-3/4 bg-primary/35" />
      <Bar className="h-1 w-3/4 bg-primary/35" />
    </span>
  </span>
);

export const SidePanelAnnouncement: FC<{ className?: string }> = ({
  className,
}) => {
  const t = useT();
  const source = useComposerModelPickerSource();
  const dismissed = useSyncExternalStore(subscribe, readDismissed, () => true);
  // Beside the onboarding dialog's edge it read as a doubled border.
  const onboarding = useOnboardingStore((s) => s.pages !== null);
  const underHint = usePlusMenuHintOnScreen();
  const panelAvailable = useBrowserPanelAvailable();
  const [open, setOpen] = useState(false);
  const [at, setAt] = useState(0);
  const openPanelOnClose = useRef(false);

  // Chat only: Translate browses, and Compare and the API page own their composers.
  if (!source || source.browseOnly || source.selection || !panelAvailable) {
    return null;
  }

  const page = PAGES[at];
  const last = at === PAGES.length - 1;
  const advance = () => {
    if (!last) {
      setAt(at + 1);
      return;
    }
    openPanelOnClose.current = true;
    setOpen(false);
  };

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
          <div className="relative w-full max-w-[calc(420px*var(--ui-space-scale,1))]">
            <button
              type="button"
              onClick={() => {
                setAt(0);
                setOpen(true);
              }}
              className="announcement-surface glass-float-surface relative flex h-[calc(84px*var(--ui-space-scale,1))] w-full flex-col items-start justify-center gap-1 overflow-hidden rounded-[calc(20px*var(--ui-space-scale,1))] bg-white ps-5 pe-[calc(200px*var(--ui-space-scale,1))] text-start shadow-[var(--composer-shadow)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring dark:bg-card"
            >
              <span className="font-heading font-semibold text-foreground text-ui-15 leading-tight tracking-[-0.01em]">
                {t("composerModelPicker.announcement.title")}
              </span>
              <span className="inline-flex items-center gap-0.5 text-muted-foreground text-xs">
                {t("composerModelPicker.announcement.learnMore")}
                <HugeiconsIcon
                  icon={ChevronRightStandardIcon}
                  strokeWidth={2}
                  className="size-3.5 rtl:rotate-180"
                />
              </span>
              <CardArt />
            </button>
            <button
              type="button"
              onClick={dismiss}
              aria-label={t("composerModelPicker.announcement.hideCard")}
              className="absolute end-2 top-2 flex size-6 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <HugeiconsIcon
                icon={Cancel01Icon}
                strokeWidth={2}
                className="size-3.5"
              />
            </button>
          </div>
        </div>
      )}
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent
          showCloseButton={false}
          className="content-start gap-0 p-0 sm:max-w-[calc(30rem*var(--ui-space-scale,1))]"
          onCloseAutoFocus={(event) => {
            if (!openPanelOnClose.current) {
              return;
            }
            openPanelOnClose.current = false;
            event.preventDefault();
            useBrowserStore.getState().openPanel();
          }}
        >
          <DialogClose asChild={true}>
            <Button
              variant="ghost"
              size="icon-sm"
              className="absolute end-3 top-3 z-10 max-sm:fixed max-sm:top-[calc(0.75rem+var(--studio-window-chrome-top,0px))]"
            >
              <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} />
              <span className="sr-only">{t("common.close")}</span>
            </Button>
          </DialogClose>
          <div
            aria-hidden="true"
            className="relative h-[calc(256px*var(--ui-space-scale,1))] select-none overflow-hidden bg-linear-to-b from-primary/5 to-primary/15"
          >
            <div
              key={at}
              className="absolute inset-0 motion-safe:fade-in motion-safe:slide-in-from-bottom-2 motion-safe:animate-in motion-safe:duration-300"
            >
              {page.scene}
            </div>
          </div>
          <div
            aria-live="polite"
            className="flex min-h-[calc(112px*var(--ui-space-scale,1))] flex-col gap-2 px-7 pt-6"
          >
            <DialogTitle className="text-balance font-heading font-semibold text-[1.35rem] leading-tight tracking-[-0.02em]">
              {t(page.title)}
            </DialogTitle>
            <DialogDescription className="text-pretty text-ui-14 leading-relaxed">
              {t(page.description)}
            </DialogDescription>
          </div>
          <div className="flex items-center justify-between px-7 pt-5 pb-6">
            <div className="-ms-1.5 flex">
              {PAGES.map(({ title }, index) => (
                <button
                  key={title}
                  type="button"
                  onClick={() => setAt(index)}
                  aria-label={t("composerModelPicker.announcement.page", {
                    page: index + 1,
                  })}
                  aria-current={index === at ? "step" : undefined}
                  className="group/dot flex h-6 cursor-pointer items-center rounded-full px-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                >
                  <span
                    className={cn(
                      "block h-1.5 rounded-full transition-all duration-300",
                      index === at
                        ? "w-5 bg-foreground"
                        : "w-1.5 bg-muted-foreground/30 group-hover/dot:bg-muted-foreground/60",
                    )}
                  />
                </button>
              ))}
            </div>
            <Button
              variant="dark"
              size="hero"
              className="px-5 py-2 text-ui-14"
              onClick={advance}
            >
              {last
                ? t("browser.surfaces.openPanel")
                : t("composerModelPicker.announcement.next")}
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
};
