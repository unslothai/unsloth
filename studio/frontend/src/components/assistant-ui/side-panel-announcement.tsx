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
import {
  useBrowserPanelAvailable,
  useBrowserPrefsStore,
  useBrowserStore,
} from "@/features/browser";
import { useOnboardingStore } from "@/features/onboarding/store";
import { type TranslationKey, useT } from "@/i18n";
import { browserAccountKey } from "@/lib/account-transition";
import {
  ChevronDownStandardIcon,
  ChevronRightStandardIcon,
} from "@/lib/chevron-icons";
import { FilterHorizontalCircleIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import {
  Activity01Icon,
  ArrowTurnBackwardIcon,
  ArrowUp02Icon,
  Cancel01Icon,
  CheckListIcon,
  CheckmarkCircle02Icon,
  CircleIcon,
  Clock01Icon,
  ComputerTerminal01Icon,
  Edit03Icon,
  FilterIcon,
  FolderLibraryIcon,
  GitBranchIcon,
  InternetIcon,
  LayoutAlignLeftIcon,
  LayoutAlignRightIcon,
  LayoutTwoColumnIcon,
  ListIcon,
  MessageAdd01Icon,
  MessageCirclePlusIcon,
  PictureInPictureOnIcon,
  PlusSignIcon,
  QuoteUpIcon,
  Search01Icon,
  Telescope02Icon,
  ViewIcon,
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

const EDGE =
  "ring-1 ring-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-edge-gain,1)),transparent)]";
const SHEET = cn(EDGE, "bg-white shadow-[var(--popup-shadow)] dark:bg-card");
const CLOSE =
  "flex cursor-pointer items-center justify-center rounded-full bg-background/60 text-foreground/70 backdrop-blur-md transition-colors hover:bg-background hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring dark:bg-accent dark:hover:bg-accent dark:hover:text-foreground";
const INSET =
  "bg-[color-mix(in_oklab,var(--foreground)_calc(5%*var(--contrast-wash-gain,1)),transparent)]";

/** Soft light over mint; nearly flat in dark mode. */
const Backdrop: FC<{ className?: string }> = ({ className }) => (
  <span
    className={cn(
      "absolute inset-0 block overflow-hidden bg-[#97e8ca] dark:bg-[color-mix(in_oklab,var(--background)_82%,black)]",
      className,
    )}
  >
    <span className="absolute inset-0 block blur-[14px] dark:opacity-[0.035]">
      <span className="absolute -top-[10%] -left-[10%] h-[45%] w-[55%] rounded-full bg-[#82e4b8] blur-[18px]" />
      <span className="absolute -bottom-[15%] -left-[10%] h-[75%] w-[50%] rounded-full bg-[#abecdf] blur-[22px]" />
      <span className="absolute -top-[45%] -right-[12%] h-[88%] w-[72%] rotate-[8deg] rounded-[50%] bg-[#e0f8e8] blur-[14px]" />
      <span className="absolute top-[22%] left-[33%] h-[115%] w-[17%] -rotate-[34deg] rounded-[50%] bg-[#d9f6e2] blur-[12px]" />
      <span className="absolute -top-[18%] left-[27%] h-[62%] w-[4%] -rotate-[38deg] rounded-[50%] bg-[#b5efbf] blur-[4px]" />
      <span className="absolute top-[42%] left-[58%] h-[70%] w-[30%] rounded-full bg-[#89e3c6] blur-[20px]" />
    </span>
  </span>
);

const Bar: FC<{ className?: string }> = ({ className }) => (
  <span
    className={cn("block h-1.5 rounded-full bg-muted-foreground/20", className)}
  />
);

const Bubble: FC<{ className?: string }> = ({ className }) => (
  <span
    className={cn("block h-6 shrink-0 self-end rounded-full", INSET, className)}
  />
);

const Icon: FC<{ icon: IconSvgElement; className?: string }> = ({
  icon,
  className,
}) => (
  <HugeiconsIcon
    icon={icon}
    strokeWidth={1.75}
    className={cn("size-3.5 shrink-0", className)}
  />
);

/** The header button's own icon, on the side the panel opens. */
const PanelIcon: FC<{ className?: string }> = ({ className }) => {
  const onLeft = useBrowserPrefsStore((state) => state.chatSide === "right");
  return (
    <Icon
      icon={onLeft ? LayoutAlignLeftIcon : LayoutAlignRightIcon}
      className={className}
    />
  );
};

const TILES: readonly { icon: IconSvgElement; label: TranslationKey }[] = [
  { icon: Activity01Icon, label: "browser.surfaces.activity" },
  { icon: FolderLibraryIcon, label: "browser.surfaces.files" },
  { icon: Edit03Icon, label: "browser.surfaces.edits" },
  { icon: MessageCirclePlusIcon, label: "browser.surfaces.side" },
];

const PanelScene: FC = () => {
  const t = useT();
  return (
    <div
      className={cn(
        SHEET,
        "absolute inset-x-12 top-9 -bottom-4 flex overflow-hidden rounded-xl",
      )}
    >
      <div className="flex min-w-0 flex-1 flex-col gap-2.5 p-4">
        <span className="-mt-1.5 -me-1.5 mb-1 flex h-6 items-center gap-2.5 text-foreground">
          <Bar className="me-auto w-1/4" />
          <Icon icon={ListIcon} />
          <Icon icon={FilterHorizontalCircleIcon} />
        </span>
        <Bubble className="mb-1 w-3/5" />
        <Bar className="w-11/12" />
        <Bar className="w-full" />
        <Bar className="w-3/5" />
        <Bubble className="my-1 w-2/5" />
        <Bar className="w-4/5" />
        <Bar className="w-11/12" />
      </div>
      <div className="flex w-[58%] shrink-0 flex-col border-border/60 border-s">
        <div className="flex items-center gap-1.5 p-2 text-muted-foreground text-ui-11">
          <span
            className={cn(
              INSET,
              "flex min-w-0 items-center gap-1.5 rounded-full px-2.5 py-1 text-foreground",
            )}
          >
            <Icon icon={InternetIcon} className="size-3" />
            <span className="truncate">{t("browser.title")}</span>
          </span>
          <Icon icon={PlusSignIcon} className="mx-1" />
          <span className="ms-auto me-1 flex size-6 items-center justify-center rounded-full bg-primary text-primary-foreground">
            <PanelIcon />
          </span>
        </div>
        <div className="flex flex-col gap-2 px-3 pt-2">
          <span
            className={cn(
              EDGE,
              "flex items-center gap-2 rounded-full px-3 py-2 text-muted-foreground text-ui-11",
            )}
          >
            <Icon icon={Search01Icon} className="size-3" />
            <span className="truncate">{t("browser.addressPlaceholder")}</span>
          </span>
          <div className="grid grid-cols-2 gap-2">
            {TILES.map(({ icon, label }) => (
              <span
                key={label}
                className={cn(
                  INSET,
                  "flex min-w-0 flex-col gap-2 rounded-lg p-2.5 text-foreground text-ui-11",
                )}
              >
                <Icon icon={icon} />
                <span className="truncate">{t(label)}</span>
              </span>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};

const TODO_WIDTHS = ["w-2/5", "w-3/5", "w-1/2"];

const StepsScene: FC = () => {
  const t = useT();
  const steps = [
    {
      icon: InternetIcon,
      text: t("chatExtras.activity.search.done", { subject: "pandas" }),
    },
    {
      icon: Edit03Icon,
      text: t("chatExtras.activity.edit.done", { subject: "sales.py" }),
    },
    {
      icon: ComputerTerminal01Icon,
      text: t("chatExtras.activity.terminal.running", { subject: "pytest" }),
      running: true,
    },
  ];
  return (
    <div
      className={cn(
        SHEET,
        "absolute inset-x-16 top-9 -bottom-4 flex flex-col overflow-hidden rounded-xl p-4 text-ui-12",
      )}
    >
      <div className="flex items-center justify-between">
        <span className="font-medium text-foreground">
          {t("browser.surfaces.plan")}
        </span>
        <span className="text-muted-foreground text-ui-11">
          {t("browser.surfaces.tasksProgress", { done: 2, total: 3 })}
        </span>
      </div>
      <div className="mt-2.5 flex flex-col gap-2 border-border/60 border-b pb-3.5">
        {TODO_WIDTHS.map((width, index) => (
          <span key={width} className="flex items-center gap-2.5">
            <Icon
              icon={index < 2 ? CheckmarkCircle02Icon : CircleIcon}
              className={
                index < 2 ? "text-foreground" : "text-muted-foreground"
              }
            />
            <Bar className={width} />
          </span>
        ))}
      </div>
      <div className="flex flex-col gap-2.5 pt-3.5">
        {steps.map(({ icon, text, running }) => (
          <span
            key={text}
            className="flex min-w-0 items-center gap-2.5 text-foreground"
          >
            <Icon icon={icon} className="text-muted-foreground" />
            <span className="min-w-0 flex-1 truncate">{text}</span>
            {running ? (
              <span className="size-1.5 shrink-0 rounded-full bg-primary" />
            ) : null}
          </span>
        ))}
      </div>
    </div>
  );
};

type DiffRow = {
  mark: " " | "+" | "-";
  at: number;
  text: string;
  word?: string;
};

const DIFF: readonly DiffRow[] = [
  { mark: " ", at: 4, text: "def load(path):" },
  { mark: "-", at: 5, text: "    return pd.read_csv(", word: "path" },
  { mark: "+", at: 5, text: "    return pd.read_csv(", word: "path, dates" },
  { mark: " ", at: 6, text: "" },
  { mark: "+", at: 7, text: "def monthly(rows):" },
  { mark: "+", at: 8, text: "    return rows.sum()" },
];

const DIFF_ROW = {
  " ": { row: "border-transparent", word: "" },
  "+": {
    row: "border-emerald-500 bg-emerald-500/10",
    word: "bg-emerald-500/25",
  },
  "-": { row: "border-red-500 bg-red-500/10", word: "bg-red-500/25" },
} as const;

const Counts: FC<{ added: number; removed: number }> = ({ added, removed }) => (
  <span className="flex gap-1.5 text-ui-11 tabular-nums">
    <span className="text-emerald-700 dark:text-emerald-400">+{added}</span>
    <span className="text-red-700 dark:text-red-400">−{removed}</span>
  </span>
);

const EditsScene: FC = () => (
  <div
    dir="ltr"
    className={cn(
      SHEET,
      "absolute inset-x-12 top-9 -bottom-4 overflow-hidden rounded-xl text-ui-12",
    )}
  >
    <div className="flex items-center gap-2 px-3.5 py-2.5">
      <Icon
        icon={ChevronDownStandardIcon}
        className="size-3 text-muted-foreground"
      />
      <span className="flex-1 font-medium text-foreground">sales.py</span>
      <Counts added={3} removed={1} />
    </div>
    <div className="font-[ui-monospace,SFMono-Regular,Menlo,Consolas,monospace] text-foreground text-ui-11 leading-[21px]">
      {DIFF.map(({ mark, at, text, word }, index) => (
        <div
          // biome-ignore lint/suspicious/noArrayIndexKey: fixed rows
          key={index}
          className={cn(
            "flex gap-4 whitespace-pre border-s-2 px-3.5",
            DIFF_ROW[mark].row,
          )}
        >
          <span className="w-2 text-end text-muted-foreground">{at}</span>
          <span>
            {text}
            {word ? (
              <>
                <span className={cn("rounded-[3px]", DIFF_ROW[mark].word)}>
                  {word}
                </span>
                )
              </>
            ) : null}
          </span>
        </div>
      ))}
    </div>
    <div className="mt-2 flex items-center gap-2 border-border/60 border-t px-3.5 py-2.5">
      <Icon
        icon={ChevronRightStandardIcon}
        className="size-3 text-muted-foreground"
      />
      <span className="flex-1 font-medium text-foreground">notes.md</span>
      <Counts added={12} removed={0} />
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
          "absolute start-12 top-14 -bottom-4 flex w-[58%] flex-col gap-2.5 rounded-xl p-4",
        )}
      >
        <Bubble className="mb-1.5 w-1/2" />
        <Bar className="w-3/5" />
        <Bar className="w-1/2" />
        <span className="-ms-1 my-0.5 block w-[55%] rounded-md bg-muted-foreground/15 p-1">
          <Bar className="w-full bg-muted-foreground/50" />
        </span>
        <Bar className="w-1/2" />
        <Bar className="w-2/5" />
      </div>
      <div
        className={cn(
          SHEET,
          "absolute end-12 top-9 bottom-6 flex w-[52%] flex-col gap-2.5 rounded-xl p-3.5",
        )}
      >
        <span className="flex items-center gap-2 font-medium text-foreground text-ui-12">
          <Icon icon={MessageCirclePlusIcon} />
          <span className="truncate">{t("browser.surfaces.side")}</span>
        </span>
        <Bubble className="mb-1 w-3/5" />
        <Bar className="w-full" />
        <Bar className="w-11/12" />
        <Bar className="w-1/2" />
        <span
          className={cn(
            EDGE,
            "mt-auto flex items-center justify-between rounded-full p-1.5 ps-3.5",
          )}
        >
          <Bar className="w-1/3" />
          <span className="flex size-5 items-center justify-center rounded-full bg-foreground text-background">
            <Icon icon={ArrowUp02Icon} className="size-3" />
          </span>
        </span>
      </div>
    </>
  );
};

type Feature = { icon: IconSvgElement | null; label: TranslationKey };

type Page = {
  title: TranslationKey;
  description: TranslationKey;
  features: readonly Feature[];
  scene: ReactNode;
};

const PAGES: readonly Page[] = [
  {
    title: "composerModelPicker.announcement.title",
    description: "composerModelPicker.announcement.description",
    features: [
      {
        icon: null,
        label: "composerModelPicker.announcement.features.toggle",
      },
      {
        icon: FilterHorizontalCircleIcon,
        label: "composerModelPicker.announcement.features.runSettings",
      },
      {
        icon: Search01Icon,
        label: "composerModelPicker.announcement.features.suggestions",
      },
      {
        icon: PictureInPictureOnIcon,
        label: "composerModelPicker.announcement.features.floating",
      },
    ],
    scene: <PanelScene />,
  },
  {
    title: "composerModelPicker.announcement.stepsTitle",
    description: "composerModelPicker.announcement.stepsDescription",
    features: [
      {
        icon: CheckListIcon,
        label: "composerModelPicker.announcement.features.todos",
      },
      {
        icon: ViewIcon,
        label: "composerModelPicker.announcement.features.openStep",
      },
      {
        icon: ListIcon,
        label: "composerModelPicker.announcement.features.summary",
      },
      {
        icon: Telescope02Icon,
        label: "composerModelPicker.announcement.features.research",
      },
    ],
    scene: <StepsScene />,
  },
  {
    title: "composerModelPicker.announcement.editsTitle",
    description: "composerModelPicker.announcement.editsDescription",
    features: [
      {
        icon: GitBranchIcon,
        label: "composerModelPicker.announcement.features.compare",
      },
      {
        icon: LayoutTwoColumnIcon,
        label: "composerModelPicker.announcement.features.sideBySide",
      },
      {
        icon: FilterIcon,
        label: "composerModelPicker.announcement.features.jumpToFile",
      },
      {
        icon: FolderLibraryIcon,
        label: "composerModelPicker.announcement.features.projectFiles",
      },
    ],
    scene: <EditsScene />,
  },
  {
    title: "composerModelPicker.announcement.sideTitle",
    description: "composerModelPicker.announcement.sideDescription",
    features: [
      {
        icon: MessageAdd01Icon,
        label: "composerModelPicker.announcement.features.newSide",
      },
      {
        icon: QuoteUpIcon,
        label: "composerModelPicker.announcement.features.askAbout",
      },
      {
        icon: ArrowTurnBackwardIcon,
        label: "composerModelPicker.announcement.features.addReply",
      },
      {
        icon: Clock01Icon,
        label: "composerModelPicker.announcement.features.earlier",
      },
    ],
    scene: <SideScene />,
  },
];

/** Every page's text shares one grid cell, so the dialog keeps the tallest one's height. */
const PageText: FC<{ page: Page; shown: boolean }> = ({ page, shown }) => {
  const t = useT();
  const Title = shown ? DialogTitle : "p";
  const Description = shown ? DialogDescription : "p";
  return (
    <div
      aria-hidden={!shown}
      className={cn(
        "flex flex-col gap-1.5 [grid-area:1/1]",
        !shown && "invisible",
      )}
    >
      <Title className="text-balance font-heading font-semibold text-[1.35rem] leading-tight tracking-[-0.02em]">
        {t(page.title)}
      </Title>
      <Description className="text-pretty text-ui-14 leading-relaxed">
        {t(page.description)}
      </Description>
      <ul className="mt-2.5 flex flex-col gap-2.5 text-foreground text-ui-13">
        {page.features.map(({ icon, label }) => (
          <li key={label} className="flex items-start gap-3">
            {icon ? (
              <Icon icon={icon} className="mt-0.5 size-4 text-primary" />
            ) : (
              <PanelIcon className="mt-0.5 size-4 text-primary" />
            )}
            {t(label)}
          </li>
        ))}
      </ul>
    </div>
  );
};

const CARD_ICONS = [
  ListIcon,
  FilterHorizontalCircleIcon,
  ...TILES.map(({ icon }) => icon),
];

const CardArt: FC = () => (
  <span
    aria-hidden="true"
    className="absolute inset-y-0 end-0 block w-[calc(196px*var(--ui-space-scale,1))]"
  >
    <Backdrop className="dark:hidden [mask-image:linear-gradient(to_right,transparent,black_60%)]" />
    <span
      className={cn(
        SHEET,
        "absolute start-8 end-11 top-6 -bottom-3 flex overflow-hidden rounded-lg dark:bg-muted",
      )}
    >
      <span className="flex flex-1 flex-col gap-1.5 p-2.5">
        <Bar className="h-2 w-3/5 self-end" />
        <Bar className="h-1 w-full" />
        <Bar className="h-1 w-4/5" />
        <Bar className="h-1 w-1/2" />
        <Bar className="mt-1 h-2 w-2/5 self-end" />
        <Bar className="h-1 w-full" />
        <Bar className="h-1 w-3/5" />
      </span>
      <span className="grid w-[52%] grid-cols-2 content-start gap-1 border-border/60 border-s p-2">
        {CARD_ICONS.map((icon, index) => (
          <span
            // biome-ignore lint/suspicious/noArrayIndexKey: fixed icons
            key={index}
            className={cn(
              INSET,
              "flex h-[calc(20px*var(--ui-space-scale,1))] items-center justify-center rounded text-foreground/80",
            )}
          >
            <Icon icon={icon} className="size-3" />
          </span>
        ))}
      </span>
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
              className="announcement-surface glass-float-surface relative flex h-[calc(108px*var(--ui-space-scale,1))] w-full items-center overflow-hidden rounded-[calc(20px*var(--ui-space-scale,1))] bg-white ps-6 pe-[calc(168px*var(--ui-space-scale,1))] text-start shadow-[var(--composer-shadow)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring dark:bg-card"
            >
              <span className="flex min-w-0 flex-col gap-1">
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
              </span>
              <CardArt />
            </button>
            <button
              type="button"
              onClick={dismiss}
              aria-label={t("composerModelPicker.announcement.hideCard")}
              className={cn(CLOSE, "absolute end-2.5 top-2.5 size-6")}
            >
              <HugeiconsIcon
                icon={Cancel01Icon}
                strokeWidth={1.75}
                className="size-3"
              />
            </button>
          </div>
        </div>
      )}
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent
          showCloseButton={false}
          className="content-start gap-0 p-0 sm:max-w-[calc(31rem*var(--ui-space-scale,1))]"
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
            <button
              type="button"
              aria-label={t("common.close")}
              className={cn(
                CLOSE,
                "absolute end-3 top-3 z-10 size-7 max-sm:fixed max-sm:top-[calc(0.75rem+var(--studio-window-chrome-top,0px))]",
              )}
            >
              <HugeiconsIcon
                icon={Cancel01Icon}
                strokeWidth={1.75}
                className="size-3.5"
              />
            </button>
          </DialogClose>
          <div
            aria-hidden="true"
            className="relative h-[calc(248px*var(--ui-space-scale,1))] select-none overflow-hidden"
          >
            <Backdrop />
            <div
              key={at}
              className="absolute inset-0 motion-safe:fade-in motion-safe:slide-in-from-bottom-2 motion-safe:animate-in motion-safe:duration-300"
            >
              {page.scene}
            </div>
          </div>
          <div aria-live="polite" className="grid px-7 pt-6">
            {PAGES.map((each, index) => (
              <PageText key={each.title} page={each} shown={index === at} />
            ))}
          </div>
          <div className="flex items-center justify-between px-7 pt-7 pb-6">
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
              className="gap-2 px-5 py-2 text-ui-14"
              onClick={advance}
            >
              {last ? <PanelIcon className="size-4" /> : null}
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
