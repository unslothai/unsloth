// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import cardDark from "@/assets/side-panel-card-dark.webp?inline";
import cardLight from "@/assets/side-panel-card-light.webp?inline";
import introDark from "@/assets/side-panel-intro-dark.webp?inline";
import introLight from "@/assets/side-panel-intro-light.webp?inline";
import introNarrowDark from "@/assets/side-panel-intro-narrow-dark.webp?inline";
import introNarrowLight from "@/assets/side-panel-intro-narrow-light.webp?inline";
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
import { Folder02Icon, FolderOpenIcon } from "@/lib/folder-icons";
import { FilterHorizontalCircleIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import {
  ArrowTurnBackwardIcon,
  ArrowUp02Icon,
  Cancel01Icon,
  CheckListIcon,
  ComputerTerminal01Icon,
  Layers01Icon,
  File02Icon,
  FolderLibraryIcon,
  GitBranchIcon,
  GitCommitHorizontalIcon,
  GitPullRequestIcon,
  InternetIcon,
  LayoutAlignLeftIcon,
  LayoutAlignRightIcon,
  ListIcon,
  MessageCirclePlusIcon,
  PlusMinusSquare01Icon,
  PlusSignIcon,
  Search01Icon,
  SparklesIcon,
  ViewIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import {
  type FC,
  Fragment,
  type ReactNode,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";

// Kept across sign-ins and resets: only the X hides it.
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
  "flex cursor-pointer items-center justify-center rounded-full bg-background/60 dark:bg-background/40 text-foreground/70 backdrop-blur-md transition-colors hover:bg-background hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring";
const INSET =
  "bg-[color-mix(in_oklab,var(--foreground)_calc(5%*var(--contrast-wash-gain,1)),transparent)]";

/** Pictures: live blurs held 190 MB of video memory in WebKitGTK while on screen. */
const ARTWORK = {
  card: [{ light: cardLight, dark: cardDark, at: "" }],
  intro: [
    { light: introLight, dark: introDark, at: "max-[440px]:hidden" },
    { light: introNarrowLight, dark: introNarrowDark, at: "min-[440px]:hidden" },
  ],
};
const PICTURE = "absolute inset-0 bg-[length:100%_100%] forced-colors:hidden";

const Backdrop: FC<{ art: keyof typeof ARTWORK; className?: string }> = ({
  art,
  className,
}) => (
  <span
    className={cn(
      "absolute inset-0 block overflow-hidden bg-[#97e8ca] dark:bg-[#1f3f35]",
      className,
    )}
  >
    {ARTWORK[art].map(({ light, dark, at }) => (
      <Fragment key={light}>
        <span
          className={cn(PICTURE, at, "dark:hidden")}
          style={{ backgroundImage: `url("${light}")` }}
        />
        <span
          className={cn(PICTURE, at, "not-dark:hidden")}
          style={{ backgroundImage: `url("${dark}")` }}
        />
      </Fragment>
    ))}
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
  { icon: Layers01Icon, label: "browser.surfaces.activity" },
  { icon: FolderLibraryIcon, label: "browser.surfaces.files" },
  { icon: PlusMinusSquare01Icon, label: "browser.file.changes" },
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

const ActivityScene: FC = () => {
  const t = useT();
  const sections = [
    {
      title: t("browser.file.changes"),
      rows: [
        [
          PlusMinusSquare01Icon,
          t("chatExtras.edits.uncommitted"),
          <Counts key="counts" added={15} removed={1} />,
        ],
        [GitCommitHorizontalIcon, HISTORY[0].subject, null],
      ],
    },
    {
      title: t("browser.surfaces.activity"),
      rows: [
        [ComputerTerminal01Icon, "pytest", "1m 41s"],
        [Layers01Icon, t("browser.surfaces.activityFinished", { count: 14 }), null],
      ],
    },
  ] as const;
  return (
    <div
      className={cn(
        SHEET,
        "absolute inset-x-12 top-9 -bottom-4 flex overflow-hidden rounded-xl",
      )}
    >
      <div className="flex min-w-0 flex-1 flex-col gap-2.5 p-4">
        <span className="-mt-1.5 -me-1.5 mb-1 flex h-6 items-center gap-2 text-foreground">
          <Bar className="me-auto w-1/5" />
          <span className="flex size-6 items-center justify-center rounded-full bg-primary text-primary-foreground">
            <Icon icon={ListIcon} />
          </span>
          <Icon icon={FilterHorizontalCircleIcon} />
          <PanelIcon />
        </span>
        <Bubble className="mb-1 w-3/5" />
        <Bar className="w-11/12" />
        <Bar className="w-full" />
        <Bar className="w-3/5" />
        <Bubble className="my-1 w-2/5" />
        <Bar className="w-4/5" />
        <Bar className="w-11/12" />
      </div>
      <div className="flex w-[56%] shrink-0 flex-col border-border/60 border-s px-3.5 pt-3 text-foreground text-ui-12">
        <span className="font-medium text-ui-13">
          {t("chatFiles.summary.title")}
        </span>
        {sections.map(({ title, rows }) => (
          <div key={title} className="flex flex-col gap-2 pt-2.5">
            <span className="text-muted-foreground text-ui-11">{title}</span>
            {rows.map(([icon, label, meta]) => (
              <span key={label} className="flex min-w-0 items-center gap-2">
                <Icon icon={icon} className="text-muted-foreground" />
                <span className="min-w-0 flex-1 truncate">{label}</span>
                <span className="shrink-0 text-muted-foreground text-ui-11 tabular-nums">
                  {meta}
                </span>
              </span>
            ))}
          </div>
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

const EditsScene: FC = () => {
  const t = useT();
  return (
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
        <Counts added={1} removed={1} />
      </div>
      <div className="font-[ui-monospace,SFMono-Regular,Menlo,Consolas,monospace] text-foreground text-ui-11 leading-ui-21">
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
        <Counts added={14} removed={0} />
      </div>
      <div className={cn(EDGE, "mx-2.5 rounded-xl p-1.5")}>
        <div className="flex items-center gap-2 px-1.5 pt-1 pb-2.5 text-foreground">
          <span className="min-w-0 flex-1 truncate">{HISTORY[0].subject}</span>
          <Icon icon={SparklesIcon} className="text-muted-foreground" />
        </div>
        <span className="flex justify-end">
          <span className="flex items-center gap-1.5 rounded-full bg-foreground px-3 py-1 text-background text-ui-11">
            {t("chatExtras.git.commitPush")}
            <Icon icon={ArrowUp02Icon} className="size-3" />
          </span>
        </span>
      </div>
    </div>
  );
};

const HISTORY = [
  {
    subject: "Read dates from the file",
    by: "A",
    at: 0,
    ref: "monthly-totals",
  },
  { subject: "Merge main into monthly-totals", by: "G", at: 0 },
  { subject: "Fix the total for refunds", by: "L", at: 1, ref: "main" },
  { subject: "Skip empty rows", by: "A", at: 0 },
  { subject: "Load sales files faster", by: "G", at: 0 },
  { subject: "First version", by: "A", at: 0 },
] as const;

const HistoryScene: FC = () => {
  const t = useT();
  return (
    <div
      className={cn(
        SHEET,
        "absolute inset-x-12 top-9 -bottom-4 flex flex-col overflow-hidden rounded-xl px-2.5 pt-3 text-foreground text-ui-12",
      )}
    >
      <span
        className={cn(
          EDGE,
          "mx-1 mb-2 flex items-center gap-2 rounded-full px-3 py-1.5 text-muted-foreground text-ui-11",
        )}
      >
        <Icon icon={Search01Icon} className="size-3" />
        <span className="truncate">{t("chatExtras.git.searchCommits")}</span>
      </span>
      <div dir="ltr" className="relative flex flex-col">
        <svg
          aria-hidden="true"
          viewBox="0 0 28 168"
          fill="none"
          strokeWidth={1.5}
          className="absolute inset-y-0 left-1.5 h-full"
        >
          <path d="M8 14V168" className="stroke-violet-500" />
          <path
            d="M8 42C8 56 20 56 20 70C20 84 8 84 8 98"
            className="stroke-sky-500"
          />
          {HISTORY.map(({ subject, at }, index) => (
            <circle
              key={subject}
              cx={at ? 20 : 8}
              cy={14 + index * 28}
              r={3.5}
              className={at ? "fill-sky-500" : "fill-violet-500"}
            />
          ))}
        </svg>
        {HISTORY.map((commit) => (
          <span
            key={commit.subject}
            className="flex h-7 items-center gap-2 ps-10 pe-2"
          >
            <span className="min-w-0 flex-1 truncate">{commit.subject}</span>
            {"ref" in commit ? (
              <span className="flex shrink-0 items-center gap-1 rounded-full bg-muted px-2 py-0.5 text-muted-foreground text-ui-11">
                <Icon icon={GitBranchIcon} className="size-3" />
                {commit.ref}
              </span>
            ) : null}
            <span className="flex size-4.5 shrink-0 items-center justify-center rounded-full bg-muted text-muted-foreground text-ui-10">
              {commit.by}
            </span>
          </span>
        ))}
      </div>
    </div>
  );
};

const TREE: readonly {
  name: string;
  depth: number;
  open?: boolean;
  mark?: "M" | "U";
}[] = [
  { name: "docs", depth: 0, open: false },
  { name: "src", depth: 0, open: true },
  { name: "sales.py", depth: 1, mark: "M" },
  { name: "charts.py", depth: 1 },
  { name: "notes.md", depth: 0, mark: "U" },
];

const FolderScene: FC = () => {
  const t = useT();
  return (
    <div
      className={cn(
        SHEET,
        "absolute inset-x-16 top-9 -bottom-4 flex flex-col overflow-hidden rounded-xl px-3.5 pt-3.5 text-foreground text-ui-12",
      )}
    >
      <div className="flex items-center gap-2 px-1">
        <Icon icon={Folder02Icon} />
        <span className="flex-1 font-medium">sales-report</span>
        <span
          className={cn(
            INSET,
            "flex items-center gap-1.5 rounded-full px-2.5 py-1 text-muted-foreground text-ui-11",
          )}
        >
          <Icon icon={GitBranchIcon} className="size-3" />
          main
          <Icon icon={ChevronDownStandardIcon} className="size-3" />
        </span>
      </div>
      <span
        className={cn(
          EDGE,
          "mt-3 mb-1.5 flex items-center gap-2 rounded-full px-3 py-1.5 text-muted-foreground text-ui-11",
        )}
      >
        <Icon icon={Search01Icon} className="size-3" />
        <span className="truncate">{t("chatExtras.projectFiles.search")}</span>
      </span>
      {TREE.map(({ name, depth, open, mark }) => (
        <span
          key={name}
          className={cn(
            "flex items-center gap-2 rounded-full px-2 py-1.25",
            depth > 0 && "ps-7",
            name === "sales.py" && INSET,
          )}
        >
          {open === undefined ? (
            <Icon icon={File02Icon} className="ms-5 text-muted-foreground" />
          ) : (
            <>
              <Icon
                icon={open ? ChevronDownStandardIcon : ChevronRightStandardIcon}
                className="size-3 text-muted-foreground"
              />
              <Icon
                icon={open ? FolderOpenIcon : Folder02Icon}
                className="text-muted-foreground"
              />
            </>
          )}
          <span className="flex-1">{name}</span>
          {mark ? (
            <span className="pe-1 text-muted-foreground text-ui-11">
              {mark}
            </span>
          ) : null}
        </span>
      ))}
    </div>
  );
};

type Text = Extract<
  TranslationKey,
  `composerModelPicker.announcement.${string}`
> extends `composerModelPicker.announcement.${infer Key}`
  ? Key
  : never;

type Page = {
  title: Text;
  description: Text;
  /** No icon: the panel's own, which follows the side it is on. */
  features: readonly (readonly [IconSvgElement | null, Text])[];
  scene: ReactNode;
};

const PAGES: readonly Page[] = [
  {
    title: "title",
    description: "description",
    features: [
      [null, "features.toggle"],
      [FilterHorizontalCircleIcon, "features.runSettings"],
      [MessageCirclePlusIcon, "features.sideQuestion"],
    ],
    scene: <PanelScene />,
  },
  {
    title: "folderTitle",
    description: "folderDescription",
    features: [
      [Folder02Icon, "features.chooseFolder"],
      [Search01Icon, "features.projectFiles"],
      [GitBranchIcon, "features.branches"],
    ],
    scene: <FolderScene />,
  },
  {
    title: "stepsTitle",
    description: "stepsDescription",
    features: [
      [ListIcon, "features.openActivity"],
      [CheckListIcon, "features.summary"],
      [ViewIcon, "features.openStep"],
    ],
    scene: <ActivityScene />,
  },
  {
    title: "editsTitle",
    description: "editsDescription",
    features: [
      [PlusMinusSquare01Icon, "features.compare"],
      [SparklesIcon, "features.commitMessage"],
      [GitPullRequestIcon, "features.push"],
    ],
    scene: <EditsScene />,
  },
  {
    title: "historyTitle",
    description: "historyDescription",
    features: [
      [GitBranchIcon, "features.graph"],
      [GitCommitHorizontalIcon, "features.openCommit"],
      [ArrowTurnBackwardIcon, "features.undo"],
    ],
    scene: <HistoryScene />,
  },
];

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
        {t(`composerModelPicker.announcement.${page.title}`)}
      </Title>
      <Description className="text-pretty text-ui-14 leading-relaxed">
        {t(`composerModelPicker.announcement.${page.description}`)}
      </Description>
      <ul className="mt-2.5 flex flex-col gap-2.5 text-foreground text-ui-13">
        {page.features.map(([icon, text]) => (
          <li key={text} className="flex items-start gap-3">
            {icon ? (
              <Icon icon={icon} className="mt-0.5 size-4 text-primary" />
            ) : (
              <PanelIcon className="mt-0.5 size-4 text-primary" />
            )}
            {t(`composerModelPicker.announcement.${text}`)}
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
    <Backdrop art="card" className="[mask-image:linear-gradient(to_right,transparent,black_60%)]" />
    <span
      className={cn(
        SHEET,
        "absolute start-8 end-11 top-6 -bottom-3 flex overflow-hidden rounded-lg",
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
  const onboarding = useOnboardingStore((s) => s.pages !== null);
  const underHint = usePlusMenuHintOnScreen();
  const panelAvailable = useBrowserPanelAvailable();
  const [open, setOpen] = useState(false);
  const [at, setAt] = useState(0);
  const openPanelOnClose = useRef(false);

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
            "[@media(max-height:34rem)]:hidden",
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
              <Icon icon={Cancel01Icon} className="size-3" />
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
              <Icon icon={Cancel01Icon} />
            </button>
          </DialogClose>
          <div
            aria-hidden="true"
            className="relative h-[calc(248px*var(--ui-space-scale,1))] select-none overflow-hidden"
          >
            <Backdrop art="intro" />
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
